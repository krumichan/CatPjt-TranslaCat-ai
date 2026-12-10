from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from app.ai.providers.gemini.client import GeminiService, GeminiTtsQuotaCooldownError


class _FakeModels:
    # 합성 응답 목록을 복사하고 실행 횟수를 0으로 초기화한다.
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    # SDK 호출을 한 건 기록하고 준비한 합성 응답을 순서대로 반환한다.
    async def generate_content(self, **kwargs):
        del kwargs
        self.calls += 1
        return self.responses.pop(0)


# 음성 파트가 비어 있는 합성 SDK 응답을 반환한다.
def _empty_response():
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))])


# PCM 바이트가 포함돼 WAV 생성으로 이어질 수 있는 합성 SDK 응답을 반환한다.
def _audio_response():
    inline = SimpleNamespace(data=b"\x01\x00" * 2400)
    part = SimpleNamespace(inline_data=inline)
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])


class GeminiTtsRetryTest(IsolatedAsyncioTestCase):
    # 서비스의 공용 쿼터 상태를 초기화해 앞선 실행이 재시도 검증에 영향을 주지 않게 한다.
    def setUp(self):
        GeminiService._tts_quota_cooldown_until = 0.0

    # 최초 빈 응답 뒤 한 번만 대기·재시도하고 정상 PCM을 WAV로 반환하는지 확인한다.
    async def test_empty_audio_response_is_retried_then_succeeds(self):
        models = _FakeModels([_empty_response(), _audio_response()])
        service = GeminiService()
        service._client = SimpleNamespace(aio=SimpleNamespace(models=models))

        with patch(
            "app.ai.providers.gemini.client.asyncio.sleep",
            new=AsyncMock(),
        ) as sleep:
            result = await service.synthesize_speech(
                text="こんにちは",
                voice="Kore",
                language="ja",
                speed="NORMAL",
            )

        # 반환된 WAV와 실제 호출 횟수를 함께 검사해 대기가 호출을 중복시키지 않는지 확인한다.
        self.assertEqual(2, models.calls)
        self.assertTrue(result.audio_bytes.startswith(b"RIFF"))
        sleep.assert_awaited_once()

    # 허용한 재시도까지 모두 음성 파트가 비면 ValueError를 반환하고 추가 송신을 시작하지 않는지 확인한다.
    async def test_empty_audio_response_fails_after_bounded_retries(self):
        models = _FakeModels([_empty_response(), _empty_response(), _empty_response()])
        service = GeminiService()
        service._client = SimpleNamespace(aio=SimpleNamespace(models=models))

        with patch(
            "app.ai.providers.gemini.client.asyncio.sleep",
            new=AsyncMock(),
        ) as sleep:
            with self.assertRaisesRegex(ValueError, "no audio part"):
                await service.synthesize_speech(
                    text="こんにちは",
                    voice="Kore",
                    language="ja",
                    speed="NORMAL",
                )

        self.assertEqual(3, models.calls)
        self.assertEqual(2, sleep.await_count)


class _QuotaError(RuntimeError):
    # 대기 시간이 포함된 SDK 쿼터 응답의 예외 형태를 모의한다.
    def __init__(self):
        super().__init__(
            "429 RESOURCE_EXHAUSTED. {'error': {'details': "
            "[{'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
            "'retryDelay': '41520s'}]}}"
        )


class GeminiTtsQuotaCooldownTest(IsolatedAsyncioTestCase):
    # 쿼터 검증 시작 전에 기존 쿨다운을 없애 첫 요청은 공급자에 전달되도록 한다.
    def setUp(self):
        GeminiService._tts_quota_cooldown_until = 0.0

    # SDK 쿼터 응답의 대기 시간을 읽어 후속 합성을 즉시 429로 돌려주며 추가 호출은 차단하는지 확인한다.
    async def test_retry_info_activates_fail_fast_quota_cooldown(self):
        class _RaisingModels:
            # 첫 SDK 오류 전후의 전송 횟수를 비교할 카운터를 준비한다.
            def __init__(self):
                self.calls = 0

            # 합성 요청을 기록한 뒤 고정 쿼터 예외를 전달한다.
            async def generate_content(self, **kwargs):
                del kwargs
                self.calls += 1
                raise _QuotaError()

        models = _RaisingModels()
        service = GeminiService()
        service._client = SimpleNamespace(aio=SimpleNamespace(models=models))

        with self.assertRaises(_QuotaError):
            await service.synthesize_speech(
                text="こんにちは", voice="Kore", language="ja", speed="NORMAL"
            )
        self.assertEqual(1, models.calls)

        # 첫 원인 예외를 관측한 뒤 후속 요청을 보내야 공용 쿨다운에서 차단되는지 검증할 수 있다.
        with self.assertRaises(GeminiTtsQuotaCooldownError) as raised:
            await service.synthesize_speech(
                text="次の文", voice="Kore", language="ja", speed="NORMAL"
            )
        self.assertGreater(raised.exception.retry_after_seconds, 41_000)
        self.assertEqual(429, raised.exception.status_code)
        self.assertEqual(1, models.calls)

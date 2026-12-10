from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import httpx2 as httpx
import pytest
import pytest_asyncio
from openai import AsyncOpenAI

from app.core.config import settings
from app.features.voice_translation.errors import VoicePipelineException
from app.features.voice_translation.language import LanguageStateManager
from app.features.voice_translation.transcribe_stt import OpenAITranscribeVoiceSttProvider
from app.schemas.voice_translation import VoiceErrorCode

PCM = b"\x01\x00" * 1600


# 합성 키로 만든 테스트 SDK 목록을 제공하고 테스트 종료 시 등록한 연결을 닫는다.
@pytest_asyncio.fixture
async def clients() -> AsyncIterator[list[AsyncOpenAI]]:
    # 준비 / 정리: 실제 자격 증명과 네트워크를 사용하지 않는다.
    created: list[AsyncOpenAI] = []
    yield created
    for client in created:
        await client.close()


# 주입한 메모리 HTTP 응답과 지정한 확정 슬롯 수로 전사 제공자를 초기화한다. 테스트가 닫을 SDK를 목록에 추가한다.
def provider_for(
    clients: list[AsyncOpenAI],
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
    *,
    max_concurrency: int = 4,
) -> OpenAITranscribeVoiceSttProvider:
    client = AsyncOpenAI(
        api_key="synthetic-test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=2,
    )
    clients.append(client)
    return OpenAITranscribeVoiceSttProvider(client=client, max_concurrency=max_concurrency)


def transcript(*languages: str) -> dict[str, Any]:
    return {
        "text": "Synthetic spoken sentence.",
        "languages": [{"code": item} for item in languages],
    }


# 확정과 미리보기 모두 원본 PCM만 메모리 WAV로 전송하고, 강제 언어와 문맥 없이 지원 코드를 감지하는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("is_final", [True, False])
@pytest.mark.parametrize(
    "language,expected", [("en", "en"), ("ko", "ko"), ("ja", "ja"), ("jpn", "ja")]
)
async def test_final_and_preview_detect_language_without_forcing_or_invented_scores(
    clients: list[AsyncOpenAI], language: str, expected: str, is_final: bool
):
    # 준비
    captured: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.content)
        return httpx.Response(200, json=transcript(language))

    provider = provider_for(clients, handler)

    # 실행: 수동 언어 및 이전 문맥은 외부 인식의 언어를 강제하지 않는다.
    result = await provider.transcribe_pcm(
        PCM, language="en", is_final=is_final, initial_prompt="Previous sentence."
    )

    # 검증: 오디오는 메모리 WAV에만 포장되며 final/preview 모두 동일한 감지 계약이다.
    assert result.language == expected
    assert result.language_confidence is None
    assert result.no_speech_probability is None
    assert result.trusted_language
    assert result.model == "gpt-transcribe"
    assert not provider.supports_partial
    assert provider.partial_available
    assert len(captured) == 1
    body = captured[0]
    assert b"gpt-transcribe" in body and b'name="response_format"\r\n\r\njson' in body
    assert b'name="language"' not in body and b'name="languages"' not in body
    assert b'name="prompt"' not in body
    with wave.open(io.BytesIO(body[body.index(b"RIFF") :]), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        assert wav.readframes(wav.getnframes()) == PCM


# 언어가 없거나 미확정 또는 지원 언어가 여럿이면 자막을 보존하되 특정 언어를 확정하지 않는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("languages", [[], ["und"], ["en", "ja"]])
async def test_unknown_or_mixed_supported_language_does_not_claim_one_language(
    clients: list[AsyncOpenAI], languages: list[str]
):
    # 준비
    provider = provider_for(clients, lambda _: httpx.Response(200, json=transcript(*languages)))

    # 실행
    result = await provider.transcribe_pcm(PCM, language="en", is_final=False)

    # 검증
    assert result.text
    assert result.language is None and not result.trusted_language


# 지원하지 않는 언어 코드가 들어와도 이전 잠금 언어로 재해석하지 않고 비지원 오류를 내는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("languages", [["fr"], ["en", "fr"], ["zh-cn"]])
async def test_unsupported_language_cannot_become_previously_locked_language(
    clients: list[AsyncOpenAI], languages: list[str]
):
    # 준비: 이전 영어 잠금보다 새 비지원 언어 감지를 우선한다.
    provider = provider_for(clients, lambda _: httpx.Response(200, json=transcript(*languages)))
    state = LanguageStateManager(
        lock_confidence=0.8,
        switch_confidence=0.85,
        switch_consecutive_count=3,
        initial_locked_language="en",
    )

    # 실행
    result = await provider.transcribe_pcm(PCM, language=None, is_final=True)

    # 검증
    assert not result.trusted_language
    with pytest.raises(VoicePipelineException) as error:
        state.observe(result.language, None, trusted_language=result.trusted_language)
    assert error.value.code == VoiceErrorCode.UNSUPPORTED_LANGUAGE


# 필수 필드 누락과 잘못된 언어·길이를 재시도 불가 오류로 처리하고 공급자 본문은 공개 응답에 넣지 않는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"text": "missing language field"},
        {"text": 123, "languages": [{"code": "en"}]},
        {"text": "test", "languages": None},
        {"text": "test", "languages": ["en"]},
        {"text": "test", "languages": [{"code": 123}]},
        {"text": "test", "languages": [{"code": "english"}]},
        {"text": "test", "languages": [{"code": ""}]},
        {"text": "x" * 10_001, "languages": []},
        {"text": "test", "languages": [{"code": "en"}] * 33},
    ],
)
async def test_invalid_provider_payload_is_nonretryable_and_redacted(
    clients: list[AsyncOpenAI], payload: dict[str, Any]
):
    # 준비
    provider = provider_for(clients, lambda _: httpx.Response(200, json=payload))

    # 실행 / 검증
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(PCM, language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.STT_FAILED
    assert not error.value.retryable
    assert "missing language" not in error.value.public_message


# 빈 자막 응답과 요청 전 디지털 무음에서 모두 가짜 확률을 만들지 않고 무음 입력은 업로드하지 않는지 확인한다.
@pytest.mark.asyncio
async def test_empty_response_and_digital_silence_do_not_create_probability(
    clients: list[AsyncOpenAI],
):
    # 준비
    calls = 0

    # 외부 요청 수를 기록하고 텍스트가 비어 있으며 언어도 없는 응답을 만든다.
    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"text": "  ", "languages": []})

    provider = provider_for(clients, handler)

    # 실행
    empty = await provider.transcribe_pcm(PCM, language=None, is_final=True)
    silent = await provider.transcribe_pcm(bytes(3200), language=None, is_final=False)

    # 검증: 무음 PCM은 업로드하지 않으며 점수 부재를 실제 확률로 바꾸지 않는다.
    assert calls == 1
    for result in [empty, silent]:
        assert result.text == "" and not result.trusted_language
        assert result.no_speech_probability is None


# 전체가 0인 입력도 16비트 샘플이 잘렸으면 무음 단축 경로 전에 거부하고 외부 호출을 생략하는지 확인한다.
@pytest.mark.asyncio
async def test_invalid_pcm_is_rejected_before_silence_shortcut(clients: list[AsyncOpenAI]):
    # 준비
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Invalid PCM must not upload")

    provider = provider_for(clients, handler)

    # 실행 / 검증
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(b"\x00", language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.INVALID_AUDIO_FRAME


# 미리보기 HTTP가 완료되지 않아도 별도 슬롯의 확정 전사가 먼저 반환되는지 확인한다.
@pytest.mark.asyncio
async def test_blocked_preview_does_not_occupy_final_slot(clients: list[AsyncOpenAI]):
    # 준비: 하나의 preview가 멈춘 동안 최종 인식을 시작한다.
    release = asyncio.Event()
    preview_started = asyncio.Event()
    calls = 0

    # 첫 요청만 신호를 보내고 기다린다. 두 번째 요청은 바로 반환해 두 슬롯의 독립성을 비교하게 한다.
    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            preview_started.set()
            await release.wait()
        return httpx.Response(200, json=transcript("en"))

    provider = provider_for(clients, handler, max_concurrency=1)
    preview = asyncio.create_task(provider.transcribe_pcm(PCM, language=None, is_final=False))
    try:
        await asyncio.wait_for(preview_started.wait(), 1)

        # 실행 / 검증: preview 완료를 기다리지 않고 final이 반환된다.
        final = await asyncio.wait_for(
            provider.transcribe_pcm(PCM, language=None, is_final=True), 1
        )
        assert final.text and calls == 2
        assert not preview.done()
    finally:
        release.set()
        await preview


# 확정과 미리보기 모두 외부 실행과 슬롯 대기를 같은 기한으로 제한하고 다음 요청에 슬롯을 돌려주는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("is_final", [True, False])
async def test_deadline_includes_slot_wait_and_capacity_recovers(
    clients: list[AsyncOpenAI], monkeypatch: pytest.MonkeyPatch, is_final: bool
):
    # 준비: 실행 요청과 자리 대기 요청 모두 기한 안에 반환해야 한다.
    monkeypatch.setattr(settings, "AI_VOICE_STT_FINAL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(settings, "AI_VOICE_STT_PARTIAL_TIMEOUT_SECONDS", 0.05)
    release = asyncio.Event()

    async def handler(_: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200, json=transcript("en"))

    provider = provider_for(clients, handler, max_concurrency=1)

    # 실행
    results = await asyncio.gather(
        *(provider.transcribe_pcm(PCM, language=None, is_final=is_final) for _ in range(2)),
        return_exceptions=True,
    )

    # 검증: 취소 후 같은 슬롯을 후속 호출이 다시 사용할 수 있다.
    assert all(
        isinstance(result, VoicePipelineException) and result.code == VoiceErrorCode.STT_TIMEOUT
        for result in results
    )
    release.set()
    assert (await provider.transcribe_pcm(PCM, language=None, is_final=is_final)).text


# 공급자의 4xx·5xx 응답을 한 번만 받고 상태별 재시도 표시를 반환하되 원문은 노출하지 않는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("status,retryable", [(400, False), (401, False), (429, True), (500, True)])
async def test_http_failure_is_redacted_and_never_retried(
    clients: list[AsyncOpenAI], status: int, retryable: bool
):
    # 준비
    calls = 0

    # 상태 코드별로 고정한 가짜 오류 응답을 돌려주고 스스로 재시도했는지 호출 횟수로 관찰한다.
    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": {"message": "Private provider details"}})

    provider = provider_for(clients, handler)

    # 실행 / 검증
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(PCM, language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.STT_FAILED
    assert error.value.retryable is retryable
    assert "Private" not in error.value.public_message
    assert calls == 1


# SDK가 시간 초과를 일으켜도 같은 요청을 다시 보내지 않고 전용 STT 타임아웃을 반환하는지 확인한다.
@pytest.mark.asyncio
async def test_sdk_timeout_preserves_timeout_code_without_retries(clients: list[AsyncOpenAI]):
    # 준비
    calls = 0

    # 호출을 기록하고 HTTP 클라이언트의 읽기 타임아웃을 직접 발생시킨다.
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    provider = provider_for(clients, handler)

    # 실행 / 검증
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(PCM, language=None, is_final=False)
    assert error.value.code == VoiceErrorCode.STT_TIMEOUT
    assert calls == 1


# 어댑터가 닫힌 뒤 슬롯을 얻는 요청은 업로드하지 않고, 주입된 SDK는 닫지 않는지 확인한다.
@pytest.mark.asyncio
async def test_shutdown_blocks_queued_upload_and_preserves_borrowed_client(
    clients: list[AsyncOpenAI],
):
    # 준비: 한 요청 실행 중 다른 요청은 같은 preview 슬롯을 기다린다.
    release = asyncio.Event()
    started = asyncio.Event()
    calls = 0

    # 실행 중 호출이 확보된 것을 알려 주고 해제까지 기다려 두 번째 요청을 대기 상태에 둘 수 있게 한다.
    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return httpx.Response(200, json=transcript("en"))

    provider = provider_for(clients, handler)
    active = asyncio.create_task(provider.transcribe_pcm(PCM, language=None, is_final=False))
    await asyncio.wait_for(started.wait(), 1)
    waiting = asyncio.create_task(provider.transcribe_pcm(PCM, language=None, is_final=False))
    await asyncio.sleep(0)

    # 실행
    await provider.shutdown()
    release.set()
    results = await asyncio.gather(active, waiting, return_exceptions=True)

    # 검증: 대기 요청은 종료 후 새 업로드를 하지 않는다. 주입 SDK는 호출자가 닫는다.
    assert calls == 1 and not provider.ready and not provider.partial_available
    assert not clients[-1].is_closed()
    assert isinstance(results[1], VoicePipelineException)
    assert results[1].code == VoiceErrorCode.MODEL_NOT_READY


# 직접 만든 클라이언트만 종료하고 키 없는 인스턴스는 준비되지 않으며 허용 범위 밖의 슬롯은 거부하는지 확인한다.
@pytest.mark.asyncio
async def test_owned_client_is_closed_and_missing_key_is_not_ready():
    # 준비
    owned = OpenAITranscribeVoiceSttProvider(api_key="synthetic-test-key")
    missing = OpenAITranscribeVoiceSttProvider(api_key="")

    # 실행
    await owned.shutdown()

    # 검증
    assert not owned.ready and not missing.ready
    assert owned._client is not None and owned._client.is_closed()
    with pytest.raises(ValueError):
        OpenAITranscribeVoiceSttProvider(api_key="", max_concurrency=5)
    with pytest.raises(ValueError):
        OpenAITranscribeVoiceSttProvider(api_key="", max_preview_concurrency=3)

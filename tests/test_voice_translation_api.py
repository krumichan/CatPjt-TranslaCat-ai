from __future__ import annotations

import asyncio
import struct
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.ai.ports import VoiceTranslationGenerationResult
from app.api.internal import voice as voice_api
from app.core.config import settings
from app.features.voice_translation.stream import VoiceStreamApplicationService
from app.features.voice_translation.stt import VoiceSttResult
from app.features.voice_translation.translation import VoiceTranslationService


# 지정한 진폭과 길이의 16kHz 16비트 PCM 프레임을 리틀엔디언 바이트로 만든다.
def pcm_frame(value: int, duration_ms: int = 100) -> bytes:
    return struct.pack("<h", value) * (16 * duration_ms)


# 내부 WebSocket 시험에 사용할 PCM 형식, 언어 및 경계 감지 옵션이 포함된 시작 요청을 반환한다.
def stream_open_payload():
    return {
        "type": "STREAM_OPEN",
        "requestId": "trace-api-1",
        "sessionId": "session-api-1",
        "channel": "SELF",
        "mode": "MIC",
        "sourceLanguageMode": "AUTO",
        "manualSourceLanguage": None,
        "targetLanguage": "ja",
        "audioFormat": {
            "encoding": "PCM_S16LE",
            "sampleRate": 16000,
            "channels": 1,
            "frameDurationMs": 100,
        },
        "policy": {
            "endpointingSilenceMs": 300,
            "minUtteranceDurationMs": 250,
            "maxUtteranceDurationMs": 10000,
            "languageLockConfidence": 0.80,
            "languageSwitchConfidence": 0.85,
            "languageSwitchConsecutiveCount": 3,
        },
    }


class ApiSttProvider:
    model_version = "api-fake-stt"

    # 테스트에서 관찰할 STT 준비 상태를 설정한다.
    def __init__(self, *, ready: bool = True) -> None:
        self.ready = ready

    # 실제 음원을 읽지 않고 부분 또는 최종 인식의 길이가 다른 합성 한국어 결과를 반환한다.
    async def transcribe_pcm(
        self,
        pcm_bytes: bytes,
        *,
        language: str | None,
        is_final: bool,
        initial_prompt: str | None = None,
    ) -> VoiceSttResult:
        del pcm_bytes, language, initial_prompt
        await asyncio.sleep(0)
        return VoiceSttResult(
            text="안녕하세요" if is_final else "안녕",
            language="ko",
            language_confidence=0.97,
            no_speech_probability=0.01,
            provider="fake",
            model="api-fake-stt",
        )


class ApiTranslationProvider:
    ready = True

    # 재시도 멱등성을 검증할 수 있도록 합성 번역 호출 수를 초기화한다.
    def __init__(self) -> None:
        self.calls = 0

    # 호출 횟수를 올리고 합성 일본어 번역을 반환한다. 실제 공급자를 호출하지 않는다.
    async def translate_voice_utterance(
        self,
        *,
        source_text: str,
        source_language: str,
        target_language: str,
        previous_source_text: str | None = None,
    ) -> VoiceTranslationGenerationResult:
        del source_text, source_language, target_language, previous_source_text
        self.calls += 1
        return VoiceTranslationGenerationResult(
            translated_text="こんにちは",
            source_reading_tokens=[],
            provider="fake",
            model="api-fake-translation",
        )


class VoiceTranslationApiTest(unittest.TestCase):
    # 음성 라우터만 등록한 ASGI 앱과 공급자 대역을 준비하고, 복구할 기존 인증 키를 보관한다.
    @classmethod
    def setUpClass(cls):
        cls.original_api_key = settings.SERVER_API_KEY
        settings.SERVER_API_KEY = "internal-secret"
        cls.translation_provider = ApiTranslationProvider()
        cls.translation_service = VoiceTranslationService(
            cls.translation_provider,
            max_retries=0,
        )
        cls.stream_service = VoiceStreamApplicationService(
            stt_provider=ApiSttProvider(),
            translation_service=cls.translation_service,
        )

        # 서비스와 합성 키를 정한 뒤 필요한 라우트에 대역을 연결한다. 다른 앱 초기화와 외부 제공자는 관여하지 않는다.
        app = FastAPI()
        app.include_router(voice_api.router, prefix="/internal/v1")
        app.dependency_overrides[voice_api.get_voice_stream_service] = lambda: cls.stream_service
        app.dependency_overrides[voice_api.get_voice_translation_service] = (
            lambda: cls.translation_service
        )
        cls.client = TestClient(app)

    # 테스트 클라이언트를 닫고 다른 테스트가 사용할 원래 서버 키를 복구한다.
    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        settings.SERVER_API_KEY = cls.original_api_key

    # 서비스 인증 후 유음과 무음을 보내며 시작·최종 인식·번역 완료의 순서와 종료 상태를 확인한다.
    def test_internal_websocket_contract_and_event_order(self):
        with self.client.websocket_connect(
            "/internal/v1/voice/streams",
            headers={"X-API-KEY": "internal-secret"},
        ) as websocket:
            websocket.send_json(stream_open_payload())
            ready = websocket.receive_json()
            self.assertEqual(ready["type"], "STREAM_READY")
            self.assertEqual(ready["requestId"], "trace-api-1")

            # 준비를 확인한 뒤 유음을 보내고 이어서 무음을 넣어 실제 발화 경계에서 최종화를 시작한다.
            for _ in range(4):
                websocket.send_bytes(pcm_frame(4000))
            for _ in range(3):
                websocket.send_bytes(pcm_frame(0))

            event_types = []
            completed = None
            for _ in range(8):
                event = websocket.receive_json()
                event_types.append(event["type"])
                if event["type"] == "VOICE_PIPELINE_COMPLETED":
                    completed = event
                    break

            self.assertIsNotNone(completed)
            self.assertLess(
                event_types.index("SPEECH_STARTED"),
                event_types.index("TRANSCRIPT_FINAL"),
            )
            self.assertLess(
                event_types.index("TRANSCRIPT_FINAL"),
                event_types.index("VOICE_PIPELINE_COMPLETED"),
            )
            assert completed is not None
            self.assertEqual(completed["translatedText"], "こんにちは")
            self.assertNotIn("provider", completed)

            # 최종 번역을 검증한 뒤 정상 종료를 보내 열린 세션이 남지 않는지 확인한다.
            websocket.send_json({"type": "STREAM_CLOSE", "reason": "TEST_DONE"})
            closed = websocket.receive_json()
            self.assertEqual(closed["type"], "STREAM_CLOSED")

        self.assertEqual(self.stream_service.active_stream_count, 0)

    # 서비스 키가 없는 연결은 음성 세션을 시작하기 전에 WebSocket 인증 코드로 닫히는지 확인한다.
    def test_websocket_rejects_missing_service_credential(self):
        with self.assertRaises(WebSocketDisconnect) as caught:
            with self.client.websocket_connect("/internal/v1/voice/streams"):
                pass
        self.assertEqual(caught.exception.code, 4401)

    # 지원하지 않는 인코딩으로 시작하면 구조화된 음성 형식 오류 이벤트가 오는지 확인한다.
    def test_stream_open_maps_unsupported_format_to_typed_error(self):
        payload = stream_open_payload()
        payload["audioFormat"]["encoding"] = "OPUS"
        with self.client.websocket_connect(
            "/internal/v1/voice/streams",
            headers={"X-API-KEY": "internal-secret"},
        ) as websocket:
            websocket.send_json(payload)
            failure = websocket.receive_json()
            self.assertEqual(failure["type"], "VOICE_PIPELINE_FAILED")
            self.assertEqual(
                failure["error"]["code"],
                "VOICE_AI_UNSUPPORTED_AUDIO_FORMAT",
            )

    # 이미 열린 연결에서 스트림 시작을 다시 보내면 잘못된 요청 오류를 전달하고 연결을 닫는지 확인한다.
    def test_second_stream_open_is_rejected(self):
        with self.client.websocket_connect(
            "/internal/v1/voice/streams",
            headers={"X-API-KEY": "internal-secret"},
        ) as websocket:
            websocket.send_json(stream_open_payload())
            self.assertEqual(websocket.receive_json()["type"], "STREAM_READY")
            websocket.send_json(stream_open_payload())
            failure = websocket.receive_json()
            self.assertEqual(failure["type"], "VOICE_PIPELINE_FAILED")
            self.assertEqual(
                failure["error"]["code"],
                "VOICE_AI_INVALID_STREAM_OPEN",
            )
            self.assertEqual(websocket.receive_json()["type"], "STREAM_CLOSED")

    # 같은 세션·세그먼트의 번역 재시도를 두 번 보내도 동일한 camelCase 응답을 반환하며 제공자는 한 번만 호출하는지 확인한다.
    def test_translation_retry_uses_camel_case_and_is_idempotent(self):
        before = self.translation_provider.calls
        payload = {
            "requestId": "retry-api-1",
            "sessionId": "session-api-1",
            "segmentId": 101,
            "sourceText": "안녕하세요",
            "sourceLanguage": "ko",
            "targetLanguage": "ja",
        }

        # 같은 요청 키와 동일한 본문을 연달아 보내야 둘째 요청이 별도 실행을 만들지 않는지 확인할 수 있다.
        first = self.client.post(
            "/internal/v1/voice/translation/retry",
            headers={"X-API-KEY": "internal-secret"},
            json=payload,
        )
        second = self.client.post(
            "/internal/v1/voice/translation/retry",
            headers={"X-API-KEY": "internal-secret"},
            json=payload,
        )
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json(), second.json())
        self.assertEqual(first.json()["translatedText"], "こんにちは")
        self.assertEqual(self.translation_provider.calls, before + 1)

    # 준비 URL도 서비스 키를 요구하고 인증 후에만 상태와 활성 스트림 수를 반환하는지 확인한다.
    def test_readiness_is_service_authenticated(self):
        unauthorized = self.client.get("/internal/v1/voice/readiness")
        self.assertEqual(unauthorized.status_code, 401)

        ready = self.client.get(
            "/internal/v1/voice/readiness",
            headers={"X-API-KEY": "internal-secret"},
        )
        self.assertEqual(ready.status_code, 200)
        self.assertTrue(ready.json()["ready"])
        self.assertEqual(ready.json()["activeStreams"], 0)


if __name__ == "__main__":
    unittest.main()

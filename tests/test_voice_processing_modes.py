from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from app.features.voice_translation.errors import VoicePipelineException
from app.features.voice_translation.local_translation import LocalVoiceTranslationProvider
from app.features.voice_translation.stream import (
    VoiceProcessingProviders,
    VoiceStreamApplicationService,
    _preserves_transcript_coverage,
)
from app.features.voice_translation.stt import VoiceSttResult
from app.features.voice_translation.translation import VoiceTranslationService
from app.schemas.voice_translation import (
    VoicePipelineCompletedEvent,
    VoicePipelineFailedEvent,
    VoiceProcessingMode,
    VoiceStreamOpen,
)
from tests.test_voice_translation import pcm_frame, stream_open_payload


@pytest.mark.parametrize(
    ("original", "candidate", "accepted"),
    [
        ("이번 배포는 on Thursday.", "이번 발표는.", False),
        ("이번 배포는 on Thursday", "이번 배포는 on Thursday.", True),
        ("", "Not Friday.", True),
        ("Do not send the report.", "", False),
    ],
)
def test_selective_recognition_preserves_mixed_utterance_coverage(original, candidate, accepted):
    """재인식으로 원문의 일부가 빠지는 경우와 최초 인식이 비어 있는 경우를 구분한다."""
    assert _preserves_transcript_coverage(original, candidate) is accepted


@pytest.mark.asyncio
async def test_free_stream_uses_only_local_recognition_and_translation():
    """언어가 바뀐 두 문장을 무료 경로로 처리하고 외부 공급자 호출이 없는지 확인한다."""
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/languages":
            return httpx.Response(200, json=[
                {"code": code, "targets": ["ko", "en", "ja"]} for code in ("ko", "en", "ja")
            ])
        return httpx.Response(200, json={"translatedText": "보내지 마세요."})

    # 준비: 클라우드 대신 해당 세션에만 로컬 공급자 경로를 구성한다.
    external = AsyncMock(ready=True)
    local_stt = AsyncMock(ready=True, model_version="base")
    local_stt.transcribe_pcm.return_value = VoiceSttResult(
        "送らないでください。 Do not send it.", "ja", 0.9, None, "faster-whisper", "base",
    )
    translator = LocalVoiceTranslationProvider(enabled=True, transport=httpx.MockTransport(respond))
    service = VoiceStreamApplicationService(
        stt_provider=external,
        translation_service=external,
        processing_providers={
            VoiceProcessingMode.FREE: VoiceProcessingProviders(
                local_stt, VoiceTranslationService(translator), supports_target=translator.supports_target,
            ),
        },
    )

    # 실행: 가짜 인식기를 사용하되 일반 스트림의 발화 구분과 확정 이벤트를 통과한다.
    stream = await service.open_stream(VoiceStreamOpen.model_validate(
        stream_open_payload(processingMode="FREE", targetLanguage="ko"),
    ))
    try:
        for value in [4000] * 7 + [0] * 6:
            await stream.feed_audio(pcm_frame(value))
        async with asyncio.timeout(3):
            while not isinstance(event := await stream.next_event(), VoicePipelineCompletedEvent):
                assert not isinstance(event, VoicePipelineFailedEvent), event

        # 검증: 자동 언어로 문장을 각각 번역하고 동일한 음성을 유료 모델로 보내지 않는다.
        assert local_stt.transcribe_pcm.await_count == 1
        external.transcribe_pcm.assert_not_awaited()
        external.translate.assert_not_awaited()
        assert [request.url.host for request in requests] == ["voice-local-translate"] * 3
        assert [json.loads(request.content)["source"] for request in requests[1:]] == ["auto", "auto"]
    finally:
        await service.release_stream(stream)


@pytest.mark.asyncio
async def test_free_endpoint_never_follows_redirects():
    """로컬 번역기가 외부 주소를 돌려주어도 원문을 다시 보내지 않는다."""
    sent = []

    def redirect(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://example.invalid/translate"})

    provider = LocalVoiceTranslationProvider(enabled=True, transport=httpx.MockTransport(redirect))

    with pytest.raises(VoicePipelineException):
        await provider.translate_voice_utterance(
            source_text="Voice QA text", source_language="en", target_language="ja",
        )
    assert sent == ["voice-local-translate"]

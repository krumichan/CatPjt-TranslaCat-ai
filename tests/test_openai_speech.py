from __future__ import annotations

import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai.provider_factory import (
    create_speech_synthesis_provider,
    create_text_generation_provider,
)
from app.ai.providers.openai.speech import (
    OpenAISpeechService,
    normalize_complete_speech_wav,
    validate_speech_wav,
)
from app.core.config import settings


# 입력 시간만큼의 모노 16kHz PCM 무음을 WAV 컨테이너에 담아 테스트용 바이트로 반환한다.
def _wav(seconds: float = 1.0) -> bytes:
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(b"\x00\x00" * int(seconds * 16_000))
    return data.getvalue()


# Gemini 키 없이 OpenAI 음성 공급자가 준비되고, 합성 요청의 모델·음성과 응답 길이를 보존하는지 확인한다.
@pytest.mark.asyncio
async def test_factory_uses_openai_speech_without_gemini_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "local-test-only")
    provider = create_speech_synthesis_provider()
    assert isinstance(provider, OpenAISpeechService)
    assert provider.ready

    # 공급자를 선택한 뒤 HTTP만 WAV 대역으로 바꿔 설정과 오디오 검증은 실제 경로를 거치게 한다.
    create = AsyncMock(return_value=SimpleNamespace(aread=AsyncMock(return_value=_wav())))
    provider._client = SimpleNamespace(audio=SimpleNamespace(speech=SimpleNamespace(create=create)))  # type: ignore[assignment]

    # 실제 어댑터로 요청을 조립해 반환 오디오와 호출 인자를 함께 대조한다.
    result = await provider.synthesize_speech(
        text="明日は会議です。", voice="marin", language="ja", speed="NORMAL"
    )

    # 검증. 공급자 표시와 WAV 길이 외에 SDK 경계로 전달한 모델·음성·포맷을 확인한다.
    assert result.provider == "openai"
    assert result.duration_seconds == 1
    assert create.call_args.kwargs["response_format"] == "wav"
    assert create.call_args.kwargs["voice"] == "marin"
    assert create.call_args.kwargs["model"] == settings.OPENAI_SPEECH_MODEL


# OpenAI 경로에 Gemini 음성을 넘겼을 때 SDK에 요청을 보내기 전에 입력 오류를 반환하는지 확인한다.
@pytest.mark.asyncio
async def test_gemini_voice_rejected_before_any_speech_call() -> None:
    provider = OpenAISpeechService()
    create = AsyncMock()
    provider._client = SimpleNamespace(audio=SimpleNamespace(speech=SimpleNamespace(create=create)))  # type: ignore[assignment]

    # 먼저 입력 오류를 확인하고 SDK 호출이 시작되지 않았는지 검증한다.
    with pytest.raises(ValueError, match="voice"):
        await provider.synthesize_speech(
            text="こんにちは", voice="Kore", language="ja", speed="NORMAL"
        )
    create.assert_not_called()


def test_text_factory_refuses_new_gemini_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AI_TEXT_PROVIDER", "gemini")
    with pytest.raises(ValueError, match="disabled"):
        create_text_generation_provider()


# 정상 WAV의 실제 재생 시간을 반환하고, 잘린 프레임과 오디오가 아닌 오류 본문은 거절하는지 확인한다.
def test_wav_full_frame_decode_rejects_truncation() -> None:
    good = _wav(0.5)
    assert validate_speech_wav(good) == 0.5

    # 동일한 헤더로 끝이 잘린 입력과 WAV 자체가 아닌 응답을 각각 검사한다.
    with pytest.raises(ValueError):
        validate_speech_wav(good[:-8])
    with pytest.raises(ValueError):
        validate_speech_wav(b"<html>upstream error</html>")


# 길이가 미정인 스트리밍 헤더를 실제 프레임에 맞춰 정규화하고 PCM 바이트를 보존하는지 확인한다.
def test_complete_streaming_wav_with_unknown_header_lengths_uses_actual_frames() -> None:
    # Speech transports may publish RIFF/data lengths as 0xFFFFFFFF before
    # streaming but still return a complete HTTP body; this is not a truncated
    # PCM frame. A normally declared truncated body remains rejected above.
    audio = bytearray(_wav(1.25))
    audio[4:8] = b"\xff" * 4
    audio[40:44] = b"\xff" * 4

    # 검증 후 헤더를 수정해 RIFF·data 길이와 원본 PCM을 따로 대조한다.
    assert validate_speech_wav(bytes(audio)) == 1.25
    normalized, duration = normalize_complete_speech_wav(bytes(audio))
    assert duration == 1.25
    assert int.from_bytes(normalized[4:8], "little") == len(normalized) - 8
    assert int.from_bytes(normalized[40:44], "little") == len(normalized) - 44
    assert normalized[44:] == audio[44:]

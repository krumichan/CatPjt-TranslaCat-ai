from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.core.config import settings
from app.features.speech_to_text import (
    FasterWhisperRuntime,
    InferencePriority,
    SpeechRuntimeClosed,
    SpeechRuntimeNotReady,
    SpeechRuntimeQueueFull,
)
from app.features.voice_translation.errors import VoicePipelineException
from app.schemas.voice_translation import VoiceErrorCode, VoiceStage


@dataclass(frozen=True)
class VoiceSttResult:
    text: str
    language: str | None
    language_confidence: float | None
    no_speech_probability: float | None
    provider: str
    model: str
    model_version: str | None = None
    # 공급자의 명시적 언어 감지를 신뢰하되 수치 신뢰도를 만들어 내지는 않는다.
    trusted_language: bool = False


class VoiceSttProvider(Protocol):
    @property
    def ready(self) -> bool: ...

    @property
    def model_version(self) -> str: ...

    async def transcribe_pcm(
        self,
        pcm_bytes: bytes,
        *,
        language: str | None,
        is_final: bool,
        initial_prompt: str | None = None,
    ) -> VoiceSttResult: ...


class FasterWhisperVoiceSttProvider:
    def __init__(self, runtime: FasterWhisperRuntime) -> None:
        self.runtime = runtime

    @property
    def ready(self) -> bool:
        return self.runtime.ready

    @property
    def model_version(self) -> str:
        return self.runtime.model_version

    @property
    def partial_available(self) -> bool:
        return self.runtime.partial_available

    # 자동 또는 지정 언어로 PCM을 인식한다. 임시·확정 우선순위를 보존하고 큐·런타임 오류는 음성 오류로 변환한다.
    async def transcribe_pcm(
        self,
        pcm_bytes: bytes,
        *,
        language: str | None,
        is_final: bool,
        initial_prompt: str | None = None,
    ) -> VoiceSttResult:
        import numpy as np

        audio = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        options = {
            "language": language,
            "initial_prompt": initial_prompt or None,
            "beam_size": 1,
            "temperature": 0,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "word_timestamps": False,
        }
        try:
            result = await self.runtime.transcribe(
                audio,
                options=options,
                priority=(InferencePriority.FINAL if is_final else InferencePriority.PARTIAL),
            )
        except SpeechRuntimeQueueFull as exc:
            raise VoicePipelineException(
                code=VoiceErrorCode.BACKPRESSURE,
                stage=VoiceStage.STT,
                message="STT 추론 Queue가 가득 찼습니다.",
                retryable=True,
            ) from exc
        except (SpeechRuntimeNotReady, SpeechRuntimeClosed) as exc:
            raise VoicePipelineException(
                code=VoiceErrorCode.MODEL_NOT_READY,
                stage=VoiceStage.RUNTIME,
                message="STT Model이 요청을 받을 준비가 되지 않았습니다.",
                retryable=True,
            ) from exc

        # 런타임이 준 구간 확률을 집계하고 무발화 기준을 넘는 결과의 원문을 비운다.
        no_speech_values = [
            segment.no_speech_probability
            for segment in result.segments
            if segment.no_speech_probability is not None
        ]
        no_speech_probability = (
            sum(no_speech_values) / len(no_speech_values) if no_speech_values else None
        )
        if no_speech_probability is not None:
            no_speech_probability = max(0.0, min(1.0, no_speech_probability))
        text = result.text.strip()
        if (
            no_speech_probability is not None
            and no_speech_probability >= settings.AI_VOICE_STT_NO_SPEECH_PROBABILITY_THRESHOLD
        ):
            text = ""

        return VoiceSttResult(
            text=text,
            language=result.language,
            language_confidence=result.language_probability,
            no_speech_probability=no_speech_probability,
            provider=result.provider,
            model=result.model,
            model_version=result.model_version,
        )

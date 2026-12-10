import io
import logging

from app.core.config import settings
from app.features.speech_to_text import FasterWhisperRuntime, InferencePriority

logger = logging.getLogger(__name__)


class EmptyAudioFile(ValueError):
    pass


class AudioFileTooLarge(ValueError):
    pass


class STTService:
    """Compatibility adapter for the legacy multipart STT endpoint."""

    def __init__(self, runtime: FasterWhisperRuntime | None = None) -> None:
        self.runtime = runtime or FasterWhisperRuntime()

    # 한도 내 업로드를 기존 STT 런타임으로 전사해 텍스트를 반환한다. 빈 파일과 최대 크기 초과는 전용 오류다.
    async def transcribe_file(self, upload_file) -> str:
        audio_bytes = await upload_file.read(settings.AI_STT_MAX_AUDIO_FILE_BYTES + 1)
        if not audio_bytes:
            raise EmptyAudioFile("업로드된 Audio File이 비어 있습니다.")
        if len(audio_bytes) > settings.AI_STT_MAX_AUDIO_FILE_BYTES:
            raise AudioFileTooLarge("업로드된 Audio File이 허용 크기를 초과했습니다.")

        # 유효한 업로드에 한해 런타임 예열을 시작한 뒤 파일 원래 형식으로 추론을 요청한다.
        if not self.runtime.ready:
            await self.runtime.warm_up()
        try:
            result = await self.runtime.transcribe(
                io.BytesIO(audio_bytes),
                options={
                    "beam_size": 1,
                    "language": None,
                    "vad_filter": True,
                    "vad_parameters": {"min_silence_duration_ms": 500},
                    "condition_on_previous_text": False,
                },
                priority=InferencePriority.STANDARD,
            )
            return result.text
        except Exception:
            logger.error("Legacy STT processing failed")
            raise

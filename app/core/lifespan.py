"""FastAPI 시작 전에 제공자를 확인하고 서비스 종료에서 자원을 정리한다."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.dependencies import (
    get_ai_provider,
    get_model_execution_provider,
    get_ocr_service,
    get_speaking_speech_runtime,
    get_speech_runtime,
    get_speech_synthesis_provider,
    get_voice_speech_evidence_guard,
    get_voice_stream_service,
    get_voice_stt_provider,
    get_voice_translation_service,
    prepare_spending_analysis_provider,
)
from app.api.internal.content_execution import content_lifespan
from app.api.internal.speech_transcription import get_speech_evidence_runtime
from app.core.chat_auth import validate_chat_auth_configuration
from app.core.config import settings
from app.core.content_auth import validate_content_auth
from app.core.novel_auth import validate_novel_auth_configuration
from app.core.webtoon_auth import validate_webtoon_auth_configuration


# 앱을 열기 전에 인증 설정과 선택적으로 예열할 모델을 준비한다.
# 종료할 때 스트림 작업부터 정리하고 공급자 연결을 닫는다.
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 명시 활성화한 Chat 인증 오류는 Provider warm-up보다 먼저, 비밀값 없이 거부한다.
    validate_chat_auth_configuration(settings)
    validate_novel_auth_configuration(settings)
    validate_content_auth(settings)
    validate_webtoon_auth_configuration(settings)

    if settings.AI_VOICE_TRANSLATION_ENABLED and settings.AI_VOICE_WARM_UP:
        await get_voice_translation_service().warm_up()
        await get_voice_speech_evidence_guard().warm_up()
        # 외부 Voice 인식에서는 사용하지 않는 CPU 모델을 미리 적재하지 않는다.
        # 기존 파일 STT와 Speaking은 각 서비스의 기존 lazy warm-up을 유지한다.
        if (
            settings.AI_VOICE_STT_PROVIDER == "faster-whisper"
            or settings.AI_VOICE_LOCAL_TRANSLATION_ENABLED
        ):
            await get_speech_runtime().warm_up()

    if settings.OCR_WARM_UP and (
        not settings.AI_ACCOUNT_BOOK_ENABLED or not settings.RECEIPT_VISION_DISABLE_OCR_WARMUP
    ):
        await get_ocr_service().warm_up()

    if settings.AI_ACCOUNT_BOOK_ENABLED:
        prepare_spending_analysis_provider()

    try:
        async with content_lifespan(app):
            yield
    # 스트림을 먼저 종료해 새 추론 없이 후속 모델과 공유 연결을 정리한다.
    finally:
        if settings.AI_VOICE_TRANSLATION_ENABLED:
            await get_voice_stream_service().shutdown()
            shutdown_voice_stt = getattr(get_voice_stt_provider(), "shutdown", None)
            if shutdown_voice_stt is not None:
                await shutdown_voice_stt()
        await get_speech_runtime().shutdown()
        if get_speaking_speech_runtime() is not get_speech_runtime():
            await get_speaking_speech_runtime().shutdown()
        # LL이 요청하는 범용 음성 근거 검사기의 자원을 종료한다.
        await get_speech_evidence_runtime().shutdown()
        if settings.AI_VOICE_TRANSLATION_ENABLED:
            await get_voice_speech_evidence_guard().shutdown()
        shutdown_provider = getattr(get_ai_provider(), "shutdown", None)
        if shutdown_provider is not None:
            await shutdown_provider()
        await get_model_execution_provider().shutdown()
        shutdown_speech_provider = getattr(get_speech_synthesis_provider(), "shutdown", None)
        if shutdown_speech_provider is not None:
            await shutdown_speech_provider()

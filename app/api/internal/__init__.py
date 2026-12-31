from fastapi import APIRouter

from app.api.internal import (
    image_translation,
    speech_execution,
    speech_transcription,
    webtoon_translation,
)
from app.core.config import settings

internal_router = APIRouter()
internal_router.include_router(image_translation.router)
internal_router.include_router(webtoon_translation.router)
if settings.AI_VOICE_TRANSLATION_ENABLED:
    from app.api.internal import voice

    internal_router.include_router(voice.router)
if settings.AI_MODEL_EXECUTION_ENABLED:
    from app.api.internal import content_execution, model_execution

    internal_router.include_router(model_execution.router)
    internal_router.include_router(content_execution.router)
    if settings.AI_NOVEL_ENABLED:
        from app.api.internal import model_profile_execution

        internal_router.include_router(model_profile_execution.router)

internal_router.include_router(speech_execution.router)
internal_router.include_router(speech_transcription.router)

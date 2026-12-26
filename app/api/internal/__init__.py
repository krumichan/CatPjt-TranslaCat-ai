from fastapi import APIRouter

from app.api.internal import image_translation
from app.core.config import settings

internal_router = APIRouter()
internal_router.include_router(image_translation.router)

if not settings.AI_OCR_ONLY:
    from app.api.internal import (
        model_execution,
        model_profile_execution,
        speech_execution,
        speech_transcription,
        voice,
    )

    internal_router.include_router(voice.router)
    internal_router.include_router(model_execution.router)
    internal_router.include_router(model_profile_execution.router)
    internal_router.include_router(speech_execution.router)
    internal_router.include_router(speech_transcription.router)

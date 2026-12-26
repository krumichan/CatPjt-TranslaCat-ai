from fastapi import APIRouter

from app.api.v1 import camera_translation
from app.core.config import settings

api_router = APIRouter()

if not settings.AI_OCR_ONLY:
    from app.api.v1 import receipt, spending_analysis, stt, translate

    api_router.include_router(translate.router)
    api_router.include_router(stt.router)
    api_router.include_router(receipt.router)
    api_router.include_router(spending_analysis.router)

api_router.include_router(camera_translation.router)

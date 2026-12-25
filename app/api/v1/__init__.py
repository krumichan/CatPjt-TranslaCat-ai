from fastapi import APIRouter

from app.api.v1 import camera_translation, stt, translate
from app.core.config import settings

api_router = APIRouter()

api_router.include_router(translate.router)
api_router.include_router(stt.router)
if settings.AI_ACCOUNT_BOOK_ENABLED:
    from app.api.v1 import receipt, spending_analysis

    api_router.include_router(receipt.router)
    api_router.include_router(spending_analysis.router)

api_router.include_router(camera_translation.router)

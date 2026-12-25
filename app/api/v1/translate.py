from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_translation_service
from app.core.config import settings
from app.features.translation.service import TranslationService
from app.schemas.translation import (
    BatchTranslationRequest,
    SingleTranslationRequest,
)

router = APIRouter(
    prefix="/translate",
    tags=["Translation"],
)


# 호환 경로가 공통 키로 비활성 기능을 대신 실행하지 않도록 빈 배치도 공급자 전에 거부한다.
def _require_active_task(type_name: str) -> None:
    if (
        not settings.novel_translation_enabled and type_name in {"RANK", "NOVEL", "EPISODE"}
    ) or (
        not settings.AI_ACCOUNT_BOOK_ENABLED
        and type_name in {
            "RECEIPT_ANALYSIS", "ACCOUNT_BOOK_SPENDING_ANALYSIS", "ACCOUNT_BOOK_SPENDING_REVIEW"
        }
    ):
        raise HTTPException(status_code=400, detail=f"Invalid type: {type_name}")


@router.post("/single")
async def translate_single(
    request: SingleTranslationRequest,
    service: Annotated[TranslationService, Depends(get_translation_service)],
):
    _require_active_task(request.type)
    translated_text = await service.translate_single(
        text=request.text,
        type_name=request.type,
    )

    return {
        "translated": translated_text,
    }


@router.post("/batch")
async def translate_batch(
    request: BatchTranslationRequest,
    service: Annotated[TranslationService, Depends(get_translation_service)],
):
    _require_active_task(request.type)
    results = await service.translate_batch(
        texts=request.texts,
        type_name=request.type,
    )

    return {
        "translated": results,
    }

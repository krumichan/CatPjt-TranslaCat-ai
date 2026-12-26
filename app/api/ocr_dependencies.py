"""전용 배치의 카메라 OCR과 페이지 번역 런타임을 관리한다."""

from functools import lru_cache

from app.ai.provider_factory import create_text_generation_provider
from app.ai.provider_pool import AiProviderPool
from app.features.translation.service import TranslationService
from app.services.ocr_service import OCRService


@lru_cache(maxsize=1)
def get_ocr_service() -> OCRService:
    """二つの OCR 経路と起動時の予熱で共有するインスタンスを返す。"""
    return OCRService()


# 첫 페이지 번역에 필요한 텍스트 제공자를 만든다.
@lru_cache(maxsize=1)
def _get_text_provider() -> AiProviderPool:
    return create_text_generation_provider()


@lru_cache(maxsize=1)
def get_translation_service() -> TranslationService:
    """페이지 경로에서 사용하는 번역 서비스를 첫 호출 때 만든다."""
    return TranslationService(provider=_get_text_provider())


async def close_text_provider() -> None:
    """페이지 번역이 사용한 제공자 연결을 닫는다. 사용 이력이 없으면 만들지 않는다."""
    if _get_text_provider.cache_info().currsize:
        await _get_text_provider().shutdown()

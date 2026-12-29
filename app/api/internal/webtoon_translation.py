"""웹툰 OCR이 구성한 이미지 번역 묶음을 기존 AI 처리기로 전달하는 내부 경계."""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.dependencies import get_translation_service
from app.core.webtoon_auth import BATCH_PATH
from app.features.translation.service import TranslationService

router = APIRouter()
_MAX_BYTES = 1024 * 1024
_MAX_ITEMS = 20
_TASKS = frozenset({"IMAGE_ja", "IMAGE_ko", "IMAGE_en"})


# JSON 필드가 겹치면 중계기와 수신 측에서 서로 다른 작업을 선택할 수 있어 거절한다.
def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate field")
    return values


# 전용 경계에서만 엄격히 검사한다. 오류 본문과 로그에 원문이나 인증값을 반환하지 않는다.
async def _read_batch(request: Request) -> tuple[str, list[str]]:
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media != "application/json":
        raise HTTPException(415, "Expected JSON")

    # Content-Length가 없는 전송에도 같은 한도를 적용한 뒤 UTF-8과 필드 구성을 확인한다.
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > _MAX_BYTES:
            raise HTTPException(413, "Batch too large")
        raw.extend(chunk)
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid batch") from None

    # OCR 전송 단위 하나만 받아들이고 모델·추론·프로필 등의 추가 옵션은 허용하지 않는다.
    if not isinstance(data, dict) or set(data) != {"type", "texts"}:
        raise HTTPException(400, "Invalid batch")
    task, texts = data["type"], data["texts"]
    if (
        not isinstance(task, str) or task not in _TASKS
        or not isinstance(texts, list) or not 1 <= len(texts) <= _MAX_ITEMS
        or any(not isinstance(item, str) or not item.strip() for item in texts)
    ):
        raise HTTPException(400, "Invalid batch")
    try:
        for item in texts:
            item.encode("utf-8")
    except UnicodeEncodeError:
        raise HTTPException(400, "Invalid batch") from None
    return task, texts


@router.post(BATCH_PATH, include_in_schema=False)
async def translate_webtoon_batch(
    request: Request,
    service: Annotated[TranslationService, Depends(get_translation_service)],
) -> dict[str, list[str]]:
    """웹툰 전용 단일 배치다. 순서를 보존하고 오류·취소 시 다른 경로로 다시 보내지 않는다."""
    # 경로 재작성이나 미들웨어 누락으로 공용 인증만 통과한 요청도 여기에서 거절한다.
    if not getattr(request.state, "webtoon_authenticated", False):
        raise HTTPException(401, "Unauthorized")
    task, texts = await _read_batch(request)
    if len(texts) > service.batch_size:
        raise HTTPException(503, "Batch unavailable")

    # 기존 모델·계측·슬롯·응답 검증을 그대로 적용한다. 별도 공급자나 재시도 루프를 만들지 않는다.
    results = await service.translate_batch(texts=texts, type_name=task)
    return {"translated": results}

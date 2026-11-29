"""공용 OCR·음성 초기화 없이 문서 모델 실행만 제공하는 내부 진입점."""

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from app.ai.providers.openai.client import OpenAIService
from app.core.config import settings
from app.features.model_execution import execute_model_request, has_shared_backend_key
from app.schemas.model_execution import ModelExecutionResponse


# 문서 본문을 다루는 Python 프로세스의 실제 leaf에서 메모리 설정을 확인한다.
def _require_no_swap() -> None:
    root = Path("/sys/fs/cgroup")
    entry = Path("/proc/self/cgroup").read_text("ascii").strip()
    if not re.fullmatch(r"0::/[A-Za-z0-9_./-]*", entry):
        raise RuntimeError("Document model runtime requires a unified Linux cgroup")
    relative = Path(entry[4:])
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("Invalid document model memory cgroup")

    cgroup = root / relative
    memory = (cgroup / "memory.max").read_text("ascii").strip()
    limit = (cgroup / "memory.swap.max").read_text("ascii").strip()
    current = (cgroup / "memory.swap.current").read_text("ascii").strip()
    if not re.fullmatch(r"[1-9][0-9]*", memory) or limit != "0" or current != "0":
        raise RuntimeError("Document model runtime requires finite RAM and zero swap")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """커널과 모델 설정을 검사한 뒤 문서 요청용 클라이언트만 열고 회수한다."""
    _require_no_swap()
    if not settings.SERVER_API_KEY or not settings.OPENAI_MODEL_DOCUMENT_TRANSLATION:
        raise RuntimeError("Missing document model runtime configuration")
    service = OpenAIService()
    app.state.document_model = service
    try:
        yield
    finally:
        await service.shutdown()


app = FastAPI(
    lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
)


@app.get("/health", include_in_schema=False)
async def health() -> dict[str, str]:
    """전용 프로세스의 준비 상태만 반환한다."""
    return {"status": "ok"}


@app.post("/internal/v1/model/execute", response_model=ModelExecutionResponse)
async def execute_document_model(request: Request) -> ModelExecutionResponse:
    """동일 BE 자격증명과 문서 계약을 충족한 경우에만 모델 실행을 전달한다."""
    if not has_shared_backend_key(request):
        raise HTTPException(401, detail="Unauthorized")
    return await execute_model_request(request, request.app.state.document_model, document_only=True)

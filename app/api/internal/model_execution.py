"""인증된 일반 내부 라우터에 기존 모델 실행 계약을 연결한다."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.ai.providers.openai.client import OpenAIService
from app.api.dependencies import get_model_execution_provider
from app.features.model_execution import execute_model_request
from app.schemas.model_execution import ModelExecutionResponse

router = APIRouter(prefix="/model", tags=["Internal Model Execution"])


@router.post("/execute", response_model=ModelExecutionResponse)
async def execute_model(
    request: Request,
    provider: Annotated[OpenAIService, Depends(get_model_execution_provider)],
) -> ModelExecutionResponse:
    """기존 일반 서비스와 테스트가 쓰는 Provider 의존성으로 같은 모델 실행을 제공한다."""
    return await execute_model_request(request, provider)

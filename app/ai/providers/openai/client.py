from __future__ import annotations

import base64
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, cast

from fastapi import HTTPException
from openai import AsyncOpenAI
from openai.types.responses.response_input_param import ResponseInputParam
from openai.types.responses.response_text_config_param import ResponseTextConfigParam
from openai.types.shared_params.reasoning import Reasoning

from app.ai.call_timing import current_timing
from app.ai.model_policy import (
    AiModelTier,
    get_model_name_for_task,
    get_model_name_for_tier,
    get_task_model_policy,
)
from app.ai.ports import (
    StructuredGenerationResult,
    VoiceReadingGenerationToken,
    VoiceTranslationGenerationResult,
)
from app.ai.prompt_registry import get_prompt_rule
from app.ai.providers.openai.error_diagnostics import safe_openai_error_metadata
from app.ai.providers.openai.http_client import create_openai_http_client
from app.ai.providers.openai.response import (
    OpenAIProviderResponseError as OpenAIProviderResponseError,
)
from app.ai.providers.openai.response import (
    decode_response,
)
from app.ai.providers.openai.schema import build_explicit_text_config, build_openai_text_config
from app.core.config import settings
from app.features.voice_translation.prompts import build_voice_translation_prompt
from app.schemas.voice_translation import VoiceTranslationProviderPayload

logger = logging.getLogger(__name__)


class OpenAIService:
    provider_name = "openai"

    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=settings.OPENAI_REQUEST_TIMEOUT_SECONDS,
                # Application services already own retry/idempotency policy. Avoid
                # hidden SDK retries that could multiply cost or duplicate work.
                max_retries=0,
                http_client=create_openai_http_client(),
            )
        return self._client

    @property
    def ready(self) -> bool:
        return bool(settings.OPENAI_API_KEY.strip())

    async def warm_up(self) -> None:
        if self.ready:
            _ = self.client

    # 만들어 둔 비동기 SDK 클라이언트를 닫고 참조를 지운다.
    # 클라이언트를 사용한 적이 없으면 반환한다.
    async def shutdown(self) -> None:
        if self._client is None:
            return
        await self._client.close()
        self._client = None

    def model_name_for(self, type_name: str) -> str:
        return get_model_name_for_task(type_name)

    async def call(
        self,
        type_name: str,
        data: str,
        schema: dict | None = None,
    ) -> Any:
        result = await self.call_with_metadata(
            type_name=type_name,
            data=data,
            schema=schema,
        )
        return result.data

    async def call_with_metadata(
        self,
        type_name: str,
        data: str,
        schema: dict | None = None,
    ) -> StructuredGenerationResult:
        return await self._create_response(
            type_name=type_name,
            user_input=data,
            schema=schema,
        )

    async def execute_explicit(
        self,
        *,
        instructions: str,
        messages: list[dict[str, str]],
        tier: AiModelTier,
        reasoning_effort: str,
        verbosity: str,
        max_output_tokens: int,
        remaining_milliseconds: int,
        response_schema: dict | None,
        schema_name_value: str | None,
        strict: bool,
        usage_recorder: Callable[[int, int], Awaitable[None]] | None = None,
        model_override: str | None = None,
    ) -> StructuredGenerationResult:
        """범용 모델을 실행한다. 요청한 경우 디코딩 전에 공급자가 확정한 사용량을 기록한다."""
        model = model_override or get_model_name_for_tier(tier)
        text_config = build_explicit_text_config(
            schema=response_schema,
            schema_name_value=schema_name_value,
            strict=strict,
            verbosity=verbosity,
        )
        # LL이 전달한 남은 전체 deadline을 줄이는 방향으로만 적용한다.
        provider_timeout = (
            max(85.0, settings.OPENAI_REQUEST_TIMEOUT_SECONDS)
            if tier == AiModelTier.SOL
            else settings.OPENAI_REQUEST_TIMEOUT_SECONDS
        )
        timeout = min(remaining_milliseconds / 1000.0, provider_timeout)
        try:
            response = await self.client.with_options(timeout=timeout).responses.create(
                model=model,
                instructions=instructions,
                input=cast(ResponseInputParam, messages),
                reasoning=cast(Reasoning, {"effort": reasoning_effort}),
                max_output_tokens=max_output_tokens,
                text=cast(ResponseTextConfigParam, text_config),
                store=False,
            )
            usage = getattr(response, "usage", None)
            if usage_recorder is not None:
                # 본문 해석 실패와 실제 과금을 구분한다. 값이 없을 때 0으로 간주하지 않는다.
                used = getattr(usage, "input_tokens", None)
                generated = getattr(usage, "output_tokens", None)
                if type(used) is not int or type(generated) is not int:
                    raise ValueError("Missing model usage")
                await usage_recorder(used, generated)

            return StructuredGenerationResult(
                data=decode_response(response, structured=response_schema is not None),
                input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
                provider="openai",
                model=str(getattr(response, "model", None) or model),
            )
        except Exception as exc:
            diagnostic = safe_openai_error_metadata(exc, schema=response_schema)
            logger.error(
                "Explicit model execution failed. model=%s errorType=%s "
                "status=%s providerCode=%s schemaSha256=%s",
                model,
                type(exc).__name__,
                diagnostic["status_code"],
                diagnostic["provider_code"],
                diagnostic["schema_sha256"],
            )
            raise

    async def call_with_image(
        self,
        type_name: str,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        schema: dict | None = None,
    ) -> Any:
        result = await self.call_with_image_with_metadata(
            type_name=type_name,
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            schema=schema,
        )
        return result.data

    # 이미지와 MIME 및 프롬프트를 같은 요청에 담아 레지스트리의 작업으로 실행한다.
    # 응답과 해당 호출의 진단 정보를 반환한다.
    async def call_with_image_with_metadata(
        self,
        type_name: str,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        schema: dict | None = None,
    ) -> StructuredGenerationResult:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        image_url = f"data:{mime_type};base64,{encoded}"

        # 데이터 URL에 실제 이미지 형식을 포함한 뒤
        # 텍스트와 이미지가 같은 사용자 입력 안에 오도록 조립한다.
        user_input = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": image_url,
                        # Receipts contain small text; prioritize extraction quality.
                        "detail": "high",
                    },
                ],
            }
        ]
        return await self._create_response(
            type_name=type_name,
            user_input=user_input,
            schema=schema,
        )

    # 발화와 이전 문맥을 받아 번역 결과·읽기 토큰·사용량을 반환한다.
    # 검증할 수 없는 모델 결과는 예외로 전파한다.
    async def translate_voice_utterance(
        self,
        *,
        source_text: str,
        source_language: str,
        target_language: str,
        previous_source_text: str | None = None,
    ) -> VoiceTranslationGenerationResult:
        prompt = build_voice_translation_prompt(
            source_text=source_text,
            source_language=source_language,
            target_language=target_language,
            previous_source_text=previous_source_text,
        )
        schema = VoiceTranslationProviderPayload.model_json_schema(by_alias=True)
        try:
            result = await self.call_with_metadata(
                type_name="VOICE_TRANSLATION",
                data=prompt,
                schema=schema,
            )

            # 요청 결과를 스키마로 다시 검사한 뒤 읽기 토큰과 모델 사용량을 공통 응답에 옮긴다.
            payload = VoiceTranslationProviderPayload.model_validate(result.data)
            return VoiceTranslationGenerationResult(
                translated_text=payload.translated_text,
                source_reading_tokens=[
                    VoiceReadingGenerationToken(
                        surface=token.surface,
                        reading=token.reading,
                    )
                    for token in payload.source_reading_tokens
                ],
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                provider="openai",
                model=result.model,
            )
        except Exception:
            # Voice content and raw provider responses must never enter logs.
            logger.warning("Voice translation provider call failed")
            raise

    # 등록된 작업의 프롬프트·모델·토큰 한도로 Responses를 호출한다.
    # 타입·응답 구조가 맞지 않으면 오류를 전달한다.
    async def _create_response(
        self,
        *,
        type_name: str,
        user_input: Any,
        schema: dict | None,
    ) -> StructuredGenerationResult:
        rule = get_prompt_rule(type_name)
        if not rule:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid type: {type_name}",
            )

        # 유효한 작업을 확인한 다음 모델과 출력 제약을 하나의 호출 구성으로 확정한다.
        policy = get_task_model_policy(type_name)
        model = get_model_name_for_task(type_name)
        text_config = build_openai_text_config(
            type_name=type_name,
            schema=schema,
            verbosity=policy.verbosity,
        )

        timing = current_timing()
        started = time.perf_counter()
        try:
            # 등록된 작업의 기한을 우선 적용하고, 지정이 없으면 기존 모델별 기한을 유지한다.
            timeout = policy.provider_timeout_seconds
            if timeout is None and model == "gpt-5.6-sol":
                timeout = max(85.0, settings.OPENAI_REQUEST_TIMEOUT_SECONDS)
            client = self.client if timeout is None else self.client.with_options(timeout=timeout)

            # SDK 대기는 요청 전송부터 응답 수신까지다. 서버 내부에서만 쓴 시간은 아니다.
            if timing:
                timing.mark("sdk")
            response = await client.responses.create(
                model=model,
                instructions=rule,
                input=user_input,
                reasoning=cast(Reasoning, {"effort": policy.reasoning_effort}),
                max_output_tokens=policy.max_output_tokens,
                text=cast(ResponseTextConfigParam, text_config),
                prompt_cache_key=self._prompt_cache_key(type_name, model),
                store=False,
            )
            if timing:
                timing.mark("decode")
            data = decode_response(response, structured=schema is not None)

            # 일반 번역의 최상위 배열은 provider 전송용 object에서만 꺼낸다.
            # LL/CHAT의 명시 schema 경로와 기존 object 응답은 건드리지 않는다.
            if schema is not None and schema.get("type") in ("ARRAY", "array"):
                if (
                    not isinstance(data, dict)
                    or set(data) != {"items"}
                    or not isinstance(data["items"], list)
                ):
                    raise OpenAIProviderResponseError(
                        "OpenAI array envelope is invalid", reason_code="ARRAY_ENVELOPE_INVALID"
                    )
                data = data["items"]

            # 배열 래퍼를 검증한 뒤 같은 응답의 사용량과 종료 사유를 추출한다.
            # 추가 요청은 하지 않는다.
            usage = getattr(response, "usage", None)
            if timing:
                timing.record_usage(usage)
            incomplete = getattr(response, "incomplete_details", None)
            incomplete_reason = (
                incomplete.get("reason")
                if isinstance(incomplete, dict)
                else getattr(incomplete, "reason", None)
            )
            return StructuredGenerationResult(
                data=data,
                input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
                provider="openai",
                model=str(getattr(response, "model", None) or model),
                status=str(getattr(response, "status", None) or "completed"),
                incomplete_reason=(
                    str(incomplete_reason) if incomplete_reason is not None else None
                ),
                latency_ms=round((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:
            if timing:
                timing.mark()
            # Prompt/API key/Provider body 전체는 기록하지 않는다. 4xx 원인 판별에 필요한
            # 안전한 구조화 메타데이터와 schema fingerprint만 남긴다.
            diagnostic = safe_openai_error_metadata(exc, schema=schema)
            logger.error(
                "OpenAI API call failed. "
                "type=%s model=%s errorType=%s status=%s providerCode=%s "
                "providerType=%s providerParam=%s providerRequestId=%s "
                "structured=%s schemaSha256=%s providerMessageHint=%s",
                type_name,
                model,
                type(exc).__name__,
                diagnostic["status_code"],
                diagnostic["provider_code"],
                diagnostic["provider_type"],
                diagnostic["provider_param"],
                diagnostic["provider_request_id"],
                diagnostic["structured"],
                diagnostic["schema_sha256"],
                diagnostic["provider_message_hint"],
            )
            raise
        finally:
            if timing:
                timing.mark()

    @staticmethod
    def _prompt_cache_key(type_name: str, model: str) -> str:
        # Stable per task/model bucket. The actual prefix still has to match, so this
        # cannot cross-contaminate unrelated prompts; it only improves cache locality.
        digest = hashlib.sha256(f"{type_name}|{model}".encode()).hexdigest()[:24]
        return f"translacat:{digest}"

"""Content 전용 실행의 기술 제약을 확인한다. 번역 지시와 결과 채택은 호출자가 소유한다."""

import asyncio
import json
import re
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.ai.execution_journal import ExecutionJournal
from app.ai.model_policy import AiModelTier
from app.ai.providers.openai.client import OpenAIService
from app.core.config import settings
from app.schemas.model_execution import ModelExecutionRequest, ModelExecutionResponse

router = APIRouter(prefix="/model", include_in_schema=False)
_MAX_BYTES = 500_000


# 공개 오류에는 원문이나 내부 오류를 넣지 않는다. 미결 상태의 확인은 조회 경로만 사용한다.
def _failure(status: int, code: str) -> HTTPException:
    return HTTPException(
        status, detail={"code": code, "retryable": False}, headers={"Cache-Control": "no-store"}
    )


# 여러 프로세스가 동일 저장소를 사용한다. 하나의 워커가 종료되어도 수락 기록은 유지된다.
async def _maintain(journal: ExecutionJournal) -> None:
    while True:
        await asyncio.sleep(300)
        try:
            await asyncio.to_thread(journal.maintain)
        except sqlite3.Error:
            # 다음 주기에 다시 정리한다. 발송 경로도 영속화가 불가능하면 요청을 거절한다.
            continue


@asynccontextmanager
async def content_lifespan(app) -> AsyncIterator[None]:
    """전용 계약이 켜진 프로세스만 기록 저장소를 열고 만료 작업을 소유한다."""
    if not settings.AI_CONTENT_ENABLED:
        yield
        return

    journal = await asyncio.to_thread(ExecutionJournal, settings.CONTENT_EXECUTION_DB)
    await asyncio.to_thread(journal.maintain)
    app.state.content_journal = journal
    worker = asyncio.create_task(_maintain(journal))
    try:
        yield
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        del app.state.content_journal


# 전용 인증 없이 공통 키로 상태를 보거나 비활성 DB를 열지 않는다.
def _journal(request: Request) -> ExecutionJournal:
    if not getattr(request.state, "content_authorized", False):
        raise _failure(401, "MODEL_EXECUTION_UNAUTHORIZED")
    journal = getattr(request.app.state, "content_journal", None)
    if not isinstance(journal, ExecutionJournal):
        raise _failure(503, "EXECUTION_STORE_UNAVAILABLE")
    return journal


@router.get("/executions/{execution_id}")
async def lookup_execution(execution_id: str, request: Request) -> JSONResponse:
    """전용 자격으로 기존 실행의 수락 상태와 확정 사용량만 반환한다."""
    try:
        row = await asyncio.to_thread(_journal(request).lookup, execution_id)
    except sqlite3.Error:
        raise _failure(503, "EXECUTION_STORE_UNAVAILABLE") from None
    if row is None:
        raise _failure(404, "EXECUTION_NOT_FOUND")
    return JSONResponse(row, headers={"Cache-Control": "no-store"})


# 동일 키를 여러 번 보낸 JSON에서 검증값과 실행값이 달라지는 것을 막는다.
def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(items)
    if len(items) != len(values):
        raise ValueError("Duplicate key")
    return values


# 한 번의 명시적 번역 호출에 필요한 프로필과 구조만 허용한다.
def _content_command(raw: bytes) -> ModelExecutionRequest:
    command = ModelExecutionRequest.model_validate(json.loads(raw, object_pairs_hook=_unique))
    if (
        command.schema_name != "content_translation"
        or not command.strict
        or command.task_name is not None
        or command.tier.value != "MINI"
        or command.verbosity != "low"
        or command.remaining_milliseconds > 12_000
        or len(command.messages) != 1
        or command.messages[0].role != "user"
        or not command.response_schema
        or command.response_schema.get("required") != ["segments"]
        or command.response_schema.get("additionalProperties") is not False
    ):
        raise ValueError("Invalid execution profile")

    fields = command.response_schema.get("properties")
    if not isinstance(fields, dict) or set(fields) != {"segments"}:
        raise ValueError("Invalid response fields")
    segments = fields["segments"]
    if not isinstance(segments, dict) or segments.get("type") != "array":
        raise ValueError("Invalid segments")
    item = segments.get("items")
    expected = {"id", "language", "translation"}
    if (
        not isinstance(item, dict)
        or item.get("type") != "object"
        or item.get("additionalProperties") is not False
        or not isinstance(item.get("properties"), dict)
        or set(item["properties"]) != expected
        or set(item.get("required", [])) != expected
    ):
        raise ValueError("Invalid result fields")

    # 구간은 Content에서 이미 분리되고 URL은 보호 표식으로 치환된 상태다.
    rows = json.loads(command.messages[0].content, object_pairs_hook=_unique)
    if not isinstance(rows, list) or not 1 <= len(rows) <= 16:
        raise ValueError("Invalid batch")
    seen: set[str] = set()
    total = 0
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "text"}:
            raise ValueError("Invalid fields")
        key, text = row["id"], row["text"]
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"p[0-9]{3}", key)
            or not 1 <= int(key[1:]) <= 128
            or key in seen
            or not isinstance(text, str)
            or not text.strip()
            or "\n" in text
            or "\r" in text
        ):
            raise ValueError("Invalid segment")
        seen.add(key)
        # 짧은 URL보다 긴 보호 표식은 원문 최소 길이로 센다. 원문 상한은 Content가 검사한다.
        total += len(re.sub(r"\[\[TC[0-9]+:p[0-9]{3}:[0-9]+\]\]", "http://x", text))
    if total > 2000:
        raise ValueError("Invalid size")
    return command


async def execute_content(
    request: Request, provider: OpenAIService, slot: asyncio.Semaphore
) -> ModelExecutionResponse:
    """본문 검사 전 ID를 선점한다. 공급자에 도달했을 가능성이 있으면 거절로 바꾸지 않는다."""
    journal = _journal(request)
    execution = request.headers["X-Execution-Id"]
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        if not await asyncio.to_thread(journal.claim, execution):
            raise _failure(409, "EXECUTION_ALREADY_RECORDED")
    except sqlite3.Error:
        raise _failure(503, "EXECUTION_STORE_UNAVAILABLE") from None

    # 검증이 실패하거나 대기 중 취소된 요청만 미수락으로 확정한다.
    dispatched = False
    recorded = False

    async def account(used: int, generated: int) -> None:
        """출력 해석에 실패하더라도 이미 사용한 토큰을 조회할 수 있게 한다."""
        nonlocal recorded
        await asyncio.to_thread(journal.accept, execution, used, generated)
        recorded = True

    try:
        async with asyncio.timeout_at(started + 12):
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > _MAX_BYTES:
                    raise _failure(413, "EXECUTION_REQUEST_TOO_LARGE")
                data.extend(chunk)
            try:
                command = _content_command(bytes(data))
            except (ValueError, TypeError, RecursionError):
                raise _failure(422, "EXECUTION_REQUEST_INVALID") from None

        # 기존 모델 실행과 슬롯을 공유한다. 대기 시간을 뺀 기한 내에서 단 한 번만 실행한다.
        deadline = started + command.remaining_milliseconds / 1000
        async with asyncio.timeout_at(deadline), slot:
            if loop.time() >= deadline:
                raise TimeoutError
            if not await asyncio.to_thread(journal.transition, execution, dispatch=True):
                raise _failure(409, "EXECUTION_ALREADY_RECORDED")
            remaining = int((deadline - loop.time()) * 1000)
            if remaining <= 0:
                raise TimeoutError
            dispatched = True
            result = await provider.execute_explicit(
                instructions=command.instructions,
                messages=[message.model_dump() for message in command.messages],
                tier=AiModelTier(command.tier.value),
                # 요청 본문에서 모델을 선택하지 않는다. Content의 정산 단가와 버전을 고정한다.
                model_override="gpt-5.4-mini-2026-03-17",
                reasoning_effort=command.reasoning_effort,
                verbosity=command.verbosity,
                max_output_tokens=command.max_output_tokens,
                remaining_milliseconds=remaining,
                response_schema=command.response_schema,
                schema_name_value=command.schema_name,
                strict=True,
                usage_recorder=account,
            )
            if not recorded:
                await account(result.input_tokens, result.output_tokens)
            return ModelExecutionResponse(
                output=result.data, inputTokens=result.input_tokens,
                outputTokens=result.output_tokens, model=result.model, provider=result.provider,
            )
    except HTTPException:
        if dispatched:
            raise _failure(502, "EXECUTION_OUTCOME_UNKNOWN") from None
        raise
    except TimeoutError:
        raise _failure(504, "EXECUTION_DEADLINE_EXCEEDED") from None
    except Exception:
        raise _failure(502, "EXECUTION_OUTCOME_UNKNOWN") from None
    finally:
        if not dispatched:
            try:
                await asyncio.to_thread(journal.transition, execution, dispatch=False)
            except sqlite3.Error:
                raise _failure(503, "EXECUTION_STORE_UNAVAILABLE") from None

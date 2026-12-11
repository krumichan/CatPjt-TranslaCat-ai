from __future__ import annotations

import asyncio
import json
import secrets
from typing import Annotated, Any
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.ai.ports import StructuredTextGenerationProvider
from app.api.dependencies import (
    get_model_execution_provider,
    get_voice_stream_service,
    get_voice_translation_service,
)
from app.core.config import settings
from app.features.voice_translation.errors import VoicePipelineException
from app.features.voice_translation.meeting_notes import (
    VoiceMeetingNotes,
    VoiceMeetingNotesRequest,
    generate_meeting_notes,
)
from app.features.voice_translation.stream import (
    VoiceChannelStreamContext,
    VoiceStreamApplicationService,
)
from app.features.voice_translation.translation import VoiceTranslationService
from app.schemas.voice_translation import (
    SUPPORTED_VOICE_LANGUAGES,
    VoiceChannel,
    VoiceErrorCode,
    VoicePipelineFailedEvent,
    VoiceReadinessResponse,
    VoiceStage,
    VoiceStreamClose,
    VoiceStreamFlush,
    VoiceStreamOpen,
    VoiceTranslationRetryRequest,
    VoiceTranslationRetryResponse,
)

router = APIRouter(prefix="/voice", tags=["Internal Voice Translation V2"])
_meeting_notes_slots = asyncio.Semaphore(2)


class _StreamOpenTimeout(Exception):
    pass


def verify_internal_service_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-KEY")] = None,
) -> None:
    if not _is_authorized(x_api_key):
        raise HTTPException(
            status_code=401,
            detail={
                "code": VoiceErrorCode.UNAUTHORIZED.value,
                "stage": VoiceStage.AUTH.value,
                "retryable": False,
                "message": "인증되지 않은 Internal Service 요청입니다.",
            },
        )


# 내부 인증을 검사하고 요청당 오디오 스트림 하나를 연다. 종료·오류·연결 끊김에서 스트림 핸들과 송신 작업을 반환한다.
@router.websocket("/streams")
async def stream_voice_translation(
    websocket: WebSocket,
    service: Annotated[VoiceStreamApplicationService, Depends(get_voice_stream_service)],
) -> None:
    if not _is_authorized(websocket.headers.get("X-API-KEY")):
        await websocket.close(
            code=4401,
            reason=VoiceErrorCode.UNAUTHORIZED.value,
        )
        return

    # 인증을 통과한 뒤에만 연결을 수락한다. 정상 첫 프레임과 스트림 접수가 완료되면 송신 작업을 시작한다.
    await websocket.accept()
    context: VoiceChannelStreamContext | None = None
    sender_task: asyncio.Task[None] | None = None
    open_payload: dict[str, Any] = {}
    try:
        stream_open = await _receive_stream_open(websocket, open_payload)
        context = await service.open_stream(stream_open)
        sender_task = asyncio.create_task(
            _send_events(websocket, context),
            name=f"voice-event-sender-{stream_open.session_id}",
        )
        await _receive_stream_frames(websocket, context, sender_task)
    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:
        raise
    except _StreamOpenTimeout:
        await _send_pre_open_failure(
            websocket,
            open_payload,
            VoicePipelineException(
                code=VoiceErrorCode.INVALID_STREAM_OPEN,
                stage=VoiceStage.STREAM,
                message="STREAM_OPEN 대기 시간이 초과되었습니다.",
                retryable=False,
            ),
        )
        await websocket.close(code=4408, reason="STREAM_OPEN_TIMEOUT")
    except VoicePipelineException as exc:
        if context is not None:
            await context.fail_and_close(exc)
            if sender_task is not None:
                await _wait_for_sender(sender_task)
        else:
            await _send_pre_open_failure(websocket, open_payload, exc)
            await websocket.close(code=4400, reason=exc.code.value)
    # 연결이 끝나면 먼저 서비스 슬롯을 반환하고, 여전히 남은 송신 대기는 취소한다.
    finally:
        if context is not None:
            await service.release_stream(context)
        if sender_task is not None and not sender_task.done():
            sender_task.cancel()
            await asyncio.gather(sender_task, return_exceptions=True)


# 인증된 번역 재시도를 호출한다. 동일 ID의 요청 충돌과 제공자 지연·실패는 각각의 HTTP 코드로 전달한다.
@router.post(
    "/translation/retry",
    response_model=VoiceTranslationRetryResponse,
    response_model_by_alias=True,
    dependencies=[Depends(verify_internal_service_api_key)],
)
async def retry_voice_translation(
    request: VoiceTranslationRetryRequest,
    service: Annotated[VoiceTranslationService, Depends(get_voice_translation_service)],
) -> VoiceTranslationRetryResponse:
    try:
        return await service.retry(request)
    except VoicePipelineException as exc:
        if exc.code == VoiceErrorCode.TRANSLATION_TIMEOUT:
            status_code = 504
        elif exc.code == VoiceErrorCode.INVALID_EVENT_SCHEMA:
            status_code = 409
        else:
            status_code = 502
        raise HTTPException(
            status_code=status_code,
            detail=exc.as_error().model_dump(by_alias=True, mode="json"),
        ) from exc


@router.post(
    "/meeting-notes",
    response_model=VoiceMeetingNotes,
    dependencies=[Depends(verify_internal_service_api_key)],
)
async def voice_meeting_notes(
    request: VoiceMeetingNotesRequest,
    provider: Annotated[StructuredTextGenerationProvider, Depends(get_model_execution_provider)],
) -> VoiceMeetingNotes:
    """認証済みの確定発話から議事録を作る。ライブ音声処理とは別の枠を使う。"""
    if _meeting_notes_slots.locked():
        raise HTTPException(status_code=429, detail="VOICE_MEETING_NOTES_BUSY")

    # 실시간 STT·번역 슬롯을 사용하지 않고, 제공자 응답과 검증을 별도로 제한한다.
    try:
        async with _meeting_notes_slots, asyncio.timeout(55):
            return await generate_meeting_notes(provider, request)
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="VOICE_MEETING_NOTES_TIMEOUT") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="VOICE_MEETING_NOTES_FAILED") from exc


# STT와 번역 모델 식별자, 스트림 개수 및 수용 상태를 반환한다. 서비스가 준비되지 않으면 같은 응답 본문으로 503을 보낸다.
@router.get(
    "/readiness",
    response_model=VoiceReadinessResponse,
    response_model_by_alias=True,
    dependencies=[Depends(verify_internal_service_api_key)],
)
async def voice_readiness(
    service: Annotated[VoiceStreamApplicationService, Depends(get_voice_stream_service)],
):
    payload = VoiceReadinessResponse(
        ready=service.ready,
        accepting_streams=service.accepting_streams,
        stt_model=service.stt_provider.model_version,
        translation_model=service.translation_service.model_name,
        active_streams=service.active_stream_count,
    )
    if not payload.ready:
        return JSONResponse(
            status_code=503,
            content=payload.model_dump(by_alias=True, mode="json"),
        )
    return payload


# 제한 시간 안에 첫 JSON 제어 프레임을 검증해 스트림 열기 요청을 반환한다. 실패 응답용 딕셔너리에는 스키마 검증 전 파싱한 객체를 보관한다.
async def _receive_stream_open(
    websocket: WebSocket,
    open_payload: dict[str, Any],
) -> VoiceStreamOpen:
    try:
        first_message = await asyncio.wait_for(
            websocket.receive(),
            timeout=settings.AI_VOICE_STREAM_OPEN_TIMEOUT_SECONDS,
        )
    except TimeoutError as exc:
        raise _StreamOpenTimeout from exc

    # 첫 메시지가 연결 종료이면 스키마 오류로 보고하지 않는다. 실제 제어 프레임만 텍스트 검증으로 넘긴다.
    if first_message.get("type") == "websocket.disconnect":
        disconnect_code = first_message.get("code")
        raise WebSocketDisconnect(
            code=disconnect_code if isinstance(disconnect_code, int) else 1000
        )
    text = first_message.get("text")
    if not isinstance(text, str):
        raise VoicePipelineException(
            code=VoiceErrorCode.INVALID_STREAM_OPEN,
            stage=VoiceStage.STREAM,
            message="첫 Frame은 STREAM_OPEN JSON Text여야 합니다.",
            retryable=False,
        )

    # 객체의 세션 정보를 먼저 저장해 스키마 검사에서 실패해도 적절한 채널과 세션을 응답에 담을 수 있게 한다.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            open_payload.update(parsed)
        return VoiceStreamOpen.model_validate(parsed)
    except ValidationError as exc:
        audio_format_error = any(
            error.get("loc", ())[:1] in {("audioFormat",), ("audio_format",)}
            for error in exc.errors()
        )
        raise VoicePipelineException(
            code=(
                VoiceErrorCode.UNSUPPORTED_AUDIO_FORMAT
                if audio_format_error
                else VoiceErrorCode.INVALID_STREAM_OPEN
            ),
            stage=VoiceStage.STREAM,
            message="STREAM_OPEN Schema 또는 지원 범위가 올바르지 않습니다.",
            retryable=False,
        ) from exc
    except (json.JSONDecodeError, TypeError) as exc:
        raise VoicePipelineException(
            code=VoiceErrorCode.INVALID_STREAM_OPEN,
            stage=VoiceStage.STREAM,
            message="STREAM_OPEN JSON이 올바르지 않습니다.",
            retryable=False,
        ) from exc


# 바이너리 오디오와 텍스트 제어를 읽어 해당 경로에 전달한다. 연결·송신·제어 종료 중 먼저 완료한 조건에서 반환한다.
async def _receive_stream_frames(
    websocket: WebSocket,
    context: VoiceChannelStreamContext,
    sender_task: asyncio.Task[None],
) -> None:
    while True:
        # 서버 측 포화/종료 이벤트가 먼저 끝나면 추가 클라이언트 입력을 기다리지 않는다.
        receiver_task = asyncio.create_task(websocket.receive())
        try:
            done, _ = await asyncio.wait(
                {receiver_task, sender_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if sender_task in done:
                await sender_task
                return
            message = receiver_task.result()
        finally:
            if not receiver_task.done():
                receiver_task.cancel()
                await asyncio.gather(receiver_task, return_exceptions=True)

        # 송신·수신 작업을 정리한 뒤 종료를 확인하고 바이너리 오디오와 텍스트 제어를 분기한다.
        if message.get("type") == "websocket.disconnect":
            return

        audio_bytes = message.get("bytes")
        if isinstance(audio_bytes, bytes):
            await context.feed_audio(audio_bytes)
            continue

        control_text = message.get("text")
        if not isinstance(control_text, str):
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_EVENT_SCHEMA,
                stage=VoiceStage.STREAM,
                message="Control Frame은 JSON Text여야 합니다.",
                retryable=False,
            )
        if await _handle_stream_control(control_text, context, sender_task):
            return


# 제어 JSON을 파싱해 flush 또는 close를 실행한다. 계속 수신할 때 False, 종료가 끝났을 때 True를 돌려준다.
async def _handle_stream_control(
    control_text: str,
    context: VoiceChannelStreamContext,
    sender_task: asyncio.Task[None],
) -> bool:
    try:
        control = json.loads(control_text)
        control_type = control.get("type") if isinstance(control, dict) else None
        if control_type == "STREAM_OPEN":
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_STREAM_OPEN,
                stage=VoiceStage.STREAM,
                message="동일 Connection에서 STREAM_OPEN은 한 번만 허용됩니다.",
                retryable=False,
            )

        # flush는 먼저 받은 음성을 처리하고 제어 연결을 유지한다. close는 종료 이벤트를 송신할 시간을 준 뒤 수신 루프를 끝낸다.
        if control_type == "STREAM_FLUSH":
            flush = VoiceStreamFlush.model_validate(control)
            await context.flush(flush.reason)
            return False
        if control_type == "STREAM_CLOSE":
            close = VoiceStreamClose.model_validate(control)
            await context.close(close.reason)
            await _wait_for_sender(sender_task)
            return True
    except VoicePipelineException:
        raise
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        raise VoicePipelineException(
            code=VoiceErrorCode.INVALID_EVENT_SCHEMA,
            stage=VoiceStage.STREAM,
            message="지원하지 않는 Voice Control Schema입니다.",
            retryable=False,
        ) from exc

    raise VoicePipelineException(
        code=VoiceErrorCode.INVALID_EVENT_SCHEMA,
        stage=VoiceStage.STREAM,
        message="지원하지 않는 Voice Control Type입니다.",
        retryable=False,
    )


async def _send_events(
    websocket: WebSocket,
    context: VoiceChannelStreamContext,
) -> None:
    while True:
        event = await context.next_event()
        payload = event.model_dump(by_alias=True, mode="json", exclude_none=True)
        await websocket.send_json(payload)
        if payload.get("type") == "STREAM_CLOSED":
            return


async def _wait_for_sender(sender_task: asyncio.Task[None]) -> None:
    try:
        await asyncio.wait_for(
            asyncio.shield(sender_task),
            timeout=settings.AI_VOICE_SHUTDOWN_GRACE_SECONDS,
        )
    except TimeoutError:
        sender_task.cancel()
        await asyncio.gather(sender_task, return_exceptions=True)


# 스트림 컨텍스트가 없을 때도 확인 가능한 채널·세션·대상 언어를 담아 클라이언트에 실패 이벤트를 전송한다.
async def _send_pre_open_failure(
    websocket: WebSocket,
    payload: dict[str, Any],
    error: VoicePipelineException,
) -> None:
    channel_value = payload.get("channel")
    try:
        channel = VoiceChannel(channel_value)
    except (TypeError, ValueError):
        channel = VoiceChannel.SELF
    session_id = str(payload.get("sessionId") or "unknown")[:100] or "unknown"
    target_value = payload.get("targetLanguage")
    target_language = (
        target_value
        if isinstance(target_value, str) and target_value in SUPPORTED_VOICE_LANGUAGES
        else None
    )

    # 첫 요청에서 사용할 수 있는 필드를 추린 다음 공개 실패 이벤트를 만들고 별칭으로 직렬화한다.
    event = VoicePipelineFailedEvent(
        event_id=str(uuid4()),
        session_id=session_id,
        channel=channel,
        target_language=target_language,
        error=error.as_error(),
    )
    await websocket.send_json(event.model_dump(by_alias=True, mode="json", exclude_none=True))


# 설정키와 요청키가 모두 존재하고 상수 시간 비교에서 같으면 내부 호출을 허용한다.
def _is_authorized(provided_api_key: str | None) -> bool:
    expected_api_key = settings.SERVER_API_KEY
    if not expected_api_key or not provided_api_key:
        return False
    return secrets.compare_digest(provided_api_key, expected_api_key)

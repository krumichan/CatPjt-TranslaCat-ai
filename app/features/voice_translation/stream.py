from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import TypeAlias
from uuid import uuid4

from app.core.config import settings
from app.features.voice_translation.audio import (
    AudioFrameValidator,
    PcmFrame,
    VadNoSpeech,
    VadPartial,
    VadProcessResult,
    VadUtterance,
    VoiceActivityDetector,
    normalize_voice_pcm,
)
from app.features.voice_translation.errors import VoicePipelineException
from app.features.voice_translation.language import (
    LanguageStateManager,
    VoiceLanguageObservation,
    normalize_confidence,
    normalize_voice_language,
    utterance_target,
)
from app.features.voice_translation.prompts import VOICE_TRANSLATION_CONTEXT_MAX_CHARS
from app.features.voice_translation.realtime_preview import (
    LiveVoiceSttProvider,
    VoicePreviewJob,
    VoicePreviewProvider,
    VoicePreviewUpdate,
)
from app.features.voice_translation.speech_detector import (
    PassThroughSpeechEvidenceGuard,
    SileroSpeechEvidenceGuard,
    VoiceSpeechEvidenceGuard,
)
from app.features.voice_translation.stable_prefix import StablePrefixAssembler
from app.features.voice_translation.stt import VoiceSttProvider, VoiceSttResult
from app.features.voice_translation.transcript_quality import (
    clean_transcript,
    meeting_script_language,
    script_language,
)
from app.features.voice_translation.translation import VoiceTranslationService
from app.schemas.voice_translation import (
    SUPPORTED_VOICE_LANGUAGES,
    VoiceBackpressureEvent,
    VoiceErrorCode,
    VoiceEventBase,
    VoiceLatency,
    VoiceModelMetadata,
    VoiceNoSpeechEvent,
    VoicePipelineCompletedEvent,
    VoicePipelineFailedEvent,
    VoiceProcessingMode,
    VoiceSpeechStartedEvent,
    VoiceStage,
    VoiceStreamClosedEvent,
    VoiceStreamOpen,
    VoiceStreamReadyEvent,
    VoiceTranscriptFinalEvent,
    VoiceTranscriptPartialEvent,
)

logger = logging.getLogger(__name__)
_MAX_TRANSLATION_CONTEXT_GAP_MS = 5000
_MAX_TRANSLATION_CONTEXT_SILENCE_SEGMENTS = 256
_LOCAL_MAX_UTTERANCE_MS = 4500
_LIVE_MODES = (VoiceProcessingMode.LIVE, VoiceProcessingMode.LIVE_ENHANCED)
_LIVE_AUDIO_INTERVAL_MS = 200
_SENTENCE_END = re.compile(r"""[。！？.!?]["'」』”’）)]*$""")
_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|without)\b|n['’]t\b"
    r"|(?:^|\s)(?:안|못)(?=\s)|지\s*(?:않|못|마|말)|아니|아닙|없"
    r"|ない|ません|なかった|禁止|だめ|ダメ",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VoiceProcessingProviders:
    """세션 모드에 허용된 공급자와 선택적 보완 경로를 묶는다."""

    stt: VoiceSttProvider
    translation: VoiceTranslationService
    preview: VoicePreviewProvider | None = None
    manual_language: VoiceSttProvider | None = None
    preview_translation: VoiceTranslationService | None = None
    supplemental: VoiceSttProvider | None = None
    supports_target: Callable[[str], Awaitable[bool]] | None = None


def _is_repetitive_transcript(text: str) -> bool:
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.casefold())
    return len(words) >= 8 and len(set(words)) / len(words) <= 0.40


# 추가 인식의 원문이 크게 줄면, 언어가 바뀐 뒷부분까지 잃을 수 있어 기존 결과를 유지한다.
def _preserves_transcript_coverage(original: str, candidate: str) -> bool:
    original = clean_transcript(original)
    candidate = clean_transcript(candidate)
    if not candidate or _is_repetitive_transcript(candidate):
        return False
    if not original or _is_repetitive_transcript(original):
        return True

    # 분량이 비슷해도 부정 표현이 사라지거나 새로 생기면 기존 실시간 원문을 유지한다.
    if bool(_NEGATION.search(original)) != bool(_NEGATION.search(candidate)):
        return False

    # 공백·문장부호 차이를 제외하고 두 결과의 실제 문자량을 비교한다.
    original_letters = sum(character.isalnum() for character in original)
    candidate_letters = sum(character.isalnum() for character in candidate)
    return candidate_letters * 3 >= original_letters * 2


@dataclass(frozen=True)
class _UtteranceIdentity:
    key: str
    sequence: int


@dataclass(frozen=True)
class _AudioCommand:
    frame: PcmFrame


@dataclass(frozen=True)
class _FlushCommand:
    reason: str
    future: asyncio.Future[None]


@dataclass(frozen=True)
class _CloseCommand:
    reason: str
    future: asyncio.Future[None]


@dataclass
class _PreparedUtterance:
    stt_result: VoiceSttResult | None = None
    stt_finalize_ms: int = 0
    speech_evidence_ms: int = 0
    no_speech: bool = False
    error: VoicePipelineException | None = None


@dataclass
class _FinalizationJob:
    identity: _UtteranceIdentity
    utterance: VadUtterance
    partial_inference_ms: int | None
    queued_at: float
    deadline: float
    stage: VoiceStage = VoiceStage.STT
    source_text: str | None = None
    detected_language: str | None = None
    language_confidence: float | None = None
    preparation_task: asyncio.Task[_PreparedUtterance] | None = None


_StreamCommand: TypeAlias = _AudioCommand | _FlushCommand | _CloseCommand


class VoiceChannelStreamContext:
    """Owns all mutable state for one Session/Channel WebSocket."""

    # 한 세션·채널에 공급자와 오디오 정책을 고정한다. 작업자 실행과 준비 이벤트 발행은 start가 맡는다.
    def __init__(
        self,
        stream_open: VoiceStreamOpen,
        *,
        stt_provider: VoiceSttProvider,
        translation_service: VoiceTranslationService,
        speech_evidence_guard: VoiceSpeechEvidenceGuard,
        preview_provider: VoicePreviewProvider | None = None,
        preview_language_provider: VoiceSttProvider | None = None,
        preview_translation_service: VoiceTranslationService | None = None,
        preview_slots: asyncio.Semaphore | None = None,
        supplemental_stt_provider: VoiceSttProvider | None = None,
    ) -> None:
        self.stream_open = stream_open
        self.stt_provider = stt_provider
        self.translation_service = translation_service
        self.speech_evidence_guard = speech_evidence_guard
        self._preview_provider = preview_provider
        self._preview_language_provider = preview_language_provider
        self._preview_translation_service = preview_translation_service
        self._preview_slots = preview_slots or asyncio.Semaphore(1)
        self._preview_jobs: dict[str, VoicePreviewJob] = {}
        self._supplemental_stt_provider = supplemental_stt_provider
        self._auto_translation = (
            (stream_open.processing_mode is not None or stream_open.meeting_languages is not None)
            and stream_open.manual_source_language is None
        )

        # 밀리초 예산을 프레임 수로 바꾼다. 입력·이벤트·확정 추론은 서로 다른 큐에 넣어 포화 원인을 구분한다.
        frame_duration_ms = stream_open.audio_format.frame_duration_ms
        input_capacity = max(
            1,
            settings.AI_VOICE_MAX_BUFFERED_AUDIO_MS // frame_duration_ms,
        )
        self._input_capacity = input_capacity
        self._input_queue: asyncio.Queue[_StreamCommand] = asyncio.Queue(maxsize=input_capacity)
        self._event_queue: asyncio.Queue[VoiceEventBase] = asyncio.Queue(maxsize=64)
        self._final_queue: asyncio.Queue[_FinalizationJob] = asyncio.Queue(
            maxsize=settings.AI_VOICE_FINAL_QUEUE_CAPACITY,
        )
        self._pending_final_jobs: dict[str, _FinalizationJob] = {}
        self._pending_final_audio_ms = 0
        self._active_final_job: _FinalizationJob | None = None
        self._prefetched_job: _FinalizationJob | None = None
        self._validator = AudioFrameValidator(
            stream_open.audio_format,
            minimum_frame_duration_ms=settings.AI_VOICE_MIN_FRAME_DURATION_MS,
            maximum_frame_duration_ms=settings.AI_VOICE_MAX_FRAME_DURATION_MS,
            speech_rms_threshold=settings.AI_VOICE_VAD_RMS_THRESHOLD,
            speech_candidate_rms_threshold=(
                settings.AI_VOICE_VAD_QUIET_RMS_THRESHOLD
                if isinstance(speech_evidence_guard, SileroSpeechEvidenceGuard)
                and speech_evidence_guard.enabled
                else None
            ),
        )
        policy = stream_open.policy
        # CPU 인식은 발화가 길어지면 마감 시간을 넘길 수 있어 무료 모드만 더 짧게 자른다.
        maximum_utterance_ms = policy.max_utterance_duration_ms
        if stream_open.processing_mode == VoiceProcessingMode.FREE:
            maximum_utterance_ms = min(maximum_utterance_ms, _LOCAL_MAX_UTTERANCE_MS)

        # 실시간 음성은 공급자의 전송 단위에 맞춰 새 PCM을 넘긴다. 로컬 부분 인식 주기는 유지한다.
        live = stream_open.processing_mode in _LIVE_MODES
        partial_interval_ms = (
            _LIVE_AUDIO_INTERVAL_MS if live else settings.AI_VOICE_PARTIAL_INTERVAL_MS
        )
        self._vad = VoiceActivityDetector(
            endpointing_silence_ms=policy.endpointing_silence_ms,
            minimum_utterance_ms=policy.min_utterance_duration_ms,
            maximum_utterance_ms=maximum_utterance_ms,
            start_evidence_ms=settings.AI_VOICE_VAD_START_EVIDENCE_MS,
            partial_interval_ms=partial_interval_ms,
            pre_roll_ms=settings.AI_VOICE_VAD_PRE_ROLL_MS,
            post_roll_ms=settings.AI_VOICE_VAD_POST_ROLL_MS,
            force_split_overlap_ms=settings.AI_VOICE_FORCE_SPLIT_OVERLAP_MS,
            prefer_phrase_boundaries=live or stream_open.processing_mode == VoiceProcessingMode.FINAL,
        )
        self._language = LanguageStateManager(
            lock_confidence=policy.language_lock_confidence,
            switch_confidence=policy.language_switch_confidence,
            switch_consecutive_count=policy.language_switch_consecutive_count,
            manual_language=stream_open.manual_source_language,
            initial_locked_language=stream_open.last_locked_language,
            minimum_detection_confidence=settings.AI_VOICE_LANGUAGE_MIN_CONFIDENCE,
        )
        self._last_completed_source_text: str | None = None
        self._last_completed_source_language: str | None = None
        self._last_completed_sequence: int | None = None
        self._last_completed_end_offset_ms: int | None = None
        self._context_no_speech_sequences: set[int] = set()

        # 실행 태스크와 제어 요청 Future를 따로 추적해 닫힘과 추론 취소를 같은 상태로 혼동하지 않게 한다.
        self._worker_task: asyncio.Task[None] | None = None
        self._final_worker_task: asyncio.Task[None] | None = None
        self._partial_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._current_identity: _UtteranceIdentity | None = None
        self._current_assembler: StablePrefixAssembler | None = None
        self._utterance_sequence = 0
        self._finalized_utterance_keys: set[str] = set()
        self._finalized_utterance_order: deque[str] = deque()
        self._last_partial_inference_ms: int | None = None
        self._accepting_audio = True
        self._flushed = False
        self._closed = False
        self._backpressure_announced = False
        self._flush_future: asyncio.Future[None] | None = None
        self._close_future: asyncio.Future[None] | None = None
        self._termination_lock = asyncio.Lock()
        self._termination_task: asyncio.Task[None] | None = None
        self._pipeline_failure_emitted = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def buffered_audio_ms(self) -> int:
        return self._input_queue.qsize() * self.stream_open.audio_format.frame_duration_ms

    # 채널의 입력 처리와 확정 작업을 한 번만 시작한 뒤 준비 이벤트를 게시한다.
    async def start(self) -> None:
        if self._worker_task is not None:
            return

        self._worker_task = asyncio.create_task(
            self._run(),
            name=(f"voice-stream-{self.stream_open.session_id}-{self.stream_open.channel.value}"),
        )
        self._final_worker_task = asyncio.create_task(
            self._run_finalizations(),
            name=f"voice-final-{self.stream_open.session_id}-{self.stream_open.channel.value}",
        )
        self._final_worker_task.add_done_callback(self._inference_task_done)

        # 두 작업자가 등록된 상태에서만 소켓 소비자에게 준비 신호를 보낸다.
        await self._emit(
            VoiceStreamReadyEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                request_id=self.stream_open.request_id,
                model_ready=self.stt_provider.ready,
            )
        )

    # 다음 전달 이벤트를 기다린다. 오류로 닫힌 뒤 큐가 비어 있으면 종료를 나타내는 이벤트를 반환한다.
    async def next_event(self) -> VoiceEventBase:
        # 전송 큐가 가득 차 종료 이벤트를 넣지 못한 경우에도 소비자는 종료를 확인한다.
        if self._closed and self._event_queue.empty():
            return VoiceStreamClosedEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                reason="PIPELINE_ERROR",
            )
        return await self._event_queue.get()

    # 협상한 형식의 PCM을 검사해 큐에 넣는다. 종료 중에는 입력 오류, 용량을 넘으면 재접속 가능한 역압력을 보고한다.
    async def feed_audio(self, data: bytes) -> bool:
        if not self._accepting_audio or self._closed:
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_AUDIO_FRAME,
                stage=VoiceStage.STREAM,
                message="Flush 또는 Close 이후에는 Audio를 받을 수 없습니다.",
                retryable=False,
            )

        # 프레임 단위 검증을 큐 등록 전에 마쳐 잘못된 데이터가 발화 시각 계산에 들어가지 않게 한다.
        frame = self._validator.validate(data)
        try:
            self._input_queue.put_nowait(_AudioCommand(frame=frame))
            if self._input_queue.qsize() <= self._input_capacity // 2:
                self._backpressure_announced = False
            return True
        except asyncio.QueueFull as exc:
            if not self._backpressure_announced:
                self._backpressure_announced = True
                await self._emit(
                    VoiceBackpressureEvent(
                        event_id=self._event_id(),
                        session_id=self.stream_open.session_id,
                        channel=self.stream_open.channel,
                        utterance_key=(
                            self._current_identity.key
                            if self._current_identity is not None
                            else None
                        ),
                        utterance_sequence=(
                            self._current_identity.sequence
                            if self._current_identity is not None
                            else None
                        ),
                        error=VoicePipelineException(
                            code=VoiceErrorCode.BACKPRESSURE,
                            stage=VoiceStage.STREAM,
                            message="Channel Audio Buffer가 가득 찼습니다.",
                            retryable=True,
                        ).as_error(),
                        buffered_audio_ms=self.buffered_audio_ms,
                        retry_after_ms=settings.AI_VOICE_BACKPRESSURE_RETRY_AFTER_MS,
                    )
                )
            # 수신 거절을 숨기고 계속 진행하면 음성과 타임라인이 서로 어긋난다.
            self._accepting_audio = False
            raise VoicePipelineException(
                code=VoiceErrorCode.BACKPRESSURE,
                stage=VoiceStage.STREAM,
                message="음성 입력 처리 용량을 초과하여 스트림을 종료합니다. 다시 시작해 주세요.",
                retryable=True,
            ) from exc

    # 새 입력을 닫고 큐에 있는 오디오의 발화를 끝낸다. 중복 요청은 같은 완료 신호를 기다린다.
    async def flush(self, reason: str) -> None:
        if self._flush_future is not None:
            await asyncio.shield(self._flush_future)
            return
        if self._closed:
            return

        self._accepting_audio = False
        self._flushed = True
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        self._flush_future = future
        # 오디오와 같은 큐에 제어 명령을 넣어, 앞서 받은 프레임을 처리한 뒤 플러시가 실행되게 한다.
        await self._input_queue.put(_FlushCommand(reason=reason, future=future))
        await asyncio.shield(future)

    # 앞서 받은 입력과 확정 작업을 소진한 뒤 정상 종료한다. 호출자 취소가 공용 완료 신호를 취소하지는 않는다.
    async def close(self, reason: str) -> None:
        if self._close_future is not None:
            await asyncio.shield(self._close_future)
            return
        if self._closed:
            return

        self._accepting_audio = False
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()
        self._close_future = future
        # 큐의 FIFO를 유지하고 공유 Future가 끝난 뒤 입력 작업자의 반환까지 기다린다.
        await self._input_queue.put(_CloseCommand(reason=reason, future=future))
        await asyncio.shield(future)
        if self._worker_task is not None:
            await asyncio.gather(self._worker_task, return_exceptions=True)

    # 연결을 즉시 폐기한다. 정상적인 음성 소진을 시작하지 않고 작업자, 추론, 남은 제어 대기를 정리한다.
    async def abort(self) -> None:
        if self._closed:
            return

        # 닫힘을 먼저 표시해야 늦은 완료 콜백이 새 추론이나 종료 절차를 시작하지 않는다.
        self._accepting_audio = False
        self._closed = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            await asyncio.gather(self._worker_task, return_exceptions=True)
        await self._cancel_background_tasks()
        await self._cancel_final_jobs()
        self._vad.clear()
        self._drain_input_queue()

    # 발화가 있으면 ID를 붙여 실패 이벤트를 보낸다. 로그에는 음성 원문과 공급자 본문을 넣지 않는다.
    async def emit_failure(
        self,
        error: VoicePipelineException,
        *,
        source_text: str | None = None,
        detected_language: str | None = None,
        language_confidence: float | None = None,
        identity: _UtteranceIdentity | None = None,
    ) -> None:
        identity = identity or self._current_identity
        # 실패한 구간을 건너 이전 성공 원문의 의미를 다음 발화에 이어 붙이지 않는다.
        self._clear_translation_context()
        if identity is not None:
            self._context_no_speech_sequences.discard(identity.sequence)
        # 원문/공급자 오류 메시지를 남기지 않고 실패 단계와 발화를 추적한다.
        logger.warning(
            "Voice pipeline failed session=%s channel=%s code=%s stage=%s "
            "retryable=%s utterance_sequence=%s",
            self.stream_open.session_id,
            self.stream_open.channel.value,
            error.code.value,
            error.stage.value,
            error.retryable,
            identity.sequence if identity else None,
        )
        await self._emit(
            VoicePipelineFailedEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                utterance_key=identity.key if identity else None,
                utterance_sequence=identity.sequence if identity else None,
                source_text=source_text,
                detected_language=detected_language,
                language_confidence=language_confidence,
                locked_language=self._language.locked_language,
                target_language=self._utterance_target(detected_language),
                error=error.as_error(),
            )
        )

    # 입력·플러시·종료를 수신 순서대로 처리한다. 작업자 예외는 민감 본문 없이 스트림 실패와 종료로 전달한다.
    async def _run(self) -> None:
        try:
            while True:
                command = await self._input_queue.get()
                try:
                    should_close = await self._process_command(command)
                    if should_close:
                        return
                except Exception as exc:
                    self._fail_control_command(command, exc)
                    raise
                # 제어 처리 결과와 무관하게 꺼낸 큐 항목은 완료 표시한다. 그렇지 않으면 큐의 대기자가 남는다.
                finally:
                    self._input_queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Exception messages and tracebacks can contain provider payloads.
            # Keep Voice logs metadata-only to protect transcripts.
            logger.error(
                "Voice stream worker failed session=%s channel=%s error_type=%s",
                self.stream_open.session_id,
                self.stream_open.channel.value,
                type(exc).__name__,
            )
            await self.fail_and_close(
                exc
                if isinstance(exc, VoicePipelineException)
                else VoicePipelineException(
                    code=VoiceErrorCode.INTERNAL_ERROR,
                    stage=VoiceStage.STREAM,
                    message="Voice Stream 처리 중 내부 오류가 발생했습니다.",
                    retryable=True,
                )
            )

    # 실패 이벤트를 한 번 시도하고 스트림을 닫는다. 종료 이벤트를 큐에 넣을 수 없어도 정리 절차를 수행한다.
    async def fail_and_close(self, error: VoicePipelineException) -> None:
        # worker와 WebSocket 경계가 같은 실패를 받아도 한 번만 알린다.
        # 실패한 worker에 CLOSE를 다시 넣으면 정리 중 취소된 Future를 기다리게 된다.
        self._accepting_audio = False
        if not self._pipeline_failure_emitted and not self._closed:
            self._pipeline_failure_emitted = True
            try:
                await self.emit_failure(error)
            except VoicePipelineException:
                pass
        await self._terminate_stream()

    # 중복 종료를 잠금으로 합친다. 이 작업 자신은 취소하지 않고, 실패 경로에서도 남은 제어 대기를 해제한다.
    async def _terminate_stream(self) -> None:
        async with self._termination_lock:
            if self._closed:
                return

            self._accepting_audio = False
            try:
                if (
                    self._worker_task is not asyncio.current_task()
                    and self._worker_task is not None
                ):
                    self._worker_task.cancel()
                    await asyncio.gather(self._worker_task, return_exceptions=True)
                # 입력 작업자가 더 만들 수 없게 한 뒤 확정 작업을 정리해 발화 실패를 해당 작업에 연결한다.
                try:
                    await self._cancel_final_jobs(
                        VoicePipelineException(
                            code=VoiceErrorCode.BACKPRESSURE,
                            stage=VoiceStage.STREAM,
                            message="음성 스트림이 종료되어 대기 중인 발화를 완료하지 못했습니다.",
                            retryable=True,
                        )
                    )
                except VoicePipelineException:
                    # 전송 자체가 포화여도 상태/대기 중인 제어 명령은 반드시 정리한다.
                    pass
                await self._cancel_background_tasks()
                self._vad.clear()
                self._drain_input_queue()
                try:
                    await self._finish_close("PIPELINE_ERROR")
                except VoicePipelineException:
                    pass
            finally:
                self._closed = True

    # 실패한 확정·임시 작업에만 공용 종료를 예약한다. 취소나 정상 완료에는 스트림 상태를 바꾸지 않는다.
    def _inference_task_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled() or task.exception() is None or self._closed:
            return
        if self._termination_task is None:
            self._termination_task = asyncio.create_task(self._terminate_stream())
            self._termination_task.add_done_callback(self._consume_task_result)

    # 큐에서 꺼낸 제어 또는 오디오를 한 건 적용한다. 정상 종료를 마쳤을 때만 소비 루프에 true를 반환한다.
    async def _process_command(self, command: _StreamCommand) -> bool:
        if isinstance(command, _AudioCommand):
            await self._handle_vad_result(self._vad.process(command.frame))
            return False
        if isinstance(command, _FlushCommand):
            await self._handle_vad_result(self._vad.flush())
            await self._drain_final_jobs()
            if not command.future.done():
                command.future.set_result(None)
            return False

        # CLOSE가 FLUSH 없이 왔다면 마지막 프레임을 발화로 넘긴다. 추론 결과가 끝난 뒤 닫힘을 알린다.
        if not self._flushed:
            await self._handle_vad_result(self._vad.flush())
        await self._drain_final_jobs()
        await self._finish_close(command.reason)
        if not command.future.done():
            command.future.set_result(None)
        return True

    # 플러시와 종료에는 공유 완료 신호가 있다. 이미 해결된 신호나 오디오 명령에는 예외를 붙이지 않는다.
    @staticmethod
    def _fail_control_command(command: _StreamCommand, exc: Exception) -> None:
        if isinstance(command, (_FlushCommand, _CloseCommand)):
            if not command.future.done():
                command.future.set_exception(exc)

    # VAD 결과를 발화 시작, 중간 미리보기, 최종 작업 또는 무음 이벤트로 연결한다.
    async def _handle_vad_result(self, result: VadProcessResult) -> None:
        if result.speech_started_at_offset_ms is not None:
            await self._start_utterance(result.speech_started_at_offset_ms)

        # 확정된 결과나 무음이 있으면 그 경로가 우선한다. 중간 미리보기를 뒤늦게 예약하지 않는다.
        if result.utterance is None and result.no_speech is None and result.partial:
            self._schedule_partial(result.partial)

        if result.utterance is not None:
            self._queue_finalization(result.utterance)
        elif result.no_speech is not None:
            await self._emit_no_speech(result.no_speech)

    # 채널 안에서 단조 증가하는 발화 ID를 배정하고 첫 이벤트보다 먼저 새 안정 접두어 상태를 준비한다.
    async def _start_utterance(self, started_at_offset_ms: int) -> None:
        self._utterance_sequence += 1
        identity = _UtteranceIdentity(
            key=f"{self.stream_open.channel.value}-{self._utterance_sequence}",
            sequence=self._utterance_sequence,
        )
        self._current_identity = identity
        self._current_assembler = StablePrefixAssembler()
        await self._emit(
            VoiceSpeechStartedEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                utterance_key=identity.key,
                utterance_sequence=identity.sequence,
                started_at_offset_ms=started_at_offset_ms,
            )
        )

    # 현재 발화의 미리보기를 허용된 공급자와 대기 상태에 맞춰 예약한다. 확정 추론에 필요한 용량을 우선한다.
    def _schedule_partial(self, partial: VadPartial) -> None:
        identity = self._current_identity
        assembler = self._current_assembler
        if identity is None or assembler is None:
            return
        if self._preview_provider is not None:
            self._offer_realtime_preview(partial, identity)
            return
        if self.stream_open.processing_mode is not None:
            return
        if self._pending_final_jobs:
            return
        if not getattr(self.stt_provider, "supports_partial", True):
            return
        # 취소된 native 추론도 실제로 끝날 때까지 자리를 차지하므로 공급자의 여유를 확인한다.
        if not getattr(self.stt_provider, "partial_available", True):
            return
        if self._partial_task is not None and not self._partial_task.done():
            return

        task = asyncio.create_task(
            self._run_partial(partial, identity, assembler),
            name=f"voice-partial-{identity.key}",
        )
        self._partial_task = task
        self._background_tasks.add(task)
        task.add_done_callback(self._partial_done)

    # 부분·확정·재시도 오류에서 이전 잠금 언어 대신 해당 발화의 감지 결과를 적용한다.
    def _utterance_target(self, detected: str | None) -> str:
        return utterance_target(
            self.stream_open.target_language, self.stream_open.meeting_languages, detected
        )

    # 같은 발화에 이미 있는 미리보기라도 최신 오디오를 전달한다. 새 작업은 입력 길이, 대기량, 공급자 조건이 충족될 때만 만든다.
    def _offer_realtime_preview(self, partial: VadPartial, identity: _UtteranceIdentity) -> None:
        existing = self._preview_jobs.get(identity.key)
        if existing is not None:
            existing.offer(partial)
            return
        if (
            partial.ended_at_offset_ms - partial.started_at_offset_ms
            < settings.AI_VOICE_REALTIME_PREVIEW_MIN_AUDIO_MS
            or len(self._preview_jobs) >= 2
            or len(self._pending_final_jobs) >= 2
            or self._preview_provider is None
            or (not self._auto_translation and self._preview_language_provider is None)
            or self._preview_translation_service is None
        ):
            return

        # 아직 이 발화가 미리보기를 소유하고 전송 여유가 있을 때만 임시 원문과 번역을 큐에 넣는다.
        async def emit_preview(update: VoicePreviewUpdate) -> None:
            # 최종 원문 이벤트가 소유권을 제거한다. 큐의 여유도 확정 결과에 남긴다.
            if (
                self._closed
                or identity.key not in self._preview_jobs
                or self._event_queue.qsize() >= 48
            ):
                return

            # 늦게 완료된 앞 발화의 마침표로 지금 듣는 발화를 닫지 않는다.
            if identity is self._current_identity:
                self._vad.observe_sentence_end(
                    through_ms=update.ended_at_offset_ms,
                    complete=bool(_SENTENCE_END.search(update.source_text.rstrip())),
                )

            await self._emit(VoiceTranscriptPartialEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                utterance_key=identity.key,
                utterance_sequence=identity.sequence,
                revision=update.revision,
                source_text=update.source_text,
                translated_text=update.translated_text,
                target_language=self._utterance_target(update.detected_language),
                detected_language=update.detected_language,
                started_at_offset_ms=update.started_at_offset_ms,
                ended_at_offset_ms=update.ended_at_offset_ms,
            ))

        # 공유 슬롯과 발화 전용 전달 함수를 함께 넘긴다. 이후 소유권이 사라진 미리보기는 목록에서 걸러낸다.
        job = VoicePreviewJob(
            partial,
            provider=self._preview_provider,
            language_provider=None if self._auto_translation else self._preview_language_provider,
            translation_service=self._preview_translation_service,
            speech_guard=self.speech_evidence_guard,
            target_language=self.stream_open.target_language,
            meeting_languages=self.stream_open.meeting_languages,
            manual_language=self.stream_open.manual_source_language,
            emit=emit_preview,
            slots=self._preview_slots,
        )
        self._preview_jobs[identity.key] = job
        self._background_tasks.add(job.task)
        job.task.add_done_callback(self._partial_done)

    # 현재 발화의 임시 자막을 제한 시간 안에서 만들고, 언어·발화 소유권과 변경된 접두어를 확인해 전송한다.
    async def _run_partial(
        self,
        partial: VadPartial,
        identity: _UtteranceIdentity,
        assembler: StablePrefixAssembler,
    ) -> None:
        started = time.perf_counter()
        try:
            normalized_pcm = normalize_voice_pcm(partial.pcm_bytes)
            # 잡음/음악은 임시 자막에서도 제외하고 확정 작업에는 추론 자리를 양보한다.
            has_speech = await asyncio.wait_for(
                self.speech_evidence_guard.has_speech(normalized_pcm),
                timeout=settings.AI_VOICE_VAD_SILERO_TIMEOUT_SECONDS,
            )
            if (
                not has_speech
                or identity.key in self._finalized_utterance_keys
                or self._pending_final_jobs
            ):
                return

            result = await asyncio.wait_for(
                self.stt_provider.transcribe_pcm(
                    normalized_pcm,
                    language=None,
                    is_final=False,
                    initial_prompt=assembler.stable_prefix or None,
                ),
                timeout=settings.AI_VOICE_STT_PARTIAL_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            code = (
                exc.code.value
                if isinstance(exc, VoicePipelineException)
                else VoiceErrorCode.STT_TIMEOUT.value
                if isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                else VoiceErrorCode.STT_FAILED.value
            )
            logger.warning(
                "Voice partial STT skipped session=%s channel=%s code=%s",
                self.stream_open.session_id,
                self.stream_open.channel.value,
                code,
            )
            return

        # 비동기 추론이 끝날 때 채널이나 발화가 바뀌었을 수 있다. 상태를 갱신하기 전에 현재 발화인지 다시 확인한다.
        partial_inference_ms = max(
            0,
            int((time.perf_counter() - started) * 1000),
        )
        if (
            self._closed
            or identity.key in self._finalized_utterance_keys
            or self._current_identity != identity
        ):
            return

        self._last_partial_inference_ms = partial_inference_ms

        # 표시하지 않을 언어의 임시 결과는 다음 추론의 힌트에도 섞지 않는다.
        detected_language = normalize_voice_language(result.language)
        if detected_language is None:
            return
        if self.stream_open.manual_source_language not in (None, detected_language):
            return
        if self.stream_open.manual_source_language is not None:
            confidence = normalize_confidence(result.language_confidence)
            if confidence is None or confidence < settings.AI_VOICE_LANGUAGE_MIN_CONFIDENCE:
                return
        update = assembler.update(result.text)
        if not update.changed or not update.text:
            return
        if len(update.text) > 10_000:
            logger.warning(
                "Voice partial STT skipped session=%s channel=%s code=%s",
                self.stream_open.session_id,
                self.stream_open.channel.value,
                VoiceErrorCode.INVALID_EVENT_SCHEMA.value,
            )
            return
        if identity.key in self._finalized_utterance_keys:
            return

        await self._emit(
            VoiceTranscriptPartialEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                utterance_key=identity.key,
                utterance_sequence=identity.sequence,
                revision=update.revision,
                source_text=update.text,
                detected_language=detected_language,
                language_confidence=(
                    normalize_confidence(result.language_confidence)
                    if detected_language is not None
                    else None
                ),
                started_at_offset_ms=partial.started_at_offset_ms,
                ended_at_offset_ms=partial.ended_at_offset_ms,
            )
        )
        logger.info(
            "Voice partial emitted session=%s channel=%s sequence=%s revision=%s "
            "partial_inference_ms=%s first_partial_ms=%s",
            self.stream_open.session_id,
            self.stream_open.channel.value,
            identity.sequence,
            update.revision,
            partial_inference_ms,
            (
                partial.ended_at_offset_ms - partial.started_at_offset_ms + partial_inference_ms
                if update.revision == 1
                else None
            ),
        )

    # 완료할 발화를 확정 큐에 등록하고 중간 작업을 정리한다. 발화 수나 오디오 보관량을 넘으면 역압력 오류를 발생시킨다.
    def _queue_finalization(self, utterance: VadUtterance) -> None:
        identity = self._current_identity
        if identity is None:
            return

        # 기존 미리보기에는 발화의 마지막 오디오를 준다. 확정 등록 후에는 같은 발화의 부분 추론이 새로 시작되지 않게 한다.
        preview = self._preview_jobs.get(identity.key)
        if preview is not None:
            preview.offer(VadPartial(
                pcm_bytes=utterance.pcm_bytes,
                started_at_offset_ms=utterance.started_at_offset_ms,
                ended_at_offset_ms=utterance.ended_at_offset_ms,
            ), final=True)

        # 확정 추론과 오디오 소비를 분리하되 저장하는 PCM과 발화 수를 함께 제한한다.
        audio_ms = len(utterance.pcm_bytes) // 32
        if (
            len(self._pending_final_jobs) >= settings.AI_VOICE_FINAL_QUEUE_CAPACITY
            or self._pending_final_audio_ms + audio_ms
            > settings.AI_VOICE_MAX_PENDING_FINAL_AUDIO_MS
        ):
            raise VoicePipelineException(
                code=VoiceErrorCode.BACKPRESSURE,
                stage=VoiceStage.STREAM,
                message="확정 음성 처리 용량을 초과하여 스트림을 종료합니다. 다시 시작해 주세요.",
                retryable=True,
            )
        self._mark_finalized(identity.key)
        if self._partial_task is not None and not self._partial_task.done():
            self._partial_task.cancel()
        self._partial_task = None

        # 등록 시점부터 대기 시간까지 전체 마감에 넣는다. 실행이 시작되었다고 기한을 다시 늘리지 않는다.
        queued_at = asyncio.get_running_loop().time()
        job = _FinalizationJob(
            identity=identity,
            utterance=utterance,
            partial_inference_ms=self._last_partial_inference_ms,
            queued_at=queued_at,
            deadline=queued_at + settings.AI_VOICE_PIPELINE_TIMEOUT_SECONDS,
        )
        self._pending_final_jobs[identity.key] = job
        self._pending_final_audio_ms += audio_ms
        self._final_queue.put_nowait(job)
        self._clear_current_utterance()
        self._schedule_stt_prefetch()

    # 실시간 모드에서는 앞 발화의 인식 중에도 다음 한 건만 준비한다. 언어 상태와 번역은 순서대로 반영한다.
    def _schedule_stt_prefetch(self) -> None:
        # 외부 STT만 바로 다음 한 발화를 준비한다. 언어 상태/번역 문맥은 건드리지 않는다.
        active = self._active_final_job
        if (
            not getattr(self.stt_provider, "supports_stt_prefetch", False)
            or active is None
            or (
                active.stage != VoiceStage.TRANSLATION
                and self.stream_open.processing_mode not in _LIVE_MODES
            )
            or self._prefetched_job is not None
            or self._closed
        ):
            return

        following = next(
            (
                job for job in self._pending_final_jobs.values()
                if job.identity.sequence > active.identity.sequence
            ),
            None,
        )
        if following is None:
            return

        # 미리 준비 중인 작업을 먼저 표시해 같은 발화를 여러 번 예약하지 않게 한다.
        self._prefetched_job = following
        following.preparation_task = asyncio.create_task(
            self._prepare_prefetched_utterance(following),
            name=f"voice-stt-prefetch-{following.identity.key}",
        )
        following.preparation_task.add_done_callback(self._consume_preparation_result)

    # 다음 발화의 전처리와 STT 결과를 준비한다. 기존 마감과 소유권을 통과할 때만 추론을 시작한다.
    async def _prepare_prefetched_utterance(self, job: _FinalizationJob) -> _PreparedUtterance:
        # 미리 시작해도 원래 수락 시점의 전체 기한과 STT 기한을 그대로 적용한다.
        async with asyncio.timeout_at(job.deadline):
            self._check_final_job_ownership(job)
            return await self._prepare_utterance(job)

    # 결과를 받을 소비자가 취소되었어도 준비 작업의 예외가 미회수 상태로 남지 않게 한다.
    @staticmethod
    def _consume_preparation_result(task: asyncio.Task[_PreparedUtterance]) -> None:
        if not task.cancelled():
            task.exception()

    # 발화를 큐 순서대로 확정한다. 마감이 지났거나 오류가 발생한 발화에는 해당 실패를 발행하고 예약량을 반납한다.
    async def _run_finalizations(self) -> None:
        while True:
            job = await self._final_queue.get()
            self._active_final_job = job
            if self._prefetched_job is job:
                self._prefetched_job = None
            try:
                # 같은 채널의 확정 순서와 언어 상태는 하나의 worker에서 보존한다.
                if asyncio.get_running_loop().time() >= job.deadline:
                    raise TimeoutError
                async with asyncio.timeout_at(job.deadline):
                    # 작업자가 이미 쌓인 발화를 꺼낸 경우에도 다음 한 건을 놓치지 않는다.
                    self._schedule_stt_prefetch()
                    await self._finalize_utterance(job)
            except TimeoutError:
                await self._emit_final_job_failure(
                    job,
                    VoicePipelineException(
                        code=VoiceErrorCode.STT_TIMEOUT,
                        stage=VoiceStage.STREAM,
                        message="대기 시간을 포함한 음성 처리 기한을 초과했습니다.",
                        retryable=True,
                    ),
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                await self._emit_final_job_failure(
                    job,
                    VoicePipelineException(
                        code=VoiceErrorCode.INTERNAL_ERROR,
                        stage=VoiceStage.STREAM,
                        message="확정 음성 처리 중 오류가 발생했습니다.",
                        retryable=True,
                    ),
                )
            # 모든 가지에서 발화의 예약량과 큐 계수를 정리해 다음 발화나 종료 대기가 계속 진행할 수 있게 한다.
            finally:
                if job.preparation_task is not None and not job.preparation_task.done():
                    job.preparation_task.cancel()
                if self._pending_final_jobs.pop(job.identity.key, None) is not None:
                    self._pending_final_audio_ms -= len(job.utterance.pcm_bytes) // 32
                self._active_final_job = None
                self._final_queue.task_done()

    # 플러시·종료 시 대기 중인 확정 작업을 제한 시간 내에 기다린다. 초과하면 남은 작업에 실패를 게시한다.
    async def _drain_final_jobs(self) -> None:
        # flush/close는 남은 확정을 최대 20초만 기다리며 늦은 결과를 취소한다.
        try:
            await asyncio.wait_for(
                self._final_queue.join(),
                timeout=settings.AI_VOICE_DRAIN_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            await self._cancel_final_jobs(
                VoicePipelineException(
                    code=VoiceErrorCode.STT_TIMEOUT,
                    stage=VoiceStage.STREAM,
                    message="음성 종료 처리 기한을 초과하여 남은 발화를 중단했습니다.",
                    retryable=True,
                )
            )

    # 확정 및 선행 추론을 폐기하고 큐의 완료 대기를 해제한다. 실패 이유를 받은 경우 수락했던 발화별로 알린다.
    async def _cancel_final_jobs(self, error: VoicePipelineException | None = None) -> None:
        pending = list(self._pending_final_jobs.values())
        # 공급자의 취소 응답을 기다리며 종료 기한을 다시 늘리지 않는다.
        # 소유권을 먼저 제거하므로 뒤늦게 돌아온 결과도 상태를 변경할 수 없다.
        self._pending_final_jobs.clear()
        self._pending_final_audio_ms = 0
        self._prefetched_job = None
        # 선행 STT도 같은 소유권에 속한다. 종료 후 늦은 결과가 이벤트를 만들지 못한다.
        for job in pending:
            if job.preparation_task is not None and not job.preparation_task.done():
                job.preparation_task.cancel()
        if self._final_worker_task is not None:
            worker = self._final_worker_task
            self._final_worker_task = None
            worker.cancel()
            worker.add_done_callback(self._consume_task_result)
            await asyncio.sleep(0)
        while not self._final_queue.empty():
            self._final_queue.get_nowait()
            self._final_queue.task_done()

        # 이미 수락한 발화마다 실패를 알려 DB/화면에 처리 중 상태를 남기지 않는다.
        if error is not None:
            for job in pending:
                await self._emit_final_job_failure(job, error)

    # 최종 작업의 현재 단계와 그동안 확보한 원문을 기준으로 공개 실패 이벤트를 만든다.
    async def _emit_final_job_failure(
        self,
        job: _FinalizationJob,
        error: VoicePipelineException,
    ) -> None:
        # STT가 이미 끝난 발화는 종료/전체 기한 오류에도 원문과 번역 실패 단계를 보존한다.
        code = error.code
        if code == VoiceErrorCode.STT_TIMEOUT and job.stage == VoiceStage.TRANSLATION:
            code = VoiceErrorCode.TRANSLATION_TIMEOUT
        await self.emit_failure(
            VoicePipelineException(
                code=code,
                stage=job.stage,
                message=error.public_message,
                retryable=error.retryable,
            ),
            source_text=job.source_text,
            detected_language=job.detected_language,
            language_confidence=job.language_confidence,
            identity=job.identity,
        )

    # 기본 자동 감지 결과를 우선한다. 특정 저확신 반복 결과에서만 잠금 언어로 다시 인식하고 검증된 대안을 반환한다.
    async def _transcribe_final_with_context(self, pcm_bytes: bytes) -> VoiceSttResult:
        # 자동 감지를 먼저 유지해 실제 언어 전환과 비지원 언어를 확인한다.
        deadline = asyncio.get_running_loop().time() + settings.AI_VOICE_STT_FINAL_TIMEOUT_SECONDS
        original = await self.stt_provider.transcribe_pcm(
            pcm_bytes,
            language=None,
            is_final=True,
            initial_prompt=None,
        )

        # 영어 등으로 잠긴 대화에서 저확신 비지원 언어와 반복 원문이 함께 나올 때만 재인식한다.
        # 수동 언어 선택과 자연스러운 비지원 언어 발화에는 이 문맥 보정을 적용하지 않는다.
        detected = (original.language or "").strip().lower().split("-")[0]
        confidence = normalize_confidence(original.language_confidence)
        locked = self._language.locked_language
        if (
            self.stream_open.manual_source_language is not None
            or locked is None
            or detected in SUPPORTED_VOICE_LANGUAGES
            or detected in ("", "und")
            or confidence is None
            or confidence >= 0.65
            or not _is_repetitive_transcript(original.text)
        ):
            return original

        # 두 번째 추론은 첫 번째와 같은 전체 STT 기한 안에서만 수행한다.
        remaining = deadline - asyncio.get_running_loop().time() - 0.25
        if remaining < 0.5:
            return original

        try:
            candidate = await asyncio.wait_for(
                self.stt_provider.transcribe_pcm(
                    pcm_bytes,
                    language=locked,
                    is_final=True,
                    initial_prompt=None,
                ),
                timeout=min(3.0, remaining),
            )
        except Exception:
            logger.info(
                "Voice contextual STT retry unavailable session=%s channel=%s original_language=%s",
                self.stream_open.session_id,
                self.stream_open.channel.value,
                detected,
            )
            return original

        # 강제 언어의 confidence는 독립적인 언어 판정이 아니므로 공개 결과에 사용하지 않는다.
        words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*", candidate.text.casefold())
        accepted = (
            normalize_voice_language(candidate.language) == locked
            and len(words) >= 5
            and len(set(words)) / len(words) > 0.50
            and (candidate.no_speech_probability is None or candidate.no_speech_probability < 0.50)
        )
        logger.info(
            "Voice contextual STT retry session=%s channel=%s original_language=%s "
            "original_confidence=%.2f locked_language=%s accepted=%s",
            self.stream_open.session_id,
            self.stream_open.channel.value,
            detected,
            confidence,
            locked,
            accepted,
        )
        if not accepted:
            return original
        return replace(candidate, language_confidence=None)

    # 동일한 보정 오디오로 음성 근거와 최종 원문을 확인한다. 결과, 무음 또는 공개 오류를 확정 작업자에게 넘긴다.
    async def _prepare_utterance(self, job: _FinalizationJob) -> _PreparedUtterance:
        utterance = job.utterance

        # 음량 보정은 한 번만 수행해 VAD 확인과 STT가 같은 파형을 사용한다.
        normalized_pcm = normalize_voice_pcm(utterance.pcm_bytes)
        job.stage = VoiceStage.VAD
        try:
            has_speech, speech_evidence_ms = await self._confirm_speech_evidence(normalized_pcm)
        except VoicePipelineException as exc:
            self._check_final_job_ownership(job)
            return _PreparedUtterance(error=exc)
        self._check_final_job_ownership(job)
        if not has_speech:
            return _PreparedUtterance(no_speech=True)

        # 발화 증거가 있고 작업 소유권이 유지된 뒤에만 비용이 큰 STT를 수행한다.
        stt_started = time.perf_counter()
        job.stage = VoiceStage.STT
        try:
            stt_result = await asyncio.wait_for(
                self._transcribe_selected_mode(job, normalized_pcm)
                if self.stream_open.processing_mode is not None
                else self.stt_provider.transcribe_pcm(
                    normalized_pcm, language=None, is_final=True, initial_prompt=None
                )
                if getattr(self.stt_provider, "supports_stt_prefetch", False)
                else self._transcribe_final_with_context(normalized_pcm),
                timeout=settings.AI_VOICE_STT_FINAL_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            self._check_final_job_ownership(job)
            return _PreparedUtterance(
                error=VoicePipelineException(
                    code=VoiceErrorCode.STT_TIMEOUT,
                    stage=VoiceStage.STT,
                    message="Final STT 응답 시간이 초과되었습니다.",
                    retryable=True,
                ),
            )
        except VoicePipelineException as exc:
            self._check_final_job_ownership(job)
            return _PreparedUtterance(error=exc)
        except Exception:
            self._check_final_job_ownership(job)
            return _PreparedUtterance(
                error=VoicePipelineException(
                    code=VoiceErrorCode.STT_FAILED,
                    stage=VoiceStage.STT,
                    message="Final STT 처리에 실패했습니다.",
                    retryable=True,
                ),
            )

        # 원문 길이와 소유권을 확인한 뒤 순서대로 소비할 수 있는 준비 결과를 돌려준다.
        stt_finalize_ms = max(0, int((time.perf_counter() - stt_started) * 1000))
        self._check_final_job_ownership(job)
        source_text = clean_transcript(stt_result.text)
        if not source_text:
            return _PreparedUtterance(no_speech=True)
        if len(source_text) > 10_000:
            return _PreparedUtterance(
                error=VoicePipelineException(
                    code=VoiceErrorCode.STT_FAILED,
                    stage=VoiceStage.STT,
                    message="Final STT 결과가 허용 길이를 초과했습니다.",
                    retryable=False,
                ),
            )
        # 한글·가나가 지배적인 원문만 수동 언어의 보조 근거로 삼는다.
        # 라틴 문자만으로는 언어를 바꾸지 않아 실제 외국어가 필터를 통과하지 않는다.
        manual_language = self.stream_open.manual_source_language
        if (
            manual_language is not None
            and stt_result.language_confidence is None
            and normalize_voice_language(stt_result.language) != manual_language
            and script_language(source_text) == manual_language
        ):
            stt_result = replace(stt_result, language=manual_language, trusted_language=True)

        return _PreparedUtterance(
            stt_result=replace(stt_result, text=source_text),
            stt_finalize_ms=stt_finalize_ms,
            speech_evidence_ms=speech_evidence_ms,
        )

    # 실시간 완료 원문이 도착하면 같은 PCM을 다시 보내지 않는다. 미확정 조각은 사용하지 않는다.
    async def _primary_transcript(self, job: _FinalizationJob, pcm: bytes) -> VoiceSttResult:
        preview = self._preview_jobs.get(job.identity.key)

        # 진행 중인 연결은 바깥의 STT 마감까지 유지한다. 연결이 실제로 끝난 경우에만 다시 보낸다.
        if preview is not None:
            preview_source = await preview.final_source(settings.AI_VOICE_STT_FINAL_TIMEOUT_SECONDS)
            if preview_source:
                return LiveVoiceSttProvider.result(preview_source)
            preview.cancel()

        # 짧은 발화나 미리보기 연결 실패는 같은 모드의 기본 공급자로 한 번만 확정한다.
        return await self.stt_provider.transcribe_pcm(pcm, language=None, is_final=True)

    # 부가 인식 실패는 기존 원문을 폐기할 이유가 아니다. 상위 작업의 취소는 전파한다.
    async def _supplement(self, pcm: bytes, timeout: float) -> VoiceSttResult | None:
        if self._supplemental_stt_provider is None or timeout <= 0:
            return None
        try:
            return await asyncio.wait_for(
                self._supplemental_stt_provider.transcribe_pcm(pcm, language=None, is_final=True),
                min(2.5, timeout),
            )
        except Exception as exc:
            logger.info("Voice supplemental STT skipped kind=%s", type(exc).__name__)
            return None

    # 자동 보완만 같은 발화의 두 확정 경로를 쓴다. 성공한 보완을 주 인식의 타임아웃과 함께 버리지 않는다.
    async def _enhanced_transcript(self, job: _FinalizationJob, pcm: bytes) -> VoiceSttResult:
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = min(job.deadline, started + settings.AI_VOICE_STT_FINAL_TIMEOUT_SECONDS)
        budget = max(0.0, deadline - started)
        immediate = job.utterance.forced_split or 0 < job.utterance.rms < 0.025
        primary = asyncio.create_task(self._primary_transcript(job, pcm))
        try:
            # 일반 음량은 주 인식이 정상 종료되면 보완 비용을 쓰지 않는다.
            if not immediate:
                await asyncio.wait({primary}, timeout=min(3.5, budget / 2))
                if primary.done() and primary.exception() is None:
                    result = primary.result()
                    if clean_transcript(result.text) and not _is_repetitive_transcript(result.text):
                        return result

            # 보완은 최대 한 번만 요청한다. 바깥 마감이 주 인식까지 취소하기 전에 확정 판단 시간을 남긴다.
            remaining = deadline - loop.time() - min(0.1, budget / 5)
            candidate = await self._supplement(pcm, remaining)
            if not candidate or not _preserves_transcript_coverage("", candidate.text):
                return await primary

            # 이미 진행 중인 주 인식에 짧은 대조 시간을 준다. 임시 원문은 부정·분량 손실을 막는 용도로만 쓴다.
            wait = started + min(1.5, budget / 2) - loop.time()
            if wait > 0 and not primary.done():
                await asyncio.wait({primary}, timeout=wait)
            failure = primary.exception() if primary.done() else None
            timed_out = isinstance(failure, TimeoutError) or (
                isinstance(failure, VoicePipelineException) and failure.code == VoiceErrorCode.STT_TIMEOUT
            )
            if not primary.done() or timed_out:
                preview = self._preview_jobs.get(job.identity.key)
                if not preview or _preserves_transcript_coverage(preview.latest_source, candidate.text):
                    return candidate

            # 두 확정 결과가 있으면 기존 원문의 의미와 분량을 지킨다.
            original = await primary
            return candidate if _preserves_transcript_coverage(original.text, candidate.text) else original
        finally:
            if not primary.done():
                primary.cancel()
            await asyncio.gather(primary, return_exceptions=True)

    # 세션에 배정된 공급자만 호출한다. 일반 실시간과 무료 모드에는 파일 보완을 추가하지 않는다.
    async def _transcribe_selected_mode(self, job: _FinalizationJob, pcm: bytes) -> VoiceSttResult:
        if self._supplemental_stt_provider is not None:
            original = await self._enhanced_transcript(job, pcm)
        else:
            original = await self._primary_transcript(job, pcm)

        # 수동 선택은 감지 결과를 강제하지 않는다. 실시간 모델이 제공하지 않는 언어 근거만 독립적으로 확인한다.
        if (
            self.stream_open.manual_source_language is not None
            and self._preview_language_provider is not None
            and original.text.strip()
        ):
            detected = await self._preview_language_provider.transcribe_pcm(pcm, language=None, is_final=False)
            original = replace(
                original,
                language=detected.language,
                language_confidence=detected.language_confidence,
                trusted_language=detected.trusted_language,
            )
        return original

    # 한 발화의 준비 결과를 순서에 맞게 확정하고 사용자 언어 정책으로 번역한다. 취소된 결과로 채널 문맥을 바꾸지 않는다.
    async def _finalize_utterance(self, job: _FinalizationJob) -> None:
        identity = job.identity
        utterance = job.utterance

        # 준비 결과의 성공/무음/오류는 모두 순서대로 소비해 발화 이벤트 순서를 유지한다.
        prepared = (
            await job.preparation_task
            if job.preparation_task is not None
            else await self._prepare_utterance(job)
        )
        self._check_final_job_ownership(job)
        if prepared.error is not None:
            await self.emit_failure(prepared.error, identity=identity)
            return
        if prepared.no_speech:
            await self._emit_no_speech(
                VadNoSpeech(
                    started_at_offset_ms=utterance.started_at_offset_ms,
                    ended_at_offset_ms=utterance.ended_at_offset_ms,
                ),
                identity=identity,
                clear_current=False,
            )
            return

        stt_result = prepared.stt_result
        if stt_result is None:
            raise RuntimeError("Missing prepared STT result")
        source_text = stt_result.text.strip()
        stt_finalize_ms = prepared.stt_finalize_ms
        speech_evidence_ms = prepared.speech_evidence_ms

        # 원문은 보존하되 비지원/선택 불일치 언어를 번역하거나 잠금에 반영하지 않는다.
        job.source_text = source_text
        job.stage = VoiceStage.LANGUAGE
        language_error: VoicePipelineException | None = None
        # 인식기가 언어를 반환하지 않은 자동 회의만 문자로 보완한다. 선택 밖의 언어는 덮어쓰지 않는다.
        detected_language = stt_result.language
        if self.stream_open.meeting_languages and detected_language in (None, "und"):
            detected_language = meeting_script_language(
                source_text, self.stream_open.meeting_languages
            )

        try:
            observation = self._language.observe(
                detected_language,
                stt_result.language_confidence if detected_language == stt_result.language else None,
                trusted_language=stt_result.trusted_language,
            )
        except VoicePipelineException as exc:
            if not self._auto_translation:
                language_error = exc
            detected = normalize_voice_language(stt_result.language)
            observation = VoiceLanguageObservation(
                detected_language=detected,
                confidence=normalize_confidence(stt_result.language_confidence)
                if detected
                else None,
                locked_language=self._language.locked_language,
            )
        job.detected_language = observation.detected_language
        job.language_confidence = observation.confidence

        # 화면이 확정 번역을 기다리는 동안 같은 방향의 기존 미리보기만 유지할 수 있게 한다.
        target_language = self._utterance_target(observation.detected_language)
        final_event = VoiceTranscriptFinalEvent(
            event_id=self._event_id(),
            session_id=self.stream_open.session_id,
            channel=self.stream_open.channel,
            utterance_key=identity.key,
            utterance_sequence=identity.sequence,
            source_text=source_text,
            target_language=target_language,
            detected_language=observation.detected_language,
            language_confidence=observation.confidence,
            locked_language=observation.locked_language,
            started_at_offset_ms=utterance.started_at_offset_ms,
            ended_at_offset_ms=utterance.ended_at_offset_ms,
            speech_duration_ms=utterance.speech_duration_ms,
            no_speech_probability=stt_result.no_speech_probability,
        )

        # 번역을 시작하기 전에 원문을 송신한다. 뒤의 언어·번역 실패에서도 원문 이벤트로 같은 발화를 추적할 수 있다.
        await self._emit(final_event)

        try:
            if language_error is not None:
                raise language_error
            job.stage = VoiceStage.TRANSLATION
            source_language = "auto" if self._auto_translation else self._language.resolve_translation_source(
                detected_language=observation.detected_language,
                confidence=observation.confidence,
                trusted_language=stt_result.trusted_language,
            )
            # 확인된 무음만 건너 같은 언어의 가까운 성공 원문을 제공한다.
            # 미확인/실패 구간은 문맥을 연결하는 근거로 사용하지 않는다.
            gap_ms = (
                max(0, utterance.started_at_offset_ms - self._last_completed_end_offset_ms)
                if self._last_completed_end_offset_ms is not None
                else None
            )
            previous_source_text = (
                self._last_completed_source_text
                if self._last_completed_source_language == observation.detected_language
                and observation.detected_language is not None
                and (self._auto_translation or observation.detected_language == source_language)
                and self._has_only_silence_context_gap(identity.sequence)
                and gap_ms is not None
                and gap_ms <= _MAX_TRANSLATION_CONTEXT_GAP_MS
                else None
            )

            # 현재 발화의 번역 문맥을 결정한 뒤 다음 STT만 겹쳐 수행한다. 언어와 이벤트는 계속 확정 순서를 따른다.
            self._schedule_stt_prefetch()
            translation = await self.translation_service.translate(
                source_text=source_text,
                source_language=source_language,
                target_language=target_language,
                previous_source_text=previous_source_text,
            )
        except VoicePipelineException as exc:
            self._check_final_job_ownership(job)
            await self.emit_failure(
                exc,
                source_text=source_text,
                detected_language=observation.detected_language,
                language_confidence=observation.confidence,
                identity=identity,
            )
            return
        except Exception:
            self._check_final_job_ownership(job)
            await self.emit_failure(
                VoicePipelineException(
                    code=VoiceErrorCode.TRANSLATION_FAILED,
                    stage=VoiceStage.TRANSLATION,
                    message="확정 원문의 번역에 실패했습니다.",
                    retryable=False,
                ),
                source_text=source_text,
                detected_language=observation.detected_language,
                language_confidence=observation.confidence,
                identity=identity,
            )
            return

        self._check_final_job_ownership(job)
        # 소유권 확인 후 전체 지연을 완료 이벤트에 넣는다. 이벤트를 게시한 원문만 다음 번역 문맥의 후보가 된다.
        total_after_speech_ms = utterance.endpointing_ms + max(
            0, int((asyncio.get_running_loop().time() - job.queued_at) * 1000)
        )
        await self._emit(
            VoicePipelineCompletedEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                utterance_key=identity.key,
                utterance_sequence=identity.sequence,
                source_text=source_text,
                detected_language=observation.detected_language,
                language_confidence=observation.confidence,
                locked_language=observation.locked_language,
                target_language=target_language,
                translated_text=translation.translated_text,
                translation_skipped=translation.translation_skipped,
                source_reading_tokens=translation.source_reading_tokens,
                warnings=translation.warnings,
                started_at_offset_ms=utterance.started_at_offset_ms,
                ended_at_offset_ms=utterance.ended_at_offset_ms,
                speech_duration_ms=utterance.speech_duration_ms,
                no_speech_probability=stt_result.no_speech_probability,
                latency=VoiceLatency(
                    endpointing_ms=utterance.endpointing_ms,
                    speech_evidence_ms=speech_evidence_ms,
                    partial_inference_ms=job.partial_inference_ms,
                    stt_finalize_ms=stt_finalize_ms,
                    translation_ms=translation.latency_ms,
                    ai_total_after_speech_ms=total_after_speech_ms,
                ),
                model=VoiceModelMetadata(
                    stt_version=(
                        stt_result.model_version
                        or stt_result.model
                        or self.stt_provider.model_version
                    ),
                    translation_version=translation.model.translation_version,
                    prompt_version=translation.model.prompt_version,
                ),
            )
        )
        # 과거 잠금으로 번역한 미확정 언어는 다음 문장의 문맥 근거로 재사용하지 않는다.
        if observation.detected_language is not None and (
            self._auto_translation or observation.detected_language == source_language
        ):
            context = "\n".join(part for part in (previous_source_text, source_text) if part)
            self._last_completed_source_text = context[-VOICE_TRANSLATION_CONTEXT_MAX_CHARS:]
            self._last_completed_source_language = observation.detected_language
            self._last_completed_sequence = identity.sequence
            self._last_completed_end_offset_ms = utterance.ended_at_offset_ms
        else:
            self._clear_translation_context()
        # VAD 무음은 앞선 최종 번역보다 먼저 올 수 있어 미래 sequence의 판정은 보존한다.
        self._context_no_speech_sequences = {
            sequence
            for sequence in self._context_no_speech_sequences
            if sequence > identity.sequence
        }
        logger.info(
            "Voice utterance completed session=%s channel=%s sequence=%s "
            "duration_ms=%s detected_language=%s total_after_speech_ms=%s "
            "rms=%.4f clipping_ratio=%.4f vad_version=%s schema_version=%s",
            self.stream_open.session_id,
            self.stream_open.channel.value,
            identity.sequence,
            utterance.speech_duration_ms,
            observation.detected_language or "und",
            total_after_speech_ms,
            utterance.rms,
            utterance.clipping_ratio,
            settings.AI_VOICE_VAD_VERSION,
            settings.AI_VOICE_SCHEMA_VERSION,
        )

    # 앞서 성공한 발화와 현재 발화가 연속이거나 그 사이가 모두 확인된 무음이면 true를 반환한다.
    def _has_only_silence_context_gap(self, sequence: int) -> bool:
        previous = self._last_completed_sequence
        if (
            previous is None
            or not 0 < sequence - previous <= len(self._context_no_speech_sequences) + 1
        ):
            return False
        return all(
            skipped in self._context_no_speech_sequences
            for skipped in range(previous + 1, sequence)
        )

    # 서로 종속된 이전 원문·언어·순번·시각을 함께 비워 새 문장으로 이전 문맥을 넘기지 않게 한다.
    def _clear_translation_context(self) -> None:
        self._last_completed_source_text = None
        self._last_completed_source_language = None
        self._last_completed_sequence = None
        self._last_completed_end_offset_ms = None

    # 발화 소유권이 사라지면 취소로, 대기 포함 기한을 넘으면 시간 초과로 처리한다.
    def _check_final_job_ownership(self, job: _FinalizationJob) -> None:
        if job.identity.key not in self._pending_final_jobs:
            raise asyncio.CancelledError
        if asyncio.get_running_loop().time() >= job.deadline:
            raise TimeoutError

    @staticmethod
    def _consume_task_result(task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()

    # 음성 근거 공급자의 판정과 소요 시간을 반환한다. 확인 실패나 시간 초과는 별도의 VAD 오류로 처리한다.
    async def _confirm_speech_evidence(
        self,
        pcm_bytes: bytes,
    ) -> tuple[bool, int]:
        started = time.perf_counter()
        try:
            has_speech = await asyncio.wait_for(
                self.speech_evidence_guard.has_speech(pcm_bytes),
                timeout=settings.AI_VOICE_VAD_SILERO_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            error = VoicePipelineException(
                code=VoiceErrorCode.INTERNAL_ERROR,
                stage=VoiceStage.VAD,
                message="Speech Evidence 확인 시간이 초과되었습니다.",
                retryable=True,
            )
        except Exception:
            error = VoicePipelineException(
                code=VoiceErrorCode.INTERNAL_ERROR,
                stage=VoiceStage.VAD,
                message="Speech Evidence 확인에 실패했습니다.",
                retryable=True,
            )
        else:
            latency_ms = max(0, int((time.perf_counter() - started) * 1000))
            return has_speech, latency_ms

        raise error

    # 무음 구간의 시간과 선택적 발화 ID를 보낸다. 보관하는 무음 순번 수를 제한해 다음 문맥 판단에 사용한다.
    async def _emit_no_speech(
        self,
        outcome: VadNoSpeech,
        *,
        identity: _UtteranceIdentity | None = None,
        clear_current: bool = True,
    ) -> None:
        identity = identity or self._current_identity
        if identity is not None:
            self._mark_finalized(identity.key)
            self._context_no_speech_sequences.add(identity.sequence)
            if len(self._context_no_speech_sequences) > _MAX_TRANSLATION_CONTEXT_SILENCE_SEGMENTS:
                self._context_no_speech_sequences.remove(min(self._context_no_speech_sequences))
        await self._emit(
            VoiceNoSpeechEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                utterance_key=identity.key if identity else None,
                utterance_sequence=identity.sequence if identity else None,
                started_at_offset_ms=outcome.started_at_offset_ms,
                ended_at_offset_ms=outcome.ended_at_offset_ms,
                speech_duration_ms=0,
            )
        )
        # 확정 작업자의 이전 발화 무음은 현재 수집 중인 다른 발화 상태를 비우면 안 된다.
        if clear_current:
            self._clear_current_utterance()

    # 하위 작업을 더 받지 않게 만들고 종료 이벤트를 보낸다. 정상 경로에서는 이 이벤트 뒤 닫힘 상태를 고정한다.
    async def _finish_close(self, reason: str) -> None:
        self._accepting_audio = False
        await self._cancel_background_tasks()
        await self._cancel_final_jobs()
        self._vad.clear()
        await self._emit(
            VoiceStreamClosedEvent(
                event_id=self._event_id(),
                session_id=self.stream_open.session_id,
                channel=self.stream_open.channel,
                reason=reason,
            )
        )
        self._closed = True

    # 임시 추론 예약을 모두 취소하고 작업이 늦게 끝나도 예외를 소비한다. 확정 작업 정리는 별도의 큐에서 수행한다.
    async def _cancel_background_tasks(self) -> None:
        for preview in self._preview_jobs.values():
            preview.cancel()
        self._preview_jobs.clear()
        # partial 공급자가 취소 응답을 늦추더라도 스트림 종료는 지연하지 않는다.
        tasks = [task for task in self._background_tasks if not task.done()]
        for task in tasks:
            task.cancel()
            task.add_done_callback(self._consume_task_result)
        if tasks:
            await asyncio.sleep(0)
        self._background_tasks.clear()
        self._partial_task = None

    # 끝난 미리보기만 추적에서 제거한다. 나중에 등록한 임시 작업을 이전 완료 콜백이 지우지 않게 한다.
    def _partial_done(self, task: asyncio.Task[None]) -> None:
        self._background_tasks.discard(task)
        if self._partial_task is task:
            self._partial_task = None
        self._inference_task_done(task)

    # 현재 수집하던 발화의 식별자, 임시 원문 조립기, 부분 추론 시간만 초기화한다.
    def _clear_current_utterance(self) -> None:
        self._current_identity = None
        self._current_assembler = None
        self._last_partial_inference_ms = None

    # 소켓으로 전달할 이벤트를 큐에 넣는다. 큐가 포화되면 새 입력을 차단하고 역압력 오류를 발생시킨다.
    async def _emit(self, event: VoiceEventBase) -> None:
        # 원문 확정/실패/무음은 모두 임시 번역보다 우선한다.
        if isinstance(
            event,
            (
                VoiceTranscriptFinalEvent,
                VoicePipelineCompletedEvent,
                VoicePipelineFailedEvent,
                VoiceNoSpeechEvent,
            )
        ):
            key = getattr(event, "utterance_key", None)
            preview = self._preview_jobs.pop(key, None) if isinstance(key, str) else None
            if preview is not None:
                preview.cancel()
        try:
            self._event_queue.put_nowait(event)
        except asyncio.QueueFull as exc:
            self._accepting_audio = False
            raise VoicePipelineException(
                code=VoiceErrorCode.BACKPRESSURE,
                stage=VoiceStage.STREAM,
                message="Voice Event Queue가 가득 찼습니다.",
                retryable=True,
            ) from exc

    # 이미 확정된 발화의 중복 전달을 막는 최근 범위를 갱신한다. 예전 키는 삽입 순서대로 제거한다.
    def _mark_finalized(self, key: str) -> None:
        if key in self._finalized_utterance_keys:
            return

        self._finalized_utterance_keys.add(key)
        self._finalized_utterance_order.append(key)
        while len(self._finalized_utterance_order) > 256:
            expired = self._finalized_utterance_order.popleft()
            self._finalized_utterance_keys.discard(expired)

    # 폐기한 큐 항목을 완료 처리하며 플러시·종료 요청의 대기를 해제한다. 종료 실패는 별도 이벤트로 알려진다.
    def _drain_input_queue(self) -> None:
        while True:
            try:
                command = self._input_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(command, (_FlushCommand, _CloseCommand)):
                if not command.future.done():
                    command.future.set_result(None)
            self._input_queue.task_done()

        # worker가 이미 꺼낸 제어 명령은 큐에 없지만 호출자는 같은 Future를 기다린다.
        # 종료 오류는 이벤트로 전달하고 제어 대기는 종료 관찰 후 정상적으로 해제한다.
        for future in (self._flush_future, self._close_future):
            if future is not None and not future.done():
                future.set_result(None)

    @staticmethod
    def _event_id() -> str:
        return str(uuid4())


class VoiceStreamApplicationService:
    # 여러 채널이 공유할 공급자와 미리보기 용량을 준비하고, 활성 연결은 세션·채널별로 등록한다.
    def __init__(
        self,
        *,
        stt_provider: VoiceSttProvider,
        translation_service: VoiceTranslationService,
        speech_evidence_guard: VoiceSpeechEvidenceGuard | None = None,
        preview_provider: VoicePreviewProvider | None = None,
        preview_language_provider: VoiceSttProvider | None = None,
        preview_translation_service: VoiceTranslationService | None = None,
        processing_providers: dict[VoiceProcessingMode, VoiceProcessingProviders] | None = None,
    ) -> None:
        self.stt_provider = stt_provider
        self.translation_service = translation_service
        self.speech_evidence_guard = speech_evidence_guard or PassThroughSpeechEvidenceGuard()
        self.preview_provider = preview_provider
        self.preview_language_provider = preview_language_provider
        self.preview_translation_service = preview_translation_service
        self._processing_providers = processing_providers or {}
        self._preview_slots = asyncio.Semaphore(settings.AI_VOICE_REALTIME_PREVIEW_MAX_CONCURRENCY)
        self._streams: dict[str, VoiceChannelStreamContext] = {}
        self._accepting_streams = True
        self._lock = asyncio.Lock()

    @property
    def ready(self) -> bool:
        return (
            self._accepting_streams
            and self.stt_provider.ready
            and self.translation_service.ready
            and self.speech_evidence_guard.ready
        )

    @property
    def accepting_streams(self) -> bool:
        return self._accepting_streams and len(self._streams) < settings.AI_VOICE_MAX_ACTIVE_STREAMS

    @property
    def active_stream_count(self) -> int:
        return len(self._streams)

    # 공급자가 준비된 경우 채널을 유일하게 등록하고 시작한다. 동시 연결 상한과 기존 연결 여부는 잠금 아래 판단한다.
    async def open_stream(
        self,
        stream_open: VoiceStreamOpen,
    ) -> VoiceChannelStreamContext:
        # 인증된 BE가 저장한 모드로만 공급자를 고른다. 명시 모드에서 빠진 경로는 다른 모드로 넘기지 않는다.
        mode = stream_open.processing_mode
        if mode is None and VoiceProcessingMode.LIVE in self._processing_providers:
            mode = VoiceProcessingMode.LIVE
            stream_open = stream_open.model_copy(update={"processing_mode": mode})
        providers = self._processing_providers.get(mode) if mode is not None else VoiceProcessingProviders(
            self.stt_provider, self.translation_service, self.preview_provider,
            self.preview_language_provider, self.preview_translation_service,
        )
        if (
            providers is None or not self._accepting_streams or not self.speech_evidence_guard.ready
            or not providers.stt.ready or not providers.translation.ready
            or (
                providers.supports_target is not None
                and not await providers.supports_target(stream_open.target_language)
            )
            # 역방향 모델도 같은 로컬 공급자에서 준비된 경우에만 회의 스트림을 시작한다.
            or (
                providers.supports_target is not None
                and stream_open.meeting_languages is not None
                and not await providers.supports_target(stream_open.meeting_languages[1])
            )
        ):
            raise VoicePipelineException(
                code=VoiceErrorCode.MODEL_NOT_READY,
                stage=VoiceStage.RUNTIME,
                message="Voice STT Runtime이 준비되지 않았습니다.",
                retryable=True,
            )
        key = self._stream_key(stream_open)
        # 바깥의 준비 검사와 실제 등록 사이에 종료가 올 수 있으므로 잠금 안에서 다시 확인한다.
        async with self._lock:
            if not self._accepting_streams or not providers.stt.ready or not providers.translation.ready:
                raise VoicePipelineException(
                    code=VoiceErrorCode.MODEL_NOT_READY,
                    stage=VoiceStage.RUNTIME,
                    message="Voice STT Runtime이 준비되지 않았습니다.",
                    retryable=True,
                )
            existing = self._streams.get(key)
            if existing is not None and not existing.closed:
                raise VoicePipelineException(
                    code=VoiceErrorCode.INVALID_STREAM_OPEN,
                    stage=VoiceStage.STREAM,
                    message="동일 Session과 Channel의 Stream이 이미 열려 있습니다.",
                    retryable=False,
                )
            if existing is None and len(self._streams) >= settings.AI_VOICE_MAX_ACTIVE_STREAMS:
                raise VoicePipelineException(
                    code=VoiceErrorCode.BACKPRESSURE,
                    stage=VoiceStage.STREAM,
                    message="Voice Stream 동시 연결 상한에 도달했습니다.",
                    retryable=True,
                )
            context = VoiceChannelStreamContext(
                stream_open,
                stt_provider=providers.stt,
                translation_service=providers.translation,
                speech_evidence_guard=self.speech_evidence_guard,
                preview_provider=providers.preview,
                preview_language_provider=providers.manual_language,
                preview_translation_service=providers.preview_translation,
                preview_slots=self._preview_slots,
                supplemental_stt_provider=providers.supplemental,
            )
            self._streams[key] = context

        # 등록을 먼저 끝내 다음 OPEN이 같은 키를 차지하지 못하게 한다. 소켓 준비 이벤트는 잠금 밖에서 만든다.
        await context.start()
        return context

    # 이 컨텍스트의 남은 작업을 폐기하고, 등록표가 아직 같은 객체를 가리킬 때만 슬롯을 지운다.
    async def release_stream(self, context: VoiceChannelStreamContext) -> None:
        if not context.closed:
            await context.abort()
        key = self._stream_key(context.stream_open)
        async with self._lock:
            if self._streams.get(key) is context:
                self._streams.pop(key, None)

    # 신규 채널 등록을 차단하고 기존 연결을 제한 시간 안에서 닫는다. 소유한 별도 미리보기 언어 공급자도 정리한다.
    async def shutdown(self) -> None:
        async with self._lock:
            self._accepting_streams = False
            streams = list(self._streams.values())
        # 현재 목록을 복사하고 잠금을 놓은 뒤 종료를 기다린다. 각 소켓의 정리는 등록표 잠금과 독립된다.
        if streams:
            await asyncio.gather(
                *(self._close_for_shutdown(stream) for stream in streams),
                return_exceptions=True,
            )
        async with self._lock:
            self._streams.clear()
        # 별도로 생성한 언어 확인 클라이언트만 닫고 주 STT의 소유권은 보존한다.
        if self.preview_language_provider is not self.stt_provider:
            shutdown = getattr(self.preview_language_provider, "shutdown", None)
            if shutdown is not None:
                await shutdown()
        # 새 모드가 공유하는 파일·언어 확인 클라이언트는 한 번씩만 종료한다.
        closed_providers = {id(self.stt_provider), id(self.preview_language_provider)}
        for providers in self._processing_providers.values():
            for provider in (providers.stt, providers.manual_language, providers.supplemental):
                if id(provider) not in closed_providers:
                    closed_providers.add(id(provider))
                    shutdown = getattr(provider, "shutdown", None)
                    if shutdown is not None:
                        await shutdown()

    # 정상 완료 유예 시간을 먼저 준다. 종료가 막히거나 실패하면 해당 채널만 즉시 폐기한다.
    async def _close_for_shutdown(self, stream: VoiceChannelStreamContext) -> None:
        try:
            await asyncio.wait_for(
                stream.close("SERVER_SHUTDOWN"),
                timeout=settings.AI_VOICE_SHUTDOWN_GRACE_SECONDS,
            )
        except Exception:
            await stream.abort()

    @staticmethod
    def _stream_key(stream_open: VoiceStreamOpen) -> str:
        return f"{stream_open.session_id}:{stream_open.channel.value}"

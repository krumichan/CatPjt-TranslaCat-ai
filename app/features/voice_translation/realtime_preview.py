from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import ssl
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from websockets.asyncio.client import connect

from app.features.voice_translation.audio import VadPartial, normalize_voice_pcm
from app.features.voice_translation.language import utterance_target
from app.features.voice_translation.speech_detector import VoiceSpeechEvidenceGuard
from app.features.voice_translation.stt import VoiceSttProvider, VoiceSttResult
from app.features.voice_translation.transcript_quality import meeting_script_language, script_language
from app.features.voice_translation.translation import VoiceTranslationService
from app.schemas.voice_translation import SUPPORTED_VOICE_LANGUAGES

logger = logging.getLogger(__name__)


# 공급자 연결이 현재 발화에서 누적해 전달하는 원문과 선택적 번역 스냅샷이다.
@dataclass(frozen=True)
class VoicePreviewSnapshot:
    source_text: str
    translated_text: str
    finalized: bool = False


PreviewReceiver = Callable[[VoicePreviewSnapshot], Awaitable[None]]


# 한 발화의 PCM 스트림을 소비하고 누적 인식 결과를 비동기 콜백으로 전달하는 공급자 경계다.
class VoicePreviewProvider(Protocol):
    # audio에서 한 발화의 PCM을 읽고 제공자별 실시간 상태를 receive로 전달한다.
    async def transcribe_stream(
        self,
        audio: AsyncIterator[bytes],
        *,
        receive: PreviewReceiver,
    ) -> None: ...


class OpenAILivePreviewProvider:
    """발화별 연결을 사용해 지연된 인식 조각의 소유권을 보존한다."""

    # 공급자 연결에서 사용할 API 키와 TLS 검증 컨텍스트를 준비한다. 이 시점에는 연결하지 않는다.
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        # 연결 도중 공유 인증서 저장소를 변경하지 않는다.
        self._ssl = ssl.create_default_context()

    # 16kHz 모노 PCM 발화 하나를 실시간 인식으로 보내고 누적 원문을 receive로 전달한다.
    # 발화 종료 후 최종 인식까지 읽는다. 설정 거절이나 인식 이벤트 불일치는 예외로 전달한다.
    async def transcribe_stream(
        self,
        audio: AsyncIterator[bytes],
        *,
        receive: PreviewReceiver,
    ) -> None:
        import av
        import numpy as np

        url = "wss://api.openai.com/v1/realtime?intent=transcription"
        async with connect(
            url,
            additional_headers={"Authorization": f"Bearer {self._api_key}"},
            ssl=self._ssl,
            open_timeout=5,
            close_timeout=1,
            max_size=512 * 1024,
            max_queue=4,
        ) as socket:
            # 음성 형식과 인식 옵션을 먼저 전송한다. 공급자가 설정을 받아들일 때까지 PCM 전송을 시작하지 않는다.
            await socket.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "type": "transcription",
                            "audio": {
                                "input": {
                                    "format": {"type": "audio/pcm", "rate": 24000},
                                    "transcription": {
                                        "model": "gpt-live-transcribe",
                                        "delay": "low",
                                    },
                                    "noise_reduction": None,
                                    "turn_detection": None,
                                }
                            },
                        },
                    }
                )
            )
            # 설정이 수락되기 전에 음성/유료 추론을 시작하지 않는다.
            async with asyncio.timeout(5):
                while True:
                    event = json.loads(await socket.recv())
                    if event.get("type") == "error":
                        raise RuntimeError("Preview configuration rejected")
                    if event.get("type") == "session.updated":
                        break

            # 발화 전체를 같은 리샘플러로 변환한다. 입력이 끝나면 잔여 샘플을 보낸 뒤 버퍼를 확정한다.
            async def send_audio() -> None:
                # 상태를 가진 resampler로 프레임 경계의 필터 연속성을 보존한다.
                resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
                pending = bytearray()

                # 리샘플링 결과를 기존 잔여 바이트와 합치고 9,600바이트가 찰 때마다 순서대로 보낸다.
                async def send_frames(frames: list[av.AudioFrame]) -> None:
                    for frame in frames:
                        pending.extend(frame.to_ndarray().astype("<i2").tobytes())
                    while len(pending) >= 9600:
                        chunk = bytes(pending[:9600])
                        del pending[:9600]
                        await socket.send(
                            json.dumps(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(chunk).decode("ascii"),
                                }
                            )
                        )

                # 한 발화에서 누적된 필터 상태를 유지한다. 원본 입력이 끝난 다음 필터 지연과 전송 잔여분까지 비운다.
                async for pcm in audio:
                    frame = av.AudioFrame.from_ndarray(
                        np.frombuffer(pcm, dtype="<i2").reshape(1, -1),
                        format="s16",
                        layout="mono",
                    )
                    frame.sample_rate = 16000
                    await send_frames(resampler.resample(frame))
                await send_frames(resampler.resample(None))
                if pending:
                    await socket.send(
                        json.dumps(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": base64.b64encode(pending).decode("ascii"),
                            }
                        )
                    )
                # 발화 끝을 commit하고 해당 item의 최종 인식까지 drain한다.
                await socket.send(json.dumps({"type": "input_audio_buffer.commit"}))

            # 첫 유효한 인식 이벤트의 항목 ID에 연결을 고정하고 해당 항목의 최종 원문까지 전달한다.
            # 다른 항목, 형식 오류, 최종 이벤트 이전 연결 종료는 호출자에 오류로 전달한다.
            async def receive_text() -> None:
                source = ""
                event_ids: set[str] = set()
                item_id: str | None = None
                async for raw in socket:
                    event = json.loads(raw)
                    kind = event.get("type")
                    if kind in {"error", "conversation.item.input_audio_transcription.failed"}:
                        raise RuntimeError("Preview provider failed")
                    if kind not in {
                        "conversation.item.input_audio_transcription.delta",
                        "conversation.item.input_audio_transcription.completed",
                    }:
                        continue

                    # 제공자 이벤트가 현재 발화에 속하는지 확인한 뒤 중복 이벤트를 제외한다.
                    event_item = event.get("item_id")
                    if not isinstance(event_item, str) or not event_item:
                        raise ValueError("Missing preview item identity")
                    if item_id is not None and item_id != event_item:
                        raise ValueError("Unexpected preview item")
                    item_id = event_item

                    identifier = event.get("event_id")
                    if not isinstance(identifier, str) or not identifier:
                        raise ValueError("Missing preview event identity")
                    if identifier in event_ids:
                        continue
                    if len(event_ids) >= 2048:
                        raise ValueError("Too many preview events")
                    event_ids.add(identifier)

                    # 부분 결과는 누적한다. 완료 이벤트의 교정된 원문이 있으면 누적 원문 전체를 대체한다.
                    complete = kind == "conversation.item.input_audio_transcription.completed"
                    delta = event.get("transcript" if complete else "delta")
                    if not isinstance(delta, str):
                        raise ValueError("Invalid preview text")
                    source = delta if complete else source + delta
                    if len(source) > 10_000:
                        raise ValueError("Preview text exceeds limit")
                    await receive(VoicePreviewSnapshot(source.strip(), "", finalized=complete))
                    if complete:
                        return
                raise RuntimeError("Preview stream closed before drain")

            # 송수신 어느 쪽이 실패해도 다른 쪽을 남기지 않는다. 재전송은 하지 않는다.
            async with asyncio.TaskGroup() as group:
                group.create_task(send_audio())
                group.create_task(receive_text())


class LiveVoiceSttProvider:
    """짧아서 미리보기를 시작하지 않은 발화도 같은 실시간 인식 모델로 확정한다."""

    ready = True
    supports_partial = False
    supports_stt_prefetch = True
    model_version = "gpt-live-transcribe"

    def __init__(self, provider: VoicePreviewProvider) -> None:
        self._provider = provider

    # 정규화된 PCM을 한 번 전송하고 완료 이벤트의 원문만 사용한다.
    async def transcribe_pcm(
        self, pcm_bytes: bytes, *, language: str | None, is_final: bool, initial_prompt: str | None = None,
    ) -> VoiceSttResult:
        source = ""

        async def audio() -> AsyncIterator[bytes]:
            for offset in range(0, len(pcm_bytes), 6400):
                yield pcm_bytes[offset:offset + 6400]

        async def receive(snapshot: VoicePreviewSnapshot) -> None:
            nonlocal source
            if snapshot.finalized:
                source = snapshot.source_text

        await self._provider.transcribe_stream(audio(), receive=receive)
        return self.result(source)

    # 별도로 확인된 언어 확률은 없으므로 자동 번역에서 표시용 문자 근거만 제공한다.
    @staticmethod
    def result(source: str) -> VoiceSttResult:
        language = script_language(source)
        return VoiceSttResult(
            text=source, language=language, language_confidence=None, no_speech_probability=None,
            provider="openai", model="gpt-live-transcribe", trusted_language=language is not None,
        )


# 화면에 전달하는 인식 리비전이다. 시간은 발화가 속한 세션의 오프셋이다.
@dataclass(frozen=True)
class VoicePreviewUpdate:
    revision: int
    source_text: str
    translated_text: str | None
    detected_language: str | None
    started_at_offset_ms: int
    ended_at_offset_ms: int


class _PreviewRejected(Exception):
    pass


class VoicePreviewJob:
    """최신 PCM snapshot 하나만 보관하며 확정 파이프라인과 독립적으로 실행한다."""

    # 실행 중인 이벤트 루프에서 첫 VAD 스냅샷을 등록하고 미리보기 작업을 시작한다.
    # 호출자는 같은 발화의 누적 스냅샷만 offer로 넘기고 화면이 끝나면 cancel로 게시를 중단한다.
    def __init__(
        self,
        initial: VadPartial,
        *,
        provider: VoicePreviewProvider,
        language_provider: VoiceSttProvider | None,
        translation_service: VoiceTranslationService,
        speech_guard: VoiceSpeechEvidenceGuard,
        target_language: str,
        manual_language: str | None,
        emit: Callable[[VoicePreviewUpdate], Awaitable[None]],
        slots: asyncio.Semaphore,
        meeting_languages: tuple[str, ...] | None = None,
    ) -> None:
        self._initial = initial
        self._provider = provider
        self._language_provider = language_provider
        self._translation_service = translation_service
        self._speech_guard = speech_guard
        self._target = target_language
        self._meeting_languages = meeting_languages
        self._manual = manual_language
        self._emit = emit
        self._slots = slots
        self._queue: asyncio.Queue[tuple[VadPartial, bool]] = asyncio.Queue(maxsize=1)
        self._queue.put_nowait((initial, False))

        self._active = True
        self._finished = False
        self._language: str | None = None
        self._latest = VoicePreviewSnapshot("", "")
        self._revision = 0
        self._last_emitted: tuple[str, str | None] | None = None
        self._ended_at = initial.ended_at_offset_ms
        self._source_ended_at = self._ended_at
        self._publish_lock = asyncio.Lock()
        self._source_changed = asyncio.Event()
        self._stream_finished = False
        self._final_source: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._translated_source = ""
        self._translated_target: str | None = None
        self._translated_text: str | None = None
        self._gain = 1.0
        self._dc = 0.0
        self._started = time.perf_counter()
        self._first_source_ms: int | None = None
        self._first_translation_ms: int | None = None
        # 콜백이 사용할 상태와 시각을 모두 준비한 뒤 작업을 생성한다.
        self.task = asyncio.create_task(self._run(), name="voice-realtime-preview")

    # 같은 발화의 최신 누적 스냅샷을 등록한다. 종료 스냅샷은 한 번만 수락하며 이전 대기 스냅샷을 대체한다.
    def offer(self, partial: VadPartial, *, final: bool = False) -> None:
        if not self._active or self._finished or self.task.done():
            return

        self._finished = final
        # 누적 snapshot을 교체해도 소비자는 마지막 전송 byte부터 이어 보낸다.
        if self._queue.full():
            self._queue.get_nowait()
        self._queue.put_nowait((partial, final))

    # 게시 권한을 먼저 해제한 뒤 백그라운드 작업에 취소를 요청한다. 호출은 작업 종료를 기다리지 않는다.
    def cancel(self) -> None:
        # 취소를 무시하고 돌아오는 공급자도 확정 이후 UI를 갱신하지 못한다.
        self._active = False
        self.task.cancel()

    @property
    def latest_source(self) -> str:
        """보완 결과의 누락을 확인하는 근거로만 쓴다. 미완성 원문을 확정할 수 없다."""
        return self._latest.source_text

    # 확정 원문만 반환한다. 외부의 발화 마감과 세션 취소는 호출자에게 전파한다.
    async def final_source(self, timeout: float) -> str:
        try:
            return await asyncio.wait_for(asyncio.shield(self._final_source), timeout)
        except TimeoutError:
            return ""

    # 누적 PCM 스냅샷에서 아직 전송하지 않은 부분만 꺼내 16비트 PCM으로 보낸다.
    # 마지막 스냅샷의 후행 무음 제거는 허용한다. 전송하지 않은 형식 오류는 공급자 호출을 중단한다.
    async def _audio(self) -> AsyncIterator[bytes]:
        import numpy as np

        sent = 0
        while self._active:
            partial, final = await self._queue.get()
            pcm = partial.pcm_bytes
            if len(pcm) > 336_000 or len(pcm) % 2:
                raise ValueError("Invalid preview audio snapshot")

            # 마지막 VAD snapshot은 이미 보낸 후행 무음 일부를 잘라낼 수 있다.
            if len(pcm) < sent:
                if final:
                    return

                raise ValueError("Preview audio moved backwards")

            # 검증된 스냅샷의 끝 시간을 반영하고 새 바이트에만 발화 전체의 보정값을 사용한다.
            self._ended_at = partial.ended_at_offset_ms
            if len(pcm) > sent:
                samples = np.frombuffer(pcm[sent:], dtype="<i2").astype(np.float32)
                samples = (samples - self._dc) * self._gain
                yield np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()
                sent = len(pcm)
            if final:
                return

    # 발화 근거를 확인하고 확보한 동시 실행 슬롯 안에서 언어 판정·인식·번역을 진행한다.
    # 미리보기 실패는 발화 확정 경로에 전달하지 않는다. 취소는 상위 작업에 전달하고 큐에 남은 PCM을 정리한다.
    async def _run(self) -> None:
        # 임시 작업은 슬롯을 기다려 오래된 음성을 재생하지 않고 즉시 양보한다.
        try:
            if self._slots.locked():
                return

            async with self._slots, asyncio.timeout(18):
                import numpy as np

                # 외부 인식을 시작하기 전에 제한 시간 안에서 초기 PCM의 발화 근거를 확인한다.
                normalized = normalize_voice_pcm(self._initial.pcm_bytes)
                if not await asyncio.wait_for(self._speech_guard.has_speech(normalized), 1):
                    return

                # 조용한 발화도 동일한 초기 이득으로 보낸다. 프레임마다 음량을 흔들지 않는다.
                samples = np.frombuffer(self._initial.pcm_bytes, dtype="<i2").astype(np.float32)
                self._dc = float(samples.mean())
                rms = float(np.sqrt(np.mean((samples - self._dc) ** 2)))
                if rms > 0:
                    normalized_samples = np.frombuffer(normalized, dtype="<i2").astype(np.float32)
                    self._gain = float(np.sqrt(np.mean(normalized_samples**2))) / rms

                # 초기 음량 보정을 준비한 뒤 세 작업을 함께 시작한다. 언어 확인 전 결과의 게시 여부는 별도로 판정한다.
                async with asyncio.TaskGroup() as group:
                    group.create_task(self._check_language(normalized))
                    group.create_task(self._transcribe())
                    group.create_task(self._translate())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # 음성/원문/공급자 응답 본문을 로그에 남기지 않는다. 확정 처리는 계속된다.
            logger.info("Voice realtime preview skipped kind=%s", type(exc).__name__)
        finally:
            if not self._final_source.done():
                self._final_source.set_result("")
            logger.info(
                "Voice realtime preview finished duration_ms=%s first_source_ms=%s "
                "first_translation_ms=%s revisions=%s",
                max(0, int((time.perf_counter() - self._started) * 1000)),
                self._first_source_ms,
                self._first_translation_ms,
                self._revision,
            )
            self._active = False
            self._initial = VadPartial(b"", 0, 0)
            while not self._queue.empty():
                self._queue.get_nowait()

    # 초기 PCM에서 표시해도 되는 언어인지 확인하고 대기 중인 게시와 번역을 깨운다.
    # 판정 근거가 없거나 수동 지정과 불일치하면 해당 미리보기만 중단한다.
    async def _check_language(self, pcm: bytes) -> None:
        if self._language_provider is None:
            self._language = "auto"
            self._source_changed.set()
            await self._publish()
            return

        result = await asyncio.wait_for(
            self._language_provider.transcribe_pcm(
                pcm,
                language=None,
                is_final=False,
                initial_prompt=None,
            ),
            3,
        )

        # 신뢰도·지원 범위·수동 설정이 모두 맞아야 언어를 확정하고 먼저 도착한 원문을 게시할 수 있다.
        language = result.language
        if (
            not result.text.strip()
            or not result.trusted_language
            or language not in SUPPORTED_VOICE_LANGUAGES
            or self._manual not in (None, language)
        ):
            raise _PreviewRejected()
        self._language = language
        self._source_changed.set()
        await self._publish()

    # 현재 발화를 공급자에 연결한다. 반환하거나 실패하면 번역 대기 작업에 스트림 종료를 알린다.
    async def _transcribe(self) -> None:
        try:
            await self._provider.transcribe_stream(self._audio(), receive=self._receive)
        finally:
            # 공급자가 완료 이벤트 없이 끝났다면 늦은 임시 번역을 기다리지 않고 재인식을 허용한다.
            if not self._final_source.done():
                self._final_source.set_result("")
            self._stream_finished = True
            self._source_changed.set()

    # 누적 인식 스냅샷을 교체하고 번역과 게시를 깨운다. 실제 화면 반영은 현재 발화와 언어 조건을 확인한 뒤에 한다.
    async def _receive(self, snapshot: VoicePreviewSnapshot) -> None:
        # 번역만 늦게 도착해도 기존 마침표가 새 PCM의 문장 끝으로 이동하지 않게 한다.
        if self._latest.source_text != snapshot.source_text:
            self._source_ended_at = self._ended_at
        self._latest = snapshot
        if snapshot.finalized and not self._final_source.done():
            self._final_source.set_result(snapshot.source_text)
        self._source_changed.set()
        await self._publish()

    # 자동 감지는 발화가 늘면서 방향이 바뀔 수 있으므로 번역 요청과 게시 시점에 같은 기준으로 판단한다.
    def _direction(self, source: str) -> tuple[str | None, str]:
        detected = (
            meeting_script_language(source, self._meeting_languages)
            if self._language == "auto"
            else self._language
        )
        return detected, utterance_target(self._target, self._meeting_languages, detected)

    # 언어가 확인된 원문의 안정된 범위를 최대 두 번 번역한다. 최신 인식과 동일한 앞부분에만 결과를 붙인다.
    async def _translate(self) -> None:
        calls = 0
        last_request: tuple[str, str] | None = None
        last_called_at = 0.0
        while self._active and calls < 2:
            await self._source_changed.wait()
            self._source_changed.clear()
            # 완성된 구절은 즉시 번역하고, 단어 조각이 이어질 때만 짧게 합친다.
            if not self._stream_finished and not self._latest.source_text.endswith(
                ("。", "！", "？", ".", "!", "?", "、", ",", ";", "；")
            ):
                await asyncio.sleep(0.1)

            # 최종 원문은 별도 확정 번역으로 넘어가므로 같은 시점에 미리보기를 요청하지 않는다.
            if self._latest.finalized:
                return
            # 두 번의 예산을 초반에 모두 쓰지 않고 뒤쪽 내용에도 번역 기회를 남긴다.
            # 종료 신호에서는 간격을 기다리지 않고 마지막 원문으로 갱신한다.
            if calls and not self._stream_finished and time.perf_counter() - last_called_at < 3:
                continue

            source = _translation_prefix(self._latest.source_text, final=self._stream_finished)
            _, target = self._direction(self._latest.source_text)
            if self._language is None or not source or (source, target) == last_request:
                if self._stream_finished and self._language is not None:
                    return
                continue
            if self._language == target:
                return

            # 실제 외부 요청 직전에 호출 횟수와 시작 시각을 기록한다. 요청이 실패해도 이미 사용한 호출은 복구하지 않는다.
            calls += 1
            last_request = (source, target)
            last_called_at = time.perf_counter()
            try:
                result = await self._translation_service.translate(
                    source_text=source,
                    source_language=self._language,
                    target_language=target,
                )
            except Exception:
                if self._stream_finished and self._latest.source_text == source:
                    return
                continue
            # 앞부분이 바뀐 인식 결과에는 이전 번역을 붙이지 않는다.
            if self._latest.source_text.startswith(source):
                self._translated_source = source
                self._translated_target = target
                self._translated_text = result.translated_text
                await self._publish()
            # 이전 prefix를 번역하는 동안 live final이 교정/확장됐으면 남은 한 번을 사용한다.
            if self._stream_finished and self._latest.source_text == source:
                return

    # 같은 발화의 원문·번역 게시를 직렬화한다. 이전과 다른 결과에만 새 리비전을 붙여 화면으로 전달한다.
    async def _publish(self) -> None:
        async with self._publish_lock:
            if not self._active or self._language is None or not self._latest.source_text:
                return

            # 음성의 판정 언어를 먼저 확인한 상태에서 현재 원문과 일치하는 번역만 사용한다.
            source = self._latest.source_text
            detected, target = self._direction(source)
            translated = (
                source
                if self._language == target
                else self._translated_text
                if self._translated_target == target and source.startswith(self._translated_source)
                else None
            )
            if (source, translated) == self._last_emitted:
                return

            self._last_emitted = (source, translated)
            self._revision += 1
            elapsed_ms = max(0, int((time.perf_counter() - self._started) * 1000))
            if self._first_source_ms is None:
                self._first_source_ms = elapsed_ms
            if translated and self._first_translation_ms is None:
                self._first_translation_ms = elapsed_ms
            await self._emit(
                VoicePreviewUpdate(
                    revision=self._revision,
                    source_text=source,
                    translated_text=translated,
                    detected_language=detected,
                    started_at_offset_ms=self._initial.started_at_offset_ms,
                    ended_at_offset_ms=self._source_ended_at,
                )
            )


# 실시간 음성 번역에 보낼 안전한 원문 범위를 고른다. 진행 중 충분한 구절이 없으면 빈 문자열을 반환한다.
def _translation_prefix(source: str, *, final: bool) -> str:
    # 문장 끝이 아직 없으면 충분한 길이의 구를 사용하되 영어 단어 중간은 자르지 않는다.
    if final:
        return source

    boundaries = list(re.finditer(r"[。！？、；]|[.!?,;](?:\s|$)", source))
    if boundaries:
        return source[: boundaries[-1].end()].strip()
    if re.search(r"[가-힣ぁ-ゖァ-ヺ一-龯]", source):
        return source if len(source) >= 18 else ""

    boundary = source.rfind(" ")
    return source[:boundary].strip() if boundary >= 32 else ""

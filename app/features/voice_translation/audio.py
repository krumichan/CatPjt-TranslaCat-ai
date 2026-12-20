from __future__ import annotations

import math
import sys
from array import array
from collections import deque
from dataclasses import dataclass

from app.features.voice_translation.errors import VoicePipelineException
from app.schemas.voice_translation import VoiceAudioFormat, VoiceErrorCode, VoiceStage


# 하나의 발화에 해당하는 리틀엔디언 16비트 PCM을 같은 형식으로 반환한다.
# 빈 입력을 유지하며 평균 오프셋을 제거하고 입력 크기에 따라 제한된 증폭을 적용한다.
def normalize_voice_pcm(pcm_bytes: bytes) -> bytes:
    import numpy as np

    # 발화 단위로 DC 성분을 제거한다. 프레임마다 이득을 바꾸어 파형을 흔들지 않는다.
    if not pcm_bytes:
        return pcm_bytes

    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    samples -= samples.mean()
    peak = float(np.max(np.abs(samples))) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples))) / 32768.0

    # 작은 음성만 최대 12배 보정한다. 무음 근처의 잡음을 무제한 증폭하지 않으며,
    # 보정된 입력도 Silero 확인을 통과해야 STT에 전달된다.
    if rms >= 0.0001 and peak > 0:
        gain = max(1.0, min(12.0, 0.04 / rms, 0.9 / peak))
        samples *= gain
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()


@dataclass(frozen=True)
class PcmFrame:
    data: bytes
    duration_ms: int
    rms: float
    peak: float
    clipping_ratio: float
    is_speech: bool


@dataclass(frozen=True)
class TimedPcmFrame:
    frame: PcmFrame
    started_at_offset_ms: int
    ended_at_offset_ms: int


@dataclass(frozen=True)
class VadPartial:
    pcm_bytes: bytes
    started_at_offset_ms: int
    ended_at_offset_ms: int


@dataclass(frozen=True)
class VadUtterance:
    pcm_bytes: bytes
    started_at_offset_ms: int
    ended_at_offset_ms: int
    speech_duration_ms: int
    endpointing_ms: int
    forced_split: bool
    rms: float
    peak: float
    clipping_ratio: float


@dataclass(frozen=True)
class VadNoSpeech:
    started_at_offset_ms: int
    ended_at_offset_ms: int


@dataclass(frozen=True)
class VadProcessResult:
    speech_started_at_offset_ms: int | None = None
    partial: VadPartial | None = None
    utterance: VadUtterance | None = None
    no_speech: VadNoSpeech | None = None


class AudioFrameValidator:
    # 채널에서 정한 PCM 형식과 프레임 길이·음성 후보 판정 한도를 보관한다.
    def __init__(
        self,
        audio_format: VoiceAudioFormat,
        *,
        minimum_frame_duration_ms: int,
        maximum_frame_duration_ms: int,
        speech_rms_threshold: float,
        speech_candidate_rms_threshold: float | None = None,
    ) -> None:
        self.audio_format = audio_format
        self.minimum_frame_duration_ms = minimum_frame_duration_ms
        self.maximum_frame_duration_ms = maximum_frame_duration_ms
        self.speech_rms_threshold = speech_rms_threshold
        # 낮은 음량 후보는 이후 음성 모델로 확인하는 경로에서만 명시적으로 허용한다.
        self.speech_candidate_rms_threshold = (
            speech_rms_threshold
            if speech_candidate_rms_threshold is None
            else min(speech_rms_threshold, speech_candidate_rms_threshold)
        )

    # PCM 프레임의 바이트 구조, 시간 경계와 연결에서 합의한 프레임 길이를 검사한다.
    # 유효하면 측정값과 음성 후보 여부를 반환하고, 잘못된 입력은 오디오 단계 오류를 던진다.
    def validate(self, data: bytes) -> PcmFrame:
        # 샘플 디코딩 전에 비어 있는 데이터와 16비트 샘플 경계가 깨진 입력을 제외한다.
        if not isinstance(data, bytes) or not data:
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_AUDIO_FRAME,
                stage=VoiceStage.AUDIO,
                message="비어 있지 않은 PCM Binary Frame이 필요합니다.",
                retryable=False,
            )
        if len(data) % 2 != 0:
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_AUDIO_FRAME,
                stage=VoiceStage.AUDIO,
                message="PCM_S16LE Frame의 Byte 길이는 짝수여야 합니다.",
                retryable=False,
            )

        # 채널과 샘플 속도로 길이를 ms로 환산해 협상한 단위와 실제 프레임 설정을 확인한다.
        bytes_per_ms = self.audio_format.sample_rate * self.audio_format.channels * 2 // 1000
        if len(data) % bytes_per_ms != 0:
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_AUDIO_FRAME,
                stage=VoiceStage.AUDIO,
                message="PCM Frame 길이가 Millisecond 경계와 일치하지 않습니다.",
                retryable=False,
            )
        duration_ms = len(data) // bytes_per_ms
        if not (self.minimum_frame_duration_ms <= duration_ms <= self.maximum_frame_duration_ms):
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_AUDIO_FRAME,
                stage=VoiceStage.AUDIO,
                message=(
                    "PCM Frame 길이는 "
                    f"{self.minimum_frame_duration_ms}~"
                    f"{self.maximum_frame_duration_ms}ms 범위여야 합니다."
                ),
                retryable=False,
            )
        if duration_ms != self.audio_format.frame_duration_ms:
            raise VoicePipelineException(
                code=VoiceErrorCode.INVALID_AUDIO_FRAME,
                stage=VoiceStage.AUDIO,
                message="PCM Frame 길이가 STREAM_OPEN의 frameDurationMs와 다릅니다.",
                retryable=False,
            )

        # 프레임 형식이 맞으면 엔디언을 보정해 동일 스케일에서 음량·피크·클리핑을 측정한다.
        samples = array("h")
        samples.frombytes(data)
        if sys.byteorder != "little":
            samples.byteswap()
        sample_count = len(samples)
        square_sum = sum(float(sample) * float(sample) for sample in samples)
        rms = math.sqrt(square_sum / sample_count) / 32768.0
        peak = max(abs(sample) for sample in samples) / 32768.0
        clipping_count = sum(1 for sample in samples if abs(sample) >= 32760)
        clipping_ratio = clipping_count / sample_count

        return PcmFrame(
            data=data,
            duration_ms=duration_ms,
            rms=rms,
            peak=peak,
            clipping_ratio=clipping_ratio,
            is_speech=rms >= self.speech_candidate_rms_threshold,
        )


class VoiceActivityDetector:
    """채널별 PCM 경계를 정한다. 실시간 자막은 무음이 있을 때만 종료 판단을 보조한다."""

    # 채널의 발화 분리, 중간 전송, 강제 분할 시 겹침 길이를 설정하고 시간축을 초기화한다.
    def __init__(
        self,
        *,
        endpointing_silence_ms: int,
        minimum_utterance_ms: int,
        maximum_utterance_ms: int,
        start_evidence_ms: int,
        partial_interval_ms: int,
        pre_roll_ms: int,
        post_roll_ms: int,
        force_split_overlap_ms: int,
        prefer_phrase_boundaries: bool = False,
    ) -> None:
        self.endpointing_silence_ms = endpointing_silence_ms
        self.minimum_utterance_ms = minimum_utterance_ms
        self.maximum_utterance_ms = maximum_utterance_ms
        self.start_evidence_ms = start_evidence_ms
        self.partial_interval_ms = partial_interval_ms
        self.pre_roll_ms = pre_roll_ms
        self.post_roll_ms = post_roll_ms
        self.force_split_overlap_ms = force_split_overlap_ms
        self._prefer_phrase_boundaries = prefer_phrase_boundaries
        self._sentence_end_ms: int | None = None
        self._background_rms: float | None = None

        self._offset_ms = 0
        self._pre_roll: deque[TimedPcmFrame] = deque()
        self._active_frames: list[TimedPcmFrame] = []
        self._active = False
        self._candidate_speech_ms = 0
        self._first_speech_offset_ms: int | None = None
        self._last_speech_offset_ms: int | None = None
        self._trailing_silence_ms = 0
        self._next_partial_at_ms = partial_interval_ms
        self._idle_started_at_ms: int | None = None

    @property
    def current_offset_ms(self) -> int:
        return self._offset_ms

    @property
    def active(self) -> bool:
        return self._active

    def observe_sentence_end(self, *, through_ms: int, complete: bool) -> None:
        """현재 발화의 최신 자막이 문장 끝인지 기록한다. 음성이 더 들어오면 힌트는 만료된다."""
        if not self._active or self._last_speech_offset_ms is None:
            return
        if through_ms < self._last_speech_offset_ms or through_ms > self._offset_ms:
            return
        self._sentence_end_ms = self._last_speech_offset_ms if complete else None

    # 자막의 종결 기호와 실제 쉼이 일치하면 기존 속도로 닫는다. 긴 발화는 상한 직전의 쉼을 우선한다.
    def _pause_required_ms(self, elapsed_ms: int) -> int:
        if not self._prefer_phrase_boundaries:
            return self.endpointing_silence_ms
        if elapsed_ms >= self.maximum_utterance_ms - min(1500, self.maximum_utterance_ms // 5):
            return min(200, self.endpointing_silence_ms)
        if self._sentence_end_ms == self._last_speech_offset_ms:
            return self.endpointing_silence_ms

        # 짧은 호흡을 별도 문장으로 잘라 보내지 않도록 제한된 여유만 둔다.
        return self.endpointing_silence_ms + 250

    # 충분한 음성 뒤에 아주 작고 일정한 소리가 지속될 때만 배경음 후보로 본다.
    # 저음량으로 시작한 발화나 강약이 있는 속삭임은 절대 음량만으로 판정하지 않는다.
    def _background_pause(self) -> float | None:
        last = self._active_frames[-1].frame
        if not self._prefer_phrase_boundaries or not last.is_speech or last.rms > 0.003:
            return None

        # 600ms 이상 안정적인 바닥 소리와 그 직전 1초의 음성 대비를 확인한다.
        duration = 0
        louder_ms = 0
        low = high = last.rms
        for timed in reversed(self._active_frames):
            frame = timed.frame
            if duration < 600:
                low, high = min(low, frame.rms), max(high, frame.rms)
                if high > 0.003 or high > low * 1.35 or frame.peak > 0.02:
                    return None
            elif frame.rms >= high * 8:
                louder_ms += frame.duration_ms
                if louder_ms >= 200:
                    return (low + high) / 2
            duration += frame.duration_ms
            if duration >= 1600:
                break
        return None

    # 검증된 프레임에 채널 시작부터의 위치를 붙인 뒤 대기 또는 발화 진행 흐름으로 전달한다.
    # 수집 상태에 따라 시작 위치, 중간 결과, 완성 발화 또는 무음 구간이 반환될 수 있다.
    def process(self, frame: PcmFrame) -> VadProcessResult:
        timed = TimedPcmFrame(
            frame=frame,
            started_at_offset_ms=self._offset_ms,
            ended_at_offset_ms=self._offset_ms + frame.duration_ms,
        )
        self._offset_ms = timed.ended_at_offset_ms

        # 시간 위치를 먼저 기록해 같은 프레임을 어느 상태에서 처리해도 오프셋 정의가 같게 한다.
        if not self._active:
            return self._process_idle(timed)
        return self._process_active(timed)

    # 더 받을 프레임이 없을 때 현재 발화를 닫거나 관측한 비활성 구간을 무음 결과로 내보낸다.
    def flush(self) -> VadProcessResult:
        if self._active:
            return self._finalize_active(forced_split=False)

        # 발화 시작이 확인되지 않았으면 실제로 받은 구간만 보고하고 대기 버퍼를 비운다.
        if self._idle_started_at_ms is not None and self._offset_ms > self._idle_started_at_ms:
            no_speech = VadNoSpeech(
                started_at_offset_ms=self._idle_started_at_ms,
                ended_at_offset_ms=self._offset_ms,
            )
            self._clear_idle_buffer()
            return VadProcessResult(no_speech=no_speech)
        return VadProcessResult()

    # 버퍼와 현재 발화 상태를 폐기한다. 채널의 누적 시간 오프셋은 유지한다.
    def clear(self) -> None:
        self._background_rms = None
        self._pre_roll.clear()
        self._active_frames.clear()
        self._active = False
        self._candidate_speech_ms = 0
        self._first_speech_offset_ms = None
        self._last_speech_offset_ms = None
        self._trailing_silence_ms = 0
        self._idle_started_at_ms = None

    # 대기 프레임의 짧은 이력을 유지하고 충분한 음성 후보가 연속으로 감지될 때 발화를 시작한다.
    def _process_idle(self, timed: TimedPcmFrame) -> VadProcessResult:
        if self._idle_started_at_ms is None:
            self._idle_started_at_ms = timed.started_at_offset_ms

        # 방금 확인한 동일한 배경음만으로 다음 발화를 열지 않는다. 음량 변화 시 즉시 해제한다.
        if self._background_rms is not None:
            if (
                timed.frame.is_speech
                and timed.frame.peak <= 0.02
                and abs(timed.frame.rms - self._background_rms) <= self._background_rms * 0.2
            ):
                return VadProcessResult()
            self._background_rms = None

        self._pre_roll.append(timed)
        self._trim_pre_roll(self.pre_roll_ms + self.start_evidence_ms + 200)

        if timed.frame.is_speech:
            self._candidate_speech_ms += timed.frame.duration_ms
        else:
            self._candidate_speech_ms = 0

        # 짧은 잡음만으로 발화를 열지 않도록 시작 증거를 확보할 때까지 기다린다.
        if self._candidate_speech_ms < self.start_evidence_ms:
            return VadProcessResult()

        # 시작이 확인되면 앞부분을 보존할 프레임을 선택하고 발화와 중간 전송의 시간 기준을 설정한다.
        selected = self._select_start_frames()
        self._active = True
        self._sentence_end_ms = None
        self._active_frames = selected
        self._pre_roll.clear()
        speech_frames = [item for item in selected if item.frame.is_speech]
        self._first_speech_offset_ms = speech_frames[0].started_at_offset_ms
        self._last_speech_offset_ms = speech_frames[-1].ended_at_offset_ms
        self._trailing_silence_ms = 0
        self._next_partial_at_ms = self.partial_interval_ms
        self._idle_started_at_ms = None

        return VadProcessResult(
            speech_started_at_offset_ms=selected[0].started_at_offset_ms,
        )

    # 활성 발화에 프레임을 추가해 중간 결과 주기, 무음 종료 또는 최대 길이 분할을 진행한다.
    def _process_active(self, timed: TimedPcmFrame) -> VadProcessResult:
        self._active_frames.append(timed)
        if timed.frame.is_speech:
            self._last_speech_offset_ms = timed.ended_at_offset_ms
            self._trailing_silence_ms = 0
        else:
            self._trailing_silence_ms += timed.frame.duration_ms

        assert self._first_speech_offset_ms is not None
        active_elapsed_ms = timed.ended_at_offset_ms - self._first_speech_offset_ms

        # 배경음 판정은 분리 시점에만 쓴다. 약한 말끝이 유실되지 않도록 PCM은 끝까지 남긴다.
        background = self._background_pause()
        if background is not None:
            self._background_rms = background
            return self._finalize_active(forced_split=False)

        # 상한에 도달한 프레임이 이미 쉼이면 뒤에 겹치는 음성을 남기지 않는다.
        if active_elapsed_ms >= self.maximum_utterance_ms:
            at_pause = self._prefer_phrase_boundaries and self._trailing_silence_ms > 0
            return self._finalize_active(forced_split=not at_pause)

        partial: VadPartial | None = None
        if active_elapsed_ms >= self._next_partial_at_ms:
            partial = VadPartial(
                pcm_bytes=b"".join(item.frame.data for item in self._active_frames),
                started_at_offset_ms=self._active_frames[0].started_at_offset_ms,
                ended_at_offset_ms=timed.ended_at_offset_ms,
            )
            while active_elapsed_ms >= self._next_partial_at_ms:
                self._next_partial_at_ms += self.partial_interval_ms

        # 같은 프레임이 중간 전송 주기와 발화 끝에 함께 해당하면 두 결과를 함께 전달한다.
        if self._trailing_silence_ms >= self._pause_required_ms(active_elapsed_ms):
            finalized = self._finalize_active(forced_split=False)
            return VadProcessResult(
                partial=partial,
                utterance=finalized.utterance,
                no_speech=finalized.no_speech,
            )

        return VadProcessResult(partial=partial)

    # 마지막 발화와 보존할 무음 길이를 기준으로 PCM을 확정한다.
    # 강제 분할의 끝부분은 다음 발화에 넘기고 최소 발화 길이에 못 미치면 무음으로 반환한다.
    def _finalize_active(self, *, forced_split: bool) -> VadProcessResult:
        assert self._active_frames
        assert self._first_speech_offset_ms is not None
        assert self._last_speech_offset_ms is not None

        speech_duration_ms = max(
            0,
            self._last_speech_offset_ms - self._first_speech_offset_ms,
        )

        # 강제 분할은 현재 프레임에서 끝낸다. 정상 종료라면 마지막 음성 뒤의 일부 무음만 보존한다.
        if forced_split:
            ended_at_ms = self._active_frames[-1].ended_at_offset_ms
            endpointing_ms = 0
        else:
            ended_at_ms = self._last_speech_offset_ms + min(
                self._trailing_silence_ms,
                self.post_roll_ms,
            )
            endpointing_ms = self._trailing_silence_ms

        frames = self._frames_until(self._active_frames, ended_at_ms)
        started_at_ms = frames[0].started_at_offset_ms
        preserved = self._tail_frames(frames, self.force_split_overlap_ms) if forced_split else []

        if speech_duration_ms < self.minimum_utterance_ms:
            no_speech = VadNoSpeech(
                started_at_offset_ms=started_at_ms,
                ended_at_offset_ms=ended_at_ms,
            )
            self._reset_after_utterance(preserved)
            return VadProcessResult(no_speech=no_speech)

        # 잘라서 보존한 구간에 포함된 샘플 수로 프레임 통계를 가중한다.
        sample_count = sum(len(item.frame.data) // 2 for item in frames)
        if sample_count:
            weighted_square = sum(
                (item.frame.rms**2) * (len(item.frame.data) // 2) for item in frames
            )
            rms = math.sqrt(weighted_square / sample_count)
            clipping_ratio = (
                sum(item.frame.clipping_ratio * (len(item.frame.data) // 2) for item in frames)
                / sample_count
            )
        else:
            rms = 0.0
            clipping_ratio = 0.0

        utterance = VadUtterance(
            pcm_bytes=b"".join(item.frame.data for item in frames),
            started_at_offset_ms=started_at_ms,
            ended_at_offset_ms=ended_at_ms,
            speech_duration_ms=speech_duration_ms,
            endpointing_ms=endpointing_ms,
            forced_split=forced_split,
            rms=rms,
            peak=max((item.frame.peak for item in frames), default=0.0),
            clipping_ratio=clipping_ratio,
        )
        self._reset_after_utterance(preserved)
        return VadProcessResult(utterance=utterance)

    # 발화를 닫고 지정된 겹침 프레임만 다음 시작 후보로 남긴다. 전체 시간축은 유지한다.
    def _reset_after_utterance(self, preserved: list[TimedPcmFrame]) -> None:
        self._active_frames.clear()
        self._active = False
        self._pre_roll = deque(preserved)
        self._candidate_speech_ms = sum(
            item.frame.duration_ms for item in preserved if item.frame.is_speech
        )
        self._first_speech_offset_ms = None
        self._last_speech_offset_ms = None
        self._trailing_silence_ms = 0
        self._next_partial_at_ms = self.partial_interval_ms
        self._idle_started_at_ms = self._offset_ms

    # 대기 구간을 보고한 뒤 이전 프레임이 새 발화에 포함되지 않도록 비운다.
    def _clear_idle_buffer(self) -> None:
        self._pre_roll.clear()
        self._candidate_speech_ms = 0
        self._idle_started_at_ms = None

    # 대기 이력에서 최초 음성 후보보다 앞선 부분을 최대 허용 길이만큼 붙여 시간순으로 반환한다.
    def _select_start_frames(self) -> list[TimedPcmFrame]:
        items = list(self._pre_roll)
        first_speech_index = next(index for index, item in enumerate(items) if item.frame.is_speech)
        prefix: list[TimedPcmFrame] = []
        kept_ms = 0
        # 음성 바로 앞 프레임부터 뒤로 읽어 허용 길이에서 가장 가까운 부분을 보존한다.
        for index in range(first_speech_index - 1, -1, -1):
            item = items[index]
            remaining_ms = self.pre_roll_ms - kept_ms
            if remaining_ms <= 0:
                break
            if item.frame.duration_ms <= remaining_ms:
                prefix.append(item)
                kept_ms += item.frame.duration_ms
                continue

            bytes_per_ms = len(item.frame.data) // item.frame.duration_ms
            prefix.append(
                TimedPcmFrame(
                    frame=PcmFrame(
                        data=item.frame.data[-remaining_ms * bytes_per_ms :],
                        duration_ms=remaining_ms,
                        rms=item.frame.rms,
                        peak=item.frame.peak,
                        clipping_ratio=item.frame.clipping_ratio,
                        is_speech=item.frame.is_speech,
                    ),
                    started_at_offset_ms=item.ended_at_offset_ms - remaining_ms,
                    ended_at_offset_ms=item.ended_at_offset_ms,
                )
            )
            break
        prefix.reverse()
        return prefix + items[first_speech_index:]

    # 대기 버퍼가 최대 길이를 넘으면 오래된 프레임 전체부터 제거한다.
    def _trim_pre_roll(self, maximum_ms: int) -> None:
        duration_ms = sum(item.frame.duration_ms for item in self._pre_roll)
        while self._pre_roll and duration_ms > maximum_ms:
            duration_ms -= self._pre_roll.popleft().frame.duration_ms

    # 프레임 목록을 지정된 종료 위치까지 반환한다. 경계를 가로지르는 마지막 프레임은 PCM 앞부분만 보존한다.
    @staticmethod
    def _frames_until(
        frames: list[TimedPcmFrame],
        ended_at_ms: int,
    ) -> list[TimedPcmFrame]:
        selected: list[TimedPcmFrame] = []
        for item in frames:
            if item.started_at_offset_ms >= ended_at_ms:
                break
            if item.ended_at_offset_ms <= ended_at_ms:
                selected.append(item)
                continue

            # 원래 오프셋에 맞춘 길이로 바이트와 종료 위치를 함께 잘라 두 표현이 일치하게 한다.
            kept_duration_ms = ended_at_ms - item.started_at_offset_ms
            bytes_per_ms = len(item.frame.data) // item.frame.duration_ms
            kept_data = item.frame.data[: kept_duration_ms * bytes_per_ms]
            selected.append(
                TimedPcmFrame(
                    frame=PcmFrame(
                        data=kept_data,
                        duration_ms=kept_duration_ms,
                        rms=item.frame.rms,
                        peak=item.frame.peak,
                        clipping_ratio=item.frame.clipping_ratio,
                        is_speech=item.frame.is_speech,
                    ),
                    started_at_offset_ms=item.started_at_offset_ms,
                    ended_at_offset_ms=ended_at_ms,
                )
            )
            break
        return selected

    # 지정 길이의 꼬리 부분을 시간순으로 반환한다. 겹침 경계에 걸친 프레임은 끝부분만 보존한다.
    @staticmethod
    def _tail_frames(
        frames: list[TimedPcmFrame],
        maximum_ms: int,
    ) -> list[TimedPcmFrame]:
        selected: list[TimedPcmFrame] = []
        duration_ms = 0
        for item in reversed(frames):
            remaining_ms = maximum_ms - duration_ms
            if remaining_ms <= 0:
                break
            if item.frame.duration_ms > remaining_ms:
                bytes_per_ms = len(item.frame.data) // item.frame.duration_ms
                kept_data = item.frame.data[-remaining_ms * bytes_per_ms :]
                selected.append(
                    TimedPcmFrame(
                        frame=PcmFrame(
                            data=kept_data,
                            duration_ms=remaining_ms,
                            rms=item.frame.rms,
                            peak=item.frame.peak,
                            clipping_ratio=item.frame.clipping_ratio,
                            is_speech=item.frame.is_speech,
                        ),
                        started_at_offset_ms=item.ended_at_offset_ms - remaining_ms,
                        ended_at_offset_ms=item.ended_at_offset_ms,
                    )
                )
                duration_ms += remaining_ms
                break

            selected.append(item)
            duration_ms += item.frame.duration_ms
        # 뒤에서 모은 겹침 프레임을 다른 오디오 프레임과 같은 시간순으로 되돌린다.
        selected.reverse()
        return selected

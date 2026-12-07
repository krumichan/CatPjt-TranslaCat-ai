from __future__ import annotations

import math

import numpy as np

from app.features.voice_translation.audio import AudioFrameValidator, normalize_voice_pcm
from app.schemas.voice_translation import VoiceAudioFormat


def validator(*, candidate_threshold: float | None = None) -> AudioFrameValidator:
    return AudioFrameValidator(
        VoiceAudioFormat(frame_duration_ms=100),
        minimum_frame_duration_ms=20,
        maximum_frame_duration_ms=200,
        speech_rms_threshold=0.012,
        speech_candidate_rms_threshold=candidate_threshold,
    )


def tone(amplitude: int, *, offset: int = 0) -> bytes:
    values = [
        round(offset + amplitude * math.sin(index * 2 * math.pi / 40))
        for index in range(1600)
    ]
    return np.array(values, dtype="<i2").tobytes()


# 작은 음성을 허용하는 후보 임계값을 명시했을 때만 판정이 달라지는지 같은 PCM으로 확인한다.
def test_quiet_candidate_requires_explicit_guarded_path():
    # 준비: 종전 기준보다 낮지만 보완 기준보다 높은 파형을 사용한다.
    pcm = tone(100)

    # 실행
    previous = validator().validate(pcm)
    guarded = validator(candidate_threshold=0.0003).validate(pcm)

    # 검증: PCM과 측정값을 바꾸지 않고 후보 분류만 확장한다.
    assert not previous.is_speech
    assert guarded.is_speech
    assert guarded.data == pcm
    assert guarded.rms == previous.rms
    assert guarded.peak == previous.peak


# 작은 음성 검사 설정을 켜도 디지털 무음과 임계값 아래의 파형은 발화 후보가 되지 않는지 확인한다.
def test_silence_and_subfloor_input_do_not_start_quiet_candidates():
    # 준비
    guarded = validator(candidate_threshold=0.0003)

    # 실행과 검증. 무음과 낮은 진폭을 나눠 바닥값 아래의 입력까지 함께 배제한다.
    assert not guarded.validate(bytes(3200)).is_speech
    assert not guarded.validate(tone(10)).is_speech


# 작은 파형의 이득이 12배에 머물고, 수치가 바뀌어도 PCM 프레임 수는 유지되는지 확인한다.
def test_normalization_bounds_gain_and_preserves_duration():
    # 준비
    pcm = tone(100)
    original = np.frombuffer(pcm, dtype="<i2").astype(np.float32)

    # 실행
    adjusted_bytes = normalize_voice_pcm(pcm)
    adjusted = np.frombuffer(adjusted_bytes, dtype="<i2").astype(np.float32)

    # 검증: 실제 증폭은 하되 12배 및 PCM 범위를 넘지 않는다.
    assert len(adjusted_bytes) == len(pcm)
    assert np.max(np.abs(adjusted)) == 12 * np.max(np.abs(original))
    assert np.max(np.abs(adjusted)) < 32767


# 정규화가 고정 오프셋을 제거하면서 디지털 무음과 빈 프레임은 유지하는지 확인한다.
def test_normalization_keeps_digital_silence_and_removes_dc():
    # 준비
    silence = bytes(3200)
    dc = np.full(1600, 100, dtype="<i2").tobytes()

    # 실행 / 검증
    assert normalize_voice_pcm(silence) == silence
    assert normalize_voice_pcm(dc) == silence
    assert normalize_voice_pcm(b"") == b""


def test_near_silence_is_not_amplified():
    # 준비
    pcm = tone(2)

    # 실행 / 검증
    assert normalize_voice_pcm(pcm) == pcm


# 큰 음성에는 이득을 더하지 않고, 평균이 작은 신호의 순간 피크도 PCM 포화에 도달하지 않는지 확인한다.
def test_normalization_does_not_amplify_loud_audio_or_clip_impulses():
    # 준비: 큰 음성은 유지하고 작은 평균 음량 속 순간 피크는 포화되지 않게 한다.
    loud = tone(10000)
    impulse = np.zeros(1600, dtype="<i2")
    impulse[200] = 20000
    impulse[201] = -20000

    # 실행
    normalized_loud = normalize_voice_pcm(loud)
    normalized_impulse = np.frombuffer(normalize_voice_pcm(impulse.tobytes()), dtype="<i2")

    # 검증
    assert normalized_loud == loud
    assert np.max(np.abs(normalized_impulse.astype(np.int32))) <= round(32768 * 0.9)
    assert not np.any(normalized_impulse == 32767)
    assert not np.any(normalized_impulse == -32768)

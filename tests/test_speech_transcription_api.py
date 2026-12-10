import base64
import io
import wave
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_speaking_speech_runtime, get_speech_runtime
from app.api.internal.speech_transcription import get_speech_evidence_runtime
from app.core.config import settings
from app.features.speech_execution.audio import AudioDecoder
from app.features.speech_to_text.runtime import WhisperRuntimeResult, WhisperRuntimeSegment


# 지정 길이의 22.05kHz 모노 PCM을 생성한다. 무음 또는 고정 파형을 담은 WAV 바이트를 반환한다.
def synthetic_wave(seconds=1, silent=False):
    values = (
        np.zeros(int(22050 * seconds))
        if silent
        else np.sin(np.arange(int(22050 * seconds)) * 0.04) * 0.1
    )
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(22050)
        writer.writeframes((values * 32767).astype("<i2").tobytes())
    return output.getvalue()


class SyntheticRuntime:
    ready = True

    # 합성 음성 런타임의 인식·발화 판정 호출 기록을 비운다.
    def __init__(self):
        self.calls = []

    # 호출자가 지정한 인식 옵션을 기록한 뒤 고정 문장·언어·구간을 가진 결과를 반환한다.
    async def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return WhisperRuntimeResult(
            "Synthetic transcript",
            "en",
            0.9,
            1,
            [WhisperRuntimeSegment(0, 1, "Synthetic transcript", -0.2, 0.01)],
            "test",
            "test",
            "synthetic",
        )

    # 합성 대역이 받은 PCM 길이를 기록하고 비어 있지 않은 경우를 발화로 취급한다.
    async def has_speech(self, pcm):
        self.calls.append({"pcm_bytes": len(pcm)})
        return bool(pcm)


# 합성 키와 음성 대역을 연결한 ASGI 클라이언트를 제공한다. 검증 종료 시 원래 키와 의존성 설정을 복구한다.
@pytest.fixture
def transcription_client():
    with patch("app.core.config_logger.setup_logging"):
        from app.main import app

    # 앱 import가 끝나면 세 런타임 의존성에 같은 대역을 연결해 어떤 경로가 호출됐는지 비교한다.
    original = settings.SERVER_API_KEY
    settings.SERVER_API_KEY = "synthetic-stt-key"
    runtime = SyntheticRuntime()
    app.dependency_overrides[get_speech_runtime] = lambda: runtime
    app.dependency_overrides[get_speaking_speech_runtime] = lambda: runtime
    app.dependency_overrides[get_speech_evidence_runtime] = lambda: runtime
    try:
        yield TestClient(app), runtime
    finally:
        settings.SERVER_API_KEY = original
        app.dependency_overrides.pop(get_speech_runtime, None)
        app.dependency_overrides.pop(get_speaking_speech_runtime, None)
        app.dependency_overrides.pop(get_speech_evidence_runtime, None)


# 유효한 WAV가 포함된 기본 음성 요청을 만든다. 시험이 고른 옵션만 덮어 쓴다.
def command(**overrides):
    return {
        "requestId": "synthetic-stt",
        "audioBase64": base64.b64encode(synthetic_wave()).decode(),
        "remainingMilliseconds": 1000,
        **overrides,
    }


# 합성 음원의 정규화 바이트와 길이·진폭·무음 비율이 기존 고정 결과와 일치하는지 확인한다.
def test_decoder_preserves_existing_pcm_conversion_and_measurements():
    # 준비: 퇴역 전 원본 Speaking 정규화의 합성 PCM 해시와 측정값을 읽는다.
    import hashlib
    import json
    from pathlib import Path

    expected = json.loads(
        (Path(__file__).parent / "fixtures/speech-normalization-speaking-original.json").read_text(
            encoding="utf-8"
        )
    )

    # 실행
    current = AudioDecoder().decode(synthetic_wave())

    # 검증: 업무 소스를 제거한 뒤에도 PCM과 수치가 기존 값과 일치해야 한다.
    assert hashlib.sha256(current.wav_bytes).hexdigest() == expected["wavSha256"]
    assert round(current.duration_seconds, 3) == expected["durationSeconds"]
    assert round(current.rms, 6) == expected["rms"]
    assert round(current.peak, 6) == expected["peak"]
    assert round(current.silence_ratio, 6) == expected["silenceRatio"]


# 정규화의 RMS가 소수점 반올림 전 정밀도를 유지해 호출자가 임계값 경계를 정확히 판정할 수 있는지 확인한다.
def test_normalizer_preserves_raw_precision_before_learning_thresholds():
    # 준비: 소수 여섯째 자리 반올림 전에는 기존 무음 경계보다 작은 PCM이다.
    import struct

    output = io.BytesIO()
    sample = int(0.0029996 * 2147483648)
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(4)
        writer.setframerate(16000)
        writer.writeframes(struct.pack("<i", sample) * 16000)

    # 실행
    decoded = AudioDecoder().decode(output.getvalue())

    # 검증: 반올림으로 무음을 합격시키지 않고 LL이 원시값으로 판정할 수 있다.
    assert decoded.rms < 0.003
    assert round(decoded.rms, 6) == 0.003


# 무음 입력도 정규화는 실측을 반환하고 인식이나 업무 무음 판정을 대신하지 않는지 확인한다.
def test_normalizer_leaves_silence_decision_to_ll(transcription_client):
    # 준비
    client, runtime = transcription_client
    payload = command(audioBase64=base64.b64encode(synthetic_wave(silent=True)).decode())

    # 실행
    response = client.post(
        "/internal/v1/speech/normalize", json=payload, headers={"X-API-KEY": "synthetic-stt-key"}
    )

    # 검증
    assert response.status_code == 200
    assert response.json()["rms"] == 0
    assert response.json()["silenceRatio"] == 1
    assert runtime.calls == []


# 인증한 요청 한 건만 인식에 전달하며 언어·힌트·VAD·이전 문장 옵션이 호출자의 선택대로 적용되는지 확인한다.
def test_transcription_uses_only_caller_options(transcription_client):
    # 준비
    client, runtime = transcription_client
    payload = command(
        runtime="shared",
        language=None,
        initialPrompt="Synthetic hint",
        beamSize=1,
        vadFilter=True,
        minSilenceDurationMs=500,
        conditionOnPreviousText=False,
        maxProviderCalls=1,
    )

    # 실행
    unauthorized = client.post("/internal/v1/speech/transcribe", json=payload)
    response = client.post(
        "/internal/v1/speech/transcribe", json=payload, headers={"X-API-KEY": "synthetic-stt-key"}
    )

    # 검증
    assert unauthorized.status_code == 401
    assert response.status_code == 200
    assert response.json()["providerCalls"] == 1
    assert len(runtime.calls) == 1
    assert runtime.calls[0]["options"] == {
        "beam_size": 1,
        "language": None,
        "initial_prompt": "Synthetic hint",
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
        "condition_on_previous_text": False,
    }


# PCM으로 발화 근거를 검사할 때 발화 판정만 한 번 사용하고 인식 런타임을 대신 실행하지 않는지 확인한다.
def test_evidence_executes_guard_without_hidden_stt_fallback(transcription_client):
    # 준비
    client, runtime = transcription_client
    audio = AudioDecoder().decode(synthetic_wave())
    payload = command(audioBase64=base64.b64encode(audio.wav_bytes).decode())

    # 실행
    response = client.post(
        "/internal/v1/speech/evidence", json=payload, headers={"X-API-KEY": "synthetic-stt-key"}
    )

    # 검증
    assert response.status_code == 200
    assert response.json() == {"hasSpeech": True}
    assert runtime.calls == [{"pcm_bytes": 32000}]


# 형식이 잘못된 음원·지원하지 않는 업무 필드·유효하지 않은 기한은 422로 처리하고 원문을 노출하지 않는지 확인한다.
@pytest.mark.parametrize(
    "override",
    [
        {"audioBase64": "invalid"},
        {"sourceText": "hidden grading input"},
        {"remainingMilliseconds": 0},
    ],
)
def test_normalization_rejects_invalid_contract_safely(transcription_client, override):
    # 준비
    client, runtime = transcription_client

    # 실행
    response = client.post(
        "/internal/v1/speech/normalize",
        json=command(**override),
        headers={"X-API-KEY": "synthetic-stt-key"},
    )

    # 검증
    assert response.status_code == 422
    assert "hidden grading" not in response.text
    assert runtime.calls == []


# 인식의 시간 초과, 호출량 제한, 값 오류, 제공자 거부를 공개 기술 코드와 재시도 플래그로 보존하는지 확인한다.
@pytest.mark.parametrize(
    "failure,status,code,retryable",
    [
        (
            RuntimeError("resource exhausted sensitive transcript"),
            429,
            "PROVIDER_RATE_LIMITED",
            True,
        ),
        (TimeoutError("sensitive transcript"), 504, "PROVIDER_TIMEOUT", True),
        (ValueError("sensitive transcript"), 400, "STT_EXECUTION_FAILED", False),
        (RuntimeError("unsafe sensitive transcript"), 422, "PROVIDER_REFUSAL", False),
        (RuntimeError("sensitive transcript"), 503, "STT_EXECUTION_FAILED", True),
    ],
)
def test_transcription_preserves_technical_failure_classification(
    transcription_client, failure, status, code, retryable
):
    # 준비
    client, runtime = transcription_client

    # 외부 인식 없이 주어진 SDK 오류를 전달해 HTTP 경계의 분류를 검증한다.
    async def failed(*args, **kwargs):
        raise failure

    runtime.transcribe = failed

    # 실행
    response = client.post(
        "/internal/v1/speech/transcribe",
        json=command(
            runtime="accurate",
            language="en",
            initialPrompt=None,
            beamSize=1,
            vadFilter=True,
            minSilenceDurationMs=500,
            conditionOnPreviousText=False,
            maxProviderCalls=1,
        ),
        headers={"X-API-KEY": "synthetic-stt-key"},
    )

    # 검증
    assert response.status_code == status
    expected = {"code": code, "retryable": retryable}

    # 공통 상태에 더해 분류 가능한 실패의 기술 유형과 신호를 기대 응답에 포함한다.
    if isinstance(failure, TimeoutError):
        expected["failureKind"] = "TIMEOUT"
    elif isinstance(failure, ValueError):
        expected["failureKind"] = "VALUE_ERROR"
    if code == "PROVIDER_RATE_LIMITED":
        expected["failureSignal"] = "RATE_LIMIT"
    elif code == "PROVIDER_REFUSAL":
        expected["failureSignal"] = "SAFETY"
    assert response.json()["detail"] == expected
    assert "sensitive transcript" not in response.text

"""로컬 이행 검사에서만 사용하는 합성 오디오·전사 출력."""

import asyncio
import io
import json
import math
import os
import struct
import threading
import wave

from app.ai.ports import SpeechSynthesisResult
from app.features.speech_to_text.runtime import WhisperRuntimeResult, WhisperRuntimeSegment
from scripts.listening_test_provider import listening_fixture_duration
from scripts.synthetic_paths import synthetic_runtime_directory

# 제어 파일과 실행 흔적은 저장소 밖 공통 검증 디렉터리에 둔다.
ROOT = synthetic_runtime_directory()
_stats_lock = threading.Lock()


# 현재 합성 단계를 설정 파일로 제어한다. 제어가 켜진 경우 단계를 집계하고 선택된 시나리오의 지연·오류를 재현한다.
async def _speaking_control(stage):
    # 테스트 명시 표식이 있는 동안에만 합성 음성 출력과 호출 수를 제어한다.
    path = ROOT / "speaking-control.json"
    control = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not control.get("speechEnabled"):
        return {}
    stats_path = ROOT / "speaking-speech-stats.json"
    with _stats_lock:
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        stats[stage] = stats.get(stage, 0) + 1
        stats_path.write_text(json.dumps(stats), encoding="utf-8")

    # 호출 수를 먼저 남겨 오류나 취소가 있어도 진입을 관측할 수 있게 한다. 이 단계에 지정된 시나리오만 적용한다.
    scenario = control.get("scenario") if control.get("stage") in (None, stage) else None
    if scenario == "hold":
        (ROOT / "speaking-provider-held.json").write_text(
            json.dumps({"stage": stage, "held": True}), encoding="utf-8"
        )
        await asyncio.sleep(60)
        raise TimeoutError()
    if scenario == f"{stage.lower()}_failure":
        error = RuntimeError("Synthetic speech unavailable")
        error.status_code = 503
        raise error
    return control


class SyntheticSpeechProvider:
    ready = True

    def __init__(self):
        if os.environ.get("TRANSLACAT_TEST_MODEL_EXECUTION") != "1":
            raise RuntimeError("Synthetic speech requires explicit local test marker")

    # 듣기 픽스처가 정한 길이 또는 기본 길이의 합성 WAV를 반환한다. 시험용 단계 오류가 있으면 대신 호출자에게 전달한다.
    async def synthesize_speech(self, *, text, voice, language, speed):
        await _speaking_control("TTS")
        # 실제 HTTP 오디오 저장·재생 경로에 넣을 PCM만 만들며 유료 SDK를 호출하지 않는다.
        buffer = io.BytesIO()
        duration = listening_fixture_duration(text) or 4.0
        with wave.open(buffer, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            frames = (
                struct.pack("<h", int(3000 * math.sin(index * 0.05)))
                for index in range(int(16000 * duration))
            )
            writer.writeframes(b"".join(frames))

        # 메모리에서 WAV 기록을 끝낸 뒤 바이트와 재생 시간, 시험 공급자 식별을 함께 반환한다.
        return SpeechSynthesisResult(
            buffer.getvalue(),
            "audio/wav",
            "test-provider",
            "synthetic-tts",
            duration,
        )

    # 합성 제어의 말하기 모드에 맞는 고정 전사와 시간 구간을 반환한다. 단계에 지정한 제어 오류는 호출자를 통해 검사한다.
    async def transcribe(self, audio, **kwargs):
        control = await _speaking_control("STT")

        # STT 제어를 먼저 읽은 뒤 낭독 또는 대화의 고정 문장으로 바꾼다. 제어가 없으면 기본 합성 문장을 사용한다.
        transcript = "Synthetic transcript"
        if control:
            transcript = (
                "I went to the park yesterday."
                if control.get("practiceMode") == "READ_ALOUD"
                else "Yesterday I went to the park with my friend. We walked around the lake "
                "and talked about our plans for the weekend. After that we found a quiet cafe "
                "and ordered some tea. I enjoyed the fresh air and I would like to go there "
                "again next week."
            )

        # 최종 문장이 정해진 뒤 응답 본문과 유일한 타임라인 구간에 같은 텍스트를 넣는다.
        return WhisperRuntimeResult(
            transcript,
            "en",
            0.99,
            4.0,
            [WhisperRuntimeSegment(0, 4.0, transcript, -0.1, 0.01)],
            "test-provider",
            "synthetic-stt",
            "fixture-v1",
        )

    async def has_speech(self, pcm):
        await _speaking_control("EVIDENCE")
        return bool(pcm)

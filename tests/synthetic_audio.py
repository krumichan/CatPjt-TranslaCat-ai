"""공유 음성 경계 검사용 합성 WAV. 실제 녹음을 읽지 않는다."""

import io
import math
import wave


# 요청 시간의 합성 정현파 또는 무음 묶음을 모노 16kHz PCM WAV의 바이트로 반환한다.
def make_wav(seconds: float = 1.2, *, silence: bool = False) -> bytes:
    sample_rate = 16000
    count = int(seconds * sample_rate)
    samples = bytearray()
    for index in range(count):
        value = 0 if silence else int(12000 * math.sin(2 * math.pi * 440 * index / sample_rate))
        samples += int(value).to_bytes(2, byteorder="little", signed=True)

    # 표본을 먼저 생성한 뒤 같은 표본 수와 샘플링 속도를 갖는 WAV 헤더 및 본문을 기록한다.
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(samples)
    return buffer.getvalue()

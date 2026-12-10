import json

import pytest

from scripts import synthetic_speech_provider as fixture


# 합성 음성 제어와 통계가 테스트별 임시 경로에만 기록되는 공급자와 경로를 반환한다.
@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    # 준비: 제어 파일과 통계는 테스트별 임시 디렉터리로 격리한다.
    monkeypatch.setenv("TRANSLACAT_TEST_MODEL_EXECUTION", "1")
    monkeypatch.setattr(fixture, "ROOT", tmp_path)
    directory = tmp_path
    return fixture.SyntheticSpeechProvider(), directory


# 말하기용 합성 제어를 켜면 인식 텍스트·WAV와 단계별 실행 수가 달라지는지 확인한다.
@pytest.mark.asyncio
async def test_explicit_control_changes_only_provider_output_and_counts(synthetic):
    # 준비
    provider, directory = synthetic
    (directory / "speaking-control.json").write_text(
        json.dumps({"speechEnabled": True, "practiceMode": "READ_ALOUD"}), encoding="utf-8"
    )

    # 실행
    transcript = await provider.transcribe(b"synthetic")
    audio = await provider.synthesize_speech(
        text="Synthetic text", voice="marin", language="en", speed="NORMAL"
    )

    # 검증: 통계에는 단계와 숫자만 남기고 합성 PCM은 실제 음성 HTTP로 전송할 수 있다.
    assert transcript.text == "I went to the park yesterday."
    assert audio.audio_bytes[:4] == b"RIFF"
    stats = json.loads((directory / "speaking-speech-stats.json").read_text())
    assert stats == {"STT": 1, "TTS": 1}


# 합성 TTS에만 실패를 주입하면 같은 설정에서도 STT는 응답하고 TTS만 503으로 끝나는지 확인한다.
@pytest.mark.asyncio
async def test_stage_failure_does_not_change_other_speech_stage(synthetic):
    # 준비
    provider, directory = synthetic
    (directory / "speaking-control.json").write_text(
        json.dumps({"speechEnabled": True, "scenario": "tts_failure", "stage": "TTS"}),
        encoding="utf-8",
    )

    # 실행
    transcript = await provider.transcribe(b"synthetic")

    # 인식이 결과를 낸 뒤 음성 합성의 오류를 따로 확인해 한 단계의 실패가 다른 모의 출력으로 전파되지 않게 한다.
    with pytest.raises(RuntimeError) as failure:
        await provider.synthesize_speech(
            text="Synthetic text", voice="marin", language="en", speed="NORMAL"
        )

    # 검증
    assert transcript.text.startswith("Yesterday")
    assert failure.value.status_code == 503


# 말하기 음성 제어가 켜져 있지 않으면 다른 기능의 기본 인식 텍스트와 통계 파일 부재를 유지하는지 확인한다.
@pytest.mark.asyncio
async def test_disabled_control_preserves_other_feature_fixture(synthetic):
    # 준비
    provider, directory = synthetic
    (directory / "speaking-control.json").write_text('{"scenario":"stt_failure"}', encoding="utf-8")

    # 실행
    transcript = await provider.transcribe(b"synthetic")

    # 검증
    assert transcript.text == "Synthetic transcript"
    assert not (directory / "speaking-speech-stats.json").exists()

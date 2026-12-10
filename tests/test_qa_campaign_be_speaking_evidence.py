from __future__ import annotations

import io
import json
import wave
from typing import Any, cast

import pytest

from scripts.qa_campaign_be_api import Client, audio_metadata
from scripts.qa_campaign_be_workflows import _audio, speaking, speaking_evidence_v2


# 말하기 모드별 점수·평가 축·미지원 축이 포함된 합성 결과를 새로 만든다. 실제 언어 평가를 수행하지 않는다.
def evaluation(mode: str = "GUIDED") -> dict[str, Any]:
    axes = (
        ["MEANING"]
        if mode == "READ_ALOUD"
        else [
            "GRAMMAR",
            "VOCABULARY",
            "NATURALNESS",
            "MEANING",
            "EXPRESSIVENESS",
            "INTERACTION",
        ]
    )

    # 모드의 평가 축을 정한 뒤 세부 행에 같은 범위의 점수만 넣는다.
    return {
        "status": "EVALUATED",
        "overallScore": 70,
        "evidencePolicyVersion": "speaking-transcript-evidence-v2",
        "evidenceSource": "TRANSCRIPT_OBSERVATION",
        "evaluatedAxes": axes,
        "evaluationCoverage": 0.1 if mode == "READ_ALOUD" else 0.65,
        "pronunciationPracticeJson": "[]",
        "metrics": [
            {
                "metricType": axis,
                "state": "EVALUATED" if axis in axes else "NOT_EVALUABLE",
                "score": 70 if axis in axes else None,
            }
            for axis in (
                "GRAMMAR",
                "VOCABULARY",
                "NATURALNESS",
                "MEANING",
                "EXPRESSIVENESS",
                "FLUENCY",
                "PRONUNCIATION",
                "INTERACTION",
            )
        ],
    }


# 세 모드에서 제공된 평가 범위와 평가할 수 없는 발음·유창성 축을 관측 결과에 보존하는지 확인한다.
@pytest.mark.parametrize("mode", ["READ_ALOUD", "GUIDED", "FREE"])
def test_observed_v2_result_preserves_axes_coverage_and_two_unsupported_axes(mode):
    value = evaluation(mode)
    observed = speaking_evidence_v2(value, mode, metrics_required=True)
    assert observed["verifiedNotEvaluableAxes"] == ["PRONUNCIATION", "FLUENCY"]
    assert observed["evaluatedAxes"] == value["evaluatedAxes"]
    assert observed["evaluationCoverage"] == value["evaluationCoverage"]
    assert value["overallScore"] == 70
    if mode == "READ_ALOUD":
        assert observed["evaluatedAxes"] == ["MEANING"]


# 공개하지 않는 낭독 지표 행을 만들어 내지 않고, 필수 모드에서는 행 누락을 거절하는지 확인한다.
def test_read_aloud_problem_dto_does_not_fabricate_unexposed_metric_rows():
    value = evaluation("READ_ALOUD")
    value.pop("metrics")
    value.pop("pronunciationPracticeJson")
    observed = speaking_evidence_v2(value, "READ_ALOUD", metrics_required=False)
    assert observed["evaluatedAxes"] == ["MEANING"]
    assert observed["verifiedNotEvaluableAxes"] == []
    assert observed["metricRowsExposed"] is False

    # 지표가 선택일 때의 관측을 먼저 확인하고 같은 입력을 지표 필수 경로에서 거절하는지 비교한다.
    with pytest.raises(ValueError, match="METRIC_ROWS_MISSING"):
        speaking_evidence_v2(value, "READ_ALOUD", metrics_required=True)


# 합성 결과의 정책·범위·지표를 하나씩 손상시켜 검증 단계가 정해진 오류를 반환하는지 확인한다.
@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda value: value.pop("evidencePolicyVersion"), "POLICY_MISSING"),
        (lambda value: value.update(evaluationCoverage=1), "COVERAGE_MISMATCH"),
        (lambda value: value["evaluatedAxes"].append("PRONUNCIATION"), "AXES_INVALID"),
        (lambda value: value["metrics"][5].update(score=50), "SCORED_UNSUPPORTED_ACOUSTICS"),
        (lambda value: value["metrics"][3].update(state="NOT_EVALUABLE"), "ROWS_DISAGREE"),
        (
            lambda value: value.update(pronunciationPracticeJson='[{"instruction":"unsupported"}]'),
            "PRONUNCIATION_PRACTICE",
        ),
    ],
)
def test_invalid_evidence_is_reported_not_relabelled(mutation, code):
    value = evaluation()
    mutation(value)
    with pytest.raises(ValueError, match=code):
        speaking_evidence_v2(value, "GUIDED", metrics_required=True)


# 종합 점수 근거가 부족할 때 빈 지표 결과와 일부 관측이 보존된 결과를 각각 허용하는지 확인한다.
def test_insufficient_evidence_is_observed_without_requiring_fake_positive_score():
    value = evaluation()
    value.update(
        status="INSUFFICIENT_EVIDENCE",
        overallScore=None,
        evaluatedAxes=[],
        evaluationCoverage=0,
        metrics=[],
    )
    observed = speaking_evidence_v2(value, "FREE", metrics_required=True)
    assert observed["evaluatedAxes"] == []
    assert observed["verifiedNotEvaluableAxes"] == []

    # 전체 신뢰도가 낮아도 노출된 직접 관측값은 남는다. 같은 상태에서 점수와 범위가 독립적인지 확인한다.
    model_insufficient = evaluation()
    model_insufficient.update(status="INSUFFICIENT_EVIDENCE", overallScore=None)
    assert (
        speaking_evidence_v2(model_insufficient, "FREE", metrics_required=True)[
            "evaluationCoverage"
        ]
        == 0.65
    )


# 프레임 수와 길이를 고정한 1초짜리 모노 PCM WAV를 메모리에서 만들어 반환한다.
def wav_bytes() -> bytes:
    result = io.BytesIO()
    with wave.open(result, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x01\x00" * 16000)
    return result.getvalue()


# WAV 바이트를 임시 다운로드 파일에 저장하고 그 파일의 메타데이터와 경로가 있는 합성 응답을 반환한다.
def audio_record(tmp_path, raw: bytes):
    path = tmp_path / "download.wav"
    path.write_bytes(raw)
    return {"httpStatus": 200, "audio": {**audio_metadata(raw, "audio/wav"), "path": str(path)}}


# 다운로드한 파일의 전체 프레임과 저장 체크섬을 검증했다고 보고하는지 확인한다.
def test_download_full_frames_and_recorded_sha_are_verified(tmp_path):
    record = audio_record(tmp_path, wav_bytes())
    result = _audio(record, verify_bytes=True)
    assert result["recordedSha256Verified"] is True
    assert result["fullWaveformDecoded"] is True
    assert result["sha256"] == record["audio"]["sha256"]


# 체크섬 불일치와 잘린 WAV 프레임을 각각 주입해 둘 다 다운로드 검증을 통과하지 못하는지 확인한다.
def test_download_checksum_and_truncated_frames_cannot_pass(tmp_path):
    record = audio_record(tmp_path, wav_bytes())
    record["audio"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="CHECKSUM"):
        _audio(record, verify_bytes=True)

    # 먼저 메타데이터 불일치를 검사한 뒤 실제 파일을 잘라 새 메타데이터가 있어도 프레임 검증이 실패하는지 확인한다.
    truncated = audio_record(tmp_path, wav_bytes()[:-2])
    with pytest.raises(ValueError, match="FRAMES_INVALID"):
        _audio(truncated, verify_bytes=True)


# 모드별 말하기 흐름이 예상한 단계를 정확한 횟수로 실행하고, 저장 WAV와 V2 평가 근거를 대조하는지 확인한다.
@pytest.mark.parametrize("mode", ["READ_ALOUD", "GUIDED", "FREE"])
def test_v2_full_fixed_workflow_records_evidence_and_sha_without_extra_actions(
    tmp_path, monkeypatch, mode
):
    from scripts import qa_campaign_be_workflows as workflow

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x01\x00" * 16000 * 12)
    audio = audio_record(tmp_path, buffer.getvalue())
    (tmp_path / "fixtures").mkdir()
    (tmp_path / "fixtures" / f"speaking-{mode.lower()}.json").write_text("{}", encoding="utf-8")

    # 합성 파일과 빈 요청 고정본을 준비한 뒤 워크플로의 HTTP 경계를 대역으로 대체한다.
    class FakeClient:
        output = tmp_path

        # 세션마다 동작 이력과 처리한 문제·턴 번호를 0부터 관리한다.
        def __init__(self):
            self.actions = []
            self.turn = 0
            self.problem = 0

        # 실제 모델이나 운영 환경의 식별 정보를 읽지 않고 합성 실행임을 나타내는 값을 반환한다.
        def ai_runtime_identity(self):
            return {"source": "explicit offline fake"}

        # 요청 순서를 남기며 정해진 동작에 해당하는 파일·턴·평가 결과만 반환한다. 다른 동작은 즉시 실패시킨다.
        def call(self, action, **kwargs):
            self.actions.append(action)
            if action.endswith("-audio"):
                return audio
            if action == "speaking-active":
                value = None
            elif action == "speaking-create":
                value = {"id": 99}
            elif action == "speaking-upload-grant":
                self.turn += 1
                value = {"turnId": self.turn, "uploadToken": "fake-private-grant"}
            elif action == "speaking-turn":
                value = {"id": self.turn, "status": "READY", "durationSeconds": 12}
            elif action == "speaking-problem-evaluate":
                self.problem += 1
                value = {"status": "PENDING"}
            elif action == "speaking-problem-evaluations":
                value = [{"problemIndex": self.problem, **evaluation(mode)}]
            elif action == "speaking-session":
                value = {"session": {"status": "COMPLETED", "evaluationStatus": "EVALUATED"}}
            elif action == "speaking-complete":
                value = {"status": "COMPLETED"}
            elif action == "speaking-evaluation":
                value = evaluation(mode)
            else:
                raise AssertionError(action)
            return {"httpStatus": 200, "response": {"body": value}}

    # 외부 음성 합성을 대신해 임시 WAV의 메타데이터를 반환한다.
    async def synthetic(*args):
        return {**audio["audio"], "source": "fake audio, not linguistic quality evidence"}

    monkeypatch.setattr(workflow, "_synthesize_learner", synthetic)
    client = FakeClient()
    result = speaking(cast(Client, client), mode, verify_evidence_v2=True)

    # 실행이 반환되면 낭독과 대화의 서로 다른 처리 횟수, WAV 체크섬, 공개 평가 축을 함께 검사한다.
    expected = 10 if mode == "READ_ALOUD" else 6
    assert result["status"] == "COMPLETED"
    assert result["evidenceV2Check"]["verifiedNotEvaluableAxes"] == ["PRONUNCIATION", "FLUENCY"]
    assert len(result["turns"]) == expected
    assert client.actions.count("speaking-turn") == expected
    assert client.actions.count("speaking-user-audio") == expected
    assert client.actions.count("speaking-problem-evaluate") == (5 if mode == "READ_ALOUD" else 0)
    assert client.actions.count("speaking-complete") == (0 if mode == "READ_ALOUD" else 1)
    assert all(row["uploadedAudioSha256MatchesReadback"] for row in result["turns"])

    # 마지막에 저장 진단을 읽어 V2 검증이 기록됐으며 비공개 업로드 승인 값이 빠졌는지 확인한다.
    artifact = (tmp_path / f"speaking-{mode.lower()}-workflow.json").read_text(encoding="utf-8")
    assert "fake-private-grant" not in artifact
    assert json.loads(artifact)["evidenceV2VerificationRequired"] is True

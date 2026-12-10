"""Offline QA-orchestration evidence, not real-provider content-quality evidence."""

from __future__ import annotations

import io
import json
import wave
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import pytest

from scripts.qa_campaign_be_api import Client, audio_metadata
from scripts.qa_campaign_be_workflows import (
    canonical_listening_items,
    listening,
    listening_case,
    validate_listening_audio,
)


# 주어진 초를 8kHz 모노 PCM 프레임으로 환산해 합성 WAV 바이트를 반환한다.
def waveform(seconds: float) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        output.writeframes(b"\0\0" * round(seconds * 8000))
    return stream.getvalue()


# 듣기 모드·난이도에 맞는 저장 이력, 공개 세트, 합성 WAV 메타데이터를 함께 만든다.
def fixture(
    tmp_path: Path, *, difficulty: str = "MY_LEVEL", seconds: float = 10.0, mode: str = "DICTATION"
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    audio_path = tmp_path / "reference.wav"
    raw = waveform(seconds)
    audio_path.write_bytes(raw)
    audio = {**audio_metadata(raw, "audio/wav"), "path": str(audio_path)}
    minimum, maximum = {"EASY": (5, 12), "MY_LEVEL": (8, 20), "CHALLENGE": (15, 30)}[difficulty]
    items = [
        {
            "itemId": index,
            "itemIndex": index,
            "replacementSequence": 0,
            "status": "READY",
            "sourceText": "synthetic source",
            "audioDurationMs": round(seconds * 1000),
            "audioContentType": "audio/wav",
            "audioChecksum": audio["sha256"],
            "audioObjectKey": f"qa/{index}",
            "generationMetadata": {
                "durationDemand": {
                    "minSeconds": minimum,
                    "maxSeconds": maximum,
                    "policyVersion": "listening-audio-duration-v1",
                    "playbackSpeed": "NORMAL",
                },
                "qualityCorrectionCount": 0,
                "referenceMeanings": ["synthetic reference"],
                "summaryKeyPoints": ["synthetic point"],
                "correctOptionKey": "A",
                "options": [{"key": "A"}, {"key": "B"}],
            },
        }
        for index in range(1, 6)
    ]
    # Two rejected originals, both replaced successfully. Keep both originals.
    for index in (1, 3):
        replacement = deepcopy(items[index - 1])
        replacement.update(itemId=index + 10, replacementSequence=1)
        replacement["generationMetadata"]["qualityCorrectionCount"] = 1
        items[index - 1].update(
            status="NOT_EVALUABLE",
            failureReason="AUDIO_TOO_SHORT",
            audioDurationMs=None,
            audioObjectKey=None,
            audioChecksum=None,
        )
        items[index - 1]["generationMetadata"]["qualityCorrectionCount"] = 1
        items.append(replacement)

    # 교체 이력의 원본과 후속 버전을 모두 보존하되 공개 응답에는 준비된 대표만 담는다.
    snapshot = {
        "dailySetId": 42,
        "status": "READY",
        "mode": mode,
        "difficulty": difficulty,
        "physicalItemCount": 7,
        "targetItemCount": 5,
        "items": items,
    }
    published = {
        "dailySetId": 42,
        "status": "READY",
        "learningMode": mode,
        "difficulty": difficulty,
        "physicalItemCount": 7,
        "targetItemCount": 5,
        "readyItemCount": 5,
        "items": [
            {
                key: item[key]
                for key in (
                    "itemId",
                    "itemIndex",
                    "replacementSequence",
                    "status",
                    "audioDurationMs",
                )
            }
            | {
                "playable": True,
                "durationValidationStatus": "VALIDATED",
                "durationPolicyVersion": "listening-audio-duration-v1",
            }
            for item in sorted(items, key=lambda item: item["itemIndex"])
            if item["status"] == "READY"
        ],
    }
    return snapshot, published, audio


# 시험 이름에 모드·난이도를 포함하고 외부 경로를 가리키거나 지원되지 않는 값은 거절하는지 확인한다.
def test_case_paths_include_mode_and_difficulty_and_reject_unsafe_label():
    assert listening_case("SUMMARY", "EASY", None) == "summary-easy"
    assert listening_case("SUMMARY", "CHALLENGE", None) == "summary-challenge"
    assert (
        listening_case("SUMMARY", "CHALLENGE", "qa-user2-summary-challenge")
        == "qa-user2-summary-challenge"
    )
    with pytest.raises(ValueError, match="case ID"):
        listening_case("SUMMARY", "MY_LEVEL", "../elsewhere")
    with pytest.raises(ValueError, match="difficulty"):
        listening_case("SUMMARY", "EASIER", None)


# 일곱 저장 행에서 공개된 다섯 문제를 선택하고 교체 전 행과 원본 저장 자료를 보존하는지 확인한다.
def test_canonical_five_slots_with_seven_rows_preserve_all_replacement_history(tmp_path):
    snapshot, published, _ = fixture(tmp_path)
    original = deepcopy(snapshot)
    selected = canonical_listening_items(snapshot, published, "DICTATION", "MY_LEVEL")
    assert [row["itemId"] for row in selected] == [11, 2, 13, 4, 5]
    assert snapshot == original and len(snapshot["items"]) == 7


# 이후의 교체 버전이 실패했어도 이미 공개된 준비 버전을 계속 선택하는지 확인한다.
def test_active_selection_preserves_published_ready_even_with_later_failed_version(tmp_path):
    snapshot, published, _ = fixture(tmp_path)
    failed = deepcopy(snapshot["items"][1])
    failed.update(itemId=102, replacementSequence=1, status="NOT_EVALUABLE")
    snapshot["items"].append(failed)
    snapshot["physicalItemCount"] = published["physicalItemCount"] = 8
    assert canonical_listening_items(snapshot, published, "DICTATION", "MY_LEVEL")[1]["itemId"] == 2


# 공개·저장 ID, 슬롯, 버전, 난이도, 음원 검증 상태가 어긋나면 임의의 문제를 선택하지 않는지 확인한다.
@pytest.mark.parametrize(
    "problem",
    ["api-id", "api-duplicate-slot", "duplicate-version", "wrong-difficulty", "legacy-audio"],
)
def test_db_api_identity_or_coverage_mismatch_never_picks_arbitrary_row(tmp_path, problem):
    snapshot, published, _ = fixture(tmp_path)
    if problem == "api-id":
        published["items"][0]["itemId"] = 1
    elif problem == "api-duplicate-slot":
        published["items"][1]["itemIndex"] = 1
    elif problem == "duplicate-version":
        snapshot["items"][-1]["replacementSequence"] = 0
    elif problem == "wrong-difficulty":
        published["difficulty"] = "EASY"
    else:
        published["items"][0]["durationValidationStatus"] = "LEGACY_UNVALIDATED"

    # 기존에 유효한 입력의 조건 하나만 바꾼 뒤 대응 행을 선택할 수 없는 경우로 처리하는지 확인한다.
    with pytest.raises(ValueError):
        canonical_listening_items(snapshot, published, "DICTATION", "MY_LEVEL")


# 난이도별 최소·최대 길이를 포함해 WAV 실측으로 합격 여부를 판정하는지 확인한다. 모델 예상치는 고의로 다르게 둔다.
@pytest.mark.parametrize(
    ("difficulty", "seconds"),
    [
        ("EASY", 5),
        ("EASY", 12),
        ("MY_LEVEL", 8),
        ("MY_LEVEL", 20),
        ("CHALLENGE", 15),
        ("CHALLENGE", 30),
    ],
)
def test_measured_waveform_boundary_acceptance_not_model_estimate(tmp_path, difficulty, seconds):
    snapshot, _, audio = fixture(tmp_path, difficulty=difficulty, seconds=seconds)
    item = snapshot["items"][1]
    item["generationMetadata"]["estimatedAudioSeconds"] = 999
    result = validate_listening_audio(item, audio, difficulty)
    assert result["withinEffectiveBounds"] and result["fullWaveformDecoded"]
    assert result["measuredSeconds"] == seconds


# 파일 길이, 음원 해시와 저장 길이, 유효 범위 중 불일치가 있으면 제출 이전에 실패하는지 확인한다.
@pytest.mark.parametrize(
    "problem", ["too-short", "effective-upper", "checksum", "duration-metadata", "truncated"]
)
def test_measured_audio_and_persisted_effective_intersection_must_match(tmp_path, problem):
    snapshot, _, audio = fixture(tmp_path, seconds=7.999 if problem == "too-short" else 10)
    item = snapshot["items"][1]
    if problem == "effective-upper":
        item["generationMetadata"]["durationDemand"]["maxSeconds"] = 9.999
    elif problem == "checksum":
        item["audioChecksum"] = "wrong"
    elif problem == "duration-metadata":
        item["audioDurationMs"] += 20
    elif problem == "truncated":
        path = Path(audio["path"])
        path.write_bytes(path.read_bytes()[:-4])

    # 차이를 하나만 만들고 같은 검증에 넣어 한 조건의 실패를 다른 조건이 가리지 않게 한다.
    with pytest.raises(ValueError):
        validate_listening_audio(item, audio, "MY_LEVEL")


# 공개된 다섯 문제만 제출하고 일곱 교체 이력은 진단에 남기는지 확인한다. 음원이 범위를 벗어나면 제출 전 실패해야 한다.
@pytest.mark.parametrize(
    ("difficulty", "seconds"), [("EASY", 6), ("MY_LEVEL", 10), ("CHALLENGE", 18)]
)
@pytest.mark.parametrize("audio_in_bounds", [True, False])
def test_complete_workflow_uses_only_published_five_and_keeps_all_history(
    tmp_path, difficulty, seconds, audio_in_bounds
):
    if not audio_in_bounds:
        seconds = {"EASY": 4.999, "MY_LEVEL": 7.999, "CHALLENGE": 14.999}[difficulty]
    snapshot, published, audio = fixture(
        tmp_path, difficulty=difficulty, seconds=seconds, mode="SUMMARY"
    )
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

    class FakeClient:
        output = tmp_path
        manifest = {"campaign": "offline-qa"}
        calls: list[tuple[str, dict[str, Any]]] = []
        attempts: list[dict[str, Any]] = []

        # 생성 결과에서 정한 세트 ID에 대해서만 합성 저장 이력의 경로를 반환한다.
        def listening_snapshot(self, set_id):
            assert set_id == 42
            return {"privateArtifact": str(snapshot_path)}

        # 듣기 상태 조회에 현재 공개 결과를 반환한다. 그 외 조회는 테스트 오류로 처리한다.
        def poll(self, action, *args, **kwargs):
            assert action == "listening-status"
            return {"httpStatus": 200, "response": {"body": published}}

        # 응답을 합성하면서 각 요청의 인수를 순서대로 기록한다. 공개 ID만 시도·제출 단계에 전달돼야 한다.
        def call(self, action, **kwargs):
            self.calls.append((action, kwargs))
            if action == "listening-create":
                assert kwargs["payload"]["difficulty"] == difficulty
                assert difficulty.lower() in kwargs["payload"]["idempotencyKey"]
                value = {"dailySetId": 42}
            elif action == "listening-session-create":
                value = {"sessionId": 9}
            elif action == "listening-item":
                identity = kwargs["identifiers"]["item_id"]
                assert identity in {11, 2, 13, 4, 5}
                value = {
                    "attempt": {
                        "attemptId": identity,
                        "tasks": [{"taskType": "SUMMARY", "status": "READY"}],
                    }
                }
            elif action == "listening-audio":
                return {"httpStatus": 200, "audio": audio}
            elif action == "listening-submit":
                self.attempts.append(
                    {
                        "attemptId": kwargs["identifiers"]["attempt_id"],
                        "status": "EVALUATED",
                        "tasks": [{"taskType": "SUMMARY", "status": "EVALUATED"}],
                    }
                )
                value = {}
            elif action == "listening-session":
                value = {"sessionId": 9, "attempts": self.attempts}
            elif action in {"listening-answer", "listening-complete", "listening-result"}:
                value = {}
            else:
                pytest.fail(action)
            return {"httpStatus": 200, "response": {"body": value}}

    # 범위를 벗어난 음원은 먼저 실패 경로를 검사한다. 정상 사례만 전체 제출과 완료로 진행해야 한다.
    fake = FakeClient()
    if not audio_in_bounds:
        with pytest.raises(ValueError, match="OUTSIDE_EFFECTIVE_BOUNDS"):
            listening(cast(Client, fake), "SUMMARY", difficulty=difficulty)
        partial = json.loads(
            (tmp_path / f"listening-summary-{difficulty.lower()}-workflow.json").read_text()
        )
        assert partial["status"] == "FAILED" and partial["partial"] is True
        assert partial["physicalItemHistory"] == snapshot["items"]
        assert partial["items"][0]["audio"] == audio
        assert not any(
            action in {"listening-answer", "listening-submit", "listening-complete"}
            for action, _ in fake.calls
        )
        return
    report = listening(cast(Client, fake), "SUMMARY", difficulty=difficulty)
    assert report["status"] == "COMPLETED" and len(report["items"]) == 5
    assert report["physicalItemHistory"] == snapshot["items"]
    assert len(report["physicalItemHistory"]) == 7
    assert report["activePublishedItemIds"] == [11, 2, 13, 4, 5]
    assert all(item["durationValidation"]["withinEffectiveBounds"] for item in report["items"])
    assert (tmp_path / f"listening-summary-{difficulty.lower()}-workflow.json").exists()
    assert sum(action == "listening-create" for action, _ in fake.calls) == 1
    assert sum(action == "listening-submit" for action, _ in fake.calls) == 5
    assert not any("retry" in action for action, _ in fake.calls)

    # 저장된 완료 보고서를 그대로 둔 채 재실행하면 동일 세트를 다시 생성하지 않는지 검사한다.
    with pytest.raises(ValueError, match="may not rerun"):
        listening(cast(Client, fake), "SUMMARY", difficulty=difficulty)


# 저장 진단의 난이도가 요청과 어긋나면 이어서 실행하거나 기존 값을 요청 기준으로 바꾸지 않는지 확인한다.
def test_resume_never_relabels_other_difficulty_or_case(tmp_path):
    path = tmp_path / "listening-summary-my_level-workflow.json"
    path.write_text(
        json.dumps({"mode": "SUMMARY", "difficulty": "EASY", "caseId": "summary-my_level"}),
        encoding="utf-8",
    )

    class NeverCalledClient:
        output = tmp_path

        # ID 검증을 통과하기 전에 HTTP 경계를 부르면 바로 실패시킨다.
        def call(self, *args, **kwargs):
            pytest.fail("Case identity must be checked before any HTTP call")

    with pytest.raises(ValueError, match="identity mismatch"):
        listening(cast(Client, NeverCalledClient()), "SUMMARY", resume_existing=True)

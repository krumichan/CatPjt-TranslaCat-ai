"""Offline API-shape tests only; fake outputs are not Japanese quality evidence."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import qa_campaign_reading
from scripts.qa_campaign_reading import NEW_RUN_CASES, ReadingCase, reading, resume_reading


class FakeReadingClient:
    # 문제 공개가 한 행부터 시작되는 합성 세트를 준비한다. 호출 인수, 답안, 오류 주입 여부는 테스트별로 보관한다.
    def __init__(self, path: Path, case: ReadingCase):
        self.output = path
        self.case = case
        self.calls: list[dict[str, Any]] = []
        self.answers: dict[int, list[str]] = {}
        self.progress = 1
        self.status = "GENERATING"
        self.early_expression = False
        self.changed_passage = False
        self.request_band = case.band
        self.snapshot_count = 0
        self.failure: BaseException | None = None
        self.stall = False

    # 현재 진행량만큼 공개 문제를 만들고, 해당 지문의 모든 답안을 저장한 뒤에만 어휘를 공개한다.
    def _questions(self) -> list[dict[str, Any]]:
        result = []
        for order in range(1, self.progress + 1):
            passage = "p1" if order <= 3 else "p2"
            expected = (1, 2, 3) if passage == "p1" else (4, 5)

            # 지문별 문제 전체의 제출을 검사해 첫 지문 완료가 두 번째 지문의 어휘를 열지 않게 한다.
            visible = all(value in self.answers for value in expected)
            result.append(
                {
                    "questionId": 100 + order,
                    "order": order,
                    "questionType": "ORDERING"
                    if self.case.mode == "STRUCTURE" and order == 5
                    else "SINGLE_CHOICE",
                    "difficulty": "CURRENT",
                    "complexityBand": self.case.band,
                    "passageId": passage,
                    "passageText": (
                        "変更した" if self.changed_passage and self.progress > 1 else ""
                    )
                    + f"{passage}の計画を確認する。\n\n計画を共有する。",
                    "prompt": "内容に合うものを選びなさい。",
                    "options": [{"key": "A", "text": "一"}, {"key": "B", "text": "二"}],
                    "skillTag": "DETAIL",
                    "answered": order in self.answers,
                    "vocabularyCandidates": ["計画"] if visible or self.early_expression else [],
                }
            )
        return result

    # 고정 세트 ID와 현재 생성·응답 상태로 공개 API 본문을 만든다. 모두 제출했을 때만 최종 점수를 포함한다.
    def _view(self) -> dict[str, Any]:
        return {
            "practiceSetId": 91,
            "domain": "READING",
            "mode": self.case.mode,
            "learningDate": "2026-09-19",
            "complexityBand": self.case.band,
            "questionCount": 5,
            "generationStatus": self.status,
            "status": "COMPLETED" if len(self.answers) == 5 else "ACTIVE",
            "answeredCount": len(self.answers),
            "questions": self._questions(),
            "officialScore": 100.0 if len(self.answers) == 5 else None,
            "metrics": [],
            "generationFailureMessage": None,
        }

    # QA 워크플로 요청과 제공자 허용 여부를 기록하고 진행·채점 응답을 모의한다. 실제 HTTP 호출은 없다.
    def call(
        self,
        action: str,
        *,
        identifiers: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        allow_provider: bool = False,
        timeout: float = 40,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "action": action,
                "identifiers": identifiers,
                "payload": payload,
                "allowProvider": allow_provider,
                "timeout": timeout,
            }
        )

        # 호출 기록을 먼저 남긴 뒤 조회 결함을 주입한다. 중단 시 직전까지 어떤 호출이 있었는지 검증할 수 있다.
        if self.failure is not None and action == "reading-status":
            raise self.failure
        if action == "reading-status" and not self.stall:
            self.progress = min(5, self.progress + 2)
            self.status = "READY" if self.progress == 5 else self.status

        # 답안 요청만 제출 기록을 바꾼다. 다른 동작은 현재 문제 상태의 복사본을 반환한다.
        if action == "reading-answer":
            assert identifiers is not None and payload is not None
            order = identifiers["question_id"] - 100
            assert order not in self.answers
            self.answers[order] = payload["answer"]
            result = {
                "questionId": 100 + order,
                "attemptNo": 1,
                "correct": True,
                "official": True,
                "setCompleted": len(self.answers) == 5,
                "officialScore": 100.0 if len(self.answers) == 5 else None,
            }
        else:
            result = self._view()
        return {"httpStatus": 200, "response": {"body": copy.deepcopy(result)}}

    # 현재 읽기 세트의 내부 요청·정답을 임시 파일에 쓰고, 외부 진단에는 경로와 저장된 문제 수를 반환한다.
    def practice_snapshot(self, set_id: int) -> dict[str, Any]:
        self.snapshot_count += 1
        path = self.output / f"snapshot-{self.snapshot_count}.json"
        path.write_text(
            json.dumps(
                {
                    "practiceSetId": set_id,
                    "generationStatus": self.status,
                    "generationRequestSnapshot": {
                        "domain": "READING",
                        "mode": self.case.mode,
                        "generationDate": "2026-09-19",
                        "questionCount": 5,
                        "complexityBand": self.request_band,
                        "selectedKeywords": [self.case.keyword],
                    },
                    "persistedQuestions": [
                        {
                            "questionId": 100 + order,
                            "order": order,
                            "correctAnswer": ["B", "A"]
                            if self.case.mode == "STRUCTURE" and order == 5
                            else ["A"],
                            "contentSha256": f"unchanged-{order}",
                        }
                        for order in range(1, self.progress + 1)
                    ],
                }
            ),
            encoding="utf-8",
        )
        return {"privateArtifact": str(path), "persistedQuestionCount": self.progress}


# 실제 대기 없이 한 읽기 워크플로를 실행한다. 모의 시간은 워크플로의 대기 요청만큼 증가한다.
def _run(client: FakeReadingClient, **kwargs: Any) -> dict[str, Any]:
    elapsed = [0.0]

    # 실제로 sleep하지 않고 다음 기한 검사에서 읽을 경과 시간만 늘린다.
    def advance(seconds: float) -> None:
        elapsed[0] += seconds

    return reading(client, client.case, sleep=advance, clock=lambda: elapsed[0], **kwargs)


# 여러 읽기 모드에서 다섯 문제의 점진 생성, 지문별 어휘 공개 시점, 제출 순서와 단일 생성 호출을 확인한다.
@pytest.mark.parametrize("case", NEW_RUN_CASES)
def test_reading_progressive_five_rows_answers_and_passage_expression_boundary(
    tmp_path: Path, case: ReadingCase
):
    client = FakeReadingClient(tmp_path, case)
    report = _run(client)
    assert report["status"] == "COMPLETED" and report["partial"] is False
    assert report["persistedQuestionCount"] == 5 and report["stablePassageCount"] == 2
    assert report["generationRetries"] == 0
    assert [row["generatedQuestionCount"] for row in report["observations"][:3]] == [1, 3, 5]

    # 점진 생성 검사를 마친 뒤 제출 시점의 공개 상태를 지문 단위로 확인한다.
    after_answers = report["observations"][3:]
    assert [row["passageExpressions"]["p1"]["expressions"] for row in after_answers] == [
        [],
        [],
        ["計画"],
        ["計画"],
        ["計画"],
    ]
    assert [row["passageExpressions"]["p2"]["expressions"] for row in after_answers] == [
        [],
        [],
        [],
        [],
        ["計画"],
    ]

    # 관측 결과에 더해 실제 대역 호출의 횟수와 답안 순서를 검사한다.
    assert [call["action"] for call in client.calls].count("reading-start") == 1
    assert sum(call["allowProvider"] for call in client.calls) == 1
    assert [
        call["identifiers"]["question_id"]
        for call in client.calls
        if call["action"] == "reading-answer"
    ] == [101, 102, 103, 104, 105]
    assert client.answers[5] == (["B", "A"] if case.mode == "STRUCTURE" else ["A"])
    assert report["humanComprehensionEvidence"] is False

    # 완료 기록을 남긴 뒤 다시 실행해 같은 진단에서 원래 생성 요청을 반복할 수 없는지 확인한다.
    with pytest.raises(ValueError, match="already started"):
        _run(client)


# 어휘가 너무 일찍 보이거나 기존 지문이 바뀌면 답안을 보호하고 실패를 부분 기록으로 남기는지 확인한다.
@pytest.mark.parametrize(
    "fault,match",
    [
        ("early_expression", "RELEASED_BEFORE"),
        ("changed_passage", "PASSAGE_CHANGED"),
    ],
)
def test_reading_observer_rejects_premature_expressions_and_passage_mutation(
    tmp_path: Path, fault: str, match: str
):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    setattr(client, fault, True)
    with pytest.raises(ValueError, match=match):
        _run(client)

    # 검사 실패 이후 답안이 비어 있고 관측 파일에 실패가 남았는지 확인한다.
    assert not client.answers
    artifact = json.loads(
        next(tmp_path.glob("reading-*-workflow.json")).read_text(encoding="utf-8")
    )
    assert artifact["status"] == "FAILED" and artifact["partial"] is True


# 이미 생성된 문제의 난이도와 계획이 다르면 값을 다시 붙이거나 생성 요청을 추가하지 않는지 확인한다.
def test_reading_fixture_mismatch_does_not_relabel_band_or_start_another_generation(tmp_path: Path):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    client.request_band = 5
    with pytest.raises(ValueError, match="REQUEST_FIXTURE_MISMATCH"):
        _run(client)
    assert len(client.calls) == 1
    assert client.request_band == 5


# 모의 공개 학습일이 기대 날짜와 다르면 거절하고 두 날짜를 별도 항목으로 보존하는지 확인한다.
def test_reading_records_real_date_and_rejects_mismatched_fixture_without_relabelling(
    tmp_path: Path,
):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    with pytest.raises(ValueError, match="LEARNING_DATE_FIXTURE_MISMATCH"):
        _run(client, expected_learning_date="2026-09-18")

    # 날짜 검증 실패 뒤 기록에서 실제 응답 날짜와 테스트 기대값을 별도로 확인한다.
    artifact = json.loads(
        next(tmp_path.glob("reading-*-workflow.json")).read_text(encoding="utf-8")
    )
    assert artifact["learningDate"] == "2026-09-19"
    assert artifact["expectedFixtureLearningDate"] == "2026-09-18"
    assert len(client.calls) == 1 and not client.answers


# 사용자 중단이나 조회 타임아웃을 그대로 돌려주면서 이미 받은 문제 관측을 파일에 저장하는지 확인한다.
@pytest.mark.parametrize("error", [KeyboardInterrupt(), TimeoutError("bounded network")])
def test_reading_flushes_partial_observations_on_interruption(tmp_path: Path, error: BaseException):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    client.failure = error
    with pytest.raises(type(error)):
        _run(client)

    # 예외 전파 이후 파일을 읽어 처음 생성된 문제 수와 실패 유형이 그대로 남았는지 검사한다.
    artifact = json.loads(
        next(tmp_path.glob("reading-*-workflow.json")).read_text(encoding="utf-8")
    )
    assert artifact["errorType"] == type(error).__name__
    assert artifact["observations"][0]["generatedQuestionCount"] == 1
    assert artifact["partial"] is True and not client.answers


# 계속 생성 중인 세트는 조회 한도에 도달하면 종료하고 초기 생성 요청을 반복하지 않는지 확인한다.
def test_reading_bounded_poll_never_retries_generation(tmp_path: Path):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    client.stall = True
    with pytest.raises(TimeoutError, match="POLL_BOUND"):
        _run(client, max_polls=2, max_seconds=60)
    assert [call["action"] for call in client.calls] == [
        "reading-start",
        "reading-status",
        "reading-status",
    ]


# 첫 응답이 부분 생성의 최종 상태라면 그대로 보고하고 추가 조회나 답안 제출로 진행하지 않는지 확인한다.
def test_reading_terminal_partial_is_preserved_not_resubmitted(tmp_path: Path):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    client.status = "PARTIAL"
    report = _run(client)
    assert report["status"] == "GENERATION_TERMINAL_NO_RETRY" and report["partial"] is True
    assert len(client.calls) == 1 and not client.answers


# 선택 어휘가 끝까지 비어 있어도 나머지 공개·채점 요건을 충족한 세트는 완료하는지 확인한다.
def test_reading_missing_optional_expressions_does_not_fail_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    original = client._questions

    # 기본 공개 문제에서 어휘만 비워 시험 대상 외 문제 구조는 유지한다.
    def without_expressions() -> list[dict[str, Any]]:
        return [{**question, "vocabularyCandidates": []} for question in original()]

    monkeypatch.setattr(client, "_questions", without_expressions)
    assert _run(client)["status"] == "COMPLETED"


# 날짜 값이 같아도 내부 생성 요청과 공개 학습일의 키가 각 응답에서 독립적으로 유지되는지 확인한다.
def test_internal_generation_date_is_not_public_learning_date(tmp_path: Path):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[0])
    report = _run(client, expected_learning_date="2026-09-19")
    snapshot = json.loads(
        Path(report["initialDatabaseSnapshot"]["privateArtifact"]).read_text(encoding="utf-8")
    )
    assert "learningDate" not in snapshot["generationRequestSnapshot"]
    assert snapshot["generationRequestSnapshot"]["generationDate"] == report["learningDate"]


# 내부 조회의 날짜 키 오류를 한 번 주입해 복구 테스트가 읽을 실패 체크포인트를 만든다.
def _date_bug_checkpoint(client: FakeReadingClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # 이전 날짜 키를 읽을 때 발생한 KeyError를 모의해 실행을 최초 조회에서 멈춘다.
    def old_date_contract(*args: Any, **kwargs: Any) -> None:
        raise KeyError("learningDate")

    with monkeypatch.context() as patch:
        patch.setattr(qa_campaign_reading, "_snapshot", old_date_contract)
        with pytest.raises(KeyError, match="learningDate"):
            _run(client, expected_learning_date="2026-09-19")


# 정확히 일치하는 미응답 세트만 이어서 제출하고 최초 오류 기록과 단일 생성 제한을 유지하는지 확인한다.
def test_explicit_resume_preserves_failure_and_never_restarts_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[1])
    _date_bug_checkpoint(client, monkeypatch)
    assert [call["action"] for call in client.calls] == ["reading-start"]

    # 먼저 실패를 남겨야 재개가 새 실행을 시작하지 않고 그 체크포인트를 사용하는지 확인할 수 있다.
    report = resume_reading(client, client.case, 91, sleep=lambda _: None, clock=lambda: 0)
    assert report["status"] == "COMPLETED" and "errorType" not in report

    # 완료 후에도 원래 실패 내용과 함께 같은 세트의 최종 상태를 각각 조회할 수 있어야 한다.
    checkpoint = json.loads(Path(report["originalFailureCheckpoint"]).read_text(encoding="utf-8"))
    assert checkpoint["status"] == "FAILED" and checkpoint["errorType"] == "KeyError"
    assert checkpoint["answers"] == []
    assert [call["action"] for call in client.calls].count("reading-start") == 1
    assert sum(call["allowProvider"] for call in client.calls) == 1
    assert len(client.answers) == 5
    assert report["priorObservations"][0]["errorType"] == "KeyError"
    with pytest.raises(ValueError, match="Only the diagnosed"):
        resume_reading(client, client.case, 91)


# 같은 세트에 이미 답안이 있으면 재개가 기존 제출을 반복하기 전에 멈추는지 확인한다.
def test_resume_refuses_existing_answer_instead_of_resubmitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[1])
    _date_bug_checkpoint(client, monkeypatch)
    client.answers[1] = ["A"]
    with pytest.raises(ValueError, match="SAME_UNANSWERED_SET"):
        resume_reading(client, client.case, 91)
    assert all(call["action"] != "reading-answer" for call in client.calls)


# 요청한 세트 ID가 진단 기록과 다르면 읽기·답안 요청을 추가하지 않고 거절하는지 확인한다.
def test_resume_wrong_set_id_has_no_http_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    client = FakeReadingClient(tmp_path, NEW_RUN_CASES[1])
    _date_bug_checkpoint(client, monkeypatch)
    with pytest.raises(ValueError, match="Only the diagnosed"):
        resume_reading(client, client.case, 92)
    assert len(client.calls) == 1

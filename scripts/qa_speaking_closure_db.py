"""Read-only, owner-fenced Speaking DB evidence for normal browser sessions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.qa_campaign_budget import atomic_json
from scripts.qa_campaign_integration import _owned_manifest, _qa_mysql_query


# 소유한 QA DB에서 지정 세션과 모드의 평가 근거를 읽고 보고서를 저장한다. 전사 본문은 포함하지 않고 지문만 사용한다.
def snapshot(campaign: Path, session_id: int, mode: str) -> dict:
    if type(session_id) is not int or session_id <= 0 or mode not in {"READ_ALOUD", "FREE"}:
        raise ValueError("Exact positive owned Speaking session and mode required")
    environment = campaign / "integration-environment"
    manifest = _owned_manifest(environment)
    private = json.loads((environment / "secrets.private.json").read_text(encoding="utf-8"))
    owner = (
        "s.id=" + str(session_id) + " AND s.user_id=3 AND u.id=s.user_id "
        "AND u.social_type='GOOGLE' AND u.public_id='TC-GA5T-4LRB'"
    )
    raw = _qa_mysql_query(
        manifest,
        private,
        "SELECT s.id,s.practice_mode,s.status,s.evaluation_status,"
        "s.completed_turns,s.total_duration_seconds "
        "FROM language_learning_speaking_session s JOIN user u ON " + owner + ";",
    )
    fields = raw.split("\t")
    if len(fields) != 6 or int(fields[0]) != session_id or fields[1] != mode:
        raise ValueError("Speaking session/Google owner mismatch")

    # 세션의 소유자와 모드가 맞는지 확인한 뒤 해당 세션의 턴과 전사 지문을 읽는다.
    turns_raw = _qa_mysql_query(
        manifest,
        private,
        "SELECT t.id,t.turn_index,t.status,t.recording_revision,t.duration_seconds,"
        "SHA2(t.transcript,256),t.failed_stage FROM language_learning_speaking_turn t "
        "JOIN language_learning_speaking_session s ON s.id=t.session_id JOIN user u ON "
        + owner
        + " WHERE t.session_id="
        + str(session_id)
        + " ORDER BY t.turn_index;",
    )
    turns = [
        dict(
            zip(
                (
                    "id",
                    "index",
                    "status",
                    "revision",
                    "durationSeconds",
                    "transcriptSha256",
                    "failedStage",
                ),
                row.split("\t"),
                strict=True,
            )
        )
        for row in turns_raw.splitlines()
        if row
    ]

    # 낭독 전용 문항 평가가 있을 때만 행을 읽고, 전 모드에 공통인 전체 세션 평가와 구분한다.
    evaluations_raw = (
        _qa_mysql_query(
            manifest,
            private,
            "SELECT e.problem_index,e.status,e.attempt_count,e.overall_score "
            "FROM language_learning_speaking_read_aloud_problem_evaluation e "
            "JOIN language_learning_speaking_session s ON s.id=e.session_id JOIN user u ON "
            + owner
            + " WHERE e.session_id="
            + str(session_id)
            + " ORDER BY e.problem_index;",
        )
        if mode == "READ_ALOUD"
        else ""
    )
    evaluations = [
        dict(
            zip(
                ("problemIndex", "status", "attemptCount", "overallScore"),
                row.split("\t"),
                strict=True,
            )
        )
        for row in evaluations_raw.splitlines()
        if row
    ]

    # 낭독 평가를 확인한 뒤 세션 전체의 평가 상태와 적격성, 세부 지표를 따로 읽는다.
    whole = _qa_mysql_query(
        manifest,
        private,
        "SELECT e.status,e.overall_score,e.evaluation_confidence,e.eligibility_json "
        "FROM language_learning_speaking_evaluation e "
        "JOIN language_learning_speaking_session s ON s.id=e.session_id JOIN user u ON "
        + owner
        + " WHERE e.session_id="
        + str(session_id)
        + " ORDER BY e.id;",
    )
    whole_rows = [line.split("\t", 3) for line in whole.splitlines() if line]
    whole_summary = [
        {"status": row[0], "score": row[1], "confidence": row[2], "eligibility": json.loads(row[3])}
        for row in whole_rows
    ]
    metric_raw = _qa_mysql_query(
        manifest,
        private,
        "SELECT m.metric_type,m.state,m.score,m.confidence,m.not_evaluable_reason "
        "FROM language_learning_speaking_evaluation_metric m "
        "JOIN language_learning_speaking_evaluation e ON e.id=m.evaluation_id "
        "JOIN language_learning_speaking_session s ON s.id=e.session_id JOIN user u ON "
        + owner
        + " WHERE e.session_id="
        + str(session_id)
        + " ORDER BY m.metric_type;",
    )
    metrics = [
        dict(
            zip(
                ("type", "state", "score", "confidence", "notEvaluableReason"),
                row.split("\t"),
                strict=True,
            )
        )
        for row in metric_raw.splitlines()
        if row
    ]

    # 모든 조회가 끝난 뒤 선택한 세션이 일관되게 참조된 내용을 하나의 출력 보고서에 묶는다.
    report = {
        "sessionId": session_id,
        "mode": mode,
        "status": fields[2],
        "evaluationStatus": fields[3],
        "completedTurns": int(fields[4]),
        "totalDurationSeconds": fields[5],
        "turns": turns,
        "perProblemEvaluations": evaluations,
        "wholeSessionEvaluations": whole_summary,
        "metricSummaries": metrics,
        "source": (
            "owned isolated MySQL, read-only; transcript values hashed; user3 normal Google auth"
        ),
    }
    atomic_json(campaign / "closure-20260920-v1" / f"speaking-session{session_id}-db.json", report)
    return report


# 명령행의 QA 캠페인과 세션·모드를 검증해 DB 근거를 저장하고 요약을 표준 출력으로 보낸다.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--mode", choices=("READ_ALOUD", "FREE"), required=True)
    args = parser.parse_args()
    report = snapshot(args.campaign.resolve(), args.session, args.mode)
    print(
        json.dumps(
            {
                "sessionId": report["sessionId"],
                "status": report["status"],
                "evaluationStatus": report["evaluationStatus"],
                "turns": len(report["turns"]),
                "perProblemEvaluations": report["perProblemEvaluations"],
                "wholeSessionEvaluations": report["wholeSessionEvaluations"],
            }
        )
    )


if __name__ == "__main__":
    main()

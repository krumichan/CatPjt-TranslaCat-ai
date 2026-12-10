"""Append one user-approved dollar-limit extension to the existing QA ledger.

This command performs no provider or database work. It never changes an
existing call or a non-dollar guard, and refuses an unfamiliar campaign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock

from scripts.qa_campaign_budget import CampaignLedger, atomic_json

CAMPAIGN_ID = "openai-speech-campaign-20260920"
NEW_NORMAL_ADMISSION_USD = 190.0
NEW_EXCLUSIVE_AUTHORIZATION_USD = 200.0


# 대상 QA 원장의 달러 한도만 기존 승인에 맞추고 원본 바이트와 변경 이벤트를 별도로 저장한다. 이미 수정됐거나 호출이 진행 중이면 오류를 낸다.
def amend(ledger_path: Path, revision_dir: Path) -> dict:
    ledger_path = ledger_path.resolve()
    revision_dir = revision_dir.resolve()
    if ledger_path.parent.name != CAMPAIGN_ID or ledger_path.name != "budget-ledger.json":
        raise ValueError("Unexpected campaign ledger")
    if revision_dir.exists():
        raise ValueError("Authorization revision already exists")

    # 예상한 경로와 새 보관 경로를 먼저 검사한다. 그 뒤 잠금 안에서 기존 한도와 원장 상태를 다시 읽어 다른 기록과 경쟁하지 않게 한다.
    with FileLock(str(ledger_path) + ".lock"):
        raw = ledger_path.read_bytes()
        state = json.loads(raw)
        if state["campaignId"] != CAMPAIGN_ID or state["limits"]["usd"] != 90.0:
            raise ValueError("Unexpected campaign identity or pre-approval dollar limit")
        if state["stoppedReason"] is not None:
            raise ValueError("A halted ledger requires a separate audited resume")
        if any(call["status"] == "STARTED" for call in state["calls"]):
            raise ValueError("Cannot amend while a provider call is in flight")
        total = CampaignLedger.totals(state)
        if total["usd"] >= NEW_NORMAL_ADMISSION_USD:
            raise ValueError("Current exposure already exceeds new admission")

        # 한도와 진행 중 호출을 확인한 뒤 원본을 먼저 보존한다. 이 바이트 지문을 변경 이벤트의 기준으로 기록한다.
        revision_dir.mkdir(parents=True, exist_ok=False)
        snapshot = revision_dir / "budget-ledger-before-authorization.json"
        snapshot.write_bytes(raw)
        event = {
            "at": datetime.now(UTC).isoformat(),
            "source": "user instruction adopting EXECUTION_SPEC (2).md on 2026-09-20",
            "campaignId": CAMPAIGN_ID,
            "oldNormalAdmissionUsd": 90.0,
            "newNormalAdmissionUsd": NEW_NORMAL_ADMISSION_USD,
            "newAuthorizationUsdExclusive": NEW_EXCLUSIVE_AUTHORIZATION_USD,
            "oldLedgerSha256": hashlib.sha256(raw).hexdigest(),
            "snapshot": str(snapshot),
            "exposureAtAmendmentUsd": total["usd"],
            "nonDollarLimitsUnchanged": True,
        }

        # 이전 원장을 보존한 뒤 달러 한도와 이벤트를 함께 기록하고, 같은 이벤트를 보관 폴더에도 남긴다.
        state["limits"] = {**state["limits"], "usd": NEW_NORMAL_ADMISSION_USD}
        state.setdefault("authorizationEvents", []).append(event)
        atomic_json(ledger_path, state)
        atomic_json(revision_dir / "authorization-event.json", event)
        return event


# 대상 QA 원장과 변경 보관 경로를 받아 한도 변경을 한 번 실행하고 변경한 캠페인과 금액을 출력한다.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--revision-dir", type=Path, required=True)
    args = parser.parse_args()
    event = amend(args.ledger, args.revision_dir)
    print(
        json.dumps(
            {
                "campaignId": event["campaignId"],
                "newNormalAdmissionUsd": event["newNormalAdmissionUsd"],
                "exposureAtAmendmentUsd": event["exposureAtAmendmentUsd"],
            }
        )
    )


if __name__ == "__main__":
    main()

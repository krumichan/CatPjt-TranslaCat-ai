"""One-shot level prerequisite fixture for the campaign-owned Google QA user.

This does not claim that the 20-question Level Test ran. It changes no auth
policy and refuses databases or accounts outside this isolated campaign.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import qa_campaign_integration as bootstrap


# 지정 격리 QA 사용자의 현재 선행 상태를 확인하고 브라우저 검증용 프로필만 한 번 준비한다. 실행 여부와 전후 상태를 파일로 남긴다.
def prepare(directory: Path, user_id: int) -> dict[str, object]:
    directory = directory.resolve()
    manifest = bootstrap._owned_manifest(directory)
    if manifest["campaign"] != "openai-speech-campaign-20260920":
        raise ValueError("Only this owned QA campaign is eligible")
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Explicit positive Google QA user ID required")
    artifact = directory / f"browser-onboarding-user-{user_id}.json"
    if artifact.exists():
        raise ValueError("One-shot fixture already applied")
    private = json.loads((directory / "secrets.private.json").read_text(encoding="utf-8"))

    # 캠페인과 연결 정보를 다시 지정하지 않고 동일한 소유 확인을 쓰는 QA DB 도우미로 쿼리를 전달한다.
    def query(sql: str) -> str:
        return bootstrap._qa_mysql_query(manifest, private, sql)

    before = query(
        "SELECT u.id,u.social_type,p.id,p.state,COALESCE(p.base_level_score,-1),"
        "s.origin_language,s.learning_language,"
        "(SELECT COUNT(*) FROM language_learning_practice_set x WHERE x.user_id=u.id),"
        "(SELECT COUNT(*) FROM language_learning_listening_daily_set x WHERE x.user_id=u.id) "
        "FROM user u JOIN language_learning_profile p ON p.user_id=u.id "
        "JOIN language_learning_user_setting s ON s.user_id=u.id "
        f"WHERE u.id={user_id};"
    ).split("\t")
    if before[:2] != [str(user_id), "GOOGLE"] or before[3:] != [
        "LEVEL_TEST_REQUIRED",
        "-1",
        "ko",
        "ja",
        "0",
        "0",
    ]:
        raise ValueError("Exact new Google QA account/prerequisites do not match")
    # The profile belongs to the just-authenticated user, not to the synthetic
    # LOCAL account whose earlier practice sets must remain untouched.
    rows = query(
        "START TRANSACTION; "
        "UPDATE language_learning_profile p JOIN user u ON u.id=p.user_id "
        "SET p.state='CALIBRATING',p.base_level_score=30,p.updated_at=NOW(6) "
        f"WHERE u.id={user_id} AND u.social_type='GOOGLE' AND p.id={before[2]} "
        "AND p.state='LEVEL_TEST_REQUIRED' AND p.base_level_score IS NULL; "
        "SELECT ROW_COUNT(); COMMIT;"
    ).splitlines()

    # 기대했던 원본 행 하나만 변경됐는지 확인한 뒤 변경 상태를 다시 읽어 검증한다.
    if rows != ["1"]:
        raise RuntimeError("Exact QA profile compare-and-set failed")
    after = query(
        "SELECT p.state,p.base_level_score FROM language_learning_profile p "
        f"WHERE p.user_id={user_id};"
    ).split("\t")
    if after != ["CALIBRATING", "30"]:
        raise RuntimeError("QA profile postcondition failed")

    # DB의 후조건을 확인한 뒤에만 선행 상태가 준비됐다는 파일을 남긴다.
    result: dict[str, object] = {
        "campaign": manifest["campaign"],
        "database": manifest["names"]["database"],
        "userId": user_id,
        "authType": "GOOGLE",
        "previousProfile": before[3:5],
        "fixtureProfile": after,
        "levelTestPerformed": False,
        "scope": "isolated QA profile prerequisite only; normal Google auth unchanged",
    }
    artifact.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--user-id", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.environment, args.user_id), ensure_ascii=False))

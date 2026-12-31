"""Content의 기술 실행 ID와 확정 사용량만 보관한다. 원문, 지문, 사용자 ID는 받지 않는다."""

import hashlib
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path


# 실행 ID 자체를 보관하지 않고 같은 전용 요청의 재전송만 식별한다.
def _reference(execution: str) -> str:
    return hashlib.sha256(execution.encode("ascii")).hexdigest()


class ExecutionJournal:
    """같은 호스트의 AI 워커가 공유하는 전용 파일에서 발송 권한을 한 번만 선점한다."""

    def __init__(self, path: str, clock: Callable[[], float] = time.time) -> None:
        """기동 시 경로와 쓰기 권한을 확인한다. DB 장애 시 메모리로 대체하지 않는다."""
        if not Path(path).is_absolute():
            raise ValueError("Expected absolute database path")
        self._path = path
        self._clock = clock
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS content_execution ("
                "id TEXT PRIMARY KEY, state TEXT NOT NULL, updated INTEGER NOT NULL, "
                "input_tokens INTEGER, output_tokens INTEGER)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS content_expiry ON content_execution(state, updated)"
            )

    # 외부 호출 중에는 DB 잠금을 잡지 않는다. 다중 프로세스도 같은 순서로 전이를 확인한다.
    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=1)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def claim(self, execution: str) -> bool:
        """인증된 요청 ID를 선점한다. 이미 접수한 ID는 종료 상태와 관계없이 거부한다."""
        with self._transaction() as db:
            return db.execute(
                "INSERT OR IGNORE INTO content_execution VALUES(?, 'queued', ?, NULL, NULL)",
                (_reference(execution), int(self._clock())),
            ).rowcount == 1

    def transition(self, execution: str, *, dispatch: bool) -> bool:
        """선점한 요청만 전이한다. 미수락은 공급자 함수를 호출하지 않은 소유자만 기록한다."""
        with self._transaction() as db:
            # 기한 만료가 pending 커밋과 겹쳐도 실제 호출 전이라면 0회로 확정한다.
            if not dispatch:
                return db.execute(
                    "UPDATE content_execution SET state='rejected',updated=? "
                    "WHERE id=? AND state IN ('queued','pending')",
                    (int(self._clock()), _reference(execution)),
                ).rowcount == 1

            return db.execute(
                "UPDATE content_execution SET state='pending',updated=? "
                "WHERE id=? AND state='queued'",
                (int(self._clock()), _reference(execution)),
            ).rowcount == 1

    def accept(self, execution: str, used: int, generated: int) -> None:
        """공급자의 실제 토큰 수가 확인된 실행만 확정한다. 이전 사용량을 덮어쓰지 않는다."""
        if any(type(n) is not int or not 0 <= n < 2**63 for n in (used, generated)):
            raise ValueError("Unknown usage")
        with self._transaction() as db:
            changed = db.execute(
                "UPDATE content_execution SET state='accepted',updated=?,"
                "input_tokens=?,output_tokens=? WHERE id=? AND state='pending'",
                (int(self._clock()), used, generated, _reference(execution)),
            ).rowcount
            if changed != 1:
                raise ValueError("Unexpected execution state")

    def lookup(self, execution: str) -> dict[str, str | int | None] | None:
        """조회로 모델을 실행하지 않는다. 불확실한 호출 수와 토큰 수는 null로 유지한다."""
        with self._transaction() as db:
            row = db.execute(
                "SELECT state,input_tokens,output_tokens FROM content_execution WHERE id=?",
                (_reference(execution),)
            ).fetchone()
        if not row or row[0] == "retired":
            return None
        state, used, generated = row
        if state == "queued":
            state = "pending"
        return {
            "executionId": execution,
            "acceptance": state,
            "inputTokens": 0 if state == "rejected" else used,
            "outputTokens": 0 if state == "rejected" else generated,
            "providerCalls": {"accepted": 1, "rejected": 0}.get(state),
        }

    def maintain(self) -> None:
        """기한을 넘긴 발송 전 요청만 미수락 처리한다. 발송 후 미결은 삭제하지 않는다."""
        now = int(self._clock())
        with self._transaction() as db:
            # 요청 기한 12초보다 긴 60초 뒤에 중단된 대기 건을 회수한다.
            db.execute(
                "UPDATE content_execution SET state='rejected',updated=? "
                "WHERE state='queued' AND updated<=?",
                (now, now - 60),
            )
            db.execute(
                "UPDATE content_execution SET state='retired',updated=0,"
                "input_tokens=NULL,output_tokens=NULL WHERE state IN ('accepted','rejected') "
                "AND updated<=?",
                (now - 7 * 86400,),
            )

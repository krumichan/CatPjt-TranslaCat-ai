"""호출 한 건의 내부 경과와 사용량만 집계한다. 입력·응답·인증·요청 ID는 받지 않는다."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Literal

Stage = Literal["cooldown", "pool", "sdk", "decode"]


# SDK 객체와 매핑 양쪽을 허용하고, 사용량 누락이 정상 응답을 실패로 바꾸지 않게 한다.
def _count(usage: object, key: str, detail: str = "") -> int:
    try:
        value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
        if detail:
            return _count(value, detail)
        return value if type(value) is int and 0 <= value <= 2**31 - 1 else -1
    except Exception:
        return -1


@dataclass
class CallTiming:
    """한 코루틴 안의 순차 구간을 누적한다. 구간이 끝나기 전 취소된 경우도 포함한다."""

    owner: object = field(default_factory=asyncio.current_task, repr=False)
    elapsed: dict[str, int] = field(default_factory=dict)
    sends: int = 0
    input_tokens: int = -1
    output_tokens: int = -1
    cached_tokens: int = -1
    reasoning_tokens: int = -1
    _phase: str = ""
    _started: int = 0

    def mark(self, stage: Stage | None = None) -> None:
        """직전 구간을 닫고 다음 구간을 시작한다. 인자 생략은 계측 구간 종료다."""
        now = perf_counter_ns()
        if self._phase:
            self.elapsed[self._phase] = self.elapsed.get(self._phase, 0) + now - self._started

        # SDK 진입 횟수는 공급자 서버의 실제 과금 횟수를 의미하지 않는다.
        self._phase = stage or ""
        self._started = now
        if stage == "sdk":
            self.sends += 1

    def record_usage(self, usage: object) -> None:
        """단일 응답의 카운터만 수용한다. 재시도나 누락은 합계를 추정하지 않는다."""
        if self.sends != 1:
            return
        self.input_tokens = _count(usage, "input_tokens")
        self.output_tokens = _count(usage, "output_tokens")
        self.cached_tokens = _count(usage, "input_tokens_details", "cached_tokens")
        self.reasoning_tokens = _count(usage, "output_tokens_details", "reasoning_tokens")

    def numbers(self) -> tuple[int, ...]:
        """구간별 마이크로초와 토큰 수를 고정 순서로 반환한다. 미상은 -1이다."""
        durations = tuple(
            self.elapsed.get(key, 0) // 1000 for key in ("cooldown", "pool", "sdk", "decode")
        )
        usage = (
            self.input_tokens, self.output_tokens, self.cached_tokens, self.reasoning_tokens,
        ) if self.sends == 1 else (-1, -1, -1, -1)
        return (*durations, self.sends, *usage)


_active: ContextVar[CallTiming | None] = ContextVar("call_timing", default=None)


@contextmanager
def collect_call_timing() -> Iterator[CallTiming]:
    """외부에서 요청한 범위만 측정하고 중첩·예외·취소 후 이전 호출의 상태로 복원한다."""
    timing = CallTiming()
    token = _active.set(timing)
    try:
        yield timing
    finally:
        _active.reset(token)
        timing.mark()


def current_timing() -> CallTiming | None:
    """독립 태스크에는 부모의 계측 객체가 전파돼도 값을 기록하지 않는다."""
    timing = _active.get()
    return timing if timing is not None and timing.owner is asyncio.current_task() else None

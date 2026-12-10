"""Offline shared-pool boundaries; these tests do not validate audio or language."""

import asyncio

import pytest

from app.ai.provider_pool import AiProviderPool
from app.common.idempotency import InMemoryIdempotencyStore


# 세 학습 기능이 공급자 풀을 공유할 때 한 기능의 취소·시간 초과·오류가 다른 작업이나 풀을 닫지 않는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["cancel", "timeout", "failure"])
async def test_one_mode_termination_does_not_cancel_peers_or_close_shared_pool(termination):
    entered = {mode: asyncio.Event() for mode in ("VOCABULARY", "LISTENING", "SPEAKING")}
    releases = {mode: asyncio.Event() for mode in entered}

    # 기능별 진입과 완료 시점을 테스트에서 독립적으로 제어할 공급자 대역을 준비한다.
    class Provider:
        ready = True
        closed = False

        # 해당 모드가 공급자에 진입했다고 알리고 해제 신호 뒤 모드 이름이나 시험 오류를 반환한다.
        async def call(self, type_name, data, schema=None):
            entered[type_name].set()
            await releases[type_name].wait()
            if type_name == "VOCABULARY" and termination == "failure":
                raise ValueError("invalid verifier structure")
            return type_name

        async def shutdown(self):
            self.closed = True

    provider = Provider()
    pool = AiProviderPool()
    pool.dock(name="fake", provider=provider, max_concurrency=3, cooldown_seconds=0)

    # 시간 초과 사례에서만 단어장 호출에 기한을 둘러, 다른 모드가 같은 취소 범위에 들어가지 않게 한다.
    async def invoke(mode):
        if mode == "VOCABULARY" and termination == "timeout":
            async with asyncio.timeout(0.02):
                return await pool.call(mode, "no private content")
        return await pool.call(mode, "no private content")

    # 세 모드가 진입한 뒤 하나만 종료시켜, 이미 실행 중인 나머지 두 작업이 영향을 받지 않는지 확인한다.
    tasks = {mode: asyncio.create_task(invoke(mode)) for mode in entered}
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 1)
        if termination == "cancel":
            tasks["VOCABULARY"].cancel()
        elif termination == "failure":
            releases["VOCABULARY"].set()
        expected = {
            "cancel": asyncio.CancelledError,
            "timeout": TimeoutError,
            "failure": ValueError,
        }
        with pytest.raises(expected[termination]):
            await tasks["VOCABULARY"]
        assert not provider.closed
        assert not tasks["LISTENING"].done()
        assert not tasks["SPEAKING"].done()

        # 공급자와 동료 작업이 유지되는지 먼저 확인한 뒤, 실제로 완료하고 이후 호출도 받을 수 있는지 대조한다.
        releases["LISTENING"].set()
        releases["SPEAKING"].set()
        assert await tasks["LISTENING"] == "LISTENING"
        assert await tasks["SPEAKING"] == "SPEAKING"
        # The cancelled slot released its semaphore; the same pool remains usable.
        assert await asyncio.wait_for(pool.call("LISTENING", "next request"), 1) == "LISTENING"
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


# 동일 키의 첫 호출이 취소되면 대기 호출이 실행될 수 있고, 그 성공 값만 캐시에 저장되는지 확인한다.
@pytest.mark.asyncio
async def test_cancelled_idempotency_leader_does_not_cache_failure_or_cancel_waiter():
    store = InMemoryIdempotencyStore[str]()
    entered = asyncio.Event()

    # 첫 호출의 진입을 알린 뒤 대기 상태를 유지해 뒤따르는 호출을 순서대로 붙일 수 있게 한다.
    async def cancelled_operation():
        entered.set()
        await asyncio.Event().wait()
        return "unreachable"

    async def subsequent_operation():
        return "completed"

    # 첫 호출이 키를 선점한 뒤 대기자를 시작하고 첫 호출만 취소한다.
    leader = asyncio.create_task(store.execute("session:request", cancelled_operation))
    await entered.wait()
    waiter = asyncio.create_task(store.execute("session:request", subsequent_operation))
    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader

    # 첫 호출의 취소를 관측한 뒤 대기자의 새 결과와 캐시 값을 확인한다.
    assert await asyncio.wait_for(waiter, 1) == ("completed", False)
    assert store.get("session:request") == "completed"

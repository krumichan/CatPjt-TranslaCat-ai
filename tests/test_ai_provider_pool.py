import asyncio

from app.ai.provider_pool import AiProviderPool


class _TransientError(RuntimeError):
    status_code = 429


class _FakeProvider:
    # 공급자 이름과 준비 상태를 설정하고 일시 오류 여부와 실행 횟수를 보관한다.
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.name = name
        self.fail = fail
        self.calls = 0
        self.ready = True

    # 실행을 기록하고 설정에 따라 모의 일시 오류 또는 공급자 이름을 반환한다.
    async def call(self, type_name: str, data: str, schema=None):
        self.calls += 1
        if self.fail:
            raise _TransientError("busy")
        return {"provider": self.name}

    # 시험에서 어떤 제공자가 선택됐는지 식별할 고정 모델 이름을 반환한다.
    def model_name_for(self, type_name: str) -> str:
        return f"{self.name}-model"


# 첫 공급자의 429는 다음 공급자로 한 번 넘어가며 그 결과를 반환하는지 확인한다.
def test_transient_failure_falls_through_to_next_docked_provider():
    # 실패 대역을 먼저 연결하고 두 번째 성공 대역으로 요청이 진행되는지 검사한다.
    async def run():
        first = _FakeProvider("first", fail=True)
        second = _FakeProvider("second")
        pool = AiProviderPool()
        pool.dock(name="first", provider=first, max_concurrency=1, cooldown_seconds=10)
        pool.dock(name="second", provider=second, max_concurrency=1, cooldown_seconds=10)

        result = await pool.call(type_name="TEST", data="hello")

        assert result == {"provider": "second"}
        assert first.calls == 1
        assert second.calls == 1

    asyncio.run(run())


# 입력 스키마 오류와 같은 상시 실패는 두 번째 공급자에 위임하지 않고 호출자에게 전달되는지 확인한다.
def test_non_transient_failure_is_not_hidden_by_fallback():
    class _BadRequestProvider(_FakeProvider):
        # 다음 제공자로 넘기면 안 되는 스키마 오류를 발생시킨다.
        async def call(self, type_name: str, data: str, schema=None):
            self.calls += 1
            raise ValueError("bad schema")

    # 상시 실패 대역의 예외를 관측하고 두 번째 대역의 호출 수가 그대로인지 검사한다.
    async def run():
        first = _BadRequestProvider("first")
        second = _FakeProvider("second")
        pool = AiProviderPool()
        pool.dock(name="first", provider=first, max_concurrency=1, cooldown_seconds=10)
        pool.dock(name="second", provider=second, max_concurrency=1, cooldown_seconds=10)

        try:
            await pool.call(type_name="TEST", data="hello")
        except ValueError as exc:
            assert str(exc) == "bad schema"
        else:
            raise AssertionError("ValueError was expected")
        assert second.calls == 0

    asyncio.run(run())

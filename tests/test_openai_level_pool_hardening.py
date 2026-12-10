import asyncio
import time

from app.ai.provider_pool import AiProviderPool
from app.ai.providers.openai.schema import normalize_openai_response_schema


# 한정된 문자열 패턴의 OpenAI 표현을 열거형으로 바꾸는지, nullable 응답의 문자열 분기를 꺼내 확인한다.
def test_openai_schema_turns_small_patterns_into_enums():
    normalized = normalize_openai_response_schema(
        {
            "type": "object",
            "properties": {
                "generationPlanId": {
                    "anyOf": [
                        {"type": "string", "pattern": "^[AB]$"},
                        {"type": "null"},
                    ]
                }
            },
        }
    )

    branch = normalized["properties"]["generationPlanId"]["anyOf"][0]
    assert branch == {"type": "string", "enum": ["A", "B"]}


# 일시적으로만 쉬는 유일한 공급자가 짧은 시간 안에 돌아오면 호출을 거절하지 않고 이어서 실행하는지 검증한다.
def test_pool_waits_for_short_cooldown_instead_of_immediate_503():
    class Provider:
        ready = True

        async def call(self, type_name: str, data: str, schema=None):
            return "ok"

    # 대역 슬롯을 짧게 쉬게 한 뒤 풀 호출의 결과와 기다린 시간을 확인한다.
    async def run():
        pool = AiProviderPool()
        pool.dock(name="openai", provider=Provider(), max_concurrency=1, cooldown_seconds=0.01)
        pool._slots[0].activate_cooldown(0.01)

        # 대기 상태를 먼저 만든 뒤, 실제 호출 경계부터 걸린 시간을 잰다.
        started = time.monotonic()
        assert await pool.call(type_name="TEST", data="hello") == "ok"
        assert time.monotonic() - started >= 0.005

    asyncio.run(run())

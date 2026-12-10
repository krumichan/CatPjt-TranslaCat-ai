import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai.model_policy import AiModelTier
from app.core.config import settings
from scripts.novel_live_verification import (
    LIMITS,
    BudgetedExplicitProvider,
    fixed_corpus,
    provider_slot,
)
from scripts.qa_campaign_budget import CampaignBudgetExceeded, CampaignLedger


def _command():
    return {
        "tier": AiModelTier.LUNA,
        "max_output_tokens": 8192,
        "reasoning_effort": "none",
        "instructions": "synthetic",
        "messages": [{"role": "user", "content": "synthetic"}],
    }


# 공급자 타임아웃으로 실제 사용량을 받지 못하면 재시작 후에도 기존 비용 예약을 전부 유지하는지 검증한다.
@pytest.mark.asyncio
async def test_budget_failure_keeps_full_reservation_across_restart(tmp_path, monkeypatch):
    # 준비
    monkeypatch.setattr(settings, "AI_TEXT_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_MODEL_LUNA", "gpt-5.6-luna")
    path = tmp_path / "ledger.json"
    ledger = CampaignLedger(path, "novel-test", limits=LIMITS)
    upstream = SimpleNamespace(execute_explicit=AsyncMock(side_effect=TimeoutError))
    provider = BudgetedExplicitProvider(upstream, ledger, slot_root=tmp_path)

    # 실행
    with pytest.raises(TimeoutError):
        await provider.execute_explicit(**_command())

    # 실패 직후 원장을 다시 열어 이전 프로세스가 메모리에 갖고 있던 값에 기대지 않고 예약을 복원하는지 본다.
    resumed = CampaignLedger(path, "novel-test", limits=LIMITS)

    # 검증
    result = resumed.snapshot()
    assert result["totalsIncludingReserved"]["starts"] == 1
    assert result["totalsIncludingReserved"]["usd"] > 0.03
    assert result["calls"][0]["accounted"] is None
    assert result["calls"][0]["status"] == "FAILED"


# 남은 예산으로 예약할 수 없으면 공급자 실행과 원장에 새 호출을 기록하기 전에 거절하는지 검증한다.
@pytest.mark.asyncio
async def test_budget_rejects_over_limit_before_paid_call(tmp_path, monkeypatch):
    # 준비
    monkeypatch.setattr(settings, "AI_TEXT_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_MODEL_LUNA", "gpt-5.6-luna")
    ledger = CampaignLedger(tmp_path / "ledger.json", "novel-test", limits={**LIMITS, "usd": 0.001})
    upstream = SimpleNamespace(execute_explicit=AsyncMock())

    # 실행 / 검증
    with pytest.raises(CampaignBudgetExceeded, match="RESERVATION_DENIED_USD"):
        await BudgetedExplicitProvider(upstream, ledger, slot_root=tmp_path).execute_explicit(
            **_command()
        )
    upstream.execute_explicit.assert_not_awaited()
    assert len(ledger.snapshot()["calls"]) == 0


# 지원하지 않는 공급자와 단가를 알 수 없는 모델을 각각 거절하고, 어느 경우에도 공급자를 호출하지 않는지 검증한다.
@pytest.mark.asyncio
async def test_only_openai_provider_and_priced_models_are_allowed(tmp_path, monkeypatch):
    # 준비
    ledger = CampaignLedger(tmp_path / "ledger.json", "novel-test", limits=LIMITS)
    upstream = SimpleNamespace(execute_explicit=AsyncMock())
    provider = BudgetedExplicitProvider(upstream, ledger, slot_root=tmp_path)
    monkeypatch.setattr(settings, "AI_TEXT_PROVIDER", "gemini")

    # 실행 / 검증
    with pytest.raises(CampaignBudgetExceeded, match="OPENAI_ONLY_REQUIRED"):
        await provider.execute_explicit(**_command())

    # 지원 공급자로 바꾼 뒤 모델 단가를 확인하는 두 번째 경계를 따로 통과시킨다.
    monkeypatch.setattr(settings, "AI_TEXT_PROVIDER", "openai")
    monkeypatch.setattr(settings, "OPENAI_MODEL_LUNA", "unpriced-model")
    with pytest.raises(CampaignBudgetExceeded, match="UNPRICED_MODEL"):
        await provider.execute_explicit(**_command())
    upstream.execute_explicit.assert_not_awaited()


# 하나의 파일 슬롯 디렉터리를 공유하는 여섯 작업이 동시에 두 개까지만 진입하는지 확인한다.
@pytest.mark.asyncio
async def test_global_file_slots_limit_parallel_calls(tmp_path):
    # 준비
    active = maximum = 0

    # 슬롯 안에서 대기하는 동안만 동시 실행 수를 세어, 대기열에 있는 작업과 구별한다.
    async def work():
        nonlocal active, maximum
        async with provider_slot(tmp_path):
            active += 1
            maximum = max(active, maximum)
            await asyncio.sleep(0.03)
            active -= 1

    # 실행
    await asyncio.gather(*(work() for _ in range(6)))

    # 검증
    assert maximum == 2


# 고정 실험 말뭉치의 네 길이 구간, 구간 내 항목 ID 유일성과 전체 실행 예산의 기준값을 확인한다.
def test_fixed_corpus_contains_long_cases_and_stable_unique_ids():
    # 실행
    corpus = fixed_corpus()

    # 검증
    assert [case["targetCharacters"] for case in corpus["cases"]] == [500, 2000, 5000, 10000]
    for case in corpus["cases"]:
        assert case["characters"] >= case["targetCharacters"]
        assert len({item["id"] for item in case["items"]}) == len(case["items"])
    assert LIMITS["starts"] == 200
    assert LIMITS["usd"] == 10

import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts.qa_campaign_budget import (
    LIMITS,
    BudgetedTextProvider,
    CampaignBudgetExceeded,
    CampaignLedger,
    Reservation,
    _text_cost_reservation,
)


# Windows 공유 충돌이 한 번 발생하면 체크포인트 파일 교체만 다시 시도하고 최종 상태를 잃지 않는지 확인한다.
def test_budget_checkpoint_retries_transient_windows_sharing_violation(tmp_path, monkeypatch):
    from scripts import qa_campaign_budget as budget

    path = tmp_path / "budget-ledger.json"
    budget.atomic_json(path, {"calls": [1]})
    original = budget.os.replace
    starts = 0

    # 첫 파일 교체만 Windows 공유 오류를 흉내 낸다. 다음에는 원래 교체 함수로 실제 파일을 저장한다.
    def sharing_once(source, destination):
        nonlocal starts
        starts += 1
        if starts == 1:
            raise PermissionError(5, "temporary sharing violation")
        return original(source, destination)

    # 기존 파일을 만든 뒤 교체 오류를 주입해야 실제 체크포인트 갱신 경로를 검증할 수 있다.
    monkeypatch.setattr(budget.os, "replace", sharing_once)
    budget.atomic_json(path, {"calls": [1, 2]})
    assert starts == 2
    assert json.loads(path.read_text(encoding="utf-8"))["calls"] == [1, 2]


# 모델 등급별 예약 비용을 각 테스트 정책으로 계산하고 비용 정보가 없는 모델은 사전 거부하는지 확인한다.
def test_sol_reservation_uses_its_own_conservative_price_not_small_model_price():
    assert _text_cost_reservation("gpt-5.6-sol", 1_000_000, 1_000_000) == 30
    assert _text_cost_reservation("gpt-5.6-luna", 1_000_000, 1_000_000) == 5
    with pytest.raises(CampaignBudgetExceeded, match="UNPRICED_MODEL"):
        _text_cost_reservation("unknown", 1, 1)


# 실제 사용량을 확인할 수 없는 실패의 예약분을 파일에 유지하고 재시작 후에도 같은 예산에서 차감하는지 확인한다.
def test_reservation_survives_restart_and_unknown_usage(tmp_path):
    path = tmp_path / "budget-ledger.json"
    first = CampaignLedger(path, "fixed")
    n = first.reserve("text", "model", Reservation(10, 20, usd=19.9))
    first.finish(n, status="FAILED", elapsed=1, failure="CancelledError")

    # 실패를 저장한 뒤 새 원장을 열어 메모리 상태 없이 예약 금액을 복구하는지 확인한다.
    second = CampaignLedger(path, "fixed")
    assert second.snapshot()["totalsIncludingReserved"]["usd"] == 19.9
    with pytest.raises(CampaignBudgetExceeded):
        second.reserve("text", "model", Reservation(usd=0.2))
    assert len(second.snapshot()["calls"]) == 1


# 자원 한도에 따른 거부 사유를 저장해 병렬·재시작 인스턴스도 이후 실행을 거부하고 거부 요청 자체는 예약하지 않는지 확인한다.
@pytest.mark.parametrize("resource", list(Reservation.__dataclass_fields__))
def test_reservation_denial_stops_all_tasks_and_survives_restart(tmp_path, resource):
    path = tmp_path / "ledger.json"
    ledger = CampaignLedger(path, "fixed")
    concurrent_ledger = CampaignLedger(path, "fixed")
    attempt = ledger.reserve("unknown-audio", "fake", Reservation(**{resource: LIMITS[resource]}))
    ledger.finish(attempt, status="FAILED", elapsed=0, failure="SyntheticUnknownUsage")

    # 이전 예약이 한도를 채운 상태를 저장해 두고 거부가 원장에 새 호출을 추가하지 않는지 비교한다.
    before = ledger.snapshot()
    reason = "RESERVATION_DENIED_" + resource.upper()
    with pytest.raises(CampaignBudgetExceeded, match=reason):
        ledger.reserve("too-expensive", "fake", Reservation(**{resource: 1}))
    after = ledger.snapshot()
    assert after["stoppedReason"] == reason
    assert after["calls"] == before["calls"]
    assert after["totalsIncludingReserved"] == before["totalsIncludingReserved"]

    # 먼저 열린 다른 인스턴스와 새 인스턴스 모두 저장된 거부 사유를 적용해야 한다.
    for instance in (ledger, concurrent_ledger, CampaignLedger(path, "fixed")):
        with pytest.raises(CampaignBudgetExceeded, match=reason):
            instance.reserve("otherwise-free-followup", "fake", Reservation())
    assert len(ledger.snapshot()["calls"]) == 1


# 요청 시작 횟수가 한도에 닿으면 거부 사유를 저장하되 거부한 요청은 시작 횟수에 더하지 않는지 확인한다.
def test_start_limit_denial_is_durable_without_counting_rejected_start(tmp_path, monkeypatch):
    from scripts import qa_campaign_budget as budget

    # Exercise the exact boundary cheaply; the production constant remains 600.
    monkeypatch.setattr(budget, "LIMITS", {**LIMITS, "starts": 1})
    path = tmp_path / "ledger.json"
    ledger = CampaignLedger(path, "fixed")
    attempt = ledger.reserve("first", "fake", Reservation())
    ledger.finish(attempt, status="COMPLETED", elapsed=0, accounted=Reservation())
    with pytest.raises(CampaignBudgetExceeded, match="APPLICATION_START_LIMIT"):
        ledger.reserve("denied", "fake", Reservation())
    assert ledger.snapshot()["stoppedReason"] == "APPLICATION_START_LIMIT"
    with pytest.raises(CampaignBudgetExceeded, match="APPLICATION_START_LIMIT"):
        CampaignLedger(path, "fixed").reserve("after-restart", "fake", Reservation())
    assert len(ledger.snapshot()["calls"]) == 1


# 이미 실행한 요청은 실제 사용량으로 정산하되, 늦은 정산이 이전 거부 사유를 덮거나 새 호출을 허용하지 않는지 확인한다.
@pytest.mark.parametrize("settled_usd", [0.1, 20.1])
def test_late_usage_settlement_neither_reopens_nor_overwrites_denial(tmp_path, settled_usd):
    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    active = ledger.reserve("in-flight", "fake", Reservation(usd=19.9))
    with pytest.raises(CampaignBudgetExceeded, match="RESERVATION_DENIED_USD"):
        ledger.reserve("too-expensive", "fake", Reservation(usd=0.2))

    # 첫 거부보다 늦게 끝난 호출을 정산해, 사용량 수정과 실행 허용 상태가 독립적인지 확인한다.
    ledger.finish(active, status="COMPLETED", elapsed=1, accounted=Reservation(usd=settled_usd))
    state = ledger.snapshot()
    assert state["stoppedReason"] == "RESERVATION_DENIED_USD"
    assert state["totalsIncludingReserved"]["usd"] == settled_usd
    with pytest.raises(CampaignBudgetExceeded, match="RESERVATION_DENIED_USD"):
        ledger.reserve("cheap-followup", "fake", Reservation())
    assert len(ledger.snapshot()["calls"]) == 1


# 음성 합성 예약의 비용 거부가 공통 원장에 남아 이후 텍스트 호출도 제공자나 음성 영수증을 만들기 전에 막는지 확인한다.
@pytest.mark.asyncio
async def test_tts_reservation_denial_blocks_otherwise_affordable_text_provider(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock

    from app.core.config import settings
    from scripts.qa_campaign_audio_budget import GEMINI_TTS_MODEL, BudgetedSpeechProvider

    monkeypatch.setattr(settings, "AI_TEXT_PROVIDER", "openai")
    monkeypatch.setattr(settings, "GEMINI_MODEL_TTS", GEMINI_TTS_MODEL)
    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    attempt = ledger.reserve("previous-unknown", "fake", Reservation(usd=19.9))
    ledger.finish(attempt, status="FAILED", elapsed=0, failure="SyntheticUnknownUsage")
    generated = AsyncMock()
    models = SimpleNamespace(
        generate_content=generated,
        _api_client=SimpleNamespace(_http_options=SimpleNamespace(retry_options=None)),
    )
    speech = SimpleNamespace(
        client=SimpleNamespace(aio=SimpleNamespace(models=models)), synthesize_speech=AsyncMock()
    )

    # 합성 예약을 먼저 거절시켜 같은 원장을 쓰는 독립 텍스트 호출도 차단되는지 확인한다.
    with pytest.raises(CampaignBudgetExceeded, match="RESERVATION_DENIED_USD"):
        await BudgetedSpeechProvider(speech, ledger, phase="offline").synthesize_speech(
            text="synthetic", voice="Kore", language="en", speed="NORMAL"
        )
    text = SimpleNamespace(call_with_metadata=AsyncMock())
    with pytest.raises(CampaignBudgetExceeded, match="RESERVATION_DENIED_USD"):
        await BudgetedTextProvider(text, ledger, phase="offline").call(
            "LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic"
        )

    # 호출 거절 외에도 실제 합성 경로가 시작되거나 영수증이 생성되지 않았는지 확인한다.
    speech.synthesize_speech.assert_not_called()
    generated.assert_not_called()
    text.call_with_metadata.assert_not_called()
    assert len(ledger.snapshot()["calls"]) == 1
    assert not (tmp_path / "audio-budget-receipts").exists()


# 성공한 요청의 예약을 실제 사용량으로 정산한 뒤 초과 사용이 있으면 후속 호출을 차단하는지 확인한다.
def test_success_settles_and_overage_stops(tmp_path):
    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    n = ledger.reserve("text", "model", Reservation(100, 200, usd=0.5))
    ledger.finish(n, status="COMPLETED", elapsed=1, accounted=Reservation(10, 20, usd=0.1))

    # 첫 요청의 정산 뒤 두 번째 요청이 예약 사용량을 넘기도록 해 후속 거부를 검사한다.
    n = ledger.reserve("text", "model", Reservation(10, 20, usd=0.1))
    ledger.finish(n, status="COMPLETED", elapsed=1, accounted=Reservation(11, 20, usd=0.1))
    with pytest.raises(CampaignBudgetExceeded, match="USAGE_EXCEEDED"):
        ledger.reserve("text", "model", Reservation())


# QA 호출 제한 시간이 지나면 사용량 미확정 실패를 저장하고 같은 실행에서 두 번째 공급자 호출을 막는지 확인한다.
@pytest.mark.asyncio
async def test_wrapper_timeout_flushes_without_second_start(tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "AI_TEXT_PROVIDER", "openai")
    calls = []

    async def call_with_metadata(**kwargs):
        calls.append(kwargs)
        await asyncio.Event().wait()

    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    provider = BudgetedTextProvider(
        SimpleNamespace(call_with_metadata=call_with_metadata),
        ledger,
        phase="test",
        call_seconds=0.005,
    )
    with pytest.raises(TimeoutError):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "safe synthetic")

    # 시간 초과가 반환된 뒤 원장을 읽어 미확정 예약과 실행별 중단 사유를 확인한다.
    state = ledger.snapshot()
    assert len(calls) == 1
    assert state["calls"][0]["status"] == "FAILED"
    assert state["calls"][0]["failureType"] == "TimeoutError"
    assert state["calls"][0]["usageStatus"] == "UNKNOWN_RESERVED"
    assert state["stoppedReason"] is None
    assert ledger.run_stop_reason == "QA_CALL_TIMEOUT"
    with pytest.raises(CampaignBudgetExceeded, match="QA_CALL_TIMEOUT"):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "safe synthetic")
    assert len(calls) == 1


# 기존 비용 기록에 다른 캠페인 식별자로 연결하는 시도를 거부하는지 확인한다.
def test_campaign_identity_cannot_change(tmp_path):
    path = tmp_path / "ledger.json"
    CampaignLedger(path, "fixed")
    with pytest.raises(ValueError, match="identity"):
        CampaignLedger(path, "other")


# 예약하기 전에 전체 기한이 끝나면 공급자 실행 기록 없이 중단 사유를 저장하는지 확인한다.
@pytest.mark.asyncio
async def test_expired_before_reservation_never_starts_provider(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    upstream = SimpleNamespace(call_with_metadata=AsyncMock())
    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    monkeypatch.setattr(ledger, "remaining_seconds", lambda: 0)
    provider = BudgetedTextProvider(upstream, ledger, phase="test")
    with pytest.raises(CampaignBudgetExceeded, match="CAMPAIGN_DEADLINE"):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")

    # 기한 검사에서 끝난 요청이 공급자 진입이나 예약 기록을 만들지 않았는지 확인한다.
    upstream.call_with_metadata.assert_not_called()
    assert ledger.snapshot()["calls"] == []
    assert ledger.snapshot()["stoppedReason"] == "CAMPAIGN_DEADLINE"


# 예약 경계에서 기한이 지나면 실제 제공자를 부르지 않고 이미 확보한 예약분을 미확정 사용량으로 남기는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", [[1, 0], [1, 1, 0]])
async def test_expiry_during_reservation_or_context_entry_keeps_unknown_charge_without_start(
    tmp_path, monkeypatch, remaining
):
    from unittest.mock import AsyncMock, Mock

    upstream = SimpleNamespace(call_with_metadata=AsyncMock())
    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    monkeypatch.setattr(ledger, "remaining_seconds", Mock(side_effect=remaining))
    provider = BudgetedTextProvider(upstream, ledger, phase="test")
    with pytest.raises(CampaignBudgetExceeded, match="CAMPAIGN_DEADLINE"):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")

    # 예약 경계에 진입한 경우에는 공급자 실행 없이도 확보한 금액을 보수적으로 유지한다.
    upstream.call_with_metadata.assert_not_called()
    calls = ledger.snapshot()["calls"]
    assert len(calls) == 1
    assert calls[0]["status"] == "FAILED"
    assert calls[0].get("accounted") is None
    assert calls[0]["usageStatus"] == "UNKNOWN_RESERVED"


# 공급자가 시간 초과 취소를 받고도 성공을 반환하는 경우를 실패로 기록한다. 새 승인 실행은 남은 예산을 그대로 읽는지 확인한다.
@pytest.mark.asyncio
async def test_swallowed_timeout_is_failure_and_halts_only_current_run(tmp_path):
    calls = []

    # QA 타이머의 취소를 받은 뒤 정상 결과처럼 반환하는 공급자를 모의한다.
    async def ignores_cancel(**kwargs):
        calls.append(kwargs)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return SimpleNamespace(data={}, input_tokens=1, output_tokens=1)

    path = tmp_path / "ledger.json"
    ledger = CampaignLedger(path, "fixed")
    upstream = SimpleNamespace(call_with_metadata=ignores_cancel)
    provider = BudgetedTextProvider(upstream, ledger, phase="test", call_seconds=0.005)
    with pytest.raises(TimeoutError):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")

    # 모의 공급자의 반환값 대신 타임아웃이 원장에 기록되는지 검사한다.
    state = ledger.snapshot()
    assert state["calls"][0]["status"] == "FAILED"
    assert state["calls"][0]["failureType"] == "TimeoutError"
    assert state["calls"][0]["usageStatus"] == "UNKNOWN_RESERVED"
    assert state["stoppedReason"] is None
    with pytest.raises(CampaignBudgetExceeded, match="QA_CALL_TIMEOUT"):
        await BudgetedTextProvider(upstream, ledger, phase="same-run").call(
            "LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic"
        )
    assert len(calls) == 1

    # 같은 실행의 차단을 확인한 뒤 새 원장을 열어 차단 사유와 미확정 예약의 수명이 다른지 검사한다.
    next_authorized_run = CampaignLedger(path, "fixed")
    assert next_authorized_run.run_stop_reason is None
    assert (
        next_authorized_run.snapshot()["totalsIncludingReserved"]
        == state["totalsIncludingReserved"]
    )


# 공급자가 취소를 삼켜도 호출자 취소 상태와 미확정 예약분을 유지하고 현재 실행의 후속 요청을 막는지 확인한다.
@pytest.mark.asyncio
async def test_swallowed_external_cancellation_stays_cancelled_and_blocks_followup(tmp_path):
    started = asyncio.Event()
    calls = []

    # 외부에서 취소한 뒤 성공처럼 반환해 상위에서 취소 상태를 계속 보존하는지 확인하게 한다.
    async def ignores_cancel(**kwargs):
        calls.append(kwargs)
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return SimpleNamespace(data={}, input_tokens=1, output_tokens=1)

    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    provider = BudgetedTextProvider(
        SimpleNamespace(call_with_metadata=ignores_cancel), ledger, phase="test"
    )
    task = asyncio.create_task(provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic"))

    # 공급자 진입을 기다린 뒤 취소해야 요청 시작 전 거부와 구별되는 경로를 검사할 수 있다.
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # 호출이 취소로 끝난 뒤 원장의 미확정 예약과 후속 호출 차단을 함께 확인한다.
    state = ledger.snapshot()
    assert state["calls"][0]["status"] == "CANCELLED"
    assert state["calls"][0]["usageStatus"] == "UNKNOWN_RESERVED"
    assert state["stoppedReason"] is None
    with pytest.raises(CampaignBudgetExceeded, match="QA_EXECUTION_INTERRUPTED"):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")
    assert len(calls) == 1


# 공급자 자체의 시간 초과 이후에는 QA 전체 중단 사유를 추가하지 않고 기존 정책의 다음 호출이 가능한지 확인한다.
@pytest.mark.asyncio
async def test_intrinsic_provider_timeout_does_not_change_existing_retry_policy(tmp_path):
    from unittest.mock import AsyncMock

    call = AsyncMock(
        side_effect=[TimeoutError(), SimpleNamespace(data={}, input_tokens=1, output_tokens=1)]
    )
    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed")
    provider = BudgetedTextProvider(SimpleNamespace(call_with_metadata=call), ledger, phase="test")
    with pytest.raises(TimeoutError):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")

    # 공급자 자체의 실패를 관측한 뒤 같은 실행에서 두 번째 호출이 가능한지 확인한다.
    assert ledger.run_stop_reason is None
    assert await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic") == {}
    assert call.call_count == 2


# 요청별 취소 정책을 선택해도 QA 자체의 시간 초과는 현재 실행 전체를 중단하는지 확인한다.
@pytest.mark.asyncio
async def test_request_scoped_opt_in_still_halts_on_qa_own_timeout(tmp_path):
    starts = []

    async def call_with_metadata(**kwargs):
        starts.append(kwargs)
        await asyncio.Event().wait()

    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed", stop_on_caller_cancel=False)
    provider = BudgetedTextProvider(
        SimpleNamespace(call_with_metadata=call_with_metadata),
        ledger,
        phase="test",
        call_seconds=0.005,
    )
    with pytest.raises(TimeoutError):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")

    # 자체 타이머가 발동한 이후에 후속 요청을 보내 공급자 시작 횟수가 더 늘지 않는지 확인한다.
    assert ledger.run_stop_reason == "QA_CALL_TIMEOUT"
    with pytest.raises(CampaignBudgetExceeded, match="QA_CALL_TIMEOUT"):
        await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")
    assert len(starts) == 1


# 취소가 남은 태스크는 공급자를 못 부르지만 독립 태스크의 요청은 같은 원장에서 실행되는지 확인한다.
@pytest.mark.asyncio
async def test_request_scoped_opt_in_rejects_still_cancelled_task_only(tmp_path):
    from unittest.mock import AsyncMock

    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed", stop_on_caller_cancel=False)
    call = AsyncMock(return_value=SimpleNamespace(data={}, input_tokens=1, output_tokens=1))
    provider = BudgetedTextProvider(SimpleNamespace(call_with_metadata=call), ledger, phase="test")

    # 실행 요청 전에 현재 태스크를 취소해 취소 신호가 남은 호출에서 예산과 공급자 진입을 검사한다.
    async def cancelled_caller():
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        with pytest.raises(asyncio.CancelledError):
            await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic")

    await asyncio.create_task(cancelled_caller())
    call.assert_not_called()
    assert ledger.snapshot()["calls"] == []
    assert ledger.run_stop_reason is None

    # 취소된 호출이 원장을 건드리지 않은 것을 확인한 뒤 독립 요청의 실행을 검사한다.
    assert await provider.call("LANGUAGE_LEARNING_PRACTICE_GENERATION", "synthetic") == {}
    assert call.call_count == 1


# 요청 범위 취소 설정에서 키보드 중단은 여전히 현재 실행의 중단 사유로 유지되는지 확인한다.
@pytest.mark.asyncio
async def test_request_scoped_opt_in_keeps_keyboard_interrupt_sticky(tmp_path):
    from scripts.qa_campaign_budget import campaign_call_boundary

    ledger = CampaignLedger(tmp_path / "ledger.json", "fixed", stop_on_caller_cancel=False)
    with pytest.raises(KeyboardInterrupt):
        async with campaign_call_boundary(ledger, 90):
            raise KeyboardInterrupt

    # 예외가 밖으로 전파된 뒤에도 현재 실행의 중단 사유가 남아 있어야 한다.
    assert ledger.run_stop_reason == "QA_EXECUTION_INTERRUPTED"

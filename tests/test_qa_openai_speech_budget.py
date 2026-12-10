from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scripts.qa_campaign_audio_budget import BudgetedOpenAISpeechProvider
from scripts.qa_campaign_budget import CampaignBudgetExceeded, CampaignLedger


# 예산 경계 검증에 사용할 음성 공급자 대역을 반환한다. 네트워크를 사용하지 않고 합성, 준비, 종료 호출을 기록한다.
def _fake_speech() -> SimpleNamespace:
    return SimpleNamespace(
        provider_name="openai",
        ready=True,
        synthesize_speech=AsyncMock(
            return_value=SimpleNamespace(
                audio_bytes=b"fake-wav-only-for-budget-boundary",
                duration_seconds=2.0,
            )
        ),
        warm_up=AsyncMock(),
        shutdown=AsyncMock(),
    )


# 음성 합성에 성공해도 실제 사용량이 확인되지 않으면 기존 원장 지문과 보수적 비용 예약을 유지하는지 확인한다.
@pytest.mark.asyncio
async def test_openai_speech_keeps_unknown_cost_reservation_after_success(tmp_path: Path) -> None:
    upstream = _fake_speech()
    ledger = CampaignLedger(tmp_path / "ledger.json", "new", prior_ledger_sha256="prior-sha")

    # 이전 원장 지문을 연결한 상태에서 유료 작업에 해당하는 대역 호출 한 번을 흘린다.
    await BudgetedOpenAISpeechProvider(upstream, ledger, phase="VOICE_SELECT").synthesize_speech(
        text="こんにちは", voice="marin", language="ja", speed="NORMAL"
    )

    # 합성 완료 후 원장을 다시 읽어 결과 상태와 실제 사용량 상태를 구분한다.
    entry = ledger.snapshot()["calls"][0]
    assert entry["task"] == "OPENAI_TTS"
    assert entry["status"] == "COMPLETED"
    assert entry["usageStatus"] == "UNKNOWN_RESERVED"
    assert entry["accounted"] is None and entry["reserved"]["usd"] >= 0.5
    assert ledger.snapshot()["priorLedgerSha256"] == "prior-sha"
    assert upstream.synthesize_speech.await_count == 1


# 사전 비용 예약이 한도를 초과하면 공급자를 호출하지 않고 원장에 중지 이유를 남기는지 검증한다.
@pytest.mark.asyncio
async def test_openai_speech_budget_denial_prevents_upstream_start(tmp_path: Path) -> None:
    upstream = _fake_speech()
    ledger = CampaignLedger(
        tmp_path / "ledger.json",
        "new",
        limits={
            "starts": 2000,
            "input_tokens": 8_000_000,
            "output_tokens": 2_000_000,
            "tts_characters": 200_000,
            "stt_seconds": 7200,
            "usd": 0.2,
            "wall_seconds": 604_800,
            "active_seconds": 43_200,
        },
    )

    # 예약 요청을 시작하되 상한이 걸린 뒤에는 대역 호출 수가 증가하지 않는지 확인한다.
    with pytest.raises(CampaignBudgetExceeded, match="RESERVATION_DENIED_USD"):
        await BudgetedOpenAISpeechProvider(upstream, ledger, phase="test").synthesize_speech(
            text="こんにちは", voice="marin", language="ja", speed="NORMAL"
        )
    upstream.synthesize_speech.assert_not_awaited()
    assert ledger.snapshot()["stoppedReason"] == "RESERVATION_DENIED_USD"


# 진행 중 합성이 시간 초과되면 실제 사용량을 추정해 덮어쓰지 않고 후속 요청을 막는지 확인한다.
@pytest.mark.asyncio
async def test_openai_speech_timeout_keeps_unknown_reservation_and_stops_followup(
    tmp_path: Path,
) -> None:
    upstream = _fake_speech()

    # 타임아웃 경로를 시험할 수 있도록 취소될 때까지 반환하지 않는다.
    async def blocked(**_: object) -> None:
        await asyncio.Event().wait()

    upstream.synthesize_speech.side_effect = blocked
    ledger = CampaignLedger(tmp_path / "ledger.json", "new")
    provider = BudgetedOpenAISpeechProvider(upstream, ledger, phase="test", call_seconds=0.01)

    # 첫 요청만 공급자에 도달한 뒤 기한이 만료되도록 대기한다.
    with pytest.raises(TimeoutError):
        await provider.synthesize_speech(
            text="こんにちは", voice="marin", language="ja", speed="NORMAL"
        )
    assert upstream.synthesize_speech.await_count == 1
    assert ledger.snapshot()["calls"][0]["usageStatus"] == "UNKNOWN_RESERVED"

    # 이미 시작된 첫 호출의 사용량을 알 수 없을 때 예약을 남긴 상태에서 다음 호출이 막혀야 한다.
    with pytest.raises(CampaignBudgetExceeded, match="QA_CALL_TIMEOUT"):
        await provider.synthesize_speech(
            text="こんにちは", voice="marin", language="ja", speed="NORMAL"
        )
    assert upstream.synthesize_speech.await_count == 1


def test_gemini_speech_upstream_is_rejected_at_wrapper_construction(tmp_path: Path) -> None:
    ledger = CampaignLedger(tmp_path / "ledger.json", "new")
    with pytest.raises(CampaignBudgetExceeded, match="GEMINI_GENERATION_DISABLED"):
        BudgetedOpenAISpeechProvider(SimpleNamespace(provider_name="gemini"), ledger, phase="test")

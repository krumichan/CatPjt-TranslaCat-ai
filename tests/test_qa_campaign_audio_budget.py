from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from app.ai.providers.gemini.client import GeminiService
from scripts.qa_campaign_audio_budget import (
    BudgetedSpeechProvider,
    BudgetedSttProvider,
    inspect_local_stt_cache,
)
from scripts.qa_campaign_budget import CampaignBudgetExceeded, CampaignLedger
from tests.synthetic_audio import make_wav


# 합성 전송 테스트마다 클래스 수준 TTS 쿨다운을 초기화하고 완료 시 이전 값을 복구한다.
@pytest.fixture(autouse=True)
def isolate_shared_tts_quota_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    # Quota tests elsewhere deliberately activate this class-level runtime state.
    # Offline fake-transport cases start independently and restore the prior value.
    # Production cooldown behavior is not bypassed or changed.
    monkeypatch.setattr(GeminiService, "_tts_quota_cooldown_until", 0.0)


# 사용량과 합성 PCM 유무를 독립 설정할 수 있는 모의 SDK 응답을 반환한다.
def _response(*, usage=True, audio=True):
    return SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=1000,
            total_token_count=1100,
            thoughts_token_count=0,
        )
        if usage
        else None,
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x00" * 48000))]
                )
            )
        ]
        if audio
        else [],
    )


# 실제 Gemini 서비스에 지정 응답의 SDK 대역을 연결하고 서비스·대역 객체·호출 기록을 돌려준다.
def _gemini_with_fake_transport(response):
    generated = AsyncMock(return_value=response)
    models = SimpleNamespace(
        generate_content=generated,
        _api_client=SimpleNamespace(_http_options=SimpleNamespace(retry_options=None)),
    )
    service = GeminiService()
    service._client = cast(Any, SimpleNamespace(aio=SimpleNamespace(models=models)))
    return service, models, generated


# Gemini 서비스의 WAV 결과, 음성 기준 정산, 전송 대역 복구를 확인한다. 진단에는 합성 요청의 원문을 넣지 않는다.
@pytest.mark.asyncio
async def test_gemini_real_service_receipts_settle_audio_cost_not_text_output(
    tmp_path: Path,
) -> None:
    upstream, models, generated = _gemini_with_fake_transport(_response())
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    provider = BudgetedSpeechProvider(upstream, ledger, phase="speaking")
    response = await provider.synthesize_speech(
        text="こんにちは", voice="Kore", language="ja", speed="NORMAL"
    )

    # 합성 성공을 확인한 뒤 정산 비용에 음성 토큰을 적용하고 텍스트 출력 토큰을 더하지 않았는지 검사한다.
    assert response.audio_bytes.startswith(b"RIFF")
    call = ledger.snapshot()["calls"][0]
    assert call["reserved"]["input_tokens"] == 8192 * 6
    assert call["reserved"]["output_tokens"] == 0
    assert call["reserved"]["tts_characters"] == 5 * 6
    assert call["accounted"]["input_tokens"] == 200
    assert call["accounted"]["output_tokens"] == 0
    assert call["accounted"]["tts_characters"] == 10
    assert call["accounted"]["usd"] == pytest.approx(0.0201)
    assert models.generate_content is generated

    # 저장된 사용량 증빙에는 음성 수량과 비공개 텍스트의 노출 여부를 별도로 확인한다.
    receipt = json.loads((tmp_path / "audio-budget-receipts/tts-0001.json").read_text())
    assert receipt["receipts"][0]["audioOutputTokens"] == 1000
    assert "こんにちは" not in json.dumps(receipt, ensure_ascii=False)


# 빈 음성 응답 두 번 뒤 성공하는 기존 서비스 재시도를 유지하며 세 번의 사용량 모두를 한 예약에 정산하는지 확인한다.
@pytest.mark.asyncio
async def test_service_empty_audio_retries_are_preserved_and_all_receipts_count(
    tmp_path: Path,
) -> None:
    upstream, _, generated = _gemini_with_fake_transport(_response())
    generated.side_effect = [_response(audio=False), _response(audio=False), _response()]
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    with patch("app.ai.providers.gemini.client.asyncio.sleep", new=AsyncMock()):
        await BudgetedSpeechProvider(upstream, ledger, phase="speaking").synthesize_speech(
            text="hello", voice="Kore", language="en", speed="NORMAL"
        )

    # 앱의 재시도 횟수와 누적 정산을 함께 검사해 최종 성공 응답만 집계하는 변경을 막는다.
    assert generated.call_count == 3
    call = ledger.snapshot()["calls"][0]
    assert call["accounted"]["input_tokens"] == 600
    assert call["accounted"]["usd"] == pytest.approx(0.0603)


# 시간 초과와 취소를 전달한 뒤 사용량 미확정 예약과 원래 SDK 대역을 돌려놓는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TimeoutError, asyncio.CancelledError])
async def test_failed_tts_keeps_full_reservation_and_restores_interception(
    tmp_path: Path, error
) -> None:
    upstream, models, generated = _gemini_with_fake_transport(_response())
    generated.side_effect = error()
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    with pytest.raises(error):
        await BudgetedSpeechProvider(upstream, ledger, phase="speaking").synthesize_speech(
            text="hello", voice="Kore", language="en", speed="NORMAL"
        )

    # 예외가 빠져나온 뒤에도 예약 상태와 SDK 연결이 복구되는지 확인한다.
    call = ledger.snapshot()["calls"][0]
    assert call["accounted"] is None
    assert call["failureType"] == error.__name__
    assert models.generate_content is generated


# 오디오가 정상 반환돼도 사용량 메타데이터가 빠지면 원장의 예약을 정산분으로 대체하지 않는지 확인한다.
@pytest.mark.asyncio
async def test_missing_receipt_keeps_full_reservation(tmp_path: Path) -> None:
    upstream, _, _ = _gemini_with_fake_transport(_response(usage=False))
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    await BudgetedSpeechProvider(upstream, ledger, phase="speaking").synthesize_speech(
        text="hello", voice="Kore", language="en", speed="NORMAL"
    )
    assert ledger.snapshot()["calls"][0]["accounted"] is None


# QA 자체 기한이 지나면 최초 TTS 호출만 기록하고 같은 요청의 새 SDK 실행은 만들지 않는지 확인한다.
@pytest.mark.asyncio
async def test_tts_timeout_records_attempt_without_second_underlying_start(tmp_path: Path) -> None:
    upstream, _, generated = _gemini_with_fake_transport(_response())

    # 모의 합성에서 응답을 보내지 않아 QA 자체 타이머가 종료를 결정하게 한다.
    async def blocked(**kwargs):
        await asyncio.Event().wait()

    generated.side_effect = blocked
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    with pytest.raises(TimeoutError):
        await BudgetedSpeechProvider(
            upstream, ledger, phase="speaking", call_seconds=0.01
        ).synthesize_speech(text="hello", voice="Kore", language="en", speed="NORMAL")

    # 종료 이유와 호출 횟수를 함께 확인해 기존 서비스 재시도와 QA 기한 처리를 구분한다.
    assert generated.call_count == 1
    assert ledger.snapshot()["calls"][0]["failureType"] == "TimeoutError"


# 합성 WAV 길이를 읽어 로컬 STT 정책에 맞는 시간 사용량을 계산하고 달러 비용은 0으로 기록하는지 확인한다.
@pytest.mark.asyncio
async def test_stt_uses_real_wav_duration_and_local_zero_dollar_accounting(tmp_path: Path) -> None:
    upstream = SimpleNamespace(transcribe=AsyncMock(return_value="transcript"))
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    response = await BudgetedSttProvider(upstream, ledger, phase="speaking").transcribe(
        make_wav(1.2), language="ja"
    )
    assert response == "transcript"
    call = ledger.snapshot()["calls"][0]
    assert call["accounted"]["stt_seconds"] == 2.4
    assert call["accounted"]["usd"] == 0
    assert call["accounted"]["output_tokens"] == 0


# QA 원장이 예약을 거절하면 합성 SDK를 부르기 전에 오류가 호출자에게 전달되는지 확인한다.
@pytest.mark.asyncio
async def test_exhausted_ledger_prevents_audio_provider_start(tmp_path: Path) -> None:
    upstream, _, generated = _gemini_with_fake_transport(_response())
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    with patch.object(ledger, "reserve", side_effect=CampaignBudgetExceeded("TEST_CAP")):
        with pytest.raises(CampaignBudgetExceeded):
            await BudgetedSpeechProvider(upstream, ledger, phase="speaking").synthesize_speech(
                text="hello", voice="Kore", language="en", speed="NORMAL"
            )
    assert generated.call_count == 0


# 예약 비용이 보장되지 않는 SDK 재시도 횟수를 거절하며 공급자 호출과 저장 예약이 생기지 않는지 확인한다.
@pytest.mark.asyncio
async def test_changed_sdk_retry_policy_is_denied_without_provider_call(tmp_path: Path) -> None:
    upstream, models, generated = _gemini_with_fake_transport(_response())
    models._api_client._http_options.retry_options = SimpleNamespace(attempts=5)
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    with pytest.raises(CampaignBudgetExceeded, match="UNPRICED_GEMINI_RETRY_POLICY"):
        await BudgetedSpeechProvider(upstream, ledger, phase="speaking").synthesize_speech(
            text="hello", voice="Kore", language="en", speed="NORMAL"
        )
    assert generated.call_count == 0
    assert ledger.snapshot()["calls"] == []


# 로컬 캐시 조회가 다운로드 없이 실행되며 비어 있는 경로를 모델 미준비 상태로 보고하는지 확인한다.
def test_stt_cache_inspection_is_local_files_only_and_reports_missing_files(tmp_path: Path) -> None:
    with patch("faster_whisper.utils.download_model", return_value=str(tmp_path)) as lookup:
        report = inspect_local_stt_cache()
    assert lookup.call_args.kwargs["local_files_only"] is True
    assert report["cacheAvailable"] is False
    assert report["downloadRequired"] is True


# 말하기 전용 모델 설정이 다를 때도 QA 캐시 검사에서 음성 공용 모델 이름과 버전을 사용하는지 확인한다.
def test_stt_cache_uses_shared_runtime_instead_of_standalone_speaking_model(tmp_path: Path) -> None:
    from app.core.config import settings

    with (
        patch.object(settings, "AI_VOICE_STT_MODEL_NAME", "base"),
        patch.object(settings, "AI_VOICE_STT_MODEL_REVISION", "shared-revision"),
        patch.object(settings, "AI_SPEAKING_STT_MODEL_NAME", "tiny"),
        patch("faster_whisper.utils.download_model", return_value=str(tmp_path)) as lookup,
    ):
        report = inspect_local_stt_cache()
    assert lookup.call_args.args == ("base",)
    assert lookup.call_args.kwargs["revision"] == "shared-revision"
    assert lookup.call_args.kwargs["local_files_only"] is True
    assert report["configuredModel"] == "base"
    assert report["modelRevision"] == "shared-revision"


# 합성과 인식의 예약 전·후 기한 경계에서 실제 호출을 막고 이미 저장한 예약만 미확정으로 남기는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tts", "stt"])
@pytest.mark.parametrize("after_reservation", [False, True])
async def test_audio_expired_deadline_does_not_enter_upstream(
    tmp_path: Path, kind, after_reservation
) -> None:
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    if kind == "tts":
        upstream, _, generated = _gemini_with_fake_transport(_response())
        provider = BudgetedSpeechProvider(upstream, ledger, phase="test")

        # 동일한 원장의 합성 대역에 고정 텍스트를 넣어 기한 검사에 진입한다.
        async def invoke():
            return await provider.synthesize_speech(
                text="hello", voice="Kore", language="en", speed="NORMAL"
            )

        # TTS checks once before and once after its serial capture lock.
        times = [1, 1, 0] if after_reservation else [0]
    else:
        generated = AsyncMock(return_value="transcript")
        provider = BudgetedSttProvider(SimpleNamespace(transcribe=generated), ledger, phase="test")

        # 동일한 원장의 인식 대역에 합성 WAV를 넣어 기한 검사에 진입한다.
        async def invoke():
            return await provider.transcribe(make_wav(1.2), language="ja")

        times = [1, 0] if after_reservation else [0]

    # 남은 시간을 실제로 기다리지 않고 검사 지점별로 주입해 예약이 생기는 경계를 고정한다.
    with patch.object(ledger, "remaining_seconds", side_effect=times):
        with pytest.raises(CampaignBudgetExceeded, match="CAMPAIGN_DEADLINE"):
            await invoke()

    # 공급자 미호출은 두 경로에 공통이다. 예약 건수와 미확정 상태는 기한이 지난 시점에 따라 다르다.
    generated.assert_not_called()
    state = ledger.snapshot()
    assert len(state["calls"]) == int(after_reservation)
    assert state["stoppedReason"] == "CAMPAIGN_DEADLINE"
    if after_reservation:
        assert state["calls"][0]["status"] == "FAILED"
        assert state["calls"][0]["usageStatus"] == "UNKNOWN_RESERVED"


# 합성·인식 제공자가 타이머 취소를 삼켜도 실패로 저장하고 현재 실행의 다음 QA 단계를 차단하는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tts", "stt"])
async def test_audio_swallowed_timeout_cannot_succeed_or_start_another_stage(
    tmp_path: Path, kind
) -> None:
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")

    # QA 타이머가 취소할 때까지 기다린 뒤 정상 응답을 돌려줘 상위 타이머의 재판정을 검증한다.
    async def ignores_cancel(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return _response() if kind == "tts" else "transcript"

    if kind == "tts":
        upstream, models, generated = _gemini_with_fake_transport(_response())
        generated.side_effect = ignores_cancel
        provider = BudgetedSpeechProvider(upstream, ledger, phase="test", call_seconds=0.005)
        with pytest.raises(TimeoutError):
            await provider.synthesize_speech(
                text="hello", voice="Kore", language="en", speed="NORMAL"
            )
        assert models.generate_content is generated
        receipt = json.loads((tmp_path / "audio-budget-receipts/tts-0001.json").read_text())
        assert receipt["status"] == "FAILED"
        assert receipt["partial"] is True
        assert receipt["receipts"][0]["status"] == "COMPLETED"
    else:
        generated = AsyncMock(side_effect=ignores_cancel)
        provider = BudgetedSttProvider(
            SimpleNamespace(transcribe=generated), ledger, phase="test", call_seconds=0.005
        )
        with pytest.raises(TimeoutError):
            await provider.transcribe(make_wav(1.2), language="ja")

    # 합성·인식에 공통인 원장 결과를 먼저 확인한다. 그 뒤에 다음 단계의 같은 실행 제한을 검사한다.
    assert generated.call_count == 1
    state = ledger.snapshot()
    assert state["calls"][0]["status"] == "FAILED"
    assert state["calls"][0]["failureType"] == "TimeoutError"
    assert state["calls"][0]["usageStatus"] == "UNKNOWN_RESERVED"
    assert state["stoppedReason"] is None
    assert ledger.run_stop_reason == "QA_CALL_TIMEOUT"

    # 시간이 지난 요청이 끝난 뒤 새로운 모의 공급자를 연결해 실행 자체가 계속 막히는지 확인한다.
    next_stage = AsyncMock()
    with pytest.raises(CampaignBudgetExceeded, match="QA_CALL_TIMEOUT"):
        await BudgetedSttProvider(
            SimpleNamespace(transcribe=next_stage), ledger, phase="same-run"
        ).transcribe(make_wav(1.2), language="ja")
    next_stage.assert_not_called()
    assert len(ledger.snapshot()["calls"]) == 1


# 외부에서 합성·인식을 취소했을 때 제공자가 결과를 반환해도 호출자는 취소를 받고 예약 금액을 유지하는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tts", "stt"])
async def test_audio_swallowed_cancellation_still_flushes_cancelled_attempt(
    tmp_path: Path, kind
) -> None:
    ledger = CampaignLedger(tmp_path / "budget.json", "audio-test")
    started = asyncio.Event()

    # 공급자 진입을 알린 뒤 외부 취소를 받아 결과를 반환한다. 시작 전 취소와 다른 경로를 만든다.
    async def ignores_cancel(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return _response() if kind == "tts" else "transcript"

    if kind == "tts":
        upstream, _, generated = _gemini_with_fake_transport(_response())
        generated.side_effect = ignores_cancel
        speech = BudgetedSpeechProvider(upstream, ledger, phase="test")
        task = asyncio.create_task(
            speech.synthesize_speech(text="hello", voice="Kore", language="en", speed="NORMAL")
        )
    else:
        generated = AsyncMock(side_effect=ignores_cancel)
        stt = BudgetedSttProvider(SimpleNamespace(transcribe=generated), ledger, phase="test")
        task = asyncio.create_task(stt.transcribe(make_wav(1.2), language="ja"))

    # 먼저 하위 호출 진입을 기다려 아직 예약되지 않은 요청을 취소하는 경우와 구별한다.
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # 취소가 반환되고 나면 호출 횟수, 미확정 예약, 실행 중단 사유가 모두 남았는지 확인한다.
    state = ledger.snapshot()
    assert generated.call_count == 1
    assert state["calls"][0]["status"] == "CANCELLED"
    assert state["calls"][0]["failureType"] == "CancelledError"
    assert state["calls"][0]["usageStatus"] == "UNKNOWN_RESERVED"
    assert state["stoppedReason"] is None
    assert ledger.run_stop_reason == "QA_EXECUTION_INTERRUPTED"

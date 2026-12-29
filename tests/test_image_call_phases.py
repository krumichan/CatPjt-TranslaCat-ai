"""비용이 발생하지 않는 공급자 대역으로 이미지 계측의 시간 경계와 격리를 검증한다."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.ai import call_timing
from app.ai.provider_pool import AiProviderPool
from app.ai.providers.openai import client
from app.core.config import settings
from app.features.translation import service


@pytest.fixture
def runtime(monkeypatch):
    """실제 공급자 풀과 번역 서비스를 사용하고 SDK의 외부 전송만 메모리로 대체한다."""
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "synthetic-not-used")
    sdk = AsyncMock()
    provider = client.OpenAIService()
    provider._client = SimpleNamespace(responses=SimpleNamespace(create=sdk))
    pool = AiProviderPool()
    pool.dock(name="openai", provider=provider, max_concurrency=1, cooldown_seconds=0)

    # 다른 로거와 공유하지 않도록 번역 서비스의 기록 지점만 관찰한다.
    log = Mock()
    monkeypatch.setattr(service, "logger", log)
    monkeypatch.setattr(service, "_phase_logger", log)
    return service.TranslationService(pool, concurrency=2), pool, sdk, log


# 로그 원문이나 문자열 필드 유입을 검출하고 정수 값을 비교할 수 있게 분해한다.
def _samples(log):
    result = []
    for call in log.warning.call_args_list:
        message, *values = call.args
        if message.startswith("image_phases "):
            assert all(type(v) is int for v in values)
            fields = (message % tuple(values)).split()[1:]
            result.append({k: int(v) for k, v in (f.split("=") for f in fields)})
    return result


@pytest.mark.asyncio
async def test_image_intervals_and_counters(runtime, monkeypatch):
    """제어한 시계로 풀 대기·SDK·응답 해석을 구분하고 재전송 및 원문 노출을 차단한다."""
    app, pool, sdk, log = runtime
    tick = [0]
    monkeypatch.setattr(call_timing, "perf_counter_ns", lambda: tick[0])
    original = client.decode_response

    # 사용량이 0인 경우와 카운터 자체가 없는 경우를 구분한다.
    async def send(**kwargs):
        tick[0] += 3_000_000
        return SimpleNamespace(
            output_text='{"items":["hidden-result","hidden-reply"]}',
            usage=SimpleNamespace(
                input_tokens=25,
                output_tokens=14,
                input_tokens_details={"cached_tokens": 0},
                output_tokens_details=SimpleNamespace(reasoning_tokens=4),
            ),
        )

    # SDK 반환 이후에만 응답 처리 시계를 이동한다.
    def decode(*args, **kwargs):
        tick[0] += 1_000_000
        return original(*args, **kwargs)

    sdk.side_effect = send
    monkeypatch.setattr(client, "decode_response", decode)
    inputs = ["secret-input", "secret-source"]
    async with pool._slots[0].semaphore:
        task = asyncio.create_task(app.translate_batch(inputs, "IMAGE_ko"))
        await asyncio.sleep(0)
        assert not task.done() and not sdk.called
        tick[0] += 2_000_000

    assert await task == ["hidden-result", "hidden-reply"]
    sdk.assert_awaited_once()
    assert json.loads(sdk.await_args.kwargs["input"]) == inputs
    assert log.warning.call_count == 2
    assert log.warning.call_args_list[0].args[0].startswith("image_ai returned=")
    assert all(s not in repr(log.warning.call_args_list) for s in [*inputs, "hidden-result"])
    [sample] = _samples(log)
    assert sample.pop("wait_ms") >= 0 and sample.pop("elapsed_ms") >= 0
    assert sample == {
        "ok": 1, "items": 2, "pool_us": 2000, "cooldown_us": 0,
        "sdk_us": 3000, "decode_us": 1000, "calls": 1, "input_tokens": 25,
        "output_tokens": 14, "cached_tokens": 0, "reasoning_tokens": 4,
    }


@pytest.mark.asyncio
async def test_cancellation_and_reuse(runtime):
    """SDK 대기 취소 후 다음 요청에서 구간·토큰·슬롯이 재사용되지 않게 한다."""
    app, pool, sdk, log = runtime
    entered = asyncio.Event()

    # 실제 네트워크 없이 SDK 대기 중 취소가 전파되는지 확인한다.
    async def waiting(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    sdk.side_effect = waiting
    task = asyncio.create_task(app.translate_single("a", "IMAGE_en"))
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # 다음 응답에는 사용량이 없어야 하며, 이전 호출의 실패 횟수를 물려받지 않는다.
    sdk.side_effect = None
    sdk.return_value = SimpleNamespace(output_text="ok")
    assert await app.translate_single("b", "IMAGE_ko") == "ok"
    first, second = _samples(log)
    assert (first["ok"], second["ok"]) == (0, 1)
    assert first["calls"] == second["calls"] == 1
    assert first["decode_us"] == 0
    assert second["input_tokens"] == second["reasoning_tokens"] == -1
    assert pool._slots[0].active_calls == 0 and app.semaphore._value == 2
    assert call_timing.current_timing() is None


@pytest.mark.asyncio
async def test_cooldown_and_invalid_response(runtime, monkeypatch):
    """짧은 냉각 대기를 분리하고, 잘못된 배열을 성공으로 돌리거나 재요청하지 않는다."""
    app, pool, sdk, log = runtime
    real = pool._candidate_slots
    candidates = real("call")
    monkeypatch.setattr(pool, "_candidate_slots", Mock(side_effect=[[], candidates]))
    monkeypatch.setattr(pool, "_cooldown_wait_seconds", lambda name: 0.002)
    sdk.return_value = SimpleNamespace(output_text='{"other":[]}')

    # 원래의 응답 검증 오류와 슬롯 해제를 유지한다.
    with pytest.raises(client.OpenAIProviderResponseError):
        await app.translate_batch(["one", "two"], "IMAGE_ja")
    sdk.assert_awaited_once()
    [sample] = _samples(log)
    assert sample["cooldown_us"] > 0 and sample["ok"] == 0
    assert sample["calls"] == 1 and app.semaphore._value == 2
    assert call_timing.current_timing() is None


@pytest.mark.asyncio
async def test_scope_and_non_image(runtime):
    """부모 계측은 자식 태스크와 일반 번역으로 전달하지 않는다."""
    app, _, sdk, log = runtime

    # 중첩 호출의 종료 후 기존 호출만 복원한다.
    async def child():
        return call_timing.current_timing()

    with call_timing.collect_call_timing() as measured:
        assert await asyncio.create_task(child()) is None
        with call_timing.collect_call_timing() as nested:
            assert call_timing.current_timing() is nested
        assert call_timing.current_timing() is measured

    # 일반 텍스트의 공급자 계약과 계측 부재를 확인한다.
    stub = AsyncMock(return_value="ok")
    app.provider.call = stub
    assert await app.translate_single("hello", "NORMAL") == "ok"
    stub.assert_awaited_once_with(type_name="NORMAL", data="hello", schema=None)
    sdk.assert_not_awaited()
    log.warning.assert_not_called()


@pytest.mark.asyncio
async def test_usage_unknown_and_repeated_sdk():
    """누락된 값, 진짜 0, 여러 번 호출했을 때의 불명확한 사용량을 구분한다."""
    with call_timing.collect_call_timing() as measured:
        measured.mark("sdk")
        measured.record_usage({"input_tokens": 0, "output_tokens": True})
        assert measured.numbers()[-4:] == (0, -1, -1, -1)

        # 추정 합계나 마지막 응답의 사용량을 전체 값으로 표시하지 않는다.
        measured.mark("sdk")
        measured.record_usage({"input_tokens": 30})
    assert measured.numbers()[-5:] == (2, -1, -1, -1, -1)

"""공유 OCR의 순번·취소와 대량 번역 작업 수를 외부 모델 없이 확인한다."""

import asyncio
import logging
import threading
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.features.translation.service import TranslationService
from app.services.ocr_scheduler import OcrScheduler
from app.services.ocr_service import OCRDocument, OCRService


@pytest.mark.asyncio
async def test_ocr_rotates_lanes_and_limits_waiters() -> None:
    """문서와 실시간 요청은 번갈아 처리하고 같은 종류 안에서는 접수 순서를 지킨다."""
    scheduler = OcrScheduler(max_pending=4)
    order = []

    # 모델 대신 실행 순서만 기록한다.
    async def run(name: str) -> None:
        async with scheduler.slot(realtime=name.startswith("camera")):
            order.append(name)

    # 문서가 이미 실행 중일 때 두 종류의 요청을 섞고 여유 슬롯이 없는지 확인한다.
    async with scheduler.slot(realtime=False):
        pending = [
            asyncio.create_task(run(name))
            for name in ("doc1", "doc2", "camera1", "camera2")
        ]
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as rejected:
            await run("extra")

    await asyncio.wait_for(asyncio.gather(*pending), timeout=3)
    assert rejected.value.status_code == 503
    assert rejected.value.detail == "OCR_UNAVAILABLE"
    assert order == ["camera1", "doc1", "camera2", "doc2"]


@pytest.mark.asyncio
async def test_ocr_cancellation_returns_granted_and_waiting_slots() -> None:
    """호출권이 넘어온 직후의 취소도 다음 대기자를 깨운다."""
    scheduler = OcrScheduler(max_pending=2)

    # 진입한 경우에만 결과를 돌려준다.
    async def run() -> bool:
        async with scheduler.slot(realtime=True):
            return True

    async with scheduler.slot(realtime=False):
        waiting = asyncio.create_task(run())
        granted = asyncio.create_task(run())
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        survivor = asyncio.create_task(run())
        await asyncio.sleep(0)

    # 방금 호출권을 받은 태스크가 재개되기 직전에 취소한다.
    granted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await granted
    assert await asyncio.wait_for(survivor, timeout=3)
    assert await asyncio.wait_for(run(), timeout=3)


@pytest.mark.asyncio
async def test_cancelled_prediction_finishes_before_next_image(monkeypatch, caplog) -> None:
    """취소된 요청의 스레드가 이미지를 쓰는 동안 두 번째 예측을 시작하지 않는다."""
    service = OCRService()
    entered = threading.Event()
    release = threading.Event()
    history = []
    monkeypatch.setattr(service, "_get_ocr", AsyncMock(return_value=object()))
    # 앱의 로깅 초기화가 전파를 꺼도 두 지표를 출력한 로거에서 직접 수집한다.
    for name in ("app.services.ocr_scheduler", "app.services.ocr_service"):
        target = logging.getLogger(name)
        monkeypatch.setattr(target, "handlers", [caplog.handler])
        monkeypatch.setattr(target, "propagate", False)
        caplog.set_level(logging.INFO, logger=name)

    # 첫 번째 예측만 중지해 예측 중 취소를 재현한다.
    def predict(_model, name):
        history.append(name)
        if name == "first":
            entered.set()
            assert release.wait(5)
            history.append("finished")
        return OCRDocument()

    monkeypatch.setattr(service, "_extract_document_from_image", predict)
    options = {"ocr_language": "ko", "ocr_version": "v5"}
    first = asyncio.create_task(service.extract_document_from_image("first", **options))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        first.cancel()
        second = asyncio.create_task(
            service.extract_document_from_image("second", realtime=True, **options)
        )
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done()
        assert history == ["first"]
    finally:
        release.set()

    # 취소와 관계없이 작업 잠금은 스레드가 끝난 뒤에만 반환된다.
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await asyncio.wait_for(second, 3) == OCRDocument()
    assert history == ["first", "finished", "second"]
    assert "lane=camera queue_ms=" in caplog.text
    assert "lane=document predict_ms=" in caplog.text


@pytest.mark.asyncio
async def test_large_batch_is_lazy_and_keeps_input_order() -> None:
    """첫 조각이 늦어도 입력 수와 무관하게 두 작업자만 만들고 순서대로 합친다."""
    provider = AsyncMock()
    service = TranslationService(provider, batch_size=1, concurrency=2)
    ready = asyncio.Event()
    release = asyncio.Event()
    inputs = [str(i) for i in range(1000)]

    # 두 번째 호출이 먼저 끝날 수 있게 첫 조각만 별도로 양보한다.
    async def translate(*, data, **_):
        if data == "1":
            ready.set()
        await release.wait()
        if data == "0":
            await asyncio.sleep(0)
        return data

    provider.call.side_effect = translate
    before = asyncio.all_tasks()
    batch = asyncio.create_task(service.translate_batch(inputs, "BOARD_ko"))
    try:
        await asyncio.wait_for(ready.wait(), timeout=3)
        assert len(asyncio.all_tasks() - before) <= 3
        assert provider.call.await_count == 2
    finally:
        release.set()

    assert await asyncio.wait_for(batch, 5) == inputs
    assert provider.call.await_count == len(inputs)


@pytest.mark.asyncio
async def test_batch_error_cancels_peers_and_releases_shared_capacity() -> None:
    """한 조각 실패 후 이미 시작된 요청만 회수하고 다음 단건 번역을 받는다."""
    provider = AsyncMock()
    service = TranslationService(provider, batch_size=1, concurrency=2)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    # 첫째는 대기하고 둘째가 실패하도록 실행 순서를 고정한다.
    async def translate(*, data, **_):
        if data == "wait":
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        if data == "fail":
            await started.wait()
            raise ValueError("translation failed")
        return data

    provider.call.side_effect = translate
    with pytest.raises(ValueError, match="translation failed"):
        await asyncio.wait_for(
            service.translate_batch(["wait", "fail", "skip"], "BOARD_ko"), timeout=3
        )

    assert cancelled.is_set()
    assert provider.call.await_count == 2
    assert await asyncio.wait_for(service.translate_single("ok", "BOARD_ko"), 3) == "ok"

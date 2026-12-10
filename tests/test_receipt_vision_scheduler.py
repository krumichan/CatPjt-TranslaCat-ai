from __future__ import annotations

import asyncio
import time
from contextlib import suppress

import pytest

from app.core.config import settings
from app.features.receipt.vision_scheduler import (
    ReceiptVisionQueueFullError,
    ReceiptVisionScheduler,
)


# 실행 중인 영수증 호출을 취소하면 슬롯과 대기 이력이 정리되어 후속 호출이 들어갈 수 있는지 확인한다.
def test_cancel_releases_receipt_provider_permit_for_follow_up_call():
    # 슬롯을 점유한 상태에서 취소하고 동일 큐에서 후속 요청을 실행한다.
    async def exercise() -> None:
        scheduler = ReceiptVisionScheduler(max_in_flight=1, max_recovery_in_flight=1, max_pending=2)
        entered = asyncio.Event()
        blocked = asyncio.Event()

        # 스케줄러가 공급자에 진입했다는 신호를 보낸 뒤 취소 전까지 결과를 내지 않는다.
        async def wait_forever(_slot):
            entered.set()
            await blocked.wait()

        task = asyncio.create_task(
            scheduler.run(
                kind="WHOLE_IMAGE",
                deadline=time.monotonic() + 1,
                invoke=wait_forever,
            )
        )

        # 진입 신호를 확인하고 취소해야 대기열에서 지우는 경우와 실행 슬롯 반환을 구분할 수 있다.
        await entered.wait()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

        assert scheduler.snapshot.active == 0
        assert scheduler.snapshot.pending == 0
        result = await scheduler.run(
            kind="WHOLE_IMAGE",
            deadline=time.monotonic() + 1,
            invoke=lambda _slot: asyncio.sleep(0, result="ok"),
        )
        assert result == "ok"

    asyncio.run(exercise())


# 허용한 동시 실행·대기 한도를 채운 뒤 후속 요청을 거절하며 두 번째 공급자 진입이 없는지 확인한다.
def test_bounded_pending_queue_rejects_before_starting_another_provider_call():
    # 첫 호출을 유지한 채 두 번째 예약에서 큐 포화 오류를 관측한다.
    async def exercise() -> None:
        scheduler = ReceiptVisionScheduler(max_in_flight=1, max_recovery_in_flight=1, max_pending=1)
        entered = asyncio.Event()
        release = asyncio.Event()
        actual_calls = 0

        # 공급자 시작을 셈하고 신호를 보낸 뒤 시험이 대기를 해제할 때까지 점유한다.
        async def block(_slot):
            nonlocal actual_calls
            actual_calls += 1
            entered.set()
            await release.wait()

        first = asyncio.create_task(
            scheduler.run(
                kind="WHOLE_IMAGE",
                deadline=time.monotonic() + 1,
                invoke=block,
            )
        )

        # 첫 호출이 남아 있을 때만 경쟁 요청을 보내 허용 한도의 경계를 검사한다.
        await entered.wait()
        with pytest.raises(ReceiptVisionQueueFullError):
            await scheduler.run(
                kind="WHOLE_IMAGE",
                deadline=time.monotonic() + 1,
                invoke=block,
            )
        assert actual_calls == 1
        release.set()
        await first

    asyncio.run(exercise())


# 두 분할 복구가 동시에 동작해도 전체 이미지 분석을 위한 슬롯이 남아 즉시 시작되는지 확인한다.
def test_two_crop_calls_leave_capacity_for_a_whole_image_call():
    # 두 복구 요청의 진입을 관측한 뒤 셋째 슬롯에 전체 이미지 요청을 넣는다.
    async def exercise() -> None:
        scheduler = ReceiptVisionScheduler(max_in_flight=3, max_recovery_in_flight=2, max_pending=6)
        recoveries_entered = asyncio.Event()
        whole_entered = asyncio.Event()
        release = asyncio.Event()
        recovery_count = 0

        # 두 복구가 실제 슬롯에 들어온 시점만 알리고 전체 이미지 진입을 확인할 때까지 대기한다.
        async def recovery(_slot):
            nonlocal recovery_count
            recovery_count += 1
            if recovery_count == 2:
                recoveries_entered.set()
            await release.wait()

        # 전체 이미지가 남은 슬롯에 들어왔음을 알린 뒤 테스트가 슬롯 상태를 읽을 때까지 유지한다.
        async def whole(_slot):
            whole_entered.set()
            await release.wait()

        recovery_tasks = [
            asyncio.create_task(
                scheduler.run(
                    kind="RECOVERY",
                    deadline=time.monotonic() + 1,
                    invoke=recovery,
                )
            )
            for _ in range(2)
        ]

        # 복구 두 건을 먼저 확보해, 경쟁 중에도 전체 이미지용 여유가 실제로 있는지 검사한다.
        await recoveries_entered.wait()
        whole_task = asyncio.create_task(
            scheduler.run(
                kind="WHOLE_IMAGE",
                deadline=time.monotonic() + 1,
                invoke=whole,
            )
        )
        await asyncio.wait_for(whole_entered.wait(), timeout=0.2)
        assert scheduler.snapshot.active == 3
        release.set()
        await asyncio.gather(*recovery_tasks, whole_task)

    asyncio.run(exercise())


# 영수증의 시각 전용 모드, OCR 사전 로딩, 픽셀과 전체·복구 동시성의 기본값을 고정한다.
def test_receipt_vision_defaults_disable_ocr_warmup_and_bound_concurrency():
    assert settings.RECEIPT_VISION_DISABLE_OCR_WARMUP is True
    assert settings.RECEIPT_ANALYSIS_MODE == "VISION_ONLY"
    assert settings.RECEIPT_VISION_MAX_IMAGE_PIXELS == 24_000_000
    assert settings.RECEIPT_VISION_MAX_IN_FLIGHT == 3
    assert settings.RECEIPT_VISION_MAX_RECOVERY_IN_FLIGHT == 2

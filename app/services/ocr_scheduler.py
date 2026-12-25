"""카메라와 문서 요청을 번갈아 단일 OCR 예측 슬롯으로 보낸다."""

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from time import perf_counter
from typing import TypeVar

from anyio import CancelScope
from fastapi import HTTPException

logger = logging.getLogger(__name__)
_Result = TypeVar("_Result")


class OcrScheduler:
    """한 이벤트 루프에서 각 대기열의 접수 순서를 보존하고 총 대기 수를 제한한다."""

    def __init__(self, max_pending: int) -> None:
        self._limit = max_pending
        self._waiting: dict[bool, deque[asyncio.Future[None]]] = {
            False: deque(),
            True: deque(),
        }
        self._active = False
        self._last = False

    # 직전과 다른 종류에 먼저 기회를 주고, 취소된 대기자는 건너뛴다.
    def _release(self) -> None:
        for realtime in (not self._last, self._last):
            waiting = self._waiting[realtime]
            while waiting:
                ticket = waiting.popleft()
                if not ticket.done():
                    self._last = realtime
                    ticket.set_result(None)
                    return
        self._active = False

    @asynccontextmanager
    async def slot(self, *, realtime: bool) -> AsyncIterator[None]:
        """예측 한 건을 접수한다. 포화 시 503으로 거부하며 취소 시 다음 순번을 깨운다."""
        queued = perf_counter()
        lane = "camera" if realtime else "document"
        if self._active:
            if sum(map(len, self._waiting.values())) >= self._limit:
                raise HTTPException(status_code=503, detail="OCR_UNAVAILABLE")

            # 대기 중 취소와 호출권을 받은 직후 취소를 구분해 슬롯이 유실되지 않게 한다.
            ticket = asyncio.get_running_loop().create_future()
            self._waiting[realtime].append(ticket)
            try:
                await ticket
            except asyncio.CancelledError:
                if ticket.cancelled():
                    if ticket in self._waiting[realtime]:
                        self._waiting[realtime].remove(ticket)
                else:
                    self._release()
                raise
        else:
            self._active = True
            self._last = realtime

        # 대기는 실행과 별도로 기록한다. 이미지, 파일명, 추출 결과는 남기지 않는다.
        try:
            logger.info("OCR lane=%s queue_ms=%.1f", lane, (perf_counter() - queued) * 1000)
            yield
        finally:
            self._release()


async def finish_ocr_thread(operation: Callable[[], _Result]) -> _Result:
    """요청 취소 후에도 네이티브 작업이 끝나기 전에는 이미지와 잠금을 돌려주지 않는다."""
    task = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # AnyIO 기한 취소와 추가적인 asyncio 취소에서도 작업을 회수한 뒤 최초 취소를 전달한다.
        with CancelScope(shield=True):
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        if not task.cancelled():
            task.exception()
        raise

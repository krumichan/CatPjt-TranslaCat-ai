"""이미지 번역의 호출 수, 대기 시간과 오류 전파 계약을 확인한다."""

import asyncio
import json
import logging
import re

import pytest

from app.features.translation.service import TranslationService


@pytest.fixture(autouse=True)
def capture_translation_logs(caplog, monkeypatch):
    """전체 앱의 로그 전파 설정과 관계없이 번역 로그 한 건을 한 번만 수집한다."""
    logger = logging.getLogger("app.features.translation.service")
    monkeypatch.setattr(logger, "propagate", False)
    logger.addHandler(caplog.handler)
    try:
        yield
    finally:
        logger.removeHandler(caplog.handler)


class _Provider:
    # 실제 번역 요청 대신 입력 순서를 보존한 고정 응답을 생성한다.
    def __init__(self):
        self.calls = []

    # 단일 요청과 일괄 요청의 기존 구분을 검증한다.
    async def call(self, type_name, data, schema):
        self.calls.append((type_name, data, schema))
        return json.loads(data) if schema else data


@pytest.mark.asyncio
async def test_one_fast_image_batch_is_measured_once(caplog):
    """5개 문장 한 묶음의 성공을 한 번만 기록하고 일반 요청의 메시지는 만들지 않는다."""
    provider = _Provider()
    service = TranslationService(provider)
    values = [f"非公開{i}" for i in range(5)]

    with caplog.at_level(logging.WARNING):
        assert await service.translate_batch(values, "IMAGE_ko") == values
        assert await service.translate_batch(values, "OTHER") == values

    assert len(provider.calls) == 2
    entries = [r for r in caplog.records if r.name == "app.features.translation.service"]
    assert len(entries) == 1 and entries[0].levelno == logging.WARNING
    assert re.fullmatch(
        r"image_ai returned=True items=5 slot_ms=\d+ provider_ms=\d+",
        entries[0].getMessage(),
    )


@pytest.mark.asyncio
async def test_image_batch_limits_and_log_privacy(caplog):
    """긴 페이지의 잔여 한 항목과 이미지 외 경로에 다른 규칙이 적용되는지 확인한다."""
    provider = _Provider()
    service = TranslationService(provider, concurrency=1)
    values = ["不要記録" + str(i) for i in range(21)]

    with caplog.at_level(logging.INFO):
        assert await service.translate_batch(values, "IMAGE_ko") == values
        assert await service.translate_batch(values[:2], "OTHER") == values[:2]

    assert len(provider.calls) == 3
    assert ", " not in provider.calls[0][1] and ", " in provider.calls[2][1]
    assert provider.calls[1][2] is None
    assert caplog.text.count("provider_ms=") == 2
    assert "slot_ms=" in caplog.text and "不要記録" not in caplog.text


@pytest.mark.asyncio
async def test_cancel_releases_slot_and_invalid_response_fails(caplog):
    """취소한 단일 묶음이 슬롯을 놓는지 확인하고 개수가 다른 응답은 거절한다."""
    entered = asyncio.Event()

    class Paused:
        # 첫 호출은 취소될 때까지 대기하고 다음 호출은 잘못된 응답을 돌려준다.
        async def call(self, **kwargs):
            if entered.is_set():
                return []
            entered.set()
            await asyncio.Event().wait()

    service = TranslationService(Paused(), concurrency=1)
    task = asyncio.create_task(service.translate_batch(["A", "B"], "IMAGE_ko"))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ValueError, match="one string"):
        await asyncio.wait_for(service.translate_batch(["A", "B"], "IMAGE_ko"), 1)

    # 공급자의 반환 자체와 번역 결과 형식 검사를 구분한다.
    assert caplog.text.count("image_ai returned=False items=2 ") == 1
    assert caplog.text.count("image_ai returned=True items=2 ") == 1

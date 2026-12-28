"""縦列の入力と内部計時の境界を検査する。"""

import io
import logging
import re
from dataclasses import replace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.api.internal.image_translation import get_image_translation_service, router
from app.features.image_translation.balloons import translation_units
from app.features.image_translation.ocr import _Region
from app.features.image_translation.service import ImageTranslationService
from app.services.ocr_service import OCRDocument, OCRLine


# 元の座標と読順を固定し、横書き・句点など一つの条件だけを差し替える。
def _column(x: int, text: str) -> _Region:
    points = [[x, 10], [x + 20, 10], [x + 20, 110], [x, 110]]
    return _Region(text, text, points, (x, 10, x + 20, 110), "vertical-rtl", 0, False, False)


def test_safe_boundaries_and_short_answer() -> None:
    """離れた発言や確認中の列を越えず、区切れない訳は複製しない。"""
    right, left = _column(55, "今夜の星は"), _column(30, "きれいだね")
    units = translation_units([right, left], "ko")

    assert len(units) == 1 and units[0].source == "今夜の星はきれいだね"
    assert units[0].distribute("예쁘다") is None
    assert units[0].distribute("오늘 밤은 예쁘다") == {0: "오늘 밤은", 1: "예쁘다"}
    assert len(translation_units([right, left], "en")) == 2

    # 句点・隣接条件・レビュー・タイルはそれぞれ独立した境界にする。
    for item in (
        replace(right, text="きれいだね。"), replace(right, tile_top=2000),
        replace(right, writing_mode="horizontal-ltr"), _column(88, "遠くの花は"),
        replace(right, clipped=True), replace(right, text="🎶🎶"),
    ):
        assert len(translation_units([item, left], "ko")) == 2
    assert len(translation_units([right, left, _column(45, "重なり")], "ko")) == 3
    assert translation_units([replace(right, needs_review=True), left], "ko")[0].indices == (1,)


class _Reader:
    # 実画像の二列だけを返し、外部モデルを使わない。
    async def extract_document_from_image(self, image, **kwargs):
        return OCRDocument([
            OCRLine(item.text, item.polygon, 0.98)
            for item in [_column(55, "今夜の星は"), _column(30, "きれいだね")]
        ])


class _Relay:
    # 短い回答もエラーもそのまま返して再要求を検出する。
    def __init__(self, values):
        self.values = values
        self.calls = []

    # 既存の一括翻訳 API と同じ形式を受け取る。
    async def translate_batch(self, texts, type_name):
        self.calls.append((texts, type_name))
        return self.values


def test_internal_timings_and_review_without_retry(caplog) -> None:
    """元の領域を失わず、内部応答のみに数値の計測値を返す。"""
    image = io.BytesIO()
    with Image.new("RGB", (100, 130), "white") as src:
        src.save(image, format="PNG")

    for values, code in [
        (["오늘 밤 별이 예쁘네"], None), (["예쁘다"], "OCR_UNCERTAIN"),
        ([], "TRANSLATION_TEMPORARY"), ([" "], "TRANSLATION_TEMPORARY"),
    ]:
        app = FastAPI()
        app.include_router(router)
        relay = _Relay(values)
        app.dependency_overrides[get_image_translation_service] = lambda: ImageTranslationService(
            _Reader(), relay
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING), TestClient(app) as client:
            response = client.post(
                "/image-translation/page", data={"sourceLanguage": "ja", "targetLanguage": "ko"},
                files={"file": ("one.png", image.getvalue(), "image/png")},
            )

        # 原文・ID は JSON 以外の計測情報に含めない。
        assert response.status_code == 200
        assert relay.calls == [(["今夜の星はきれいだね"], "IMAGE_ko")]
        timings = dict(pair.split(";dur=") for pair in response.headers["server-timing"].split(", "))
        assert set(timings) == {"queue", "decode", "ocr", "plan", "translate", "total"}
        assert all(ms.isdigit() for ms in timings.values())

        # INFO 無効でも一行に限り、ヘッダーと同一の整数だけが出ることを確認する。
        page = [record for record in caplog.records if record.getMessage().startswith("image_page ")]
        assert len(page) == 1 and page[0].levelno == logging.WARNING
        line = page[0].getMessage()
        assert re.fullmatch(
            r"image_page state=(?:READY|FAILED) queue_ms=\d+ decode_ms=\d+ ocr_ms=\d+ "
            r"translate_ms=\d+ total_ms=\d+ plan_ms=\d+ regions=2 units=1",
            line,
        )
        assert dict(re.findall(r"([a-z]+)_ms=(\d+)", line)) == timings

        result = response.json()
        assert result.get("errorCode") == code
        segments = result["segments"]
        assert [item["segmentId"] for item in segments] == ["segment-0", "segment-1"]
        if code is None:
            assert " ".join(item["translatedText"] for item in segments) == values[0]
        elif code == "OCR_UNCERTAIN":
            assert all(item["needsReview"] for item in segments)
            assert segments[0]["translatedText"] == values[0] and not result["retryable"]
        else:
            assert result["retryable"]

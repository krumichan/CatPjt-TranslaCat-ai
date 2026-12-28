"""日本語の補助認識が別の言語、短い台詞、手動確認の対象を壊さないことを検証する。"""

from dataclasses import replace
from unittest.mock import Mock

from PIL import Image

from app.core.config import settings
from app.services.ocr_service import OCRDocument, OCRLine, OCRService
from app.services.vertical_columns import refine_columns


# 元の認識器から得た位置と信頼度の異なる縦列を模擬する。
def _line(left: int, text: str = "きょうわ") -> OCRLine:
    box = [[left, 10], [left + 22, 10], [left + 22, 128], [left, 128]]
    return OCRLine(text=text, bounding_box=box, confidence=0.78)


# 関連する縦列だけを置き換え、短い応答と絵の中の記号は元の順で保持する。
def test_vertical_keeps_geometry_and_real_short_answers():
    original = OCRDocument(lines=[_line(40), _line(15), _line(78, "え"), _line(101, "あ")])
    reader = Mock(return_value=("きょうはきょうわ", 0.96))

    with Image.new("RGB", (120, 150), "white") as image:
        result = refine_columns(image, original, reader)

    assert reader.call_count == 1
    assert result.lines[0] == replace(original.lines[0], text="きょうは", confidence=None)
    assert original.lines[0].text == "きょうわ"
    assert result.lines[1].text == original.lines[1].text
    assert result.lines[2:] == original.lines[2:]


# 孤立した列・画像外の領域・極端に短い候補・記号だけの候補は採用しない。
def test_invalid_predictions_leave_original():
    original = OCRDocument(lines=[_line(40), _line(15), _line(122), _line(164)])
    reader = Mock(side_effect=[("い", 0.99), ("!!!", 0.99)])

    with Image.new("RGB", (170, 150)) as image:
        assert refine_columns(image, original, reader) == original
    assert reader.call_count == 1


# 追加モデルが使えなくても元の解析は有効で、他言語や旧版には適用しない。
def test_fallback_and_opt_in(monkeypatch, tmp_path):
    service = OCRService()
    original = OCRDocument(lines=[_line(40), _line(15)])
    monkeypatch.setattr(service, "_extract_document_from_image", lambda *_: original)
    reader = Mock()
    reader.read.side_effect = RuntimeError("unavailable")
    service._vertical_reader = reader

    with Image.new("RGB", (120, 150)) as image:
        monkeypatch.setattr(settings, "OCR_JAPANESE_VERTICAL_MODEL_DIR", "")
        assert service._read_image(None, image, "japan", "PP-OCRv5") is original
        monkeypatch.setattr(settings, "OCR_JAPANESE_VERTICAL_MODEL_DIR", str(tmp_path))
        assert service._read_image(None, image, "en", "PP-OCRv5") is original
        assert service._read_image(None, image, "japan", "PP-OCRv4") is original
        reader.read.assert_not_called()

        assert service._read_image(None, image, "japan", "PP-OCRv5") is original
        reader.read.assert_called_once()

"""単一ワーカーでの日本語補助セッションの準備と解放を検査する。"""
import threading
from unittest.mock import Mock

import pytest

from app.core.config import settings
from app.services import japanese_reader
from app.services.ocr_service import OCRDocument, OCRService


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled,folder,fail", [
    (False, "models", False), (True, "", False), (True, "models", True),
    (True, "models", False),
])
async def test_lifetime(monkeypatch, enabled, folder, fail):
    """切替前は一度だけ初期化し、失敗や設定なしでも主モデルを利用できる。"""
    monkeypatch.setattr(settings, "AI_OCR_ONLY", True)
    monkeypatch.setattr(settings, "OCR_SINGLE_MODEL", True)
    monkeypatch.setattr(settings, "OCR_PRELOAD_JAPANESE_VERTICAL", enabled)
    monkeypatch.setattr(settings, "OCR_JAPANESE_VERTICAL_MODEL_DIR", folder)
    calls = []
    service = OCRService()

    # モデル処理の順序と実行スレッドを記録する。
    def create(language, version):
        calls.append((language, threading.get_ident()))
        return object()

    def extra(path):
        calls.append(("extra", threading.get_ident()))
        if fail:
            raise ValueError("unavailable")
        return Mock()

    monkeypatch.setattr(service, "_create_ocr", create)
    monkeypatch.setattr(japanese_reader, "JapaneseReader", extra)

    # 本番の起動順と繰り返し、言語切替、旧バージョンを検査する。
    try:
        for lang in ("en", "korean", "japan", "japan"):
            await service._run_serial(lang, "PP-OCRv5", lambda _: OCRDocument())
        assert bool(service._vertical_reader) == bool(enabled and folder and not fail)
        expected = ["en", "korean", "japan"] + (["extra"] if enabled and folder else [])
        assert [k for k, _ in calls] == expected
        assert len({t for _, t in calls}) == 1 and calls[0][1] != threading.get_ident()

        await service._run_serial("en", "PP-OCRv5", lambda _: OCRDocument())
        assert service._vertical_reader is None
        await service._run_serial("japan", "PP-OCRv3", lambda _: OCRDocument())
        assert list(service._ocr_cache) == [("japan", "PP-OCRv3")]
        assert [k for k, _ in calls] == expected + ["en", "japan"]
    finally:
        service._worker.shutdown(wait=True)


# 数値以外や過大なスレッド数の設定を起動時に拒否する。
@pytest.mark.parametrize("count", ["0", "3", "bad"])
def test_invalid_thread_count(count):
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as error:
        type(settings)(OCR_JAPANESE_VERTICAL_THREADS=count)
    assert any(item["loc"] == ("OCR_JAPANESE_VERTICAL_THREADS",) for item in error.value.errors())

"""専用 Webtoon プロセスのモデル寿命と取消時の安全性を確認する。"""

import asyncio
import sys
import threading
import weakref
from types import SimpleNamespace

import pytest
from PIL import Image

from app.core.config import settings
from app.services.ocr_service import OCRDocument, OCRLine, OCRService


class _Model:
    # 循環参照を含むモデルが切替時に解放されたことを弱参照で調べる。
    def __init__(self, language: str, version: str) -> None:
        self.key = (language, version)
        self.cycle = self


# 専用フラグは各プロセスの生成時にだけ評価する。
def _service(mp: pytest.MonkeyPatch, dedicated: bool = True, enabled: bool = True) -> OCRService:
    mp.setattr(settings, "AI_OCR_ONLY", dedicated)
    mp.setattr(settings, "OCR_SINGLE_MODEL", enabled)
    return OCRService()


# ページの所有者が処理中の画像を保持する呼出契約を再現する。
async def _page(service: OCRService, language: str) -> OCRDocument:
    with Image.new("RGB", (18, 11)) as image:
        return await service.extract_document_from_image(
            image, ocr_language=language, ocr_version="PP-OCRv5"
        )


# カメラ・既存統合プロセスは以前の言語別キャッシュを保つ。
@pytest.mark.parametrize("flags", [(False, False), (True, False), (False, True)])
@pytest.mark.asyncio
async def test_existing_cache_is_unchanged(monkeypatch, flags):
    service = _service(monkeypatch, *flags)
    monkeypatch.setattr(service, "_create_ocr", _Model)
    monkeypatch.setattr(service, "_extract_document_from_image", lambda *_: OCRDocument())

    for lang in ["en", "japan", "en"]:
        await _page(service, lang)

    assert service._worker is None
    assert set(service._ocr_cache) == {("en", "PP-OCRv5"), ("japan", "PP-OCRv5")}


# ウォームアップを含めた言語・版の切替と同一モデルの再利用を確認する。
@pytest.mark.asyncio
async def test_warmup_switch_and_reuse(monkeypatch):
    service = _service(monkeypatch)
    assert settings.__class__.model_fields["OCR_SINGLE_MODEL"].default is False
    previous = []
    threads = set()
    monkeypatch.setattr(settings, "OCR_LANGUAGE", "en")
    monkeypatch.setattr(settings, "OCR_VERSION", "PP-OCRv3")

    # 新しいネイティブ資源の確保前に旧モデルは解放済みでなければならない。
    def create(language, version):
        assert all(ref() is None for ref in previous)
        assert threading.current_thread().name.startswith("ocr-model")
        threads.add(threading.get_ident())
        model = _Model(language, version)
        previous.append(weakref.ref(model))
        return model

    # 実際の PNG 変換と座標の経路を通し、モデルの担当スレッドを照合する。
    def read(model, path):
        assert threading.get_ident() in threads
        with Image.open(path) as tile:
            assert tile.size == (18, 11)
        return OCRDocument([OCRLine(model.key[0])])

    monkeypatch.setattr(service, "_create_ocr", create)
    monkeypatch.setattr(service, "_extract_document_from_path", read)

    await service.warm_up()
    await service.warm_up()
    languages = ["en", "en", "japan", "korean", "en"]
    results = await asyncio.gather(*(_page(service, lang) for lang in languages))

    assert [result.text for result in results] == languages
    assert len(previous) == 5 and len(threads) == 1
    assert list(service._ocr_cache) == [("en", "PP-OCRv5")]


# 生成中・認識中の多重取消と、待機中だけで取り消された仕事を区別する。
@pytest.mark.parametrize("phase", ["load", "predict"])
@pytest.mark.asyncio
async def test_cancel_does_not_overlap_or_close_image(monkeypatch, phase):
    service = _service(monkeypatch)
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    events = []

    # 最初の処理だけを止め、後続が開始前であることを観測する。
    def block(stage, language):
        if language == "en" and stage == phase:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)

    # 重複生成と実行順は外部モデルを使わずに記録する。
    def create(language, version):
        events.append(("load", language))
        block("load", language)
        return _Model(language, version)

    # キャンセル後でも画素が有効な間に認識を終了させる。
    def read(model, image):
        language = model.key[0]
        block("predict", language)
        assert image.getpixel((0, 0)) == (0, 0, 0)
        events.append(("done", language))
        return OCRDocument()

    monkeypatch.setattr(service, "_create_ocr", create)
    monkeypatch.setattr(service, "_extract_document_from_image", read)
    first = asyncio.create_task(_page(service, "en"))
    await asyncio.wait_for(entered.wait(), 5)
    try:
        first.cancel()
        waiting = asyncio.create_task(_page(service, "korean"))
        second = asyncio.create_task(_page(service, "japan"))
        await asyncio.sleep(0)
        first.cancel()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert not first.done()
        assert events == [("load", "en")]
    finally:
        release.set()

    with pytest.raises(asyncio.CancelledError):
        await first
    await asyncio.wait_for(second, 5)
    assert events == [("load", "en"), ("done", "en"), ("load", "japan"), ("done", "japan")]


# 初期化失敗を隠さず、次回に古い言語を返さない。
@pytest.mark.asyncio
async def test_failed_switch_does_not_reuse_old_language(monkeypatch):
    service = _service(monkeypatch)

    # 二番目の言語だけが失敗する。
    def create(language, version):
        if language == "japan":
            raise RuntimeError("load error")
        return _Model(language, version)

    monkeypatch.setattr(service, "_create_ocr", create)
    monkeypatch.setattr(service, "_extract_document_from_image", lambda *_: OCRDocument())

    await _page(service, "en")
    with pytest.raises(RuntimeError, match="load error"):
        await _page(service, "japan")
    assert not service._ocr_cache
    await _page(service, "korean")
    assert list(service._ocr_cache) == [("korean", "PP-OCRv5")]


# 一度に読む行数だけを設定で変え、画像・言語・検出条件が同じであることを確認する。
def test_batch_override_preserves_detector(monkeypatch):
    service = _service(monkeypatch)
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=dict))
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    monkeypatch.setattr(settings, "OCR_TEXT_RECOGNITION_BATCH_SIZE", 6)
    before = service._create_ocr("japan", "PP-OCRv5")

    monkeypatch.setattr(settings, "OCR_TEXT_RECOGNITION_BATCH_SIZE", 1)
    after = service._create_ocr("japan", "PP-OCRv5")

    assert after == {**before, "text_recognition_batch_size": 1}
    assert after["text_det_limit_side_len"] == settings.OCR_TEXT_DET_LIMIT_SIDE_LEN
    assert after["text_det_limit_type"] == settings.OCR_TEXT_DET_LIMIT_TYPE
    assert after["lang"] == "japan" and after["ocr_version"] == "PP-OCRv5"


# モデル名を明示したときも言語別の既定認識器を変えない。
@pytest.mark.parametrize(
    "language,recognizer",
    [
        ("japan", "PP-OCRv5_server_rec"),
        ("en", "en_PP-OCRv5_mobile_rec"),
        ("korean", "korean_PP-OCRv5_mobile_rec"),
    ],
)
def test_optional_detection_does_not_change_recognizer(monkeypatch, language, recognizer):
    service = _service(monkeypatch)
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=dict))
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    monkeypatch.setattr(settings, "OCR_V5_MOBILE_DETECTION", True)

    selected = service._create_ocr(language, "PP-OCRv5")

    assert selected["mkldnn_cache_capacity"] == 1
    assert selected["text_detection_model_name"] == "PP-OCRv5_mobile_det"
    assert selected["text_recognition_model_name"] == recognizer
    assert "lang" not in selected and "ocr_version" not in selected
    assert selected["text_det_limit_type"] == settings.OCR_TEXT_DET_LIMIT_TYPE
    assert selected["text_det_limit_side_len"] == settings.OCR_TEXT_DET_LIMIT_SIDE_LEN


# 既定設定、統合プロセス、異なる言語・版では明示した検出器を使わない。
@pytest.mark.parametrize(
    "dedicated,enabled,language,version",
    [
        (True, False, "japan", "PP-OCRv5"),
        (False, True, "japan", "PP-OCRv5"),
        (True, True, "en", "PP-OCRv3"),
        (True, True, "fr", "PP-OCRv5"),
    ],
)
def test_detection_scope(monkeypatch, dedicated, enabled, language, version):
    service = _service(monkeypatch, dedicated)
    assert settings.__class__.model_fields["OCR_V5_MOBILE_DETECTION"].default is False
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=dict))
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    monkeypatch.setattr(settings, "OCR_V5_MOBILE_DETECTION", enabled)

    selected = service._create_ocr(language, version)

    assert selected["lang"] == language and selected["ocr_version"] == version
    assert "mkldnn_cache_capacity" not in selected
    assert "text_detection_model_name" not in selected
    assert "text_recognition_model_name" not in selected


# 軽量検出器が使用できない場合に別のモデルを追加生成しない。
def test_failed_mobile_load_does_not_retry(monkeypatch):
    service = _service(monkeypatch)
    calls = []

    # オプション拒否を模擬する。
    def unavailable(**kwargs):
        calls.append(kwargs)
        raise ValueError("offline")

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=unavailable))
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    monkeypatch.setattr(settings, "OCR_V5_MOBILE_DETECTION", True)

    with pytest.raises(ValueError, match="offline"):
        service._create_ocr("japan", "PP-OCRv5")

    assert len(calls) == 1

"""縦書きの文字認識を指定済みのローカルモデルで補う。実行時に外部へ接続しない。"""

import hashlib
import math
import unicodedata
from pathlib import Path
from typing import Any

from PIL import Image

# 検証した二つの ONNX と同じ文字表だけを使い、モデルの差し替えを検出する。
_FILES = (
    ("enc.onnx", 86967805, "a73e7a9959f3412f4d0ab60c8cd0f71c29e7e29a2e52a1e184ad6f2be3b892e3"),
    ("dec.onnx", 29627936, "2e7177d2b0a59f1c612b694ed70c13971bee765cc2b2bc7bc9376e4753652f27"),
    ("vocab.txt", 24072, "c2bd4e463e91d61f0c6e9a0cdaa221a50384c4dc"),
)


# ハッシュ計算のためにモデル全体をメモリへ複製しない。
def _verify(folder: Path) -> list[Path]:
    paths = []
    for name, size, expected in _FILES:
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError("OCR_MODEL_FILE")
        with path.open("rb") as stream:
            if name == "vocab.txt":
                digest = hashlib.sha1(b"blob 24072\0" + stream.read())
            else:
                digest = hashlib.file_digest(stream, "sha256")
        if digest.hexdigest() != expected:
            raise ValueError("OCR_MODEL_DIGEST")
        paths.append(path)
    return paths


class JapaneseReader:
    """同一 OCR ワーカー内で日本語用の推論セッションを再利用する。"""

    # 有効化した専用のプロセスだけが追加の依存関係を読み込む。
    def __init__(self, folder: Path) -> None:
        import onnxruntime as ort

        from app.core.config import settings

        encoder, decoder, vocabulary = _verify(folder)
        self._tokens = vocabulary.read_text(encoding="utf-8").splitlines()
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.OCR_JAPANESE_VERTICAL_THREADS
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        if options.intra_op_num_threads == 1:
            # 単一スレッド時は他の処理を待つための空回りも無効にする。
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self._encoder = ort.InferenceSession(
            str(encoder), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._decoder = ort.InferenceSession(
            str(decoder), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def read(self, crop: Image.Image) -> tuple[str, float] | None:
        """文字列と平均対数確率から得た指標を返し、途中終了した文字は採用しない。"""
        import numpy as np

        # トークンの上限に達した文を返さず、元の認識結果に戻す。
        with crop.convert("L") as gray, gray.resize((224, 224), Image.Resampling.BILINEAR) as square:
            px = np.asarray(square, dtype=np.float32)[None, None] / 127.5 - 1
        features = self._encoder.run(None, {"pixel_values": np.repeat(px, 3, axis=1)})[0]
        ids = [2]
        log_prob = 0.0
        for _ in range(48):
            feed: dict[str, Any] = {
                "input_ids": np.asarray([ids], dtype=np.int64),
                "encoder_hidden_states": features,
            }
            scores = self._decoder.run(["logits"], feed)[0][0, -1]
            index = int(np.argmax(scores))
            if index == 3:
                start = 2 if ids[1:2] == [2] else 1
                if len(ids) <= start:
                    return None
                text = "".join(self._tokens[i] for i in ids[start:]).strip()
                if not text or any(unicodedata.category(c) == "Cc" for c in text):
                    return None
                return text, math.exp(log_prob / (len(ids) - start))
            if index == 2 and len(ids) == 1:
                ids.append(index)
                continue
            if not 4 < index < len(self._tokens):
                return None
            log_prob -= math.log(float(np.exp(scores - scores[index]).sum()))
            ids.append(index)

        return None

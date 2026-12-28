from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from app.services.ocr_service import OCRDocument, OCRLine

_Bounds = tuple[int, int, int, int]


# 文字検出の範囲外に広げず、向きが縦の矩形だけを再認識する。
def _box(line: OCRLine, width: int, height: int) -> _Bounds | None:
    points = line.bounding_box
    if not points or len(points) != 4:
        return None
    if any(len(p) != 2 for p in points):
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if not all(math.isfinite(v) for v in (*xs, *ys)):
        return None
    x, y, right, bottom = math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys))
    if x < 0 or y < 0 or right > width or bottom > height:
        return None
    return x, y, right, bottom


# 縦列の隣接条件を満たす場合だけ対象にする。小さい一文字の台詞も元データに残す。
def _near(first: _Bounds, second: _Bounds) -> bool:
    x, y, r, b = first
    u, v, p, q = second
    scale = min(r - x, p - u)
    return (
        -0.6 * scale <= max(x, u) - min(r, p) <= 0.5 * scale
        and min(b, q) - max(y, v) >= min(b - y, q - v) * 0.55
    )


# 旧認識との編集距離で列の区切りを求める。元の列が空になる候補は拒否する。
def _align(old: list[str], new: str) -> list[str] | None:
    source = "".join(old)
    if not len(old) <= len(new) <= 48 or not 4 <= len(source) <= 64:
        return None
    if not 0.7 * len(source) <= len(new) <= 1.9 * len(source):
        return None
    if any(unicodedata.category(c) == "Cc" for c in new):
        return None
    if not any("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" for c in new):
        return None

    # 一致を優先して逆にたどるため、短いグループ内だけで表を保持する。
    costs = [list(range(len(new) + 1))]
    for i, ch in enumerate(source, 1):
        prev = costs[-1]
        row = [i]
        for j, other in enumerate(new, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + int(ch != other)))
        costs.append(row)
    if costs[-1][-1] > len(new) * 0.63:
        return None

    # 新しい文字列を失わず、各列に対応する部分だけを返す。
    i, j = len(source), len(new)
    stops = [0] * (i + 1)
    while i:
        stops[i] = j
        if j and costs[i][j] == costs[i - 1][j - 1] + int(source[i - 1] != new[j - 1]):
            i -= 1
            j -= 1
        elif costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1

    parts = []
    cursor = 0
    for word in old:
        end = cursor + len(word)
        piece = new[stops[cursor]:stops[end]]
        if not piece.strip() or len(piece) > len(word) * 3:
            return None
        parts.append(piece)
        cursor = end
    return parts


# 左右の隣接関係をたどり、見開きの上下や離れた注釈を分離する。
def _groups(columns: dict[int, _Bounds]) -> list[list[int]]:
    pending = set(columns)
    groups = []
    while pending:
        ids = [pending.pop()]
        for idx in ids:
            found = {i for i in pending if _near(columns[idx], columns[i])}
            pending.difference_update(found)
            ids.extend(found)
        if 2 <= len(ids) <= 6:
            groups.append(sorted(ids, key=lambda i: -columns[i][2]))
    return groups


def refine_columns(
    image: Image.Image,
    document: OCRDocument,
    recognize: Callable[[Image.Image], tuple[str, float] | None],
) -> OCRDocument:
    """位置・検出順を保持し、グループ内の日本語縦列だけを元画像から再読する。"""
    if not 2 <= len(document.lines) <= 100:
        return document

    # 短い応答、孤立した文字、横書きの読みを上書きしない。
    columns: dict[int, _Bounds] = {}
    boxes = [_box(line, *image.size) for line in document.lines]
    for idx, box in enumerate(boxes):
        if box is None or len(document.lines[idx].text.strip()) < 2:
            continue
        x, y, r, b = box
        if 12 <= r - x and 1.6 < (b - y) / (r - x) <= 16:
            columns[idx] = box
    if not 2 <= len(columns) <= 16:
        return document

    # 他の列が混ざる場合や元の認識内容から大きく離れた場合は、その区画全体を戻す。
    output = list(document.lines)
    for ids in _groups(columns):
        left, top, right, bottom = zip(*(columns[i] for i in ids))
        x, y, r, b = min(left), min(top), max(right), max(bottom)
        n = round(min(r - x, b - y) * 0.04)
        x, y = max(0, x - n), max(0, y - n)
        r, b = min(image.width, r + n), min(image.height, b + n)
        if (r - x) * (b - y) > 500_000 or any(
            box and i not in ids and box[0] < r and x < box[2] and box[1] < b and y < box[3]
            for i, box in enumerate(boxes)
        ):
            continue
        with image.crop((x, y, r, b)) as cropped:
            result = recognize(cropped)
        if result is None or not 0.85 <= result[1] <= 1.0:
            continue
        parts = _align([output[i].text for i in ids], result[0])
        if parts:
            for idx, text in zip(ids, parts):
                output[idx] = replace(output[idx], text=text, confidence=None)

    return replace(document, lines=output)

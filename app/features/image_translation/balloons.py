"""縦書きの続きだけを一つの翻訳単位にし、元の領域番号に結果を戻す。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.features.image_translation.ocr import _Region
from app.schemas.image_translation import ImageLanguage

_END = re.compile(r"[。！？!?」』…]$")
_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")


@dataclass(frozen=True)
class TranslationUnit:
    """領域の順序と文字数を保持する。本文や位置をページ外に保存しない。"""

    indices: tuple[int, ...]
    source: str
    lengths: tuple[int, ...]

    def distribute(self, value: str) -> dict[int, str] | None:
        """韓国語の単語を分断せずに配分する。短過ぎる回答の補完や複製は行わない。"""
        if len(self.indices) == 1:
            return {self.indices[0]: value}

        # 画面で一つの空白を挟んで連結する。明示的な改行・連続空白には境界を置かない。
        text = value.strip()
        cuts = [m.start() for m in re.finditer(r"(?<=\S) (?=[^\s,.;:!?…。，”’])", text)]
        if len(cuts) < len(self.indices) - 1:
            return None

        # 各列の原文の長さを目安にし、後続の全列に一語以上を予約する。
        start = cursor = used = 0
        result = {}
        size = sum(self.lengths)
        for pos, idx in enumerate(self.indices[:-1]):
            used += self.lengths[pos]
            limit = len(cuts) - (len(self.indices) - pos - 2)
            selected = min(range(cursor, limit), key=lambda j: abs(cuts[j] * size - len(text) * used))
            result[idx] = text[start:cuts[selected]]
            start, cursor = cuts[selected] + 1, selected + 1
        result[self.indices[-1]] = text[start:]
        return result


# 確定済みの日本語の縦列だけをまとめる。単独の記号や短い台詞は従来通り個別に訳す。
def _candidate(region: _Region) -> bool:
    left, top, right, bottom = region.bounds
    return (
        not region.needs_review
        and not region.clipped
        and region.writing_mode == "vertical-rtl"
        and 2 <= len(region.text) <= 96
        and 12 <= right - left
        and 1.6 * (right - left) < bottom - top <= 16 * (right - left)
        and bool(_JAPANESE.search(region.text))
    )


# 右から左へ進む同じ段の列を照合する。句点の後の別の台詞はつながない。
def _continues(a: _Region, b: _Region) -> bool:
    x, y, r, bottom = a.bounds
    u, v, p, q = b.bounds
    scale = min(r - x, p - u)
    return (
        a.tile_top == b.tile_top and x > u and r > p
        and not _END.search(a.text) and not b.text.startswith(("「", "『"))
        and -0.6 * scale <= x - p <= 0.5 * scale
        and min(bottom, q) - max(y, v) >= min(bottom - y, q - v) * 0.55
        and max(r - x, p - u) <= scale * 2
    )


# 別の検出領域・吹き出しまで含んでしまう候補は元の個別入力に戻す。
def _isolated(regions: list[_Region], indices: tuple[int, ...]) -> bool:
    xs, ys, rs, bs = zip(*(regions[i].bounds for i in indices), strict=True)
    x, y, r, b = min(xs), min(ys), max(rs), max(bs)
    return (r - x) * (b - y) <= 500_000 and not any(
        i not in indices and x < other.bounds[2] and other.bounds[0] < r
        and y < other.bounds[3] and other.bounds[1] < b
        for i, other in enumerate(regions)
    )


def translation_units(
    regions: list[_Region], target: ImageLanguage
) -> list[TranslationUnit]:
    """元の読取順を維持し、要確認の列を越えずに翻訳する。異なる位置の同文を統合しない。"""
    units = []
    i = 0
    while i < len(regions):
        if regions[i].needs_review:
            i += 1
            continue

        # 途中でページのバッチ境界に当たっても一文を異なる要求に分けない。
        end = i + 1
        if target == "ko" and _candidate(regions[i]):
            while end < len(regions) and _candidate(regions[end]) and _continues(
                regions[end - 1], regions[end]
            ):
                end += 1
        ids = tuple(range(i, end))
        texts = [regions[j].text for j in ids]
        source = "".join(texts)

        # 短い相づちの連続は訳語数が不足しやすいので元の単位を使う。
        if (
            2 <= len(ids) <= 6 and len(ids) * 4 <= len(source) <= 192
            and _isolated(regions, ids)
        ):
            units.append(TranslationUnit(ids, source, tuple(map(len, texts))))
        else:
            units.extend(TranslationUnit((j,), regions[j].text, (len(regions[j].text),)) for j in ids)
        i = end
    return units

from __future__ import annotations

import asyncio
import logging
from time import perf_counter_ns
from typing import Protocol

from anyio.to_thread import run_sync

from app.features.image_translation.balloons import TranslationUnit, translation_units
from app.features.image_translation.ocr import (
    ImageInputError,
    ImageOcr,
    decode_image,
    recognize_page,
)
from app.schemas.image_translation import (
    ImageLanguage,
    ImagePageState,
    ImagePageTranslation,
    ImageTranslationSegment,
)

logger = logging.getLogger(__name__)

_PAGE_CONCURRENCY = 4
_TRANSLATION_CHUNK = 20


class TextTranslation(Protocol):
    """同じ順序で受け取ったテキストの翻訳を返す既存の翻訳契約。"""

    async def translate_batch(self, texts: list[str], type_name: str) -> list[str]:
        """入力と同数の翻訳を順番どおり返す。"""
        ...


class ImageOcrUnavailable(RuntimeError):
    """画像 OCR が実行できず、今回のページ結果を確定できなかった。"""


class ImageTranslationService:
    """OCR 領域と翻訳を結び付け、回やジョブの状態を持たずにページ処理を行う。"""

    def __init__(self, ocr: ImageOcr, translation: TextTranslation) -> None:
        self._ocr = ocr
        self._translation = translation
        self._page_slots = asyncio.Semaphore(_PAGE_CONCURRENCY)
        # ページ内の並行処理を増やしても、全ページ合計の上流同時接続数は従来の上限を守る。
        self._translation_slots = asyncio.Semaphore(_PAGE_CONCURRENCY)

    async def translate_page(
        self,
        contents: bytes,
        content_type: str,
        source_language: ImageLanguage,
        target_language: ImageLanguage,
        *,
        timings: dict[str, int] | None = None,
    ) -> ImagePageTranslation:
        """静止画像を処理し、失敗時も確定済みの領域を返す。"""
        if source_language == target_language:
            raise ImageInputError(400, "INVALID_LANGUAGE_PAIR")

        # CPU の同時使用を制限し、デコード後の全画像は OCR が終わるまでだけ保持する。
        # 待機・画像変換・認識・翻訳を別々に測る。画像・本文・ID はログへ渡さない。
        queued = perf_counter_ns()
        async with self._page_slots:
            admitted = perf_counter_ns()
            image = await run_sync(decode_image, contents, content_type)
            with image:
                decoded = perf_counter_ns()
                width, height = image.size
                try:
                    regions, geometry_needs_review = await recognize_page(
                        image, source_language, self._ocr
                    )
                except Exception as exc:
                    logger.warning(
                        "Page OCR failed. error_type=%s ocr_ms=%d",
                        type(exc).__name__, (perf_counter_ns() - decoded) // 1_000_000,
                    )
                    raise ImageOcrUnavailable from exc

            # 対応関係を保持したまま、翻訳済み領域は後続の失敗時にも返す。
            recognized = perf_counter_ns()
            units = translation_units(regions, target_language)
            planned = perf_counter_ns()
            review: set[int] = set()
            translations = await self._translate_units(units, target_language, review)
            translated = perf_counter_ns()

        # OCR 検出の完了、確認が必要な領域、翻訳失敗を異なる状態として返す。
        segments = [
            ImageTranslationSegment(
                segment_id=f"segment-{index}",
                reading_order=index,
                source_text=region.text,
                translated_text=translations.get(index),
                polygon=region.polygon,
                confidence=None,
                writing_mode=region.writing_mode,
                needs_review=region.needs_review or index in review or index not in translations,
            )
            for index, region in enumerate(regions)
        ]
        ocr_needs_review = bool(review) or geometry_needs_review or any(region.needs_review for region in regions)
        translation_failed = any(
            not region.needs_review and index not in review and index not in translations
            for index, region in enumerate(regions)
        )
        state: ImagePageState = "READY" if segments else "NO_TEXT"
        if ocr_needs_review or translation_failed:
            state = "FAILED"
        result = ImagePageTranslation(
            width_px=width,
            height_px=height,
            ocr_contract_version=1,
            segments=segments,
            state=state,
        )
        if state == "FAILED":
            result.error_code = (
                "TRANSLATION_TEMPORARY" if translation_failed else "OCR_UNCERTAIN"
            )
            result.retryable = translation_failed

        # 内部レスポンスには同じ要求の時刻差だけを渡す。並列バッチの経過時間は合算しない。
        elapsed = {
            "queue": (admitted - queued) // 1_000_000,
            "decode": (decoded - admitted) // 1_000_000,
            "ocr": (recognized - decoded) // 1_000_000,
            "plan": (planned - recognized) // 1_000_000,
            "translate": (translated - planned) // 1_000_000,
            "total": (perf_counter_ns() - queued) // 1_000_000,
        }
        if timings is not None:
            timings.update(elapsed)

        # 専用ランチャーの INFO が無効でも短いページを失わない。集計対象の一行だけを出力する。
        logger.warning(
            "image_page state=%s queue_ms=%d decode_ms=%d ocr_ms=%d translate_ms=%d total_ms=%d "
            "plan_ms=%d regions=%d units=%d",
            state, elapsed["queue"], elapsed["decode"], elapsed["ocr"], elapsed["translate"],
            elapsed["total"], elapsed["plan"], len(regions), len(units),
        )
        return result

    # アイテムの位置を維持し、失敗した単位だけを未翻訳のまま残す。
    async def _translate_units(
        self, eligible: list[TranslationUnit], target_language: ImageLanguage, review: set[int]
    ) -> dict[int, str]:
        translations: dict[int, str] = {}

        # 一つの要求だけを実行し、通信失敗時は欠けた領域をそのまま再試行対象に残す。
        async def submit(chunk: list[TranslationUnit]) -> None:
            texts = [unit.source for unit in chunk]
            try:
                async with self._translation_slots:
                    values = await self._translation.translate_batch(
                        texts, type_name=f"IMAGE_{target_language}"
                    )
                if len(values) != len(texts) or any(
                    not isinstance(value, str) or not value.strip() for value in values
                ):
                    raise ValueError("Invalid image translation batch")
            except Exception as exc:
                logger.warning("Page translation batch failed. error_type=%s", type(exc).__name__)
                return

            # 完了順序に依存せず元の領域へ戻す。短い訳を繰り返したり有料で再要求したりしない。
            for unit, value in zip(chunk, values, strict=True):
                assigned = unit.distribute(value)
                if assigned is None:
                    review.update(unit.indices)
                    translations[unit.indices[0]] = value
                else:
                    translations.update(assigned)

        # 一枚につき最大二つの処理を並行させる。取消時は進行中の子処理も終了してから戻る。
        if len(eligible) <= _TRANSLATION_CHUNK:
            if eligible:
                await submit(eligible)
            return translations

        pending = iter(range(0, len(eligible), _TRANSLATION_CHUNK))

        # 次の単位は前の応答後にのみ取得する。割当中に await しないため重複しない。
        async def worker() -> None:
            for start in pending:
                await submit(eligible[start : start + _TRANSLATION_CHUNK])

        async with asyncio.TaskGroup() as group:
            group.create_task(worker())
            group.create_task(worker())
        return translations

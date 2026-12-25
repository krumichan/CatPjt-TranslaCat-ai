import asyncio
import io
import logging
import os
import tempfile
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps

from app.core.config import settings
from app.services.ocr_scheduler import OcrScheduler, finish_ocr_thread

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRLine:
    text: str
    bounding_box: list[list[float]] | None = None
    confidence: float | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bounding_box": self.bounding_box,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class OCRDocument:
    lines: list[OCRLine] = field(default_factory=list)

    @property
    def text(self) -> str:
        # Equal text at different positions belongs to different receipts.
        return "\n".join(line.text for line in self.lines)


class OCRService:
    # 언어·버전별 모델 캐시와 초기화·예측 잠금을 만든다. 모델은 최초 요청이나 예열에서 준비한다.
    def __init__(self) -> None:
        self._ocr_cache: dict[tuple[str, str], Any] = {}
        self._create_lock = asyncio.Lock()
        self._predict_lock = asyncio.Lock()
        self._scheduler = OcrScheduler(settings.OCR_MAX_PENDING)

    # 단일 모델의 예측 잠금을 유지한다. 모델 준비와 순번 대기를 제외하고 실제 실행 시간만 잰다.
    async def _predict(
        self, operation: Callable[[], OCRDocument], *, realtime: bool
    ) -> OCRDocument:
        async with self._predict_lock:
            started = perf_counter()
            try:
                return await finish_ocr_thread(operation)
            finally:
                logger.info(
                    "OCR lane=%s predict_ms=%.1f",
                    "camera" if realtime else "document",
                    (perf_counter() - started) * 1000,
                )

    async def warm_up(self) -> None:
        await self._get_ocr(settings.OCR_LANGUAGE)

    async def extract_text_from_upload(
        self,
        file: UploadFile,
        ocr_language: str | None = None,
    ) -> str:
        return (await self.extract_document_from_upload(file, ocr_language)).text

    # 업로드 형식과 크기를 확인해 이미지의 텍스트·좌표를 반환한다. 기록한 임시 파일은 성공·실패와 관계없이 정리한다.
    async def extract_document_from_upload(
        self,
        file: UploadFile,
        ocr_language: str | None = None,
    ) -> OCRDocument:
        self._validate_file(file)
        contents = await file.read(settings.OCR_MAX_FILE_SIZE + 1)

        if len(contents) > settings.OCR_MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="이미지 파일 크기가 너무 큽니다.",
            )

        # 원래 파일과 한도를 검사한 뒤에만 OCR에 전달할 임시 파일을 만든다.
        suffix = Path(file.filename or "").suffix.lower()
        async with self._scheduler.slot(realtime=False):
            language = (ocr_language or settings.OCR_LANGUAGE).strip()
            ocr = await self._get_ocr(language)

            # 순번을 받은 뒤에만 임시 파일을 만들고 작업 스레드가 끝난 뒤 삭제한다.
            temp_file_path = self._write_temp_file(contents, suffix)
            try:
                return await self._predict(
                    partial(self._extract_document_from_path, ocr, temp_file_path),
                    realtime=False,
                )
            finally:
                Path(temp_file_path).unlink(missing_ok=True)

    async def extract_document_from_image(
        self,
        image: Image.Image,
        *,
        ocr_language: str,
        ocr_version: str,
        realtime: bool = False,
    ) -> OCRDocument:
        """정규화한 이미지 좌표를 유지한다. 카메라와 문서 타일 각각 한 장씩 배정한다."""
        async with self._scheduler.slot(realtime=realtime):
            ocr = await self._get_ocr(ocr_language, ocr_version=ocr_version)
            return await self._predict(
                partial(self._extract_document_from_image, ocr, image), realtime=realtime
            )

    # OCR が終了するまで一時ファイルを保持し、再縮小・損失圧縮を避ける。
    def _extract_document_from_image(self, ocr: Any, image: Image.Image) -> OCRDocument:
        with tempfile.TemporaryDirectory(prefix="image-ocr-") as directory:
            path = str(Path(directory) / "page.png")
            image.save(path, format="PNG", compress_level=1)

            return self._extract_document_from_path(ocr, path)

    # 업로드의 MIME과 파일 확장자를 각각 확인한다. 허용하지 않는 입력은 바이트를 소비하기 전에 400으로 돌려준다.
    def _validate_file(self, file: UploadFile) -> None:
        content_type = file.content_type
        suffix = Path(file.filename or "").suffix.lower()

        if content_type not in settings.OCR_ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=400,
                detail="지원하지 않는 이미지 형식입니다.",
            )

        if suffix not in settings.OCR_ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="지원하지 않는 이미지 확장자입니다.",
            )

    def _write_temp_file(self, contents: bytes, suffix: str) -> str:
        processed_contents, processed_suffix = self._preprocess_image(contents, suffix)

        with tempfile.NamedTemporaryFile(delete=False, suffix=processed_suffix) as temp_file:
            temp_file.write(processed_contents)
            return temp_file.name

    # EXIF 방향과 모드 및 크기를 보정해 JPEG를 반환한다. 전처리가 실패하면 원래 바이트와 확장자를 OCR에 넘긴다.
    def _preprocess_image(self, contents: bytes, suffix: str) -> tuple[bytes, str]:
        try:
            image = Image.open(io.BytesIO(contents))
            image = ImageOps.exif_transpose(image)

            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")

            image = self._resize_image_safely(image)

            output = io.BytesIO()
            if image.mode == "L":
                image = image.convert("RGB")

            # 방향과 색 모드 및 크기를 맞춘 뒤에만 정해진 JPEG 품질로 인코딩한다.
            image.save(
                output,
                format="JPEG",
                quality=settings.OCR_IMAGE_QUALITY,
                optimize=True,
            )

            return output.getvalue(), ".jpg"
        except Exception as exc:
            logger.warning("Receipt image preprocessing failed. error_type=%s", type(exc).__name__)
            return contents, suffix

    # 픽셀 가로·세로 및 전체 면적 한도를 모두 적용해 비율을 유지한다. 한도 안이면 입력 이미지를 그대로 돌려준다.
    def _resize_image_safely(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        max_width = settings.OCR_MAX_IMAGE_WIDTH
        max_height = settings.OCR_MAX_IMAGE_HEIGHT
        max_pixels = settings.OCR_MAX_IMAGE_PIXELS

        ratio = min(
            max_width / width if width > max_width else 1.0,
            max_height / height if height > max_height else 1.0,
        )

        # 세로·가로 한도를 계산한 뒤 전체 픽셀 제한이 더 작으면 그 비율까지 낮춘다.
        if width * height > max_pixels:
            pixel_ratio = (max_pixels / (width * height)) ** 0.5
            ratio = min(ratio, pixel_ratio)

        if ratio < 1.0:
            new_width = max(1, int(width * ratio))
            new_height = max(1, int(height * ratio))
            logger.info(
                "OCR 이미지 리사이즈: %sx%s -> %sx%s",
                width,
                height,
                new_width,
                new_height,
            )
            return image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        return image

    # 언어와 모델 버전별로 캐시를 조회한다. 버전을 생략하면 기존 설정을 쓰고 생성에 성공한 모델만 저장한다.
    async def _get_ocr(self, language: str, *, ocr_version: str | None = None) -> Any:
        version = ocr_version or settings.OCR_VERSION
        cache_key = (language, version)

        if cache_key in self._ocr_cache:
            return self._ocr_cache[cache_key]

        # 생성 잠금을 기다리는 사이 다른 요청이 넣은 모델을 재사용하도록 캐시를 다시 확인한다.
        async with self._create_lock:
            if cache_key not in self._ocr_cache:
                self._ocr_cache[cache_key] = await finish_ocr_thread(
                    partial(self._create_ocr, language, version)
                )

        return self._ocr_cache[cache_key]

    # 지정 언어와 버전으로 PaddleOCR을 생성한다. 신형 옵션을 사용할 수 없는 오류에서는 호환 옵션으로 한 번 더 시도한다.
    def _create_ocr(self, language: str, ocr_version: str) -> Any:
        # 모델 모듈이 설정을 읽기 전에 기본값을 넣는다. 프로세스에 이미 명시된 값은 유지한다.
        os.environ.setdefault(
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK",
            str(settings.PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK),
        )

        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR가 설치되어 있지 않습니다. requirements.txt를 확인해주세요."
            ) from exc

        try:
            return PaddleOCR(
                lang=language,
                ocr_version=ocr_version,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_recognition_batch_size=settings.OCR_TEXT_RECOGNITION_BATCH_SIZE,
                text_det_limit_side_len=settings.OCR_TEXT_DET_LIMIT_SIDE_LEN,
                text_det_limit_type=settings.OCR_TEXT_DET_LIMIT_TYPE,
                enable_mkldnn=settings.OCR_ENABLE_MKLDNN,
                cpu_threads=settings.OCR_CPU_THREADS,
            )
        # 신형 옵션으로 생성할 때 TypeError 또는 ValueError가 나면 기존 인자 조합으로 다시 시도한다.
        except (TypeError, ValueError):
            logger.info(
                "PaddleOCR 3.x 파라미터 초기화에 실패하여 2.x 호환 파라미터로 재시도합니다."
            )
            return PaddleOCR(
                use_angle_cls=True,
                lang=language,
                ocr_version=ocr_version,
                enable_mkldnn=settings.OCR_ENABLE_MKLDNN,
                cpu_threads=settings.OCR_CPU_THREADS,
            )

    # PaddleOCR 버전에 맞는 호출로 로컬 파일을 인식해 공통 문서를 반환한다. 실패는 500 오류로 보고한다.
    def _extract_document_from_path(self, ocr: Any, image_path: str) -> OCRDocument:
        try:
            if hasattr(ocr, "predict"):
                result = ocr.predict(input=image_path)
            else:
                result = ocr.ocr(image_path, cls=True)

            lines = self._collect_lines(result)
        except Exception as exc:
            logger.warning("OCR failed. error_type=%s", type(exc).__name__)
            raise HTTPException(
                status_code=500,
                detail="OCR 처리 중 오류가 발생했습니다.",
            ) from exc

        return OCRDocument(lines=lines)

    # PaddleOCR의 세대별 응답 또는 페이지 반복자에서 텍스트와 좌표·신뢰도를 읽어 입력 순서대로 돌려준다.
    def _collect_lines(self, value: Any) -> list[OCRLine]:
        if value is None:
            return []
        if not isinstance(value, (dict, list, tuple, str)) and hasattr(value, "json"):
            json_value = value.json() if callable(value.json) else value.json
            return self._collect_lines(json_value)

        # 새 형식의 배열은 각 텍스트와 같은 위치의 상자·점수를 연결한다. 순서나 중복 텍스트를 합치지 않는다.
        if isinstance(value, dict):
            texts = value.get("rec_texts")
            if texts is not None:
                boxes = value.get("rec_polys")
                if boxes is None:
                    boxes = value.get("dt_polys")
                scores = value.get("rec_scores")
                return [
                    OCRLine(
                        text=str(text).strip(),
                        bounding_box=self._coerce_box(boxes[index])
                        if boxes is not None and index < len(boxes)
                        else None,
                        confidence=float(scores[index])
                        if scores is not None and index < len(scores)
                        else None,
                    )
                    for index, text in enumerate(texts)
                    if str(text).strip()
                ]
            lines: list[OCRLine] = []
            for nested in value.values():
                if isinstance(nested, (dict, list, tuple)):
                    lines.extend(self._collect_lines(nested))
            return lines

        # 구형 단일 인식 행을 먼저 식별하고 나머지 배열이면 하위 페이지·행을 재귀적으로 펼친다.
        if isinstance(value, (list, tuple)):
            if (
                len(value) == 2
                and isinstance(value[1], (list, tuple))
                and value[1]
                and isinstance(value[1][0], str)
            ):
                return [
                    OCRLine(
                        text=value[1][0].strip(),
                        bounding_box=self._coerce_box(value[0]),
                        confidence=float(value[1][1]) if len(value[1]) > 1 else None,
                    )
                ]
            return [line for item in value for line in self._collect_lines(item)]
        # Paddle predict can return a generator of per-image results.
        if not isinstance(value, str) and hasattr(value, "__iter__"):
            return [line for item in value for line in self._collect_lines(item)]
        return []

    @staticmethod
    def _coerce_box(value: Any) -> list[list[float]] | None:
        try:
            return [[float(point[0]), float(point[1])] for point in value]
        except (TypeError, ValueError, IndexError):
            return None

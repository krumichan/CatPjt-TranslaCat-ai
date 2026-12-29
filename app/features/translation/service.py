import asyncio
import json
import logging
from time import perf_counter_ns
from typing import Any

from app.ai.call_timing import collect_call_timing
from app.ai.ports import TextGenerationProvider
from app.common.collection_utils import chunk_list

logger = logging.getLogger(__name__)
_phase_logger = logging.getLogger(__name__ + ".phases")
_IMAGE_TASKS = frozenset({"IMAGE_ja", "IMAGE_ko", "IMAGE_en"})


class TranslationService:
    # 번역 공급자·배치 최대 크기·동시 실행 한도를 구성한다.
    # 하나의 세마포어를 단일과 배치 호출에서 공유한다.
    def __init__(
        self,
        provider: TextGenerationProvider,
        batch_size: int = 20,
        concurrency: int = 20,
    ) -> None:
        if batch_size < 1 or concurrency < 1:
            raise ValueError("batch_size and concurrency must be positive")
        self.provider = provider
        self.batch_size = batch_size
        self._concurrency = concurrency
        self.semaphore = asyncio.Semaphore(concurrency)

    # 기존 공급자 선택과 재시도를 그대로 두고 이미지 번역 요청의 슬롯 대기와 공급자 시간을 구분한다.
    async def _image_call(self, task: str, data: str, schema: dict | None, count: int) -> Any:
        queued = perf_counter_ns()
        async with self.semaphore:
            started = perf_counter_ns()
            ok = False
            try:
                # 공급자 호출의 내부 구간은 기존 provider_ms에 포함된다.
                with collect_call_timing() as timing:
                    result = await self.provider.call(type_name=task, data=data, schema=schema)
                ok = True
                return result
            finally:
                # 응답 오류나 취소 시에도 원문·답변·식별자 없이 숫자와 완료 여부만 기록한다.
                finished = perf_counter_ns()
                wait_ms = (started - queued) // 1_000_000
                provider_ms = (finished - started) // 1_000_000
                # 기존 대시보드의 집계 형식과 호출당 기록 횟수를 보존한다.
                logger.warning(
                    "image_ai returned=%s items=%d slot_ms=%d provider_ms=%d",
                    ok, count, wait_ms, provider_ms,
                )

                # 계측 가능한 공급자에 한해 진단 값을 기록한다. 기존 집계와 필드명이 다르다.
                if timing.elapsed or timing.sends:
                    _phase_logger.warning(
                        "image_phases ok=%d items=%d wait_ms=%d elapsed_ms=%d "
                        "cooldown_us=%d pool_us=%d sdk_us=%d decode_us=%d calls=%d "
                        "input_tokens=%d output_tokens=%d cached_tokens=%d reasoning_tokens=%d",
                        int(ok), count, wait_ms, provider_ms, *timing.numbers(),
                    )

    # 단일 요청도 배치와 같은 동시성 제한을 사용하고 실패를 호출자에게 전달한다.
    async def translate_single(self, text: str, type_name: str) -> str:
        if type_name in _IMAGE_TASKS:
            return self._validate_single_result(await self._image_call(type_name, text, None, 1))
        async with self.semaphore:
            result = await self.provider.call(type_name=type_name, data=text, schema=None)
        return self._validate_single_result(result)

    # 입력을 정해진 크기로 나눠 번역한 뒤 원래 순서로 연결한다.
    # 조각이 실패하면 남은 작업을 정리하고 예외를 전파한다.
    async def translate_batch(self, texts: list[str], type_name: str) -> list[str]:
        if not texts:
            return []

        # 한 묶음으로 끝나는 만화는 별도 태스크·결과 배열 없이 동일한 개수 검증을 거친다.
        if type_name in _IMAGE_TASKS and len(texts) <= self.batch_size:
            return await self._translate_chunk(type_name, texts)

        # 한 요청에서는 슬롯 수까지만 작업을 만들고 조각은 작업자가 빌 때 꺼낸다.
        count = (len(texts) + self.batch_size - 1) // self.batch_size
        chunks = enumerate(chunk_list(texts, self.batch_size))
        results: list[list[str]] = [[] for _ in range(count)]
        failed = False

        # 같은 이벤트 루프에서 다음 조각의 번호와 내용을 한 번에 꺼내 완료 순서와 무관하게 배치한다.
        async def translate_pending() -> None:
            nonlocal failed
            try:
                for index, chunk in chunks:
                    if failed:
                        return
                    results[index] = await self._translate_chunk(type_name, chunk)
            except BaseException:
                failed = True
                raise

        # 실패한 작업의 예외를 그대로 전달하고 먼저 시작한 다른 작업도 반드시 회수한다.
        tasks = [
            asyncio.create_task(translate_pending())
            for _ in range(min(count, self._concurrency))
        ]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # 한 조각이 실패하면 대기 중인 호출을 취소하고 부분 성공을 반환하지 않는다.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return [item for chunk in results for item in chunk]

    # 한 문장은 기존 단일 호출을 재사용하고 여러 문장은 배열로 요청한다.
    # 입력마다 비어 있지 않은 문자열이 있어야 한다.
    async def _translate_chunk(self, type_name: str, chunk: list[str]) -> list[str]:
        # 기존 단일 항목 Provider 입력 형식은 보존한다.
        if len(chunk) == 1:
            return [await self.translate_single(chunk[0], type_name)]

        # 다중 입력에서는 배열 응답을 지정한다.
        # 조각별 슬롯을 확보하고 난 뒤에만 같은 배열을 전송한다.
        schema = {"type": "ARRAY", "items": {"type": "STRING"}}
        if type_name in _IMAGE_TASKS:
            payload = json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))
            result = await self._image_call(type_name, payload, schema, len(chunk))
        else:
            async with self.semaphore:
                result = await self.provider.call(
                    type_name=type_name,
                    data=json.dumps(chunk, ensure_ascii=False),
                    schema=schema,
                )

        # 모델 출력의 개수·타입·공백 여부는 코드에서 확인한다. 원문/응답은 로그에 남기지 않는다.
        if not isinstance(result, list) or len(result) != len(chunk):
            raise ValueError("TRANSLATION_RESPONSE_INVALID: expected one string per input")
        return [self._validate_single_result(item) for item in result]

    @staticmethod
    def _validate_single_result(result: Any) -> str:
        if not isinstance(result, str) or not result.strip():
            raise ValueError("TRANSLATION_RESPONSE_INVALID: expected a nonblank string")
        # 따옴표와 대괄호는 실제 대사/본문일 수 있으므로 응답을 임의로 복구하지 않는다.
        return result

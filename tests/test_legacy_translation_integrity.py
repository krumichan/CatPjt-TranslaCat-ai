import asyncio

import pytest

from app.ai.providers.openai.response import OpenAIProviderResponseError
from app.features.translation.service import TranslationService


class FakeProvider:
    # 지정 결과 또는 오류를 사용할 번역 대역과 호출 로그를 준비한다.
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    # 번역 인수를 기록하고 설정된 오류가 있으면 전달하며, 그렇지 않으면 고정 결과를 반환한다.
    async def call(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


# 문장부호가 포함된 단일 번역 응답을 한 번 받아 인용부호와 괄호가 그대로 반환되는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("text", ['"안녕."', "'안녕.'", "[회상]", "『문』"])
async def test_single_preserves_dialogue_quotes_and_brackets(text):
    # 준비
    provider = FakeProvider(text)
    service = TranslationService(provider)

    # 실행
    result = await service.translate_single("原文", "EPISODE")

    # 검증
    assert result == text
    assert len(provider.calls) == 1


# 단건 결과가 비어 있거나 문자열이 아니면 변환이나 추가 호출 없이 정해진 응답 오류를 내는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, 17, True, {}, ["문장"], "", " \n "])
async def test_single_rejects_invalid_values_without_coercion(result):
    # 준비
    provider = FakeProvider(result)
    service = TranslationService(provider)

    # 실행 / 검증
    with pytest.raises(ValueError, match="TRANSLATION_RESPONSE_INVALID"):
        await service.translate_single("原文", "EPISODE")
    assert len(provider.calls) == 1


# 배치 결과의 길이·항목 유형이 계약과 다르면 분할 보정 없이 한 번의 실행에서 오류를 내는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        "문장",
        ["하나"],
        ["하나", "둘", "셋"],
        ["하나", None],
        ["하나", 2],
        ["하나", True],
        ["하나", {}],
        ["하나", " \n"],
    ],
)
async def test_batch_rejects_invalid_values_without_recursive_repair(result):
    # 준비
    provider = FakeProvider(result)
    service = TranslationService(provider)

    # 실행 / 검증
    with pytest.raises(ValueError, match="TRANSLATION_RESPONSE_INVALID"):
        await service.translate_batch(["一", "二"], "EPISODE")
    assert len(provider.calls) == 1


# 단일·복수 항목에서 제공자 거절·제한·응답 형식 오류가 빈 번역으로 결과에 들어가지 않고 그대로 전달되는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("texts", [["一"], ["一", "二"]])
@pytest.mark.parametrize("reason", ["REFUSAL", "OUTPUT_TOKEN_LIMIT", "JSON_INVALID"])
async def test_provider_failure_is_not_retried_or_converted_to_blank(texts, reason):
    # 준비: 잘못된 JSON과 거절도 동일한 호출에서 드러나야 한다.
    error = OpenAIProviderResponseError(
        "synthetic safe failure", reason_code=reason, retryable=False
    )
    provider = FakeProvider(error=error)
    service = TranslationService(provider)

    # 실행 / 검증
    with pytest.raises(OpenAIProviderResponseError) as caught:
        await service.translate_batch(texts, "EPISODE")
    assert caught.value is error
    assert len(provider.calls) == 1


# 한 항목으로 나뉜 조각들도 같은 동시 제한을 따르고 완성 순서가 입력 목록과 일치하는지 확인한다.
@pytest.mark.asyncio
async def test_singleton_chunks_obey_concurrency_and_preserve_order():
    # 준비: 첫 호출을 지연시켜도 모든 단일 조각이 같은 동시성 제한을 거친다.
    active = 0
    peak = 0
    calls = []

    class OrderedProvider:
        # 동시에 진입한 호출 수를 추적하고 지연 후 입력별 표식이 있는 결과를 반환한다.
        async def call(self, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            calls.append(kwargs)
            await asyncio.sleep(0.01)
            active -= 1
            return kwargs["data"] + " 번역"

    service = TranslationService(OrderedProvider(), batch_size=1, concurrency=1)

    # 실행
    result = await service.translate_batch(["一", "二", "三"], "EPISODE")

    # 검증
    assert result == ["一 번역", "二 번역", "三 번역"]
    assert peak == 1
    assert len(calls) == 3


# 정상 배치는 문자열을 보존하고 이어서 빈 입력을 전달해 추가 제공자 호출 없이 빈 결과를 반환하는지 확인한다.
@pytest.mark.asyncio
async def test_valid_batch_preserves_strings_and_empty_input_does_not_call():
    # 준비
    expected = ['"대사"', "[회상]"]
    provider = FakeProvider(expected)
    service = TranslationService(provider)

    # 실행
    result = await service.translate_batch(["一", "二"], "EPISODE")

    # 정상 호출의 결과를 받은 뒤 빈 목록도 처리해 호출 카운터가 한 건인지를 검증한다.
    empty = await service.translate_batch([], "EPISODE")

    # 검증
    assert result == expected
    assert empty == []
    assert len(provider.calls) == 1

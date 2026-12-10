from types import SimpleNamespace

import pytest

from app.ai.providers.openai.profile_execution import decode_profile_response
from app.ai.providers.openai.response import OpenAIProviderResponseError


# 최상단과 중첩 객체의 중복 키를 각각 비재시도 오류로 판정하는지 확인한다.
@pytest.mark.parametrize("raw", ['{"s0":"a","s0":"b"}', '{"items":{"s0":"a","s0":"b"}}'])
def test_profile_rejects_duplicate_raw_json_keys(raw):
    # 준비
    response = SimpleNamespace(status="completed", output=[], output_text=raw)

    # 실행 / 검증
    with pytest.raises(OpenAIProviderResponseError) as caught:
        decode_profile_response(response, structured=True)
    assert caught.value.reason_code == "DUPLICATE_JSON_KEY"
    assert caught.value.retryable is False


# 따옴표를 이스케이프한 정상 문자열을 보존하고 구문이 잘못된 JSON은 별도 오류로 거절하는지 확인한다.
def test_profile_preserves_valid_keyed_strings_and_rejects_invalid_json():
    # 준비
    valid = SimpleNamespace(status="completed", output=[], output_text='{"s0":"\\"가자\\""}')
    invalid = SimpleNamespace(status="completed", output=[], output_text='{"s0":broken}')

    # 실행 / 검증
    assert decode_profile_response(valid, structured=True) == {"s0": '"가자"'}

    # 정상 경로를 확인한 뒤 JSON 값으로 허용되지 않는 토큰을 별도로 해석해 구문 오류 코드를 대조한다.
    with pytest.raises(OpenAIProviderResponseError) as caught:
        decode_profile_response(invalid, structured=True)
    assert caught.value.reason_code == "JSON_INVALID"


# 표준 JSON 숫자가 아닌 상수를 구조화 응답에 허용하지 않는지 검증한다.
@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_profile_rejects_non_json_numeric_constants(constant):
    # 준비
    response = SimpleNamespace(
        status="completed", output=[], output_text='{"value":' + constant + "}"
    )

    # 실행 / 검증
    with pytest.raises(OpenAIProviderResponseError) as caught:
        decode_profile_response(response, structured=True)
    assert caught.value.reason_code == "JSON_INVALID"

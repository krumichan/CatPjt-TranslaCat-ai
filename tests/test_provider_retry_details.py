from types import SimpleNamespace

import pytest

from app.common.provider_retry import retry_after_details


# 제공자 예외 속성의 유효한 대기값만 올림·상한을 적용해 공개 재시도 메타데이터로 만드는지 확인한다.
@pytest.mark.parametrize(
    "attribute,expected",
    [
        (1.25, 2),
        (100_000, 86_400),
        (True, None),
        (0, None),
        (-1, None),
        (float("nan"), None),
        (float("inf"), None),
    ],
)
def test_retry_metadata_accepts_only_finite_typed_cooldown(attribute, expected):
    # 준비
    failure = RuntimeError("secret 900 seconds")
    failure.retry_after_seconds = attribute

    # 실행
    result = retry_after_details(failure)

    # 검증
    assert result == ({} if expected is None else {"retryAfterSeconds": expected})


# SDK 응답 헤더의 숫자 초와 밀리초는 처리하고, 날짜 문자열이나 비유한 값은 재시도 힌트로 사용하지 않는지 확인한다.
@pytest.mark.parametrize(
    "headers,expected",
    [
        ({"retry-after-ms": "1250"}, 2),
        ({"retry-after": "2.2"}, 3),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, None),
        ({"retry-after": "nan"}, None),
    ],
)
def test_sdk_numeric_headers_are_safely_bounded(headers, expected):
    # 준비
    failure = RuntimeError("private provider diagnostic")
    failure.response = SimpleNamespace(headers=headers)

    # 실행
    result = retry_after_details(failure)

    # 검증
    assert result == ({} if expected is None else {"retryAfterSeconds": expected})

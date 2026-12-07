from __future__ import annotations

from app.ai.providers.openai.error_diagnostics import (
    safe_openai_error_metadata,
    schema_fingerprint,
)


class _Response:
    status_code = 400
    headers = {"x-request-id": "req_test-123"}


class _BadRequest(Exception):
    status_code = 400
    response = _Response()
    body = {
        "message": (
            "Invalid schema for response_format 'writing': "
            "In context=('properties', 'items'), 'additionalProperties' is required."
        ),
        "type": "invalid_request_error",
        "param": "text.format.schema",
        "code": "invalid_json_schema",
    }


# 공급자 400 응답에서 요청 ID와 오류 코드, 제한된 메시지 힌트, 스키마 지문을 꺼내고 원문 본문은 반환하지 않는지 확인한다.
def test_safe_openai_error_metadata_keeps_diagnostic_fields_without_raw_body() -> None:
    schema = {
        "type": "object",
        "properties": {"items": {"type": "array"}},
        "required": ["items"],
        "additionalProperties": False,
    }

    # 검사 스키마를 함께 전달해 오류 식별자와 사용한 스키마를 잇는 지문을 생성한다.
    metadata = safe_openai_error_metadata(_BadRequest(), schema=schema)

    assert metadata == {
        "status_code": 400,
        "provider_code": "invalid_json_schema",
        "provider_type": "invalid_request_error",
        "provider_param": "text.format.schema",
        "provider_request_id": "req_test-123",
        "provider_message_hint": (
            "Invalid schema for response_format 'writing': "
            "In context=('properties', 'items'), 'additionalProperties' is required."
        ),
        "structured": True,
        "schema_sha256": schema_fingerprint(schema),
    }


# 진단 힌트에서 합성 인증 문자열과 긴 데이터가 가려지는지 확인한다.
def test_safe_openai_error_metadata_redacts_secret_like_values() -> None:
    exc = _BadRequest()
    exc.body = {
        "message": "Bearer abc.def.ghi sk-secret123 data:image/png;base64,AAAA verylong="
        + "A" * 100,
        "type": "invalid_request_error",
        "param": "input",
        "code": "bad_request",
    }

    # 여러 민감 값 모양을 한 오류에 넣고 반환 힌트로 제한해 개별 값의 노출 여부를 대조한다.
    metadata = safe_openai_error_metadata(exc, schema={"type": "object"})
    hint = metadata["provider_message_hint"]

    assert hint is not None
    assert "abc.def.ghi" not in hint
    assert "sk-secret123" not in hint
    assert "data:image" not in hint
    assert "A" * 80 not in hint
    assert "<redacted>" in hint


# 내용이 같은 스키마는 키 배치가 달라도 같은 24자 지문을 생성하는지 검사한다.
def test_schema_fingerprint_is_stable_and_does_not_expose_schema() -> None:
    left = {"b": 2, "a": {"x": 1}}
    right = {"a": {"x": 1}, "b": 2}

    # 키 순서를 뒤집은 쌍의 지문을 비교하고, 원본 스키마의 키가 그대로 출력되지 않는지 확인한다.
    fingerprint = schema_fingerprint(left)
    assert fingerprint == schema_fingerprint(right)
    assert fingerprint is not None
    assert len(fingerprint) == 24
    assert "x" not in fingerprint


# 공급자 진단이 없는 일반 런타임 오류에서는 구조화 표시와 지문·메시지 힌트를 세우지 않는지 확인한다.
def test_unstructured_error_has_no_schema_fingerprint() -> None:
    metadata = safe_openai_error_metadata(RuntimeError("boom"), schema=None)

    # 일반 예외를 처리한 뒤 진단 필드의 기본값을 확인한다.
    assert metadata["structured"] is False
    assert metadata["schema_sha256"] is None
    assert metadata["provider_message_hint"] is None

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

_SIMPLE_PATTERN_ENUMS: dict[str, list[str]] = {
    "^[AB]$": ["A", "B"],
    "^[A-D]$": ["A", "B", "C", "D"],
    "^(STRENGTH|WEAKNESS|IMPROVING)$": ["STRENGTH", "WEAKNESS", "IMPROVING"],
}


_TYPE_MAP = {
    "OBJECT": "object",
    "ARRAY": "array",
    "STRING": "string",
    "INTEGER": "integer",
    "NUMBER": "number",
    "BOOLEAN": "boolean",
    "NULL": "null",
}


# 공유 스키마는 복사해 사용한다. 기존 타입·nullable 표기를 OpenAI용으로 변환하고 스키마가 없으면 None을 반환한다.
def normalize_openai_response_schema(schema: dict | None) -> dict | None:
    """Normalize legacy Gemini-style JSON schemas for OpenAI Structured Outputs.

    The application still performs Pydantic/domain validation after the provider
    response. We therefore keep the service-owned schema semantics and only convert
    provider-specific syntax such as uppercase type names and `nullable`.
    """
    if schema is None:
        return None
    return _normalize_node(deepcopy(schema))


# 중첩된 스키마를 재귀적으로 변환한다. 배열과 매핑 외의 원시 제약 값은 그대로 돌려준다.
def _normalize_node(value: Any) -> Any:
    if isinstance(value, list):
        return [_normalize_node(child) for child in value]
    if not isinstance(value, dict):
        return value

    result: dict[str, Any] = {}
    nullable = bool(value.get("nullable", False))

    # nullable 표기를 타입 안에 넣고 provider에 불필요한 기존 속성은 출력에 복사하지 않는다.
    for key, child in value.items():
        if key == "nullable":
            continue
        if key == "type":
            result[key] = _normalize_type(child, nullable=nullable)
        else:
            result[key] = _normalize_node(child)

    # `nullable: true` can appear without an explicit type in some generated schemas.
    if nullable and "type" not in result:
        any_of = result.pop("anyOf", None)
        if isinstance(any_of, list):
            result["anyOf"] = [*any_of, {"type": "null"}]

    # A small finite pattern is more reliably followed as an enum by providers.
    # This is semantics-preserving and particularly important for answer/plan IDs.
    pattern = result.get("pattern")
    if isinstance(pattern, str) and pattern in _SIMPLE_PATTERN_ENUMS:
        result.pop("pattern", None)
        result["enum"] = list(_SIMPLE_PATTERN_ENUMS[pattern])

    return result


# 기존 스키마의 단일 타입 또는 타입 목록을 소문자 타입으로 맞추고 허용된 null을 그 결과에 포함한다.
def _normalize_type(value: Any, *, nullable: bool) -> Any:
    if isinstance(value, list):
        normalized = [_normalize_single_type(item) for item in value]
        if nullable and "null" not in normalized:
            normalized.append("null")
        return normalized

    normalized = _normalize_single_type(value)
    if nullable and normalized != "null":
        return [normalized, "null"]
    return normalized


def _normalize_single_type(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return _TYPE_MAP.get(value, value.lower())


def schema_name(type_name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", type_name).strip("_")
    return (normalized or "translacat_response")[:64]


class OpenAISchemaConfigurationError(ValueError):
    status_code = 400


# strict 모드에서 모든 중첩 객체가 추가 속성을 차단하고 선언한 속성을 전부 요구하는지 검사한다. 누락 시 구성 오류다.
def _assert_strict_objects(node: Any) -> None:
    if isinstance(node, list):
        for child in node:
            _assert_strict_objects(child)
    elif isinstance(node, dict):
        if node.get("type") == "object":
            if node.get("additionalProperties") is not False or set(
                node.get("required", [])
            ) != set(node.get("properties", {})):
                raise OpenAISchemaConfigurationError(
                    "Strict structured-output schemas require closed objects "
                    "and every property required"
                )

        # 현재 객체의 제약이 맞아도 내부 속성·합성도 같은 조건을 지켜야 한다.
        for child in node.values():
            _assert_strict_objects(child)


# 기존 서비스 스키마에 호환 변환을 적용해 provider 응답 설정을 만든다. 스키마를 생략하면 텍스트 설정만 돌려준다.
def build_openai_text_config(
    *,
    type_name: str,
    schema: dict | None,
    verbosity: str,
) -> dict[str, Any]:
    config: dict[str, Any] = {"verbosity": verbosity}
    if schema is None:
        return config

    normalized_schema = normalize_openai_response_schema(schema)
    assert normalized_schema is not None
    # 기존 번역 서비스는 배열을 주고받지만 OpenAI 전송 schema의 루트는 object여야 한다.
    # 내부 전송에만 감싸며 호출자의 schema와 배열 요소 조건은 변경하지 않는다.
    if normalized_schema.get("type") == "array":
        normalized_schema = {
            "type": "object",
            "properties": {"items": normalized_schema},
            "required": ["items"],
            "additionalProperties": False,
        }
    config["format"] = {
        "type": "json_schema",
        "name": schema_name(type_name),
        "strict": False,
        "schema": normalized_schema,
    }
    return config


# 명시한 구조화 스키마의 이름과 strict 객체를 검증한 다음 스키마를 복사해 전송 설정에 담는다.
def build_explicit_text_config(
    *,
    schema: dict | None,
    schema_name_value: str | None,
    strict: bool,
    verbosity: str,
) -> dict[str, Any]:
    """LL이 지정한 provider schema를 의미 변경 없이 전달한다."""
    config: dict[str, Any] = {"verbosity": verbosity}
    if schema is None:
        if schema_name_value is not None or strict:
            raise OpenAISchemaConfigurationError("Structured output requires a schema")
        return config

    # 스키마 이름을 임의로 바꾸지 않고 기존 이름 형식에 맞는지 확인한다. strict 검증이 필요한 객체는 복사하기 전에 검사한다.
    if not schema_name_value or schema_name(schema_name_value) != schema_name_value:
        raise OpenAISchemaConfigurationError("Invalid schema name")
    if strict:
        _assert_strict_objects(schema)
    config["format"] = {
        "type": "json_schema",
        "name": schema_name_value,
        "strict": strict,
        "schema": deepcopy(schema),
    }
    return config

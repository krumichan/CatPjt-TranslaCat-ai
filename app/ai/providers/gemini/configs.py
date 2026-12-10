from copy import deepcopy
from typing import Any

from google.genai import types

from app.core.constants import DEFAULT_GENERATION_CONFIG, DEFAULT_SAFETY_SETTINGS

_GEMINI_SCHEMA_KEYS_TO_DROP = frozenset(
    {
        # Gemini structured output only needs the response shape here.
        # Pydantic validates these constraints again after generation.
        "additionalProperties",
        "title",
        "description",
        "default",
        "examples",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minProperties",
        "maxProperties",
    }
)


# 기존 검증 스키마를 복사해 Gemini 전송에 필요한 구조만 반환한다. 호출자의 원래 스키마는 이후 검증에 사용한다.
def sanitize_gemini_response_schema(schema: dict | None) -> dict | None:
    """Return a Gemini-compatible copy of a JSON schema.

    Pydantic JSON Schema contains validation metadata and cardinality/range
    constraints that Gemini either does not support or can reject as a schema with
    too many serving states. Keep only the structural contract that helps Gemini
    produce valid JSON; Pydantic remains the source of truth for strict validation
    after the provider response is received.
    """
    if schema is None:
        return None

    return _sanitize_schema_node(deepcopy(schema))


# 중첩 스키마에서 제공자에 보내지 않을 제약을 제거한다. properties와 정의의 사용자 필드명은 그대로 둔다.
def _sanitize_schema_node(value: Any) -> Any:
    # 속성명이나 정의명은 스키마 제약 키와 같을 수 있으므로 하위 스키마에만 필터를 적용한다.
    if isinstance(value, dict):
        return {
            key: (
                {
                    name: _sanitize_schema_node(property_schema)
                    for name, property_schema in child.items()
                }
                if key in {"properties", "$defs"} and isinstance(child, dict)
                else _sanitize_schema_node(child)
            )
            for key, child in value.items()
            if key not in _GEMINI_SCHEMA_KEYS_TO_DROP
        }
    if isinstance(value, list):
        return [_sanitize_schema_node(child) for child in value]
    return value


def build_default_gemini_config(
    rule: str,
    schema: dict | None = None,
) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=rule,
        response_mime_type="application/json" if schema else "text/plain",
        response_schema=sanitize_gemini_response_schema(schema),
        safety_settings=DEFAULT_SAFETY_SETTINGS,
        **DEFAULT_GENERATION_CONFIG,
    )


def build_voice_translation_config(
    rule: str,
    schema: dict,
    *,
    max_output_tokens: int,
) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=rule,
        temperature=0,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
        response_schema=sanitize_gemini_response_schema(schema),
        safety_settings=DEFAULT_SAFETY_SETTINGS,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

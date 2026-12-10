from app.ai.providers.gemini.configs import (
    sanitize_gemini_response_schema,
)


# Gemini용 스키마가 바깥 객체, 배열 항목, 중첩 객체에서 additionalProperties를 모두 제거하는지 확인한다.
def test_sanitize_gemini_response_schema_removes_additional_properties_recursively():
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "metadata": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                        }
                    },
                },
            }
        },
    }

    # 실행과 검증. 변환된 객체만 대상으로 계층별 필드 제거를 대조한다.
    sanitized = sanitize_gemini_response_schema(schema)

    assert "additionalProperties" not in sanitized
    item_schema = sanitized["properties"]["items"]["items"]
    assert "additionalProperties" not in item_schema
    assert "additionalProperties" not in item_schema["properties"]["metadata"]


# Gemini용 변환본의 필드를 제거해도 동일 입력 스키마를 사용하는 다른 경로의 원본 필드는 남는지 확인한다.
def test_sanitize_gemini_response_schema_does_not_mutate_original_schema():
    schema = {
        "type": "object",
        "additionalProperties": False,
    }

    sanitized = sanitize_gemini_response_schema(schema)

    assert schema["additionalProperties"] is False
    assert "additionalProperties" not in sanitized


def test_sanitize_gemini_response_schema_accepts_none():
    assert sanitize_gemini_response_schema(None) is None


# 공급자 호환 변환이 배열·문자열·숫자의 제한을 걷어내면서 타입과 필수 키, enum은 유지하는지 확인한다.
def test_sanitize_gemini_response_schema_compacts_validation_constraints_recursively():
    schema = {
        "title": "ListeningGenerationPayload",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "items": {
                "title": "Items",
                "type": "array",
                "minItems": 1,
                "maxItems": 30,
                "items": {
                    "type": "object",
                    "properties": {
                        "sourceText": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 4000,
                            "pattern": ".+",
                        },
                        "estimatedAudioSeconds": {
                            "type": "number",
                            "minimum": 1,
                            "maximum": 60,
                        },
                        "status": {
                            "type": "string",
                            "enum": ["READY", "FAILED"],
                        },
                    },
                    "required": [
                        "sourceText",
                        "estimatedAudioSeconds",
                        "status",
                    ],
                },
            }
        },
        "required": ["items"],
    }

    sanitized = sanitize_gemini_response_schema(schema)

    # 변환된 전체 구조를 비교해 제한 삭제 과정에서 enum과 필수 키도 함께 빠지지 않았는지 본다.
    assert sanitized == {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sourceText": {"type": "string"},
                        "estimatedAudioSeconds": {"type": "number"},
                        "status": {
                            "type": "string",
                            "enum": ["READY", "FAILED"],
                        },
                    },
                    "required": [
                        "sourceText",
                        "estimatedAudioSeconds",
                        "status",
                    ],
                },
            }
        },
        "required": ["items"],
    }

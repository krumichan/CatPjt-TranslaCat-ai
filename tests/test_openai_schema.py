from app.ai.providers.openai.schema import (
    build_openai_text_config,
    normalize_openai_response_schema,
)


# Gemini식 대문자 타입과 nullable 표식을 OpenAI용 중첩 타입과 null 조합으로 변환하는지 확인한다.
def test_normalizes_legacy_gemini_schema_types_and_nullable():
    schema = {
        "type": "OBJECT",
        "properties": {
            "amount": {"type": "INTEGER", "nullable": True},
            "items": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
        },
        "required": ["amount", "items"],
    }

    normalized = normalize_openai_response_schema(schema)

    # 배열 내부를 포함한 전체 구조를 대조해 타입 외에 키 이름과 필수 필드도 유지되는지 본다.
    assert normalized == {
        "type": "object",
        "properties": {
            "amount": {"type": ["integer", "null"]},
            "items": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["amount", "items"],
    }


# 이행 중인 영수증용 스키마는 JSON 구조 출력으로 설정하고 기존 strict 값은 false로 유지하는지 확인한다.
def test_structured_output_keeps_migration_schema_non_strict():
    config = build_openai_text_config(
        type_name="RECEIPT_ANALYSIS",
        schema={"type": "OBJECT", "properties": {}},
        verbosity="low",
    )

    # SDK에 전달할 설정에서 출력 형식과 strict 및 최상단 스키마 타입을 나눠 확인한다.
    assert config["format"]["type"] == "json_schema"
    assert config["format"]["strict"] is False
    assert config["format"]["schema"]["type"] == "object"

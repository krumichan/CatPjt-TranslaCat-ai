"""소설의 언어 정책은 호출자가 소유하며 AI는 범용 요청을 그대로 실행한다."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.ai.model_policy import AiModelTier, get_model_name_for_tier
from app.ai.providers.openai.client import OpenAIService
from app.ai.providers.openai.execution_profiles import EXECUTION_PROFILES
from app.ai.providers.openai.profile_execution import ProfileExecutor
from app.ai.providers.openai.response import OpenAIProviderResponseError
from app.api.dependencies import get_model_execution_provider
from app.api.internal.model_profile_execution import get_profile_executor
from app.core.config import settings

ENDPOINTS = ("execute", "execute-profile", "execute-profile-stream")
OUTPUTS = {
    "en": {"s0": '"The book opened."', "s1": "[A quiet morning]"},
    "ko": {"s0": '"책이 펼쳐졌다."', "s1": "[조용한 아침]"},
}
SCHEMA = {
    "type": "object",
    "properties": {"s0": {"type": "string"}, "s1": {"type": "string"}},
    "required": ["s0", "s1"],
    "additionalProperties": False,
}


# 대상 언어를 담은 공통 소설 요청을 만든다. 기본 실행과 프로필 실행에 맞는 모델 지정 필드만 각각 추가한다.
def command(endpoint, target):
    language = "English" if target == "en" else "Korean"
    body = {
        "traceId": f"novel-{target}-synthetic",
        "instructions": f"Translate Japanese into {language}. Return one string per source ID.",
        "messages": [{"role": "user", "content": json.dumps({
            "sourceLanguage": "ja", "targetLanguage": target,
            "segments": [{"id": "s0", "text": "本が開いた。"},
                         {"id": "s1", "text": "[静かな朝]"}],
        }, ensure_ascii=False)}],
        "maxOutputTokens": 4096,
        "remainingMilliseconds": 30000,
        "maxProviderCalls": 1,
        "responseSchema": SCHEMA,
        "schemaName": "novel_translation",
        "strict": True,
    }

    # 공통 번역 입력을 완성한 뒤 엔드포인트에서 요구하는 모델 선택 형태를 적용한다.
    if endpoint == "execute":
        body.update(tier="LUNA", reasoningEffort="none", verbosity="low")
    else:
        body["profileId"] = "luna-6-none-v1"
    return body


class SyntheticStream:
    # 고정 SDK 응답과 초기 스트림 종료 상태를 보관한다.
    def __init__(self, response):
        self.response = response
        self.closed = False

    # 응답 텍스트를 두 델타로 나눠 보낸 뒤 같은 응답의 완료 이벤트를 발행한다.
    async def __aiter__(self):
        text = self.response.output_text
        for part in (text[:len(text) // 2], text[len(text) // 2:]):
            yield SimpleNamespace(type="response.output_text.delta", delta=part)
        yield SimpleNamespace(type="response.completed", response=self.response)

    # 어댑터가 스트림을 닫았음을 테스트가 확인할 수 있도록 상태를 바꾼다.
    async def close(self):
        self.closed = True


class SyntheticSdk:
    # 호출 인수, 반환할 합성 출력, 옵션과 종료할 스트림을 따로 추적하는 SDK 대역을 만든다.
    def __init__(self):
        self.outputs = []
        self.calls = []
        self.options = []
        self.streams = []
        self.failure = None
        self.responses = SimpleNamespace(
            create=AsyncMock(side_effect=self.create),
            with_raw_response=SimpleNamespace(create=AsyncMock(side_effect=self.create_raw)),
        )

    # 이 호출의 기한과 재시도 옵션을 기록하고 같은 SDK 대역을 반환한다.
    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    # 호출을 기록하고 지정된 오류가 있으면 먼저 전달한다. 그 외에는 대기 중인 결과를 하나 소비한다.
    def response(self, kwargs):
        self.calls.append(kwargs)
        if self.failure is not None:
            raise self.failure
        return SimpleNamespace(
            status="completed", output=[],
            output_text=json.dumps(self.outputs.pop(0), ensure_ascii=False),
            model=kwargs["model"], service_tier="default",
            usage=SimpleNamespace(
                input_tokens=10, output_tokens=8,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            ),
        )

    # 현재 요청의 고정 응답을 만들고 스트림 플래그에 따라 델타를 내는 대역을 반환한다.
    async def create(self, **kwargs):
        response = self.response(kwargs)
        if kwargs.get("stream"):
            stream = SyntheticStream(response)
            self.streams.append(stream)
            return stream
        return response

    # 고정 요청 ID와 파싱된 결과를 읽을 수 있는 SDK 원본 응답 모양을 만든다.
    async def create_raw(self, **kwargs):
        response = self.response(kwargs)
        return SimpleNamespace(parse=lambda: response, headers={"x-request-id": "synthetic"})


# 실제 라우트와 실행기에 합성 SDK를 주입해 클라이언트를 제공한다. 검증 후 의존성 설정을 복구한다.
@pytest.fixture
def harness(monkeypatch):
    # 준비: 실제 route·DTO·executor는 사용하고 SDK의 네트워크 진입만 합성 구현으로 바꾼다.
    with patch("app.core.config_logger.setup_logging"):
        from app.main import app
    monkeypatch.setattr(settings, "SERVER_API_KEY", "synthetic-legacy-key")
    monkeypatch.setattr(settings, "NOVEL_AUTH_ENVIRONMENT", "Development")
    monkeypatch.setattr(settings, "NOVEL_SERVER_API_KEY", SecretStr("synthetic-novel-key"))
    sdk = SyntheticSdk()
    service = OpenAIService()
    service._client = sdk
    app.dependency_overrides[get_model_execution_provider] = lambda: service
    app.dependency_overrides[get_profile_executor] = lambda: ProfileExecutor(service)
    client = TestClient(app, raise_server_exceptions=False)
    try:
        yield client, sdk
    finally:
        client.close()
        app.dependency_overrides.pop(get_model_execution_provider, None)
        app.dependency_overrides.pop(get_profile_executor, None)


# ASGI 합성 응답에서 SSE 데이터 행을 골라 JSON 이벤트를 수신 순서대로 반환한다.
def events(response):
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


# 세 실행 경로에서 영어·한국어·영어를 연속 처리해 언어 설정이 다른 요청으로 넘어가지 않고 문장 ID·부호·스키마가 유지되는지 확인한다.
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_novel_english_and_korean_requests_preserve_opaque_contract_without_cross_language_state(
    harness, endpoint,
):
    # 준비: 같은 실행기를 영어→한국어→영어로 재사용하여 이전 언어의 상태 유입을 찾는다.
    client, sdk = harness
    targets = ("en", "ko", "en")
    sdk.outputs.extend(OUTPUTS[target] for target in targets)

    for target in targets:
        # 실행
        body = command(endpoint, target)
        response = client.post(f"/internal/v1/model/{endpoint}", json=body,
                               headers={"X-API-KEY": "synthetic-novel-key"})

        # 검증: 문장 ID·따옴표·대괄호와 언어별 원문 결과를 그대로 제공한다.
        assert response.status_code == 200
        if endpoint.endswith("stream"):
            emitted = events(response)
            assert [item["type"] for item in emitted] == ["field", "field", "result"]
            assert [(item["key"], item["value"]) for item in emitted[:2]] == list(
                OUTPUTS[target].items()
            )
            result = emitted[-1]["result"]
        else:
            result = response.json()
        assert result["output"] == OUTPUTS[target]
        assert result["providerCalls"] == 1
        sent = sdk.calls[-1]
        assert sent["instructions"] == body["instructions"]
        assert sent["input"] == body["messages"]
        assert sent["text"]["format"]["schema"] == SCHEMA
        assert sent["max_output_tokens"] == 4096
        assert sent["reasoning"] == {"effort": "none"}
        assert sent["store"] is False
        expected_model = (get_model_name_for_tier(AiModelTier.LUNA) if endpoint == "execute"
                          else EXECUTION_PROFILES["luna-6-none-v1"].model)
        assert sent["model"] == expected_model

    # 각 언어 요청의 개별 결과를 확인한 뒤 전체 SDK 횟수, 기한, 스트림 종료를 확인한다.
    assert len(sdk.calls) == len(targets)
    assert all(0 < option["timeout"] <= 30 for option in sdk.options)
    if endpoint != "execute":
        assert all(option["max_retries"] == 0 for option in sdk.options)
    assert all(stream.closed for stream in sdk.streams)


# 영어 번역 거절을 일반 응답과 SSE의 각 오류 계약으로 전달하고 원인 원문이나 새 모델 호출을 만들지 않는지 확인한다.
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_novel_english_refusal_remains_failure_without_hidden_retry(harness, endpoint):
    # 준비
    client, sdk = harness
    sdk.failure = OpenAIProviderResponseError(
        "Synthetic private provider body", reason_code="REFUSAL", retryable=False,
    )

    # 실행
    response = client.post(f"/internal/v1/model/{endpoint}", json=command(endpoint, "en"),
                           headers={"X-API-KEY": "synthetic-novel-key"})

    # 검증: SSE와 일반 응답의 기존 실패 전달 계약을 유지하고 새 호출을 만들지 않는다.
    if endpoint.endswith("stream"):
        assert response.status_code == 200
        assert events(response) == [{"type": "error", "code": "REFUSAL"}]
    else:
        assert response.status_code == 502
        assert response.json()["detail"]["code"] == "REFUSAL"
        assert response.json()["detail"]["retryable"] is False
    assert len(sdk.calls) == 1
    assert "Synthetic private provider body" not in response.text


# 영어 목표가 지정돼도 한 요청에서 허용한 모델 호출 수를 늘릴 수 없으며 초과 시 공급자를 실행하지 않는지 확인한다.
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_novel_english_cannot_expand_provider_call_budget(harness, endpoint):
    # 준비
    client, sdk = harness
    body = command(endpoint, "en")
    body["maxProviderCalls"] = 2

    # 실행
    response = client.post(f"/internal/v1/model/{endpoint}", json=body,
                           headers={"X-API-KEY": "synthetic-novel-key"})

    # 검증: 언어 확장으로 기존 1회 제한을 우회하지 못한다.
    assert response.status_code == 422
    assert sdk.calls == []

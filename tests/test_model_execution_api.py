import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APITimeoutError

from app.ai.model_policy import AiModelTier
from app.ai.ports import StructuredGenerationResult
from app.ai.providers.openai.client import OpenAIService
from app.ai.providers.openai.response import OpenAIProviderResponseError
from app.ai.providers.openai.schema import (
    OpenAISchemaConfigurationError,
    build_explicit_text_config,
)
from app.api.dependencies import get_model_execution_provider
from app.core.config import settings


# 내부 모델 API에 두 요청을 보내 슬롯이 하나일 때 호출이 순서대로 진행되고 요청별 공급자 실행이 한 번인지 확인한다.
@pytest.mark.asyncio
async def test_explicit_execution_limits_provider_concurrency_without_hidden_retry():
    # 준비: 같은 event loop의 두 요청을 첫 Provider 호출에서 멈춘다.
    from app.main import app

    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingProvider(FakeProvider):
        # 호출을 기록한 뒤 진입 신호를 보낸다. 테스트가 대기 상태를 확인할 때까지 결과 반환을 보류한다.
        async def execute_explicit(self, **kwargs):
            self.calls.append(kwargs)
            entered.set()
            await release.wait()
            return self.result

    provider = BlockingProvider()
    original_key = settings.SERVER_API_KEY
    original_limit = settings.AI_TEXT_PROVIDER_MAX_CONCURRENCY
    settings.SERVER_API_KEY = "synthetic-internal-key"
    settings.AI_TEXT_PROVIDER_MAX_CONCURRENCY = 1
    app.dependency_overrides[get_model_execution_provider] = lambda: provider

    try:
        # 실행: 두 번째 요청은 슬롯을 기다리고 첫 요청만 Provider에 진입한다.
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {"X-API-KEY": "synthetic-internal-key"}
            first = asyncio.create_task(
                client.post(
                    "/internal/v1/model/execute",
                    json=_request(remainingMilliseconds=5000),
                    headers=headers,
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=2)
            second = asyncio.create_task(
                client.post(
                    "/internal/v1/model/execute",
                    json=_request(remainingMilliseconds=5000),
                    headers=headers,
                )
            )
            await asyncio.sleep(0.05)

            # 검증: 대기 중 추가 SDK 호출은 없고 해제 뒤 각 요청이 한 번씩 실행된다.
            assert len(provider.calls) == 1
            assert not second.done()
            release.set()
            responses = await asyncio.gather(first, second)
            assert [response.status_code for response in responses] == [200, 200]
            assert len(provider.calls) == 2

    # 단언이 실패해도 대기 중인 공급자를 먼저 해제하고 다음 테스트를 위해 전역 설정을 복구한다.
    finally:
        release.set()
        app.dependency_overrides.pop(get_model_execution_provider, None)
        settings.SERVER_API_KEY = original_key
        settings.AI_TEXT_PROVIDER_MAX_CONCURRENCY = original_limit


# 정상 모델 API 요청 본문을 새로 만들고 지정된 키만 덮는다. 테스트마다 계약의 한 요소를 바꿀 수 있다.
def _request(**overrides):
    value = {
        "traceId": "synthetic-trace-1",
        "instructions": "Synthetic system instruction",
        "messages": [{"role": "user", "content": "Synthetic input"}],
        "tier": "MINI",
        "reasoningEffort": "low",
        "verbosity": "low",
        "maxOutputTokens": 2048,
        "remainingMilliseconds": 1000,
        "maxProviderCalls": 1,
        "responseSchema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
        "schemaName": "synthetic_answer",
        "strict": True,
        "taskName": "LANGUAGE_LEARNING_WRITING_TASK_VERIFICATION",
    }
    value.update(overrides)
    return value


class FakeProvider:
    # 반환할 합성 결과 또는 발생시킬 예외를 보관하고 호출 기록을 빈 목록으로 시작한다.
    def __init__(self, result=None, failure=None):
        self.calls = []
        self.result = result or StructuredGenerationResult(
            data={"answer": "synthetic"},
            input_tokens=12,
            output_tokens=3,
            provider="fake-sdk",
            model="synthetic-model",
        )
        self.failure = failure

    # 실행 인수를 기록한 뒤 설정된 오류를 던지거나 합성 결과를 반환한다.
    async def execute_explicit(self, **kwargs):
        self.calls.append(kwargs)
        if self.failure:
            raise self.failure
        return self.result


# 주입한 테스트 제공자로 ASGI 클라이언트를 만들며, 호출자가 복구할 기존 서버 인증값을 함께 반환한다.
def _client(fake):
    with patch("app.core.config_logger.setup_logging"):
        from app.main import app

    # 앱을 가져온 뒤 합성 인증값과 제공자 대역을 등록한다. 나중에 복구할 원본을 먼저 읽는다.
    original_key = settings.SERVER_API_KEY
    settings.SERVER_API_KEY = "synthetic-internal-key"
    app.dependency_overrides[get_model_execution_provider] = lambda: fake
    return TestClient(app), original_key


# 테스트가 변경한 전역 인증값과 제공자 재정의를 원래 상태로 돌려 다음 요청이 영향을 받지 않게 한다.
def _restore(original_key):
    from app.main import app

    settings.SERVER_API_KEY = original_key
    app.dependency_overrides.pop(get_model_execution_provider, None)


# 인증 없는 요청은 401을 받고 정상 인증은 명시한 모델·메시지·스키마로 한 번 실행되는지 확인한다.
def test_internal_execution_auth_and_explicit_contract():
    fake = FakeProvider()
    client, original_key = _client(fake)
    try:
        # 인증 실패를 먼저 보내 두 요청 중 제공자에 도달한 것이 인증 성공 한 건뿐인지 확인한다.
        assert client.post("/internal/v1/model/execute", json=_request()).status_code == 401
        response = client.post(
            "/internal/v1/model/execute",
            json=_request(),
            headers={"X-API-KEY": "synthetic-internal-key"},
        )

        # 공개 응답의 사용량과 공급자에 실제 전달된 인수를 양쪽에서 비교한다.
        assert response.status_code == 200
        assert response.json() == {
            "output": {"answer": "synthetic"},
            "inputTokens": 12,
            "outputTokens": 3,
            "provider": "fake-sdk",
            "model": "synthetic-model",
            "providerCalls": 1,
        }
        assert len(fake.calls) == 1
        assert fake.calls[0]["instructions"] == "Synthetic system instruction"
        assert fake.calls[0]["messages"] == [{"role": "user", "content": "Synthetic input"}]
        assert fake.calls[0]["tier"] == AiModelTier.MINI
        assert "task_name" not in fake.calls[0]
    finally:
        _restore(original_key)


# 제공자의 밀리초 재시도 헤더를 공개 초 단위로 올림하고 비공개 오류는 노출하지 않는지 확인한다.
def test_execution_preserves_safe_provider_retry_after():
    # 준비
    failure = RuntimeError("private diagnostic")
    failure.status_code = 429
    failure.response = SimpleNamespace(headers={"retry-after-ms": "1250"})
    client, original_key = _client(FakeProvider(failure=failure))
    try:
        # 실행
        response = client.post(
            "/internal/v1/model/execute",
            json=_request(),
            headers={"X-API-KEY": "synthetic-internal-key"},
        )

        # 검증
        assert response.status_code == 503
        assert response.json()["detail"]["retryAfterSeconds"] == 2
        assert response.json()["detail"]["failureKind"] == "HTTP_STATUS"
        assert response.json()["detail"]["providerStatus"] == 429
        assert "private diagnostic" not in response.text
    finally:
        _restore(original_key)


# 수 분에서 하루까지의 허용된 재시도 대기값을 기술 오류 응답의 초 단위 필드에 보존하는지 확인한다.
@pytest.mark.parametrize("seconds", [600, 86_400])
def test_execution_preserves_long_safe_provider_retry_after(seconds):
    # 준비: SDK가 하루 상한 안의 재시도 시각을 기술 메타데이터로 전달한다.
    failure = RuntimeError("private diagnostic")
    failure.status_code = 429
    failure.retry_after_seconds = seconds
    client, original_key = _client(FakeProvider(failure=failure))

    try:
        # 실행
        response = client.post(
            "/internal/v1/model/execute",
            json=_request(),
            headers={"X-API-KEY": "synthetic-internal-key"},
        )

        # 검증: 긴 값을 잘라내지 않고 응답 본문은 안전한 코드만 포함한다.
        assert response.status_code == 503
        assert response.json()["detail"]["retryAfterSeconds"] == seconds
        assert "private diagnostic" not in response.text
    finally:
        _restore(original_key)


# 허용 호출 수를 넘는 요청은 제공자를 부르지 않고 요청 문구를 빼고 422를 반환하는지 확인한다.
def test_invalid_request_does_not_echo_prompt_or_increase_provider_calls():
    fake = FakeProvider()
    client, original_key = _client(fake)
    try:
        response = client.post(
            "/internal/v1/model/execute",
            json=_request(instructions="SENSITIVE_SYNTHETIC_MARKER", maxProviderCalls=2),
            headers={"X-API-KEY": "synthetic-internal-key"},
        )

        # 고정 오류 코드와 제공자 미호출을 함께 검사해 검증이 실행보다 앞에 있는지 확인한다.
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "EXECUTION_REQUEST_INVALID"
        assert "SENSITIVE_SYNTHETIC_MARKER" not in response.text
        assert fake.calls == []
    finally:
        _restore(original_key)


# 파서가 거부한 잘못된 본문이 고정된 재시도 불가 오류를 받으며 공급자 호출이 생기지 않는지 확인한다.
def test_deep_invalid_json_uses_fixed_protocol_error_without_provider_call():
    fake = FakeProvider()
    client, original_key = _client(fake)
    try:
        response = client.post(
            "/internal/v1/model/execute",
            content="[" * 1100 + "0" + "]" * 1100,
            headers={"X-API-KEY": "synthetic-internal-key", "Content-Type": "application/json"},
        )

        # JSON 파싱 실패에 대한 고정 상태·코드·재시도 정책을 검사한다.
        assert response.status_code == 422
        assert response.json()["detail"] == {
            "code": "EXECUTION_REQUEST_INVALID",
            "retryable": False,
        }
        assert fake.calls == []
    finally:
        _restore(original_key)


# 공급자가 요청을 거부한 경우와 스키마 설정이 잘못된 경우가 서로 다른 HTTP 응답을 반환하는지 확인한다.
def test_provider_refusal_and_schema_failure_remain_distinct():
    refusal = FakeProvider(
        failure=OpenAIProviderResponseError(
            "provider refused",
            reason_code="REFUSAL",
            retryable=False,
        )
    )
    client, original_key = _client(refusal)
    try:
        response = client.post(
            "/internal/v1/model/execute",
            json=_request(),
            headers={"X-API-KEY": "synthetic-internal-key"},
        )
        assert response.status_code == 502
        assert response.json()["detail"] == {"code": "REFUSAL", "retryable": False}
        assert len(refusal.calls) == 1
    finally:
        _restore(original_key)

    # 첫 요청의 재정의를 해제한 뒤 스키마 오류를 주입해 두 변환 결과가 섞이지 않게 한다.
    schema_failure = FakeProvider(failure=OpenAISchemaConfigurationError("synthetic"))
    client, original_key = _client(schema_failure)
    try:
        response = client.post(
            "/internal/v1/model/execute",
            json=_request(),
            headers={"X-API-KEY": "synthetic-internal-key"},
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "EXECUTION_SCHEMA_INVALID"
    finally:
        _restore(original_key)


# 전달받은 스키마와 strict 옵션을 SDK 설정에 넣고 변환본을 고쳐도 입력 스키마는 유지되는지 확인한다.
def test_schema_adapter_preserves_supplied_provider_schema_and_strict_flag():
    schema = _request()["responseSchema"]
    config = build_explicit_text_config(
        schema=schema,
        schema_name_value="synthetic_answer",
        strict=True,
        verbosity="low",
    )
    assert config["format"]["schema"] == schema
    assert config["format"]["strict"] is True

    # 값을 대조한 뒤 중첩 필드를 바꿔 원본과 변환 설정이 같은 객체를 공유하지 않는지 확인한다.
    config["format"]["schema"]["properties"]["answer"]["type"] = "integer"
    assert schema["properties"]["answer"]["type"] == "string"


# 실제 SDK 예외의 시간 초과·연결·설정 형태를 모의 주입해 공개 오류 분류와 재시도 플래그가 유지되는지 확인한다.
def test_sdk_transport_timeout_and_configuration_keep_technical_failure_classes():
    # 준비: 실제 SDK 예외 형태를 사용하되 네트워크 요청과 모델 호출은 발생시키지 않는다.
    request = httpx.Request("POST", "https://synthetic.invalid")
    configuration = type("SyntheticConfigurationError", (Exception,), {"status_code": 401})
    cases = [
        (APITimeoutError(request=request), 504, "PROVIDER_TIMEOUT", True, "SDK_TIMEOUT", None),
        (TimeoutError(), 504, "PROVIDER_TIMEOUT", True, "TIMEOUT", None),
        (
            APIConnectionError(request=request),
            503,
            "PROVIDER_UNAVAILABLE",
            True,
            "SDK_CONNECTION",
            None,
        ),
        (
            httpx.ConnectError("PRIVATE_SYNTHETIC_MARKER"),
            503,
            "PROVIDER_UNAVAILABLE",
            True,
            "CONNECTION",
            None,
        ),
        (
            configuration("PRIVATE_SYNTHETIC_MARKER"),
            502,
            "PROVIDER_CONFIGURATION_ERROR",
            False,
            "HTTP_STATUS",
            401,
        ),
    ]
    for failure, status, code, retryable, kind, provider_status in cases:
        fake = FakeProvider(failure=failure)
        client, original_key = _client(fake)
        try:
            # 실행: 범용 HTTP 경계가 기술 실패를 한 번만 분류한다.
            response = client.post(
                "/internal/v1/model/execute",
                json=_request(),
                headers={"X-API-KEY": "synthetic-internal-key"},
            )

            # 검증: 업무 재시도는 LL이 결정하며 예외 원문은 응답에 포함하지 않는다.
            assert response.status_code == status
            expected = {"code": code, "retryable": retryable, "failureKind": kind}
            if provider_status is not None:
                expected["providerStatus"] = provider_status
            assert response.json()["detail"] == expected
            assert len(fake.calls) == 1
            assert "PRIVATE_SYNTHETIC_MARKER" not in response.text
        finally:
            _restore(original_key)


# 명시 실행에서 SDK 인수와 응답 데이터가 유지되고 저장 없이 정확히 한 번 요청하는지 확인한다.
def test_openai_sdk_adapter_uses_explicit_messages_profile_and_one_call():
    calls = []

    class FakeResponses:
        # SDK 호출 인수를 기록하고 구조화 출력·사용량이 들어 있는 완료 응답을 즉시 반환한다.
        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                status="completed",
                output_text=json.dumps({"answer": "synthetic"}),
                output=[],
                model="synthetic-model",
                usage=SimpleNamespace(input_tokens=8, output_tokens=2),
            )

    class FakeClient:
        responses = FakeResponses()

        # 테스트 설정의 기한 범위를 확인하고 추가 SDK 인스턴스 생성 없이 대역을 반환한다.
        def with_options(self, **kwargs):
            assert 0 < kwargs["timeout"] <= settings.OPENAI_REQUEST_TIMEOUT_SECONDS
            return self

    provider = OpenAIService()
    provider._client = FakeClient()
    schema = _request()["responseSchema"]

    # SDK 대역을 연결한 다음 명시 계약을 전달한다. 수집한 인수로 변환과 호출 횟수를 검증한다.
    result = asyncio.run(
        provider.execute_explicit(
            instructions="Synthetic system instruction",
            messages=[{"role": "user", "content": "Synthetic input"}],
            tier=AiModelTier.MINI,
            reasoning_effort="low",
            verbosity="low",
            max_output_tokens=2048,
            remaining_milliseconds=1000,
            response_schema=schema,
            schema_name_value="synthetic_answer",
            strict=True,
        )
    )

    # 파싱된 데이터와 전송 설정을 확인한다. 상위에서 한 번만 호출하므로 기록도 한 건이어야 한다.
    assert result.data == {"answer": "synthetic"}
    assert len(calls) == 1
    assert calls[0]["instructions"] == "Synthetic system instruction"
    assert calls[0]["input"] == [{"role": "user", "content": "Synthetic input"}]
    assert calls[0]["text"]["format"]["schema"] == schema
    assert calls[0]["store"] is False


# HTTP 상태가 없는 공급자 오류에도 안전한 기술 신호만 노출하며 원문과 재시도 결정을 전달하지 않는지 확인한다.
def test_provider_signal_crosses_http_as_enum_without_original_message():
    # 준비: 상태 없는 SDK 오류도 원본 재시도 정책에서 구분하던 표식을 제공한다.
    for message, signal in (
        ("rate limit", "RATE_LIMIT"),
        ("deadline exceeded", "DEADLINE"),
        ("safety blocked", "SAFETY"),
    ):
        fake = FakeProvider(failure=RuntimeError(f"{message} PRIVATE_SYNTHETIC_MARKER"))
        client, original_key = _client(fake)
        try:
            # 실행: 기술 API는 모델 실행 한 번 뒤 고정된 진단 enum만 전달한다.
            response = client.post(
                "/internal/v1/model/execute",
                json=_request(),
                headers={"X-API-KEY": "synthetic-internal-key"},
            )

            # 검증: 원문은 응답에서 제외하며 업무별 채택·재시도는 결정하지 않는다.
            assert response.status_code == 502
            assert response.json()["detail"] == {
                "code": "PROVIDER_EXECUTION_FAILED",
                "retryable": False,
                "failureSignal": signal,
            }
            assert len(fake.calls) == 1
            assert "PRIVATE_SYNTHETIC_MARKER" not in response.text
        finally:
            _restore(original_key)

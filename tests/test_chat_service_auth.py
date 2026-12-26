from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.ai.ports import StructuredGenerationResult
from app.api.dependencies import get_model_execution_provider
from app.core.chat_auth import authorize_chat_api_key, validate_chat_auth_configuration
from app.core.config import Settings, settings

CHAT_KEY = "synthetic-chat-local-credential"
LEGACY_KEY = "synthetic-legacy-server-credential"
PRODUCTION_SHAPE_KEY = "mUJ3OvSnvtzmvN20zGhFHRbltoCsmGIWbaDrhIkC2uE="
EXECUTE_PATH = "/internal/v1/model/execute"


class FakeModelProvider:
    # 모델 실행 대역이 받은 인수의 기록을 비운다.
    def __init__(self):
        self.calls = []

    # 인증 경계를 통과한 인수를 기록하고 외부 호출 없이 합성 모델 결과를 반환한다.
    async def execute_explicit(self, **kwargs):
        self.calls.append(kwargs)
        return StructuredGenerationResult(
            data={"answer": "synthetic"},
            input_tokens=1,
            output_tokens=1,
            provider="fake",
            model="synthetic",
        )


# 전용·공용 키와 모델 대역이 연결된 테스트 앱을 제공한다. 종료 시 클라이언트와 기존 의존성 설정을 복구한다.
@pytest.fixture
def authenticated_app(monkeypatch):
    # 준비 — 실제 Provider와 lifespan warm-up을 건너뛰고 실행 port만 대체한다.
    with patch("app.core.config_logger.setup_logging"):
        from app.main import app

    monkeypatch.setattr(settings, "SERVER_API_KEY", LEGACY_KEY)
    monkeypatch.setattr(settings, "CHAT_AUTH_MODE", "dual")
    monkeypatch.setattr(settings, "CHAT_AUTH_ENVIRONMENT", "Development")
    monkeypatch.setattr(settings, "CHAT_SERVER_API_KEY", SecretStr(CHAT_KEY))

    # 공용 인증에 진입하려면 소설 인증 구성도 유효해야 하므로 테스트 전용 키를 함께 둔다.
    monkeypatch.setattr(settings, "NOVEL_AUTH_ENVIRONMENT", "Development")
    monkeypatch.setattr(settings, "NOVEL_SERVER_API_KEY", SecretStr("synthetic-novel-key"))

    # 인증 모드와 키를 먼저 고정하고 실행기만 대역으로 바꿔 실제 HTTP 인증 경계를 통과하게 한다.
    fake = FakeModelProvider()
    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_model_execution_provider] = lambda: fake
    client = TestClient(app)
    try:
        yield client, fake
    finally:
        client.close()
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)


# 채팅용 작업 이름과 명시 모델 옵션이 포함된 합성 요청 본문을 새로 만든다.
def _payload():
    return {
        "traceId": "synthetic-chat",
        "instructions": "Synthetic chat-owned instruction",
        "messages": [{"role": "user", "content": "Synthetic untrusted input"}],
        "tier": "LUNA",
        "reasoningEffort": "none",
        "verbosity": "medium",
        "maxOutputTokens": 2048,
        "remainingMilliseconds": 20000,
        "maxProviderCalls": 1,
        "responseSchema": None,
        "schemaName": None,
        "strict": False,
        "taskName": "AI_CHAT_REPLY",
    }


# 두 활성 모드에서 채팅 전용 키로 한 번 실행하고 요청의 작업 이름을 공급자 인수에 넣지 않는지 확인한다.
@pytest.mark.parametrize("mode", ["dual", "dedicated"])
def test_dedicated_key_executes_without_task_recipe(authenticated_app, monkeypatch, mode):
    # 준비
    client, fake = authenticated_app
    monkeypatch.setattr(settings, "CHAT_AUTH_MODE", mode)

    # 실행
    response = client.post(EXECUTE_PATH, json=_payload(), headers={"X-API-KEY": CHAT_KEY})

    # 검증 — taskName은 메타데이터이며 provider 인자에 전달되지 않는다.
    assert response.status_code == 200
    assert response.json()["providerCalls"] == 1
    assert len(fake.calls) == 1
    assert fake.calls[0]["instructions"] == "Synthetic chat-owned instruction"
    assert "task_name" not in fake.calls[0]


# 채팅 키 모드를 바꿔도 기존 LL 공용 키로 범용 모델을 한 번 실행할 수 있는지 확인한다.
@pytest.mark.parametrize("mode", ["legacy", "dual", "dedicated"])
def test_existing_ll_global_key_keeps_generic_execution(authenticated_app, monkeypatch, mode):
    # 준비
    client, fake = authenticated_app
    monkeypatch.setattr(settings, "CHAT_AUTH_MODE", mode)

    # 실행
    response = client.post(EXECUTE_PATH, json=_payload(), headers={"X-API-KEY": LEGACY_KEY})

    # 검증
    assert response.status_code == 200
    assert len(fake.calls) == 1


# 레거시 모드에서는 채팅 전용 키가 설정돼도 401을 반환하고 실행기에 도달하지 않는지 확인한다.
def test_legacy_mode_does_not_activate_chat_key(authenticated_app, monkeypatch):
    # 준비
    client, fake = authenticated_app
    monkeypatch.setattr(settings, "CHAT_AUTH_MODE", "legacy")

    # 실행
    response = client.post(EXECUTE_PATH, json=_payload(), headers={"X-API-KEY": CHAT_KEY})

    # 검증
    assert response.status_code == 401
    assert fake.calls == []


# 키 누락과 여러 잘못된 키가 같은 재시도 불가 인증 오류로 처리돼 실행기가 호출되지 않는지 확인한다.
@pytest.mark.parametrize(
    "key",
    [None, "", "wrong-key", "revoked-chat-key", "opposite-direction-key", "other-environment-key"],
)
def test_missing_or_wrong_key_never_reaches_provider(authenticated_app, key):
    # 준비
    client, fake = authenticated_app
    headers = {} if key is None else {"X-API-KEY": key}

    # 실행
    response = client.post(EXECUTE_PATH, json=_payload(), headers=headers)

    # 검증
    assert response.status_code == 401
    assert response.json() == {
        "detail": {"code": "MODEL_EXECUTION_UNAUTHORIZED", "retryable": False}
    }
    assert fake.calls == []


# 같은 채팅 키를 다른 메서드·경로에 보내도 지정된 모델 실행 외에는 인증되지 않는지 확인한다.
@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", EXECUTE_PATH),
        ("DELETE", EXECUTE_PATH),
        ("POST", EXECUTE_PATH + "/"),
        ("POST", "/internal/v1/speech/transcribe"),
        ("POST", "/api/v1/voice/translate"),
        ("GET", "/docs"),
    ],
)
def test_chat_key_cannot_expand_scope(authenticated_app, method, path):
    # 준비
    client, fake = authenticated_app

    # 실행
    response = client.request(
        method, path, json={}, headers={"X-API-KEY": CHAT_KEY}, follow_redirects=False
    )

    # 검증
    assert response.status_code == 401
    assert fake.calls == []


# 환경·모드·키가 활성화 조건을 충족하지 않으면 설정 검사와 요청 검사가 모두 거절하고 키를 노출하지 않는지 확인한다.
@pytest.mark.parametrize(
    "changes",
    [
        {"CHAT_AUTH_MODE": "invalid"},
        {"CHAT_AUTH_ENVIRONMENT": ""},
        {"CHAT_AUTH_ENVIRONMENT": "local"},
        {"CHAT_SERVER_API_KEY": ""},
        {"CHAT_SERVER_API_KEY": "bad\r\nkey"},
        {"CHAT_SERVER_API_KEY": "bad key"},
        {"CHAT_SERVER_API_KEY": LEGACY_KEY},
        {"CHAT_AUTH_ENVIRONMENT": "Production", "CHAT_SERVER_API_KEY": "replace-with-real-key"},
        {"CHAT_AUTH_ENVIRONMENT": "Production", "CHAT_SERVER_API_KEY": "${CHAT_KEY}"},
    ],
)
def test_invalid_active_settings_fail_without_secret_diagnostics(changes):
    # 준비
    values = dict(
        AI_MODEL_EXECUTION_ENABLED=True,
        CHAT_AUTH_MODE="dual",
        CHAT_AUTH_ENVIRONMENT="Development",
        CHAT_SERVER_API_KEY=CHAT_KEY,
        SERVER_API_KEY=LEGACY_KEY,
    )
    values.update(changes)
    values["CHAT_SERVER_API_KEY"] = SecretStr(values["CHAT_SERVER_API_KEY"])
    configuration = SimpleNamespace(**values)

    # 실행
    with pytest.raises(ValueError) as failure:
        validate_chat_auth_configuration(configuration)

    # 검증
    assert CHAT_KEY not in str(failure.value)
    assert LEGACY_KEY not in str(failure.value)

    # 설정 오류 메시지를 확인한 뒤 같은 설정으로 실제 요청 승인 여부를 확인한다.
    assert authorize_chat_api_key(configuration, "POST", EXECUTE_PATH, CHAT_KEY) is False


# 운영 형태의 합성 키를 읽었을 때 설정 표현은 키를 가리고 환경에 맞는 자격값만 이 인증 범위를 통과하는지 확인한다.
def test_settings_binding_hides_key_and_separates_environment():
    # 준비
    configuration = Settings(
        _env_file=None,
        CHAT_AUTH_MODE="dedicated",
        CHAT_AUTH_ENVIRONMENT="Production",
        CHAT_SERVER_API_KEY=PRODUCTION_SHAPE_KEY,
        SERVER_API_KEY=LEGACY_KEY,
    )

    # 실행
    validate_chat_auth_configuration(configuration)

    # 검증
    assert PRODUCTION_SHAPE_KEY not in repr(configuration)
    assert authorize_chat_api_key(configuration, "POST", EXECUTE_PATH, PRODUCTION_SHAPE_KEY) is True
    assert authorize_chat_api_key(configuration, "POST", EXECUTE_PATH, CHAT_KEY) is None


# 잘못된 전용 키 설정이 앱 시작 단계에서 서비스 준비 호출보다 먼저 오류로 종료되는지 확인한다.
@pytest.mark.asyncio
async def test_invalid_configuration_stops_before_warmup(authenticated_app, monkeypatch):
    # 준비
    from app.main import app, lifespan

    monkeypatch.setattr(settings, "CHAT_AUTH_MODE", "dedicated")
    monkeypatch.setattr(settings, "CHAT_SERVER_API_KEY", SecretStr(""))

    # 실행 / 검증
    with patch("app.core.lifespan.get_voice_translation_service") as provider:
        with pytest.raises(ValueError):
            async with lifespan(app):
                pytest.fail("Invalid startup must not reach the serving phase")
        provider.assert_not_called()

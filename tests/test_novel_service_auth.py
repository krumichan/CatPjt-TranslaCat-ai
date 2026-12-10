from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import settings


# 운영 라우터에 합성 전용 키·공용 키를 설정한 ASGI 클라이언트를 제공하고 테스트 뒤 닫는다.
@pytest.fixture
def novel_auth_client(monkeypatch):
    # 준비: 실제 모델 실행 전에 인증 경계만 검증한다.
    with patch("app.core.config_logger.setup_logging"):
        from app.main import app

    monkeypatch.setattr(settings, "SERVER_API_KEY", "synthetic-legacy-key")
    monkeypatch.setattr(settings, "NOVEL_AUTH_ENVIRONMENT", "Development", raising=False)
    monkeypatch.setattr(
        settings, "NOVEL_SERVER_API_KEY", SecretStr("synthetic-novel-key"), raising=False
    )
    client = TestClient(app, raise_server_exceptions=False)
    try:
        yield client
    finally:
        client.close()


@pytest.mark.parametrize("path", [
    "/internal/v1/model/execute", "/internal/v1/model/execute-profile",
    "/internal/v1/model/execute-profile-stream", "/internal/v1/speech/synthesize",
])
# 전용 키가 지정 모델·합성 경로의 인증을 통과해 본문 검사까지 도달하는지 확인한다.
def test_novel_key_authorizes_only_supported_explicit_execution(novel_auth_client, path):
    # 실행: 잘못된 본문은 인증 성공 후 DTO 검사에서 거부되어야 한다.
    response = novel_auth_client.post(path, json={}, headers={"X-API-KEY": "synthetic-novel-key"})

    # 검증: 인증 실패와 입력 실패를 구별하고 실제 유료 호출은 만들지 않는다.
    assert response.status_code == 422


# 다른 메서드와 경로에서 소설 전용 키가 권한을 얻지 않는지 확인한다.
@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/internal/v1/model/execute"),
        ("POST", "/internal/v1/model/execute/"),
        ("POST", "/internal/v1/speech/transcribe"),
        ("POST", "/api/v1/translate"),
        ("GET", "/docs"),
    ],
)
def test_novel_key_cannot_reach_other_operations(novel_auth_client, method, path):
    # 실행
    response = novel_auth_client.request(
        method, path, json={}, headers={"X-API-KEY": "synthetic-novel-key"}, follow_redirects=False
    )

    # 검증
    assert response.status_code == 401


# 기존 공통 키나 채팅 키를 소설 키에 그대로 쓰면 설정 검증에서 거절하는지 확인한다.
@pytest.mark.parametrize("shared", ["synthetic-legacy-key", "synthetic-chat-key"])
def test_novel_key_must_not_reuse_existing_service_credentials(shared):
    from app.core.novel_auth import validate_novel_auth_configuration

    # 준비
    configuration = SimpleNamespace(
        NOVEL_AUTH_ENVIRONMENT="Development",
        NOVEL_SERVER_API_KEY=SecretStr(shared),
        SERVER_API_KEY="synthetic-legacy-key",
        CHAT_SERVER_API_KEY=SecretStr("synthetic-chat-key"),
    )

    # 실행 / 검증
    with pytest.raises(ValueError, match="independent"):
        validate_novel_auth_configuration(configuration)


# 과거 활성화 옵션이 남아 있어도 전용 소설 경계와 범용 공통 인증의 위임이 유지되는지 확인한다.
def test_retired_novel_auth_flag_cannot_disable_dedicated_authentication():
    from app.core.novel_auth import authorize_novel_api_key

    # 준비: 과거 false 입력이 남아 있어도 전용 인증은 항상 작동해야 한다.
    configuration = SimpleNamespace(
        NOVEL_AUTH_ENABLED=False,
        NOVEL_AUTH_ENVIRONMENT="Development",
        NOVEL_SERVER_API_KEY=SecretStr("synthetic-novel-key"),
        SERVER_API_KEY="synthetic-legacy-key",
        CHAT_SERVER_API_KEY=SecretStr("synthetic-chat-key"),
    )

    # 실행 / 검증
    assert "NOVEL_AUTH_ENABLED" not in type(settings).model_fields
    assert authorize_novel_api_key(
        configuration, "POST", "/internal/v1/model/execute-profile", "synthetic-novel-key"
    ) is True
    assert authorize_novel_api_key(
        configuration, "POST", "/internal/v1/model/execute", "synthetic-legacy-key"
    ) is None


# 환경과 키 형식이 올바르지 않으면 설정과 요청 검사가 실패하며 진단에는 비공개 키가 남지 않는지 확인한다.
@pytest.mark.parametrize(
    "changes",
    [
        {"NOVEL_AUTH_ENVIRONMENT": ""},
        {"NOVEL_SERVER_API_KEY": ""},
        {"NOVEL_SERVER_API_KEY": "bad key"},
        {"NOVEL_SERVER_API_KEY": "bad\r\nkey"},
        {"NOVEL_SERVER_API_KEY": "nonascii-키"},
        {"NOVEL_AUTH_ENVIRONMENT": "Production", "NOVEL_SERVER_API_KEY": "A" * 31},
        {"NOVEL_AUTH_ENVIRONMENT": "Production", "NOVEL_SERVER_API_KEY": "synthetic-placeholder"},
    ],
)
def test_invalid_novel_configuration_fails_closed_without_secret_echo(changes):
    from app.core.novel_auth import authorize_novel_api_key, validate_novel_auth_configuration

    # 준비
    values = {
        "NOVEL_AUTH_ENVIRONMENT": "Development",
        "NOVEL_SERVER_API_KEY": "synthetic-novel-key",
        "SERVER_API_KEY": "synthetic-legacy-key",
        "CHAT_SERVER_API_KEY": SecretStr("synthetic-chat-key"),
        **changes,
    }
    values["NOVEL_SERVER_API_KEY"] = SecretStr(values["NOVEL_SERVER_API_KEY"])
    configuration = SimpleNamespace(**values)

    # 실행 / 검증
    with pytest.raises(ValueError) as error:
        validate_novel_auth_configuration(configuration)
    assert "synthetic-novel-key" not in str(error.value)
    assert (
        authorize_novel_api_key(configuration, "POST", "/internal/v1/model/execute", None) is False
    )


# 소설 전용 키가 활성인 상태에도 LL의 공통 키가 기존 모델 실행의 본문 검사에 도달하는지 확인한다.
def test_novel_enabled_keeps_existing_ll_key(novel_auth_client):
    # 실행
    response = novel_auth_client.post(
        "/internal/v1/model/execute", json={}, headers={"X-API-KEY": "synthetic-legacy-key"}
    )

    # 검증: 공통 키는 종전대로 DTO 검증까지 도달한다.
    assert response.status_code == 422


@pytest.mark.parametrize("path", [
    "/internal/v1/model/execute", "/internal/v1/model/execute-profile",
    "/internal/v1/model/execute-profile-stream", "/internal/v1/speech/synthesize",
])
# 전용 범위의 요청에 키가 없거나 틀리면 본문 검사 전에 401을 반환하는지 확인한다.
@pytest.mark.parametrize("key", [None, "incorrect-synthetic-key"])
def test_novel_enabled_rejects_missing_or_wrong_keys(novel_auth_client, path, key):
    # 준비: 유효한 요청 본문이나 provider 실행 전에 인증을 거절해야 한다.
    headers = {} if key is None else {"X-API-KEY": key}

    # 실행
    response = novel_auth_client.post(path, json={}, headers=headers)

    # 검증
    assert response.status_code == 401


@pytest.mark.parametrize("path", [
    "/internal/v1/model/execute-profile", "/internal/v1/model/execute-profile-stream",
])
# 범용 실행에 쓸 수 있는 키가 소설 프로필 전용 API의 인증에는 통과하지 않는지 확인한다.
def test_novel_profiles_reject_existing_common_service_key(novel_auth_client, path):
    # 실행: 공통키로 소설 전용 profile 권한을 얻을 수 없다.
    response = novel_auth_client.post(
        path, json={}, headers={"X-API-KEY": "synthetic-legacy-key"}
    )

    # 검증
    assert response.status_code == 401


# 영수증 배포 식별은 기존 공용 키로만 조회되며 제공자 사용량이 발생하지 않는지 확인한다.
def test_novel_auth_preserves_receipt_identity_common_key(novel_auth_client):
    # 준비: BE 영수증의 읽기 전용 기존 계약은 전용 Novel 권한과 별개다.
    path = "/api/v1/account-book/receipts/runtime-identity"

    # 실행
    common = novel_auth_client.get(path, headers={"X-API-KEY": "synthetic-legacy-key"})
    novel = novel_auth_client.get(path, headers={"X-API-KEY": "synthetic-novel-key"})

    # 검증: 실제 provider 호출 없이 기존 공통키만 허용한다.
    assert common.status_code == 200
    assert common.json()["provider_call_count"] == 0
    assert novel.status_code == 401


# 운영 규격에 맞춘 합성 키의 전용 범위를 확인한다. 공통 키의 범용 실행 인증은 기존 라우터 판단에 맡긴다.
def test_production_novel_key_shape_enables_only_dedicated_scope():
    from app.core.novel_auth import authorize_novel_api_key, validate_novel_auth_configuration

    # 준비: 난수 생성 검사가 아닌 Production 형식 검사용 합성 문자열이다.
    configuration = SimpleNamespace(
        NOVEL_AUTH_ENVIRONMENT="Production",
        NOVEL_SERVER_API_KEY=SecretStr("A" * 43),
        SERVER_API_KEY="B" * 43,
        CHAT_SERVER_API_KEY=SecretStr("C" * 43),
    )

    # 실행 / 검증: 전용 scope만 허용하고 기존 공통 인증 결정은 그대로 위임한다.
    validate_novel_auth_configuration(configuration)
    assert (
        authorize_novel_api_key(
            configuration, "POST", "/internal/v1/model/execute-profile", "A" * 43
        ) is True
    )
    assert (
        authorize_novel_api_key(
            configuration, "GET", "/api/v1/account-book/receipts/runtime-identity", "A" * 43
        ) is False
    )
    assert (
        authorize_novel_api_key(
            configuration, "POST", "/internal/v1/model/execute", "B" * 43
        ) is None
    )

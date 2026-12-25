"""소설 서비스의 범용 모델·음성 실행에만 유효한 별도 수신 자격증명."""

import secrets
from typing import Protocol

from pydantic import SecretStr

NOVEL_PROFILE_OPERATIONS = frozenset(
    {
        ("POST", "/internal/v1/model/execute-profile"),
        ("POST", "/internal/v1/model/execute-profile-stream"),
    }
)
NOVEL_OPERATIONS = NOVEL_PROFILE_OPERATIONS | frozenset(
    {
        ("POST", "/internal/v1/model/execute"),
        ("POST", "/internal/v1/speech/synthesize"),
    }
)


class NovelAuthSettings(Protocol):
    NOVEL_AUTH_ENVIRONMENT: str
    NOVEL_SERVER_API_KEY: SecretStr
    SERVER_API_KEY: str
    CHAT_SERVER_API_KEY: SecretStr


# 활성 배포의 전용 키와 인증 환경을 검사한다. 이전 인증 플래그는 무시한다.
def validate_novel_auth_configuration(settings: NovelAuthSettings) -> None:
    if getattr(settings, "AI_NOVEL_ENABLED", True) is False:
        return

    if settings.NOVEL_AUTH_ENVIRONMENT not in {"Development", "Production"}:
        raise ValueError("NOVEL_AUTH_ENVIRONMENT must be Development or Production")
    key = settings.NOVEL_SERVER_API_KEY.get_secret_value()
    if not key or not key.isascii() or any(ord(value) <= 32 or ord(value) == 127 for value in key):
        raise ValueError("NOVEL_SERVER_API_KEY must be a nonempty opaque header credential")

    # 타 서비스 키 재사용은 경로 권한의 주체를 구분할 수 없으므로 설정 단계에서 거부한다.
    for existing in (settings.SERVER_API_KEY, settings.CHAT_SERVER_API_KEY.get_secret_value()):
        if existing and secrets.compare_digest(key.encode(), existing.encode()):
            raise ValueError("NOVEL_SERVER_API_KEY must be independent from existing service keys")
    compact = key.lower().replace("-", "").replace("_", "")
    if settings.NOVEL_AUTH_ENVIRONMENT == "Production" and (
        len(key) < 32
        or compact in {"changeme", "replaceme", "placeholder", "yourapikey"}
        or "${" in key
        or key.startswith(("<", "%"))
        or key.lower().startswith(("replace-with-", "synthetic-", "test-", "development-"))
    ):
        raise ValueError("NOVEL_SERVER_API_KEY must not be a production placeholder")


# 소설 키의 허용 경로를 검사한다. None인 경우에만 다른 인증 정책에 위임한다.
def authorize_novel_api_key(
    settings: NovelAuthSettings, method: str, path: str, provided: str | None
) -> bool | None:
    # 잘못된 자격증명 구성은 fail-closed이며 None만 기존 공통 인증으로 넘긴다.
    try:
        validate_novel_auth_configuration(settings)
    except ValueError:
        return False

    # 비활성 기능의 전용 키와 경로는 공통 키 판정으로 넘기지 않는다.
    key = settings.NOVEL_SERVER_API_KEY.get_secret_value()
    matches = bool(key and provided and secrets.compare_digest(provided.encode(), key.encode()))
    if getattr(settings, "AI_NOVEL_ENABLED", True) is False:
        if matches or (method, path) in NOVEL_PROFILE_OPERATIONS:
            return False
        return None

    if matches:
        if path.startswith("/internal/v1/model/") and not getattr(
            settings, "AI_MODEL_EXECUTION_ENABLED", True
        ):
            return False
        return (method, path) in NOVEL_OPERATIONS
    return None

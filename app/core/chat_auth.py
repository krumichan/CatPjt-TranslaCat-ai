import secrets
from typing import Protocol

from pydantic import SecretStr

CHAT_OPERATIONS = frozenset(
    {
        ("POST", "/internal/v1/model/execute"),
    }
)


class ChatAuthSettings(Protocol):
    AI_MODEL_EXECUTION_ENABLED: bool
    CHAT_AUTH_MODE: str
    CHAT_AUTH_ENVIRONMENT: str
    CHAT_SERVER_API_KEY: SecretStr
    SERVER_API_KEY: str


# 전용 인증이 켜진 환경의 모드·환경·키를 확인한다. 잘못된 경우 키 값을 포함하지 않는 설정 오류를 일으킨다.
def validate_chat_auth_configuration(settings: ChatAuthSettings) -> None:
    # 기본 legacy는 기존 BE/LL 자격증명을 교체하지 않는다. 전용 수신은 명시적으로 켠다.
    if not settings.AI_MODEL_EXECUTION_ENABLED or settings.CHAT_AUTH_MODE == "legacy":
        return
    if settings.CHAT_AUTH_MODE not in {"dual", "dedicated"}:
        raise ValueError("CHAT_AUTH_MODE must be legacy, dual, or dedicated")
    if settings.CHAT_AUTH_ENVIRONMENT not in {"Development", "Production"}:
        raise ValueError("CHAT_AUTH_ENVIRONMENT must be Development or Production")

    # 전용 키의 원문은 그대로 비교한다. 다른 환경 키나 전역 키를 fallback으로 사용하지 않는다.
    key = settings.CHAT_SERVER_API_KEY.get_secret_value()
    if not key or not key.isascii() or any(ord(value) <= 32 or ord(value) == 127 for value in key):
        raise ValueError("CHAT_SERVER_API_KEY must be a nonempty opaque header credential")
    if secrets.compare_digest(key.encode(), settings.SERVER_API_KEY.encode()):
        raise ValueError("CHAT_SERVER_API_KEY must be independent from SERVER_API_KEY")
    if settings.CHAT_AUTH_ENVIRONMENT == "Production" and _is_placeholder(key):
        raise ValueError("CHAT_SERVER_API_KEY must not be a production placeholder")


# 전용 키로 요청할 수 있는 작업이면 True를 반환한다. 명시 거부는 False이며 공통 인증에서 판단할 경우 None이다.
def authorize_chat_api_key(
    settings: ChatAuthSettings, method: str, path: str, provided: str | None
) -> bool | None:
    # 모델 실행을 끈 배포는 Chat 전용 구성을 요구하지 않고 남은 전용 키는 거부한다.
    if not settings.AI_MODEL_EXECUTION_ENABLED:
        key = settings.CHAT_SERVER_API_KEY.get_secret_value()
        if settings.CHAT_AUTH_MODE != "legacy" and key and provided:
            if secrets.compare_digest(provided.encode(), key.encode()):
                return False
        return None

    # 잘못된 활성 구성은 요청 시에도 거부한다. None만 기존 공통 인증 경로로 넘긴다.
    try:
        validate_chat_auth_configuration(settings)
    except ValueError:
        return False
    if settings.CHAT_AUTH_MODE == "legacy":
        return None

    # 실행 모드와 구성이 확인된 뒤에만 전용 키를 비교한다. 일치하더라도 전용 인증으로 접근할 수 있는 작업 범위를 확인한다.
    key = settings.CHAT_SERVER_API_KEY.get_secret_value()
    if provided and secrets.compare_digest(provided.encode(), key.encode()):
        return (method, path) in CHAT_OPERATIONS

    return None


# 실제 배포에 사용하면 안 되는 예시와 템플릿 표기를 판별한다.
def _is_placeholder(key: str) -> bool:
    compact = key.lower().replace("-", "").replace("_", "")
    return (
        compact in {"changeme", "replaceme", "placeholder", "example", "yourapikey"}
        or key.startswith("<")
        and key.endswith(">")
        or "${" in key
        or key.startswith("%")
        and key.endswith("%")
        or key.lower().startswith(
            ("replace-with-", "replace_with_", "synthetic-", "test-", "development-")
        )
    )

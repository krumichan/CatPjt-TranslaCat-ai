"""Content 전용 자격은 번역 실행과 해당 실행의 수락 조회에만 사용한다."""

import re
import secrets
from pathlib import Path

from app.core.config import Settings

_EXECUTE = "/internal/v1/model/execute"
_LOOKUP = "/internal/v1/model/executions/"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")


def validate_content_auth(settings: Settings) -> None:
    """일반 실행과 전용 자격 및 별도 영속 경로가 함께 설정된 경우에만 활성화한다."""
    if not settings.AI_CONTENT_ENABLED:
        return
    key = settings.CONTENT_SERVER_API_KEY.get_secret_value()
    if not settings.AI_MODEL_EXECUTION_ENABLED or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", key):
        raise ValueError("Invalid Content execution configuration")
    if not Path(settings.CONTENT_EXECUTION_DB).is_absolute():
        raise ValueError("Content execution database requires an absolute path")

    # 같은 키가 다른 기능의 권한으로도 해석되지 않도록 등록 자체를 막는다.
    for other in (
        settings.SERVER_API_KEY,
        settings.WEBTOON_SERVER_API_KEY.get_secret_value(),
        settings.CHAT_SERVER_API_KEY.get_secret_value(),
        settings.NOVEL_SERVER_API_KEY.get_secret_value(),
    ):
        if secrets.compare_digest(key.encode(), other.encode()):
            raise ValueError("Content execution credential must be independent")


def authorize_content(
    settings: Settings, method: str, path: str, credentials: list[str], executions: list[str]
) -> bool | None:
    """전용 호출만 승인하고, ID가 붙은 요청과 조회 경로는 다른 키로 대체하지 않는다."""
    if len(credentials) > 1:
        return False
    configured = settings.CONTENT_SERVER_API_KEY.get_secret_value()
    matches = bool(configured and credentials) and secrets.compare_digest(
        credentials[0].encode(), configured.encode()
    )
    if not matches:
        if path.startswith(_LOOKUP) or (path == _EXECUTE and executions):
            return False
        return None

    # 설정 오류가 있어도 공용 경로나 다른 서비스 전용 정책으로 다시 판정하지 않는다.
    if not settings.AI_CONTENT_ENABLED:
        return False
    try:
        validate_content_auth(settings)
    except ValueError:
        return False
    if method == "POST" and path == _EXECUTE:
        return len(executions) == 1 and _UUID.fullmatch(executions[0]) is not None
    return (
        method == "GET"
        and not executions
        and path.startswith(_LOOKUP)
        and _UUID.fullmatch(path[len(_LOOKUP):]) is not None
    )

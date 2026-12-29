"""웹툰 OCR 전용 자격을 한 가지 내부 이미지 번역 작업에만 허용한다."""

import secrets

from app.core.config import Settings

BATCH_PATH = "/webtoon/translate/batch"
_ENDPOINT = "/internal/v1" + BATCH_PATH


def validate_webtoon_auth_configuration(settings: Settings) -> None:
    """빈 설정은 미등록이다. 등록한다면 HTTP 헤더용 독립 키만 허용하고 값은 노출하지 않는다."""
    key = settings.WEBTOON_SERVER_API_KEY.get_secret_value()
    if not key:
        return

    # 쉼표를 포함한 키는 중계기가 복수 헤더를 합친 값과 구분할 수 없어 금지한다.
    if (
        len(key) < 32 or not key.isascii() or not key.isprintable()
        or "," in key or " " in key or "${" in key
        or key.lower().startswith(("<", "%", "replace-", "test-", "synthetic-", "development-"))
    ):
        raise ValueError("Invalid WEBTOON_SERVER_API_KEY configuration")

    # 다른 서비스가 정지 중이어도 나중에 활성화하면 같은 권한이 될 수 있어 재사용을 막는다.
    for other in (
        settings.SERVER_API_KEY,
        settings.CHAT_SERVER_API_KEY.get_secret_value(),
        settings.NOVEL_SERVER_API_KEY.get_secret_value(),
    ):
        if other and secrets.compare_digest(key.encode(), other.encode()):
            raise ValueError("WEBTOON_SERVER_API_KEY must be independent")


def authorize_webtoon_api_key(
    settings: Settings, method: str, path: str, values: list[str]
) -> bool | None:
    """전용 요청은 승인 또는 거부로 확정하고, 관계없는 요청만 기존 정책에 위임한다."""
    # 첫 번째 값만 고르면 공용 키 뒤에 전용 키를 숨길 수 있어 전체 헤더를 확인한다.
    key = settings.WEBTOON_SERVER_API_KEY.get_secret_value()
    matches = bool(key) and any(
        secrets.compare_digest(value.encode(), key.encode()) for value in values
    )
    if path.rstrip("/") != _ENDPOINT and not matches:
        return None
    if method != "POST" or path != _ENDPOINT or len(values) != 1 or not matches:
        return False

    # 기동 검증을 생략한 실행 환경에서도 잘못된 자격에 권한을 부여하지 않는다.
    try:
        validate_webtoon_auth_configuration(settings)
    except ValueError:
        return False
    return True

"""모의 공급자에서 웹툰 전용 자격의 양방향 격리와 기존 이미지 번역 흐름을 검사한다."""

import asyncio
import json
import logging
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from app.api.dependencies import get_translation_service
from app.core.config import settings
from app.core.webtoon_auth import validate_webtoon_auth_configuration
from app.features.translation.service import TranslationService
from app.main import app

PATH = "/internal/v1/webtoon/translate/batch"
LEGACY = "/api/v1/translate/batch"
KEY = "w" * 40
COMMON = "c" * 40
NOVEL = "n" * 40
CHAT = "h" * 40
HEADERS = {"X-API-KEY": KEY}
BODY = {"type": "IMAGE_ko", "texts": ["合成の例", "二行目"]}


@pytest.fixture
def isolated(monkeypatch):
    """진짜 라우팅·인증·슬롯을 사용하고 전송과 자격은 시험 안에서만 대체한다."""
    # 글로벌 설정과 주입 테이블은 각 시험이 끝나면 원래 값으로 복원한다.
    monkeypatch.setattr(settings, "WEBTOON_SERVER_API_KEY", SecretStr(KEY))
    monkeypatch.setattr(settings, "SERVER_API_KEY", COMMON)
    monkeypatch.setattr(settings, "NOVEL_SERVER_API_KEY", SecretStr(NOVEL))
    monkeypatch.setattr(settings, "CHAT_SERVER_API_KEY", SecretStr(CHAT))
    monkeypatch.setattr(settings, "CHAT_AUTH_ENVIRONMENT", "Development")
    monkeypatch.setattr(settings, "CHAT_AUTH_MODE", "dedicated")
    monkeypatch.setattr(settings, "NOVEL_AUTH_ENVIRONMENT", "Development")

    # 유료 호출과 네트워크 전송은 모두 모의 객체로 격리한다.
    provider = AsyncMock()
    provider.call.return_value = ["합성 예", "두 번째"]
    service = TranslationService(provider, concurrency=1)
    monkeypatch.setitem(app.dependency_overrides, get_translation_service, lambda: service)
    return service


# 리다이렉트를 따르지 않고 내부 HTTP 응답을 직접 확인한다.
def _client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="https://isolated.invalid",
        follow_redirects=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["IMAGE_ja", "IMAGE_ko", "IMAGE_en"])
@pytest.mark.parametrize("count", [1, 5, 20])
async def test_same_image_call(isolated, task, count, caplog, monkeypatch):
    """웹툰과 공용 요청의 공급자 인자·응답, 계측 횟수 및 슬롯 반환이 같아야 한다."""
    # 앱의 전용 로거가 상위 로거로 전달하지 않아 시험 동안에만 이 로거에서 직접 수집한다.
    logger = logging.getLogger("app.features.translation.service")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)

    # 단일 입력은 문자열, 여러 항목은 배열인 기존 응답을 준비한다.
    texts = [f"合成-{i}" for i in range(count)]
    replies = [f"답변-{i}" for i in range(count)]
    call = isolated.provider.call
    call.return_value = replies[0] if count == 1 else replies
    body = {"texts": texts, "type": task}

    # 웹툰 경로를 호출한 뒤 같은 데이터를 카메라가 쓰는 공용 경로로 보낸다.
    async with _client() as client:
        page = await client.post(PATH, headers=HEADERS, json=body)
        regular = await client.post(LEGACY, headers={"X-API-KEY": COMMON}, json=body)

    # 둘 다 정확히 한 번만 호출하며, 새 인증 정보나 원문을 로그에 남기지 않는다.
    assert page.status_code == regular.status_code == 200
    assert page.json() == regular.json() == {"translated": replies}
    assert call.await_count == 2 and call.await_args_list[0] == call.await_args_list[1]
    assert call.await_args.kwargs["type_name"] == task
    assert isolated.semaphore._value == 1
    assert caplog.text.count("image_ai returned=True") == 2
    assert KEY not in caplog.text and texts[0] not in caplog.text


@pytest.mark.asyncio
async def test_deny_wrong_identity_and_scope(isolated):
    """경로와 자격이 한 쌍으로 일치해야 하며 다른 인증 플래그를 추가해도 우회할 수 없다."""
    async with _client() as client:
        # 등록된 다른 서비스도 전용 경로로는 들어올 수 없다.
        for key in ("", COMMON, CHAT, NOVEL, "z" * 40, KEY + "," + COMMON):
            headers = {"X-API-KEY": key} if key else {}
            response = await client.post(PATH, headers=headers, json=BODY)
            assert response.status_code == 401

        # 키가 어느 위치에 있든 중복 자격을 허용하지 않는다.
        for first, last in [(KEY, KEY), (KEY, COMMON), (COMMON, KEY)]:
            headers = [("X-API-KEY", first), ("x-api-key", last)]
            for path in (PATH, LEGACY):
                assert (await client.post(path, headers=headers, json=BODY)).status_code == 401

        # 전용 키는 다른 업무와 공개 예외, 잘못된 메서드나 끝 슬래시에도 효력이 없다.
        for path in (
            LEGACY, "/api/v1/translate/single", "/internal/v1/image-translation/page",
            "/internal/v1/model/execute", PATH + "/", "/",
        ):
            assert (await client.post(path, headers=HEADERS, json=BODY)).status_code == 401
        assert (await client.get(PATH, headers=HEADERS)).status_code == 401
        assert (await client.get("/", headers=HEADERS)).status_code == 401

    isolated.provider.call.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_registration_and_withdrawal(isolated, monkeypatch):
    """미등록 및 회수 후에도 공용 경로는 독립적이고 이전 키가 공용 권한을 얻지 않는다."""
    monkeypatch.setattr(settings, "WEBTOON_SERVER_API_KEY", SecretStr(""))
    validate_webtoon_auth_configuration(settings)

    async with _client() as client:
        for path, key in [(PATH, COMMON), (PATH, KEY), (LEGACY, KEY)]:
            denied = await client.post(path, headers={"X-API-KEY": key}, json=BODY)
            assert denied.status_code == 401
        assert (await client.get("/")).status_code == 200
        response = await client.post(LEGACY, headers={"X-API-KEY": COMMON}, json=BODY)

    assert response.status_code == 200
    isolated.provider.call.assert_awaited_once()
    assert PATH not in app.openapi()["paths"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [COMMON, CHAT, NOVEL, "short", " " * 40, "test-" + KEY, KEY + ","])
async def test_bad_configuration(isolated, monkeypatch, key):
    """기존 키 재사용과 잘못된 키는 기동 검증에서 차단하고 HTTP 검증에서도 거부한다."""
    monkeypatch.setattr(settings, "WEBTOON_SERVER_API_KEY", SecretStr(key))
    with pytest.raises(ValueError) as error:
        validate_webtoon_auth_configuration(settings)

    assert key not in str(error.value)
    async with _client() as client:
        denied = await client.post(PATH, headers={"X-API-KEY": key}, json=BODY)
    assert denied.status_code == 401
    isolated.provider.call.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_or_oversized_batch(isolated):
    """임의 작업, 모호한 JSON 및 분할을 유발하는 입력은 전송 전에 거부한다."""
    # 준비된 데이터의 일부만 바꿔 검사할 계약을 한정한다.
    invalid = [
        {"type": "NOVEL"}, {"type": "IMAGE_fr"}, {"type": []}, {"type": "image_ko"},
        {"model": "other"}, {"source": "ja"}, {"texts": []}, {"texts": ["a"] * 21},
        {"texts": [1]}, {"texts": [" "]}, {"texts": "x"},
    ]
    async with _client() as client:
        for fields in invalid:
            response = await client.post(PATH, json=BODY | fields, headers=HEADERS)
            assert response.status_code == 400 and BODY["texts"][0] not in response.text

        # 잘못된 전송 형식과 UTF-8, 중복 필드, 실제 전송 바이트 상한을 확인한다.
        headers = HEADERS | {"Content-Type": "application/json"}
        for payload in (
            b'{"type":"IMAGE_ko","type":"IMAGE_en","texts":["a"]}', b"\xff", b"[]",
            json.dumps({"type": "IMAGE_ko", "texts": ["\ud800"]}).encode(),
        ):
            assert (await client.post(PATH, content=payload, headers=headers)).status_code == 400
        large = await client.post(PATH, content=b"x" * 1048577, headers=headers)
        assert large.status_code == 413
        assert (await client.post(PATH, content=b"{}", headers=HEADERS)).status_code == 415

        # 공급자 구성의 배치 상한이 더 낮아도 요청을 자동으로 나누지 않는다.
        isolated.batch_size = 1
        assert (await client.post(PATH, headers=HEADERS, json=BODY)).status_code == 503
    isolated.provider.call.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TimeoutError, ValueError, asyncio.CancelledError])
async def test_no_retry_or_downgrade(isolated, error):
    """공급자 실패·취소가 다른 경로로 이어지지 않으며 기존 번역 슬롯을 반환한다."""
    # 취소는 ASGI 서버의 예외 변환을 거치지 않고 핸들러에서 직접 확인한다.
    from starlette.requests import Request

    from app.api.internal.webtoon_translation import translate_webtoon_batch

    request = Request({
        "type": "http", "method": "POST", "path": PATH,
        "headers": [(b"content-type", b"application/json")],
    }, AsyncMock(return_value={"type": "http.request", "body": json.dumps(BODY).encode()}))
    request.state.webtoon_authenticated = True
    isolated.provider.call.side_effect = error

    # 원래 예외가 전파되는 동안 추가 전송이 없어야 한다.
    with pytest.raises(error):
        await translate_webtoon_batch(request, isolated)
    isolated.provider.call.assert_awaited_once()
    assert isolated.semaphore._value == 1

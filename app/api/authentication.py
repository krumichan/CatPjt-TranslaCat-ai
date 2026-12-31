"""공용 요청과 전용 서버 요청의 HTTP 인증과 오류 응답을 처리한다."""

import secrets

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.chat_auth import authorize_chat_api_key
from app.core.config import settings
from app.core.content_auth import authorize_content
from app.core.novel_auth import authorize_novel_api_key
from app.core.webtoon_auth import authorize_webtoon_api_key
from app.schemas.voice_translation import VoiceErrorCode, VoiceStage


# 전용 키와 서버 공통 키의 허용 범위를 판정하고, 거절 사유는 기존 경로별 401 형식으로 반환한다.
# 허용한 요청만 다음 핸들러로 넘기며, 공용 문서 경로는 전용 키 판정 대상이 아닐 때 통과시킨다.
async def check_api_key_middleware(request: Request, call_next):
    exempt_paths = ["/", "/docs", "/redoc", "/openapi.json"]

    # 전용 경로와 전용 키는 양방향으로 격리한다. 거절한 요청을 공통 키로 재판정하지 않는다.
    webtoon = authorize_webtoon_api_key(
        settings, request.method, request.url.path, request.headers.getlist("X-API-KEY")
    )
    if webtoon is False:
        return JSONResponse(status_code=401, content={"detail": "인증되지 않은 요청입니다."})
    if webtoon is True:
        request.state.webtoon_authenticated = True
        return await call_next(request)

    # 실행 ID가 붙은 요청과 수락 조회는 Content 전용이다. 공통 키로 우회하지 않는다.
    content = authorize_content(
        settings, request.method, request.url.path,
        request.headers.getlist("X-API-KEY"), request.headers.getlist("X-Execution-Id"),
    )
    if content is False:
        return JSONResponse(
            {"detail": {"code": "MODEL_EXECUTION_UNAUTHORIZED", "retryable": False}},
            status_code=401,
            headers={"Cache-Control": "no-store"},
        )
    if content is True:
        request.state.content_authorized = True
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    # 소설·Chat 전용 키의 명시적 거부가 있으면 다른 키 정책으로 다시 허용하지 않는다.
    provided_api_key = request.headers.get("X-API-KEY")
    novel_decision = authorize_novel_api_key(
        settings, request.method, request.url.path, provided_api_key
    )
    chat_decision = authorize_chat_api_key(
        settings, request.method, request.url.path, provided_api_key
    )

    # 둘 중 하나라도 명시 거부하면 전용 인증으로 승인하지 않는다.
    # 나머지 요청에서 공개 경로와 공통 키를 차례로 판단한다.
    if novel_decision is not False and chat_decision is not False and (
        novel_decision is True or chat_decision is True
    ):
        return await call_next(request)

    # 두 전용 정책 모두 적용되지 않는 요청만 공개 문서 예외의 대상이 된다.
    if novel_decision is None and chat_decision is None and request.url.path in exempt_paths:
        return await call_next(request)

    # 남은 요청은 공통 키로 검증하고, 비교할 수 없는 입력은 사전에 거부한다.
    if (
        novel_decision is False
        or chat_decision is False
        or not settings.SERVER_API_KEY
        or not provided_api_key
        or not provided_api_key.isascii()
        or not secrets.compare_digest(provided_api_key, settings.SERVER_API_KEY)
    ):
        # 모델 호출자와 음성 호출자는 서로 다른 오류 본문을 사용하므로 경로에 맞춰 반환한다.
        if request.url.path.startswith("/internal/v1/"):
            if request.url.path == "/internal/v1/model/execute":
                return JSONResponse(
                    status_code=401,
                    content={
                        "detail": {"code": "MODEL_EXECUTION_UNAUTHORIZED", "retryable": False}
                    },
                )
            return JSONResponse(
                status_code=401,
                content={
                    "detail": {
                        "code": VoiceErrorCode.UNAUTHORIZED.value,
                        "stage": VoiceStage.AUTH.value,
                        "retryable": False,
                        "message": "인증되지 않은 Internal Service 요청입니다.",
                    }
                },
            )
        return JSONResponse(
            status_code=401,
            content={"detail": "인증되지 않은 요청입니다."},
        )

    return await call_next(request)

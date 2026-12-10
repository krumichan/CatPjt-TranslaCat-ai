import logging
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

import app.features.spending_analysis.service as module
from app.schemas.spending_analysis import SpendingAnalysisRequest
from tests.test_spending_analysis import request_data
from tests.test_spending_coaching import coaching


PRIVATE = "synthetic-private-comment-and-token"


# 각 테스트에서 실제 소비 분석 로거에 캡처 핸들러를 연결하고 종료 시 연결을 해제한다.
@pytest.fixture(autouse=True)
def capture_service_logs(caplog):
    # 앱의 propagate=False 설정에도 실제 서비스 logger에서 같은 로그를 검사한다.
    module.logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=module.__name__)
    try:
        yield
    finally:
        module.logger.removeHandler(caplog.handler)


# 공개하면 안 되는 합성 표시를 메모와 코멘트에 넣은 유효한 분석 요청을 반환한다.
def request() -> SpendingAnalysisRequest:
    data = request_data()
    data["comment"] = PRIVATE
    data["transactions"][0]["memo"] = PRIVATE
    return SpendingAnalysisRequest.model_validate(data)


# 소비 분석 로그의 단계·오류 코드·처리 시간을 검사하고 비공개 입력과 예외 원문이 남지 않았는지 확인한다.
def assert_safe_logs(caplog, stage: str, code: str) -> None:
    assert f"stage={stage}" in caplog.text
    assert f"code={code}" in caplog.text
    assert "elapsed_ms=" in caplog.text
    assert PRIVATE not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


# 초안 생성 실패·기한·HTTP 오류의 공개 상태는 유지하고 로그에는 기술 코드만 남기는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("exception,status,code", [
    (RuntimeError(PRIVATE), 503, "UNAVAILABLE"),
    (TimeoutError(PRIVATE), 504, "TIMEOUT"),
    (HTTPException(status_code=429, detail=PRIVATE), 429, "UPSTREAM_HTTP"),
])
async def test_generation_failures_keep_public_status_and_redact_exception_messages(
    caplog, exception, status, code
):
    # 준비: 실제 공급자 대신 민감한 메시지가 포함된 예외를 주입한다.
    provider = AsyncMock()
    provider.call.side_effect = exception
    caplog.set_level(logging.INFO, logger=module.__name__)

    # 실행
    with pytest.raises(HTTPException) as caught:
        await module.SpendingAnalysisService(provider).analyze(request())

    # 검증: 원래 응답과 단일 호출을 유지하고 메시지·입력·traceback은 기록하지 않는다.
    assert caught.value.status_code == status
    provider.call.assert_awaited_once()
    assert_safe_logs(caplog, "GENERATE", code)
    assert "schema_enum_values=" in caplog.text


# 같은 응답 구조 오류를 초안과 검토에서 각각 만들어 로그 단계와 고정 검사 유형이 구별되는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("review", [False, True])
async def test_draft_and_review_schema_failures_log_only_fixed_validation_types(caplog, review):
    # 준비: 공급자 원문에는 비밀 표식을, summary에는 잘못된 타입을 넣는다.
    invalid = {"policyVersion": "recurring-choice-v6", "summary": {"private": PRIVATE}, "findings": []}
    provider = AsyncMock()
    provider.call.side_effect = [coaching(), invalid] if review else [invalid]

    # 실행
    with pytest.raises(HTTPException) as caught:
        await module.SpendingAnalysisService(provider).analyze(request())

    # 검증
    assert caught.value.status_code == 502
    assert provider.call.await_count == (2 if review else 1)
    assert_safe_logs(caplog, "VALIDATE_REVIEW" if review else "VALIDATE_DRAFT", "SCHEMA_VALIDATION")
    assert "string_type" in caplog.text


# 초안 완료 후 검토가 실패하면 검토 단계의 503을 남기고 새로 초안을 요청하지 않는지 확인한다.
@pytest.mark.asyncio
async def test_semantic_reviewer_failure_is_distinguished_without_another_generation(caplog):
    # 준비
    provider = AsyncMock()
    provider.call.side_effect = [coaching(), RuntimeError(PRIVATE)]

    # 실행
    with pytest.raises(HTTPException) as caught:
        await module.SpendingAnalysisService(provider).analyze(request())

    # 검증
    assert caught.value.status_code == 503
    assert provider.call.await_count == 2
    assert_safe_logs(caplog, "REVIEW", "UNAVAILABLE")


# 존재하지 않는 거래 참조가 최종 검증에서 502와 정해진 오류 코드로 처리되는지 확인한다.
@pytest.mark.asyncio
async def test_grounding_rejection_logs_fixed_reason_and_preserves_502(caplog):
    # 준비
    invalid = deepcopy(coaching())
    invalid["findings"][0]["evidenceRefs"] = ["tx-999"]
    provider = AsyncMock()
    provider.call.return_value = invalid

    # 실행
    with pytest.raises(HTTPException) as caught:
        await module.SpendingAnalysisService(provider, semantic_review=False).analyze(request())

    # 검증
    assert caught.value.status_code == 502
    provider.call.assert_awaited_once()
    assert_safe_logs(caplog, "FINALIZE", "UNKNOWN_PURCHASE_REFERENCE")


# 요청 문맥 준비가 실패하면 원래 예외를 전달하고 공급자 호출 없이 준비 단계의 안전한 로그를 남기는지 확인한다.
@pytest.mark.asyncio
async def test_context_preparation_failure_keeps_original_exception_without_provider_call(caplog, monkeypatch):
    # 준비: 기존 try 바깥 예외를 같은 타입으로 유지한다.
    provider = AsyncMock()
    error = ValueError(PRIVATE)

    # 문맥 준비 위치에서 같은 예외 객체를 던져 이후 제공자 진입이 없는지 검사한다.
    def fail(*_args):
        raise error

    monkeypatch.setattr(module, "prepare_coaching_payload", fail)

    # 실행
    with pytest.raises(ValueError) as caught:
        await module.SpendingAnalysisService(provider).analyze(request())

    # 검증
    assert caught.value is error
    provider.call.assert_not_awaited()
    assert_safe_logs(caplog, "PREPARE_CONTEXT", "CONTEXT_PREPARATION")

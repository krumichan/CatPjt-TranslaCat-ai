"""Speaking 평가·코칭의 원본 계약 HTTP 검사용 합성 모델 출력이다."""

import json
import os
from functools import lru_cache
from pathlib import Path

import httpx
from openai import APIConnectionError, APITimeoutError

from app.ai.ports import StructuredGenerationResult
from app.ai.providers.openai.response import OpenAIProviderResponseError


# LL의 평가 대조표 또는 AI 단독 실행용 스냅샷을 읽어 사례 이름으로 조회할 수 있게 한다.
@lru_cache(maxsize=1)
def _cases():
    # LL 결합 테스트에서는 원본 fixture를 사용하고 AI 단독 CI는 최소 snapshot을 사용한다.
    sibling = (
        Path(__file__).resolve().parents[2]
        / "CatPjt-TranslaCat-ll/src/test/resources/contracts/speaking-evaluation-python-golden.json"
    )
    fixture = (
        sibling
        if sibling.is_file()
        else Path(__file__).resolve().parents[1]
        / "tests/fixtures/ll_contract_snapshots/speaking-evaluation-python-golden.json"
    )
    return {row["name"]: row for row in json.loads(fixture.read_text(encoding="utf-8"))}


# 로컬 실행 표식과 등록된 세션의 평가·코칭 요청에 합성 모델 결과나 지정한 공급자 오류를 돌려준다.
def execute_speaking_evaluation_fixture(kwargs):
    if kwargs.get("schema_name_value") not in {
        "LANGUAGE_LEARNING_SPEAKING_EVALUATION",
        "LANGUAGE_LEARNING_SPEAKING_SESSION_COACHING",
    }:
        return None
    if os.environ.get("TRANSLACAT_TEST_MODEL_EXECUTION") != "1":
        raise RuntimeError("Synthetic provider requires explicit test marker")

    # 허용 스키마와 명시 표식을 확인한 다음 세션에서 기록된 이름을 찾는다. 일반 요청에는 대역 결과를 쓰지 않는다.
    payload = json.loads(kwargs["messages"][0]["content"].rsplit("\n", 1)[-1])
    session_id = payload.get("sessionId", "")
    if not session_id.startswith("speaking-evaluation-http-"):
        return None
    case = _cases()[session_id.removeprefix("speaking-evaluation-http-")]

    # 원본 예외 종류만 합성하며 외부 모델 호출이나 업무 상태 전이는 하지 않는다.
    failure = case["providerFailure"]
    if failure == "REFUSAL":
        raise OpenAIProviderResponseError(
            "OpenAI declined the request", reason_code="REFUSAL", retryable=False
        )
    if failure == "TIMEOUT":
        raise TimeoutError()
    if failure == "SDK_TIMEOUT":
        raise APITimeoutError(request=httpx.Request("POST", "https://synthetic.invalid"))
    if failure == "SDK_CONNECTION":
        raise APIConnectionError(request=httpx.Request("POST", "https://synthetic.invalid"))
    markers = {
        "RATE_SIGNAL": "rate limit",
        "DEADLINE_SIGNAL": "deadline exceeded",
        "SAFETY_SIGNAL": "safety blocked",
        "VALUE_ERROR": "Synthetic value failure",
    }
    if failure in markers:
        error_type = ValueError if failure == "VALUE_ERROR" else RuntimeError
        raise error_type(markers[failure])
    if failure:
        error = RuntimeError(
            "safety blocked" if failure == "SAFETY_400" else "Synthetic provider failure"
        )
        error.status_code = 400 if failure == "SAFETY_400" else int(failure)
        raise error
    return StructuredGenerationResult(case["output"], 7, 2, "synthetic", "fixed")

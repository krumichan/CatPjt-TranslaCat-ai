"""이행 전 합성 Provider로 검증한 HTTP 입력/출력을 업무 모듈 없이 재생한다."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.ai.ports import StructuredGenerationResult
from app.ai.providers.openai.response import OpenAIProviderResponseError
from app.ai.providers.openai.schema import OpenAISchemaConfigurationError

_CORRELATION = re.compile(
    r"(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-f])"
    r"|(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])"
    r"|daily-(?:generate|regen)-[0-9]+-[0-9]+"
)


# 기록 조회에 사용할 정규화 문자열과 등장 순서대로 정리한 상관 ID의 원본 목록을 반환한다.
def _canonical(request: dict[str, Any]) -> tuple[str, list[str]]:
    # 남은 기한과 실행마다 바뀌는 상관 ID만 제외하며 schema·메시지·모델 요구는 그대로 비교한다.
    value = {key: item for key, item in request.items() if key != "remaining_milliseconds"}
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=lambda item: item.value)
    identifiers: list[str] = []

    # 같은 상관 ID가 반복되면 최초에 부여한 자리표시자를 다시 쓴다.
    def replace(match: re.Match[str]) -> str:
        identifier = match.group()
        if identifier not in identifiers:
            identifiers.append(identifier)
        return f"<correlation-{identifiers.index(identifier)}>"

    return _CORRELATION.sub(replace, encoded), identifiers


# 고정 합성 기록을 읽고 정규화된 요청으로 인덱스를 구성한다. 같은 요청에 서로 다른 결과가 있으면 오류를 알린다.
@lru_cache(maxsize=1)
def _fixtures() -> dict[str, tuple[dict[str, Any], list[str]]]:
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/model_execution_replay.jsonl"
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key, identifiers = _canonical(record["request"])

        # 결과가 충돌하는 경우 마지막 행으로 덮으면 재생 결과가 기록 순서에 따라 달라지므로 중단한다.
        if key in result and result[key][0] != record["result"]:
            raise ValueError("Conflicting synthetic replay fixture")
        result[key] = record["result"], identifiers
    return result


# 일치하는 합성 응답을 현재 식별자로 재생한다. 기록이 없으면 None을 반환하며, 기록에 실패가 있으면 해당 오류를 발생시킨다.
def execute_replay(kwargs: dict[str, Any]) -> StructuredGenerationResult | None:
    key, identifiers = _canonical(kwargs)
    fixture = _fixtures().get(key)
    if fixture is None:
        return None

    result, recorded_identifiers = fixture

    # 고정 거부/Schema 오류도 원래 기술 분류로 재생한다. 응답을 정상 데이터로 보정하지 않는다.
    if result.get("errorType") == "OpenAIProviderResponseError":
        raise OpenAIProviderResponseError(
            "synthetic provider error",
            reason_code=result["reasonCode"],
            retryable=result["retryable"],
        )
    if result.get("errorType") == "OpenAISchemaConfigurationError":
        raise OpenAISchemaConfigurationError("synthetic schema rejection")

    # 기록의 오류를 먼저 처리한 뒤 정상 데이터의 상관 ID만 현 실행의 원본 ID로 복구한다.
    encoded = json.dumps(result["data"], ensure_ascii=False)
    mapping = dict(zip(recorded_identifiers, identifiers, strict=True))
    encoded = _CORRELATION.sub(lambda match: mapping.get(match.group(), match.group()), encoded)
    return StructuredGenerationResult(
        json.loads(encoded),
        7,
        2,
        "test-provider",
        "synthetic-replay",
    )

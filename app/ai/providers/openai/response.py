"""OpenAI response decoding with safe reason codes; no SDK import or raw-body logs."""

from __future__ import annotations

import json
from typing import Any


class OpenAIProviderResponseError(RuntimeError):
    status_code = 502

    # 정해진 실패 사유와 재시도 가능 여부를 보관해 상위 호출자가 공급자 본문 없이 오류를 구분할 수 있게 한다.
    def __init__(
        self, message: str, *, reason_code: str = "RESPONSE_INCOMPLETE", retryable: bool = True
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.retryable = retryable


# 응답 완료와 거절 상태를 확인한 뒤 텍스트 또는 파싱된 JSON을 반환한다. 불완전한 결과에는 분류된 오류를 일으킨다.
def decode_response(response: Any, *, structured: bool) -> Any:
    status = getattr(response, "status", "completed") or "completed"
    incomplete = getattr(response, "incomplete_details", None)
    reason = getattr(incomplete, "reason", None)
    if isinstance(incomplete, dict):
        reason = incomplete.get("reason")
    if status != "completed":
        if reason == "max_output_tokens":
            # Repeating the same token budget is not a remedy. Do not multiply calls.
            raise OpenAIProviderResponseError(
                "OpenAI output exceeded its token limit",
                reason_code="OUTPUT_TOKEN_LIMIT",
                retryable=False,
            )
        if reason == "content_filter":
            raise OpenAIProviderResponseError(
                "OpenAI declined the request", reason_code="REFUSAL", retryable=False
            )
        raise OpenAIProviderResponseError("OpenAI response did not complete")

    # 일반 완료로 표시된 응답에도 거절 콘텐츠가 있을 수 있으므로 텍스트를 읽기 전에 검사한다.
    for output in getattr(response, "output", None) or []:
        content = (
            (output.get("content") or [])
            if isinstance(output, dict)
            else getattr(output, "content", None) or []
        )
        for item in content:
            kind = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if kind == "refusal":
                raise OpenAIProviderResponseError(
                    "OpenAI declined the request", reason_code="REFUSAL", retryable=False
                )

    # 완료·거절 조건을 통과한 텍스트만 읽는다. 구조화 출력인 경우에만 JSON으로 해석한다.
    text = getattr(response, "output_text", None)
    if not isinstance(text, str) or not text.strip():
        raise OpenAIProviderResponseError(
            "OpenAI response has no output text", reason_code="EMPTY_OUTPUT"
        )
    if not structured:
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise OpenAIProviderResponseError(
            "OpenAI structured response is not valid JSON", reason_code="JSON_INVALID"
        ) from exc

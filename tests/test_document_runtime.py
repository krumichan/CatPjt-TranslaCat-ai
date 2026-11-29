"""실제 키나 외부 호출 없이 문서 모델 전용 진입점의 계약을 검증한다."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import document_runtime


def test_document_runtime_limits_calls_to_authenticated_document_requests(monkeypatch):
    """기존 경로에서 문서 한 건만 전달하고 비인가·다른 업무 입력은 거부한다."""
    class FixtureProvider:
        """공급자 연결 없이 호출 파라미터와 종료만 보존한다."""

        def __init__(self):
            self.calls = []
            self.closed = False

        async def execute_explicit(self, **kwargs):
            """실제 API 없이 기존 응답 데이터 모양으로 반환한다."""
            self.calls.append(kwargs)
            return SimpleNamespace(
                data={"segments": []}, input_tokens=1, output_tokens=1,
                provider="openai", model="gpt-5.4-mini-2026-03-17",
            )

        async def shutdown(self):
            """작업과 함께 클라이언트가 닫혔음을 기록한다."""
            self.closed = True

    # 준비: 기존 요청 모양과 일치하는 짧은 합성 값만 보낸다.
    provider = FixtureProvider()
    monkeypatch.setattr(document_runtime, "_require_no_swap", lambda: None)
    monkeypatch.setattr(document_runtime, "OpenAIService", lambda: provider)
    monkeypatch.setattr(document_runtime.settings, "SERVER_API_KEY", "local-document-fixture")
    monkeypatch.setattr(
        document_runtime.settings, "OPENAI_MODEL_DOCUMENT_TRANSLATION", "gpt-5.4-mini-2026-03-17",
    )
    payload = {
        "traceId": "test", "instructions": "Synthetic contract", "tier": "MINI",
        "messages": [{"role": "user", "content": "Synthetic content"}],
        "reasoningEffort": "low", "verbosity": "low", "maxOutputTokens": 96,
        "remainingMilliseconds": 3000, "maxProviderCalls": 1,
        "responseSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "schemaName": "document_translation_v1", "taskName": "DOCUMENT_TRANSLATION_V1", "strict": True,
    }
    route = "/internal/v1/model/execute"
    headers = {"X-API-KEY": "local-document-fixture"}

    # 실행: 각 거부 응답에도 공급자 요청이 추가되지 않아야 한다.
    with TestClient(document_runtime.app) as client:
        anonymous = client.post(route, content="unparsed synthetic body")
        other_task = client.post(route, headers=headers, json=payload | {"taskName": "OTHER"})
        successful = client.post(route, headers=headers, json=payload)

    # 검증: 기존 모델 재정의와 응답 계약을 유지하고 같은 공급자를 닫는다.
    assert anonymous.status_code == 401
    assert other_task.status_code == 422
    assert successful.status_code == 200
    assert successful.json()["providerCalls"] == 1
    assert len(provider.calls) == 1
    assert provider.calls[0]["model_override"] == "gpt-5.4-mini-2026-03-17"
    assert provider.closed

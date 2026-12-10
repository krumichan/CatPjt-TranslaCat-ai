import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request

from scripts import novel_quality_server as server


# 자식 추적 관측과 일반 ASGI 미들웨어를 적용한 테스트 앱에 지정 실행 핸들러를 등록한다.
def application(handler):
    app = FastAPI()
    app.add_middleware(server.LegacyChildTraceMiddleware)

    # BaseHTTPMiddleware의 실제 자식 task 경계를 포함해서 ContextVar 공유를 확인한다.
    # 일반 ASGI 미들웨어의 자식 태스크 경계를 포함한 채 요청을 핸들러로 위임한다.
    @app.middleware("http")
    async def ordinary_middleware(request, call_next):
        return await call_next(request)

    app.add_api_route("/internal/v1/model/execute", handler, methods=["POST"])
    return app


# 두 스트림 본문이 교차 도착해도 본문 바이트와 각 요청의 자식 추적 ID가 독립적으로 유지되는지 확인한다.
@pytest.mark.asyncio
async def test_interleaved_streaming_requests_preserve_body_and_isolate_child_trace():
    # 준비: 서로 다른 청크의 본문이 병행해서 도착한다.
    # 하위 라우터가 실제 받은 본문 지문과 해당 요청에 관측된 자식 ID를 돌려준다.
    async def handler(request: Request):
        body = await request.body()
        await asyncio.sleep(0)
        return {
            "sha": hashlib.sha256(body).hexdigest(),
            "child": (server.LEGACY_CHILD_TRACE.get() or {}).get("childTraceId"),
        }

    # 본문을 7바이트씩 보내면서 실행을 양보해 다른 요청의 조각과 섞여 도착하도록 한다.
    async def chunks(body):
        for index in range(0, len(body), 7):
            yield body[index : index + 7]
            await asyncio.sleep(0)

    bodies = [
        json.dumps({"traceId": f"job-{i}:chunk:attempt", "instructions": "safe synthetic"}).encode()
        for i in range(2)
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application(handler)), base_url="http://local"
    ) as client:
        # 실행 / 검증: 본문을 재작성하지 않고 각 request의 자식 ID만 관찰한다.
        results = await asyncio.gather(
            *(client.post("/internal/v1/model/execute", content=chunks(body)) for body in bodies)
        )
    assert [row.json()["child"] for row in results] == [f"job-{i}:chunk:attempt" for i in range(2)]
    assert [row.json()["sha"] for row in results] == [
        hashlib.sha256(body).hexdigest() for body in bodies
    ]
    assert server.LEGACY_CHILD_TRACE.get() is None


# JSON, 추적 형식 또는 본문 크기가 부적합하면 추적 관측은 건너뛰어도 실제 본문을 전달하는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b"not-json",
        b'{"traceId":"bad key"}',
        b'{"traceId":"accepted","data":"' + b"x" * 500000 + b'"}',
    ],
    ids=["invalid-json", "invalid-trace", "too-large"],
)
async def test_invalid_or_oversized_trace_observation_is_not_claimed(body):
    # 관측하지 못한 요청도 본문을 전부 받았는지 바이트 길이로 확인한다.
    async def handler(request: Request):
        actual = await request.body()
        return {
            "bytes": len(actual),
            "child": (server.LEGACY_CHILD_TRACE.get() or {}).get("childTraceId"),
        }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application(handler)), base_url="http://local"
    ) as client:
        result = await client.post("/internal/v1/model/execute", content=body)
    assert result.json() == {"bytes": len(body), "child": None}


# 자식 ID를 원장의 QA 메타데이터에만 추가하며 기존 모델 공급자에 전달하는 인수를 바꾸지 않는지 확인한다.
@pytest.mark.asyncio
async def test_budgeted_legacy_records_observed_child_without_changing_provider_kwargs(
    monkeypatch, tmp_path
):
    # 준비: 외부 provider와 영속 장부 대신 작은 stub을 사용한다.
    recorded = []
    kwargs_seen = []

    class Ledger:
        path = tmp_path / "ledger.json"

        # 파일 없이 메타데이터를 기록하고 고정 시도 번호를 반환한다.
        def reserve(self, task, model, amount, *, metadata):
            recorded.append(metadata)
            return 1

        def finish(self, *args, **kwargs):
            pass

        def annotate(self, *args, **kwargs):
            pass

    class Provider:
        # 제공자에게 실제 전달될 인수를 기록하고 합성 사용량을 반환한다.
        async def execute_explicit(self, **kwargs):
            kwargs_seen.append(kwargs)
            return SimpleNamespace(input_tokens=5, output_tokens=5)

    # 실제 공유 슬롯을 잠그지 않고 한 번의 합성 호출 범위를 만든다.
    @asynccontextmanager
    async def slot(_path):
        yield

    monkeypatch.setattr(server, "provider_slot", slot)
    upstream = server.BudgetedLegacyExecutor(Provider(), Ledger(), phase="final")

    # 라우트가 본문을 소비한 뒤에만 관측된 ID가 실행 원장에 연결되는지 확인한다.
    async def handler(request: Request):
        from app.ai.model_policy import AiModelTier

        await request.body()
        await upstream.execute_explicit(tier=AiModelTier.LUNA, max_output_tokens=32)
        return {"ok": True}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application(handler)), base_url="http://local"
    ) as client:
        # 실행 / 검증: child ID는 QA metadata만 보강한다.
        response = await client.post("/internal/v1/model/execute", json={"traceId": "job:0:1"})
    assert response.status_code == 200
    assert recorded[0]["childTraceId"] == "job:0:1"
    assert recorded[0]["phase"] == "final"
    assert "traceId" not in kwargs_seen[0]

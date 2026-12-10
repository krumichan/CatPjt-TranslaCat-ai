from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import qa_campaign_integration as qa


# 원자 교체가 한 번 실패할 때 기존 JSON을 유지하고 재시도로 새 JSON 전체를 저장하는지 확인한다.
def test_atomic_qa_snapshot_survives_one_windows_sharing_violation(tmp_path, monkeypatch):
    destination = tmp_path / "diagnostic.json"
    destination.write_text('{"previous": true}', encoding="utf-8")
    real_replace = qa.os.replace
    calls = 0

    # 첫 교체를 실패시키기 직전에 이전 파일을 검사한다. 두 번째는 실제 교체를 실행해 원자성을 확인한다.
    def sharing_once(source, target):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert json.loads(destination.read_text(encoding="utf-8")) == {"previous": True}
            raise PermissionError(5, "temporary sharing violation")
        return real_replace(source, target)

    monkeypatch.setattr(qa.os, "replace", sharing_once)
    monkeypatch.setattr(qa.time, "sleep", lambda delay: None)

    # 교체 재시도 횟수와 최종 파일 내용을 함께 확인해 오류만 삼키는 구현을 걸러낸다.
    qa._write_json(destination, {"complete": True})
    assert calls == 2
    assert json.loads(destination.read_text(encoding="utf-8")) == {"complete": True}


# 교체 권한 오류가 계속되면 호출자에게 예외를 전달하고 이전 파일을 보존하는지 확인한다.
def test_atomic_qa_snapshot_does_not_mask_permanent_permission_error(tmp_path, monkeypatch):
    destination = tmp_path / "diagnostic.json"
    destination.write_text('{"previous": true}', encoding="utf-8")
    monkeypatch.setattr(qa.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError(5)))
    monkeypatch.setattr(qa.time, "sleep", lambda delay: None)

    # 호출 실패와 기존 파일 보존을 모두 확인해 부분 저장을 감지한다.
    with pytest.raises(PermissionError):
        qa._write_json(destination, {"complete": True})
    assert json.loads(destination.read_text(encoding="utf-8")) == {"previous": True}


# 임시 경로를 받은 뒤 격리 캠페인이 실행 준비됐다는 최소 매니페스트를 반환한다. 실제 자원은 조회하지 않는다.
def _report(directory: Path) -> dict:
    return {
        "owner": qa.OWNER,
        "campaign": "test-isolated",
        "names": qa.resource_names("test-isolated"),
        "ports": qa.PORTS,
        "images": {kind: {"id": f"sha256:{kind}", "digests": []} for kind in ("mysql", "redis")},
        "readyForFreshInfrastructure": True,
        "status": "PREPARED",
        "infraHealth": {"hostPublishedPortsReady": {"mysql": True, "redis": True}},
        "directory": str(directory),
        "createdResources": [],
    }


# 경로와 자원 이름에 쓰기 어려운 캠페인 값을 넘겨 이름 생성 단계의 ValueError를 확인한다.
@pytest.mark.parametrize("value", ["../prod", "production;docker", "UPPER", "", "aa", "a" * 41])
def test_campaign_rejects_unsafe_names(value):
    with pytest.raises(ValueError):
        qa.resource_names(value)


# 임시 경로에서 생성한 BE 설정이 QA 루프백·로컬 저장소를 사용하고 비공개 값은 환경 변수로 받는지 확인한다.
def test_properties_target_only_qa_ports_local_storage_and_redact_secrets(tmp_path):
    names = qa.resource_names("test-isolated")
    properties = qa.be_properties(tmp_path, names)

    # 연결 주소와 저장 위치를 먼저 확인하고, 비공개 값의 주입 방식과 개발 프로필 상속 여부를 확인한다.
    assert "127.0.0.1:13316/translacat_qa_test_isolated" in properties
    assert "ai-server.url=http://127.0.0.1:18082" in properties
    assert "spring.data.redis.port=16389" in properties
    assert "translacat.storage.type=local" in properties
    assert "ApiLoggingFilter=OFF" in properties
    assert "logging.level.jdbc=OFF" in properties
    assert "${QA_DB_PASSWORD}" in properties
    assert "${QA_JWT_SECRET}" in properties
    assert "${QA_AI_API_KEY}" in properties
    assert "${QA_GOOGLE_CLIENT_ID:qa-disabled}" in properties
    assert "http://localhost:3000" in properties
    assert "http://localhost:13010" in properties
    assert "jdbc:log4jdbc" not in properties
    assert "spring.profiles.active=local" not in properties
    assert "s3" not in properties


# 원격 DOCKER_HOST를 설정하면 Docker 명령을 호출하기 전에 사전 검사에서 거절하는지 확인한다.
def test_remote_docker_host_is_refused_before_any_command(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://remote.invalid:2375")
    monkeypatch.setattr(qa, "_docker", lambda *args, **kwargs: pytest.fail("must not call Docker"))
    with pytest.raises(ValueError, match="DOCKER_HOST"):
        qa.preflight("test-isolated")


# 환경 변수에 원격 주소가 없어도 활성 컨텍스트가 원격이면 QA 시작을 거절하는지 확인한다.
def test_nonlocal_docker_context_refused(monkeypatch):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(
        qa,
        "_docker",
        lambda *args, **kwargs: "remote" if args[1] == "show" else "ssh://remote.invalid",
    )
    with pytest.raises(ValueError, match="local Windows"):
        qa.preflight("test-isolated")


# 기존 자원과 충돌하면 준비된 매니페스트가 있어도 변경 명령에 진입하기 전에 중단하는지 확인한다.
def test_start_infra_rejects_existing_resources_without_writes(tmp_path, monkeypatch):
    qa._write_json(tmp_path / "manifest.json", _report(tmp_path))
    monkeypatch.setattr(qa, "preflight", lambda campaign: {"readyForFreshInfrastructure": False})
    monkeypatch.setattr(qa, "_docker", lambda *args, **kwargs: pytest.fail("no mutations"))
    with pytest.raises(ValueError, match="collision"):
        qa.start_infrastructure(tmp_path)


# 시작 단계가 소유 라벨, 고정 이미지, 루프백 포트를 사용하고 비밀번호가 명령 및 매니페스트에 남지 않는지 확인한다.
def test_start_infra_uses_fresh_labels_pinned_images_loopback_and_secret_env_only(
    tmp_path, monkeypatch
):
    report = _report(tmp_path)
    qa._write_json(tmp_path / "manifest.json", report)
    qa._write_json(
        tmp_path / "secrets.private.json",
        {"QA_DB_PASSWORD": "not-a-real-db-secret", "QA_DB_ROOT_PASSWORD": "not-a-real-root-secret"},
    )
    monkeypatch.setattr(qa, "preflight", lambda campaign: report.copy())
    calls = []

    # 모의 Docker 명령 순서와 환경을 따로 기록한다. 반환한 자원 ID는 매니페스트 저장에 사용된다.
    def capture(*args, environment=None):
        calls.append((args, environment))
        return f"created-{len(calls)}"

    monkeypatch.setattr(qa, "_docker", capture)
    result = qa.start_infrastructure(tmp_path)

    # 인프라 시작만 보고됐는지 확인한 뒤 성공한 각 명령의 소유권·노출 범위를 대조한다.
    assert result["status"] == "INFRASTRUCTURE_STARTED_NOT_APPLICATION_READY"
    assert len(result["createdResources"]) == 5
    assert calls[0][0][:3] == ("network", "create", "--internal")
    for args, _ in calls:
        assert "qa.owner=translacat-isolated-qa" in args
        assert "qa.campaign=test-isolated" in args
        assert "not-a-real-db-secret" not in str(args)
        assert "not-a-real-root-secret" not in str(args)

    # 컨테이너 생성까지 도달하면 환경에만 비밀번호가 전달됐는지 확인하고 마지막으로 저장 결과를 검사한다.
    mysql_args, mysql_env = calls[-2]
    assert "127.0.0.1:13316:3306" in mysql_args
    assert mysql_args[-1] == "sha256:mysql"
    assert "--pull=never" in mysql_args
    assert mysql_env["MYSQL_PASSWORD"] == "not-a-real-db-secret"
    assert "127.0.0.1:16389:6379" in calls[-1][0]
    persisted = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    assert "not-a-real" not in persisted


# 일부 자원 생성 뒤 오류가 발생하면 이미 생성한 자원 ID를 남기고 자동 삭제를 시작하지 않는지 확인한다.
def test_partial_start_failure_preserves_owned_manifest_without_deleting(tmp_path, monkeypatch):
    report = _report(tmp_path)
    qa._write_json(tmp_path / "manifest.json", report)
    qa._write_json(
        tmp_path / "secrets.private.json", {"QA_DB_PASSWORD": "fake", "QA_DB_ROOT_PASSWORD": "fake"}
    )
    monkeypatch.setattr(qa, "preflight", lambda campaign: report.copy())
    calls = []

    # 네트워크에 ID를 먼저 부여하고 뒤따르는 볼륨 생성에서 실패시켜 부분 성공을 재현한다.
    def fail_volume(*args, **kwargs):
        calls.append(args)
        if args[0] == "volume":
            raise RuntimeError("injected")
        return "network-owned"

    monkeypatch.setattr(qa, "_docker", fail_volume)
    with pytest.raises(RuntimeError, match="injected"):
        qa.start_infrastructure(tmp_path)

    # 오류 이후에도 디스크의 소유 자원을 식별할 수 있고 삭제 명령이 없음을 확인한다.
    persisted = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "PARTIAL_INFRASTRUCTURE_FAILURE_NO_AUTOMATIC_DELETION"
    assert persisted["createdResources"][0]["id"] == "network-owned"
    assert not any("rm" in args or "prune" in args for args in calls)


# QA 준비용 HTTP 함수가 생성 엔드포인트 입력을 네트워크 연결 전에 거절하는지 확인한다.
def test_bootstrap_api_refuses_generation_endpoint_before_network(monkeypatch):
    monkeypatch.setattr(qa.urllib.request, "build_opener", lambda *args: pytest.fail("no network"))
    with pytest.raises(ValueError, match="generation"):
        qa._qa_request("/api/v1/language-learning/practice/today")


# 개발자가 설정한 DB·JVM·공급자 환경을 제외한 채 모의 BE 프로세스가 QA 전용 인자로 실행되는지 확인한다.
def test_be_launch_does_not_inherit_developer_db_or_jvm_overrides(tmp_path, monkeypatch):
    report = _report(tmp_path)
    monkeypatch.setattr(qa, "check_infrastructure", lambda directory: report)
    monkeypatch.setattr(qa, "_ports_free", lambda: {key: True for key in qa.PORTS})
    monkeypatch.setenv("SPRING_DATASOURCE_URL", "jdbc:mysql://forbidden/production")
    monkeypatch.setenv("SPRING_APPLICATION_JSON", '{"spring":{"profiles":{"active":"prod"}}}')
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", "-Dspring.datasource.url=forbidden")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-must-not-enter-be")
    qa._write_json(tmp_path / "secrets.private.json", {"QA_DB_PASSWORD": "qa-fake"})
    (tmp_path / "application-qa.properties").write_text(
        qa.be_properties(tmp_path, report["names"]), encoding="utf-8"
    )

    # QA 환경이 준비된 뒤에만 프로세스 호출을 검사할 수 있도록 임시 JAR와 실행 대역을 만든다.
    repository = tmp_path / "be"
    libs = repository / "build" / "libs"
    libs.mkdir(parents=True)
    (libs / "qa.jar").write_bytes(b"fixture")
    invocations = []

    class Process:
        pid = 4242

    # 실제 프로세스 시작 대신 인수와 환경을 기록하고 고정 PID를 반환한다.
    def spawn(command, **kwargs):
        invocations.append((command, kwargs))
        return Process()

    monkeypatch.setattr(qa.subprocess, "Popen", spawn)
    result = qa.start_be(tmp_path, repository, tmp_path / "java")

    # 결과에 모의 PID가 저장된 것을 확인하고, 자식 프로세스의 인수와 환경을 개별적으로 검사한다.
    assert result["beProcess"]["pid"] == 4242
    command, kwargs = invocations[0]
    assert "--spring.profiles.active=qa" in command
    assert kwargs["env"]["QA_DB_PASSWORD"] == "qa-fake"
    assert not {
        "SPRING_DATASOURCE_URL",
        "SPRING_APPLICATION_JSON",
        "JAVA_TOOL_OPTIONS",
        "OPENAI_API_KEY",
    } & set(kwargs["env"])
    assert "qa-fake" not in str(command)


# 합성 사용자와 실패한 로그인 기록을 임시 경로에 만들고, 소유 확인에서 그 매니페스트를 반환하게 한다.
def _auth_fixture(tmp_path, monkeypatch):
    manifest = _report(tmp_path)
    manifest["beProcess"] = {"command": ["java", "-jar", "synthetic-qa.jar"]}
    monkeypatch.setattr(qa, "_owned_manifest", lambda directory: manifest)
    qa._write_json(
        tmp_path / "auth-reproduction.json",
        {
            "campaign": "test-isolated",
            "registeredUserId": 1,
            "registerHttpStatus": 200,
            "loginHttpStatus": 500,
            "accessTokenReceived": False,
        },
    )
    qa._write_json(
        tmp_path / "secrets.private.json",
        {
            "QA_DB_PASSWORD": "synthetic",
            "QA_APP_EMAIL": "qa-test-isolated@example.invalid",
            "QA_APP_PASSWORD": "synthetic-password",
        },
    )
    return manifest


# 합성 사용자의 기존 실패를 재현하고, 대상 행 확인 이후에만 데이터를 준비해 정상 로그인으로 검증하는지 확인한다.
def test_auth_fixture_only_mutates_exact_new_synthetic_identity_and_uses_normal_login(
    tmp_path, monkeypatch
):
    _auth_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(qa, "_bcrypt_fixture_hash", lambda *args: "$2a$12$synthetic-only")
    queries = []
    calls = []

    # 소유 사용자 확인과 데이터 준비 명령을 순서대로 기록하고 각각 한 행을 대상으로 했다고 반환한다.
    def query(manifest, private, sql):
        queries.append(sql)
        return "1"

    # 합성 토큰을 반환해 정상 로그인 경로와 반환 진단에서 토큰이 가려지는지 확인하게 한다.
    def api(path, payload):
        calls.append((path, payload))
        return 200, {"body": {"accessToken": "synthetic-private-token"}}

    monkeypatch.setattr(qa, "_qa_mysql_query", query)
    monkeypatch.setattr(qa, "_qa_request", api)
    result = qa.seed_qa_auth_fixture(tmp_path, Path("java"))

    # 성공 여부와 기록된 대상 조건을 함께 확인해 합성 사용자 외 행을 건드리는 변경을 잡는다.
    assert result["accessTokenReceived"] is True
    assert result["providerCalls"] == 0
    assert len(queries) == 2
    for sql in queries:
        assert "id=1 AND email=CONVERT(0x" in sql
        assert "AND password=CONVERT(0x" in sql
        assert "AND social_type='LOCAL'" in sql
    assert calls[0][0] == "/api/v1/auth/login"
    assert "synthetic-private-token" not in json.dumps(result)

    # 최초 실패 기록이 보존됐는지 확인한 뒤 같은 준비 작업을 다시 실행할 수 없는지 검사한다.
    original = json.loads((tmp_path / "auth-reproduction.json").read_text(encoding="utf-8"))
    assert original["loginHttpStatus"] == 500
    with pytest.raises(ValueError, match="one-shot"):
        qa.seed_qa_auth_fixture(tmp_path, Path("java"))


# 일치하는 사용자가 없으면 비밀번호를 처리하거나 결과 파일을 쓰기 전에 중단하는지 확인한다.
def test_auth_fixture_identity_mismatch_prevents_write(tmp_path, monkeypatch):
    _auth_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(qa, "_qa_mysql_query", lambda *args: "0")
    monkeypatch.setattr(
        qa, "_bcrypt_fixture_hash", lambda *args: pytest.fail("no hash or mutation")
    )
    with pytest.raises(ValueError, match="no write"):
        qa.seed_qa_auth_fixture(tmp_path, Path("java"))
    assert not (tmp_path / "auth-fixture-result.json").exists()


# QA용 이메일 조건을 만족하지 않는 구성은 대상 확인 쿼리에도 도달하지 않는지 확인한다.
def test_auth_fixture_non_synthetic_email_prevents_even_sql(tmp_path, monkeypatch):
    _auth_fixture(tmp_path, monkeypatch)
    private_path = tmp_path / "secrets.private.json"
    private = json.loads(private_path.read_text(encoding="utf-8"))
    private["QA_APP_EMAIL"] = "someone@example.com"
    qa._write_json(private_path, private)
    monkeypatch.setattr(qa, "_qa_mysql_query", lambda *args: pytest.fail("no SQL"))
    with pytest.raises(ValueError, match="synthetic"):
        qa.seed_qa_auth_fixture(tmp_path, Path("java"))


# DB 상태가 준비로 표시돼도 호스트 공개 포트가 준비되지 않으면 BE 프로세스를 시작하지 않는지 확인한다.
def test_be_cannot_launch_when_internal_db_ready_but_host_port_unpublished(tmp_path, monkeypatch):
    manifest = _report(tmp_path)
    manifest["infraHealth"]["hostPublishedPortsReady"]["mysql"] = False
    monkeypatch.setattr(qa, "check_infrastructure", lambda directory: manifest)
    monkeypatch.setattr(qa.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("no launch"))
    with pytest.raises(ValueError, match="host-published"):
        qa.start_be(tmp_path, tmp_path, Path("java"))


# Next.js 개발 환경에서 읽은 QA 공개 식별자를 기존 비공개 설정에 병합하고 진단에는 남기지 않는지 확인한다.
def test_google_qa_audience_uses_next_env_and_never_exposes_value(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "_owned_manifest", lambda directory: _report(tmp_path))
    fe = tmp_path / "fe"
    (fe / "node_modules" / "@next" / "env").mkdir(parents=True)
    qa._write_json(tmp_path / "secrets.private.json", {"QA_DB_PASSWORD": "preserved-synthetic"})
    calls = []
    client_id = "synthetic-qa.apps.googleusercontent.com"

    # Node를 띄우지 않고 개발 환경 로더 실행 인수를 기록하며 합성 식별자를 반환한다.
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"clientId": client_id}))

    monkeypatch.setattr(qa.subprocess, "run", run)
    result = qa.configure_qa_google(tmp_path, fe, Path("node"))

    # 비공개 파일을 먼저 읽어 병합을 확인하고 응답과 진단 파일에서 시험 값을 다시 찾는다.
    private = json.loads((tmp_path / "secrets.private.json").read_text(encoding="utf-8"))
    assert private == {"QA_DB_PASSWORD": "preserved-synthetic", "QA_GOOGLE_CLIENT_ID": client_id}
    assert "loadEnvConfig(root,true" in calls[0][2]
    assert client_id not in json.dumps(result)
    assert client_id not in (tmp_path / "google-audience-configuration.json").read_text(
        encoding="utf-8"
    )
    assert result["productionConfigurationChanged"] is False


# Node 산출값의 형식이 틀리면 예외에 값을 노출하지 않고 기존 비공개 설정도 유지하는지 확인한다.
def test_invalid_google_audience_does_not_write_private_config(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, "_owned_manifest", lambda directory: _report(tmp_path))
    fe = tmp_path / "fe"
    (fe / "node_modules" / "@next" / "env").mkdir(parents=True)
    private = tmp_path / "secrets.private.json"
    private.write_text('{"preserved": true}', encoding="utf-8")
    monkeypatch.setattr(
        qa.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"clientId": "invalid-sensitive-output"}),
        ),
    )

    # 읽기 성공 뒤 값 검증에서 거절되게 만들어 예외 내용과 기존 저장본을 모두 검사한다.
    with pytest.raises(ValueError, match="output suppressed") as caught:
        qa.configure_qa_google(tmp_path, fe, Path("node"))
    assert "invalid-sensitive-output" not in str(caught.value)
    assert private.read_text(encoding="utf-8") == '{"preserved": true}'

"""새 프로세스의 기동·인증·공개 경로가 기능 설정을 함께 따르는지 확인한다."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


# 같은 프로세스에 이미 등록된 라우터나 설정 캐시를 재사용하지 않고 기동한다.
@pytest.mark.parametrize("mode", ["shared", "novel-no-model", "stale-key"])
def test_execution_registration_at_startup(mode: str, tmp_path: Path) -> None:
    """전용 기능의 일부 또는 전부를 내려도 공통 음성과 선택한 실행 경로만 남는다."""
    fixture = tmp_path / "synthetic.env"
    fixture.touch()
    novel = mode == "novel-no-model"
    env = {
        name: value
        for name, value in os.environ.items()
        if name in {"PATH", "SYSTEMROOT", "HOME", "TEMP", "TMP", "LD_LIBRARY_PATH", "LANG"}
    }

    # 배포 환경의 인증 정보와 설정 파일은 읽지 않고 예열과 실제 공급자 호출을 막는다.
    env.update(
        AI_SETTINGS_ENV_FILE=str(fixture),
        APP_PROFILE="test",
        SERVER_API_KEY="synthetic-core",
        NOVEL_AUTH_ENVIRONMENT="Development",
        NOVEL_SERVER_API_KEY="synthetic-novel" if mode != "shared" else "",
        AI_NOVEL_ENABLED=str(novel),
        AI_NOVEL_TRANSLATION_ENABLED=str(not novel),
        AI_ACCOUNT_BOOK_ENABLED="false",
        AI_MODEL_EXECUTION_ENABLED=str(not novel),
        AI_VOICE_WARM_UP="false",
        OCR_WARM_UP="false",
        OPENAI_API_KEY="synthetic-openai",
    )

    # 기동과 종료까지 모두 완료한 프로세스만 성공으로 판정한다.
    subprocess.run(
        [sys.executable, "-B", "-c",
         "import runpy; runpy.run_path('tests/test_msa_execution_boundary.py')['_check_mode']()"],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        timeout=60,
    )


# 새 앱 인스턴스에서 공개 경로와 인증 판정, 기능별 정책의 일치 여부를 확인한다.
def _check_mode() -> None:
    from fastapi.testclient import TestClient

    with patch("app.core.config_logger.setup_logging"):
        from app.main import app
    from app.ai.model_policy import _TASK_POLICIES
    from app.ai.prompt_registry import PROMPT_MAP
    from app.core.config import settings

    core = {"X-API-KEY": "synthetic-core"}
    dedicated = {"X-API-KEY": "synthetic-novel"}
    execute = "/internal/v1/model/execute"
    with TestClient(app) as client:
        # 공통 합성은 유지하고 끈 경로는 문서와 실제 라우터에서 함께 닫는다.
        paths = app.openapi()["paths"]
        assert client.get("/").status_code == 200
        assert "/internal/v1/speech/synthesize" in paths
        assert (execute in paths) == settings.AI_MODEL_EXECUTION_ENABLED
        assert execute + "-profile" not in paths
        assert execute + "-profile-stream" not in paths
        assert not any("/account-book/" in path for path in paths)
        assert client.post(execute, headers=dedicated, json={}).status_code == 401
        if settings.AI_MODEL_EXECUTION_ENABLED:
            assert client.post(execute, json={}).status_code == 401
            invalid = client.post(execute, headers=core, json={})
            assert invalid.status_code == 422
            assert invalid.json()["detail"]["code"] == "EXECUTION_REQUEST_INVALID"
            assert client.post(execute + "-profile", headers=core, json={}).status_code == 401
        else:
            assert client.post(execute, headers=core, json={}).status_code == 404

        # 끈 도메인이 종전의 공통 번역 경로를 거쳐 실행되는 경우도 차단한다.
        from app.ai.model_policy import AiModelTier

        assert _TASK_POLICIES["VOICE_MEETING_NOTES"].tier == AiModelTier.LUNA
        assert "VOICE_TRANSLATION" in PROMPT_MAP
        for task in (
            "RANK", "NOVEL", "EPISODE", "RECEIPT_ANALYSIS",
            "ACCOUNT_BOOK_SPENDING_ANALYSIS", "ACCOUNT_BOOK_SPENDING_REVIEW",
        ):
            assert task not in PROMPT_MAP
            assert task not in _TASK_POLICIES
            response = client.post(
                "/api/v1/translate/batch", headers=core, json={"texts": [], "type": task}
            )
            assert response.status_code == 400

        # 업무 모듈이 빠진 배포에서도 비활성 정책이 간접 import되지 않는다.
        assert "app.features.receipt.service" not in sys.modules
        assert "app.features.spending_analysis.service" not in sys.modules
        assert "app.features.translation.novel_prompts" not in sys.modules
        assert "app.api.internal.model_profile_execution" not in sys.modules


def test_disabled_novel_is_explicit_and_does_not_relax_enabled_validation() -> None:
    """소설 기능의 기본값은 활성이고, 전용 키가 없으면 활성 모드만 기동에 실패한다."""
    from app.core.config import Settings
    from app.core.novel_auth import validate_novel_auth_configuration

    assert Settings.model_fields["AI_NOVEL_ENABLED"].default is True
    enabled = Settings(
        _env_file=None, AI_NOVEL_ENABLED=True, NOVEL_AUTH_ENVIRONMENT="Development",
        NOVEL_SERVER_API_KEY="",
    )
    with pytest.raises(ValueError, match="NOVEL_SERVER_API_KEY"):
        validate_novel_auth_configuration(enabled)

    disabled = enabled.model_copy(update={"AI_NOVEL_ENABLED": False})
    validate_novel_auth_configuration(disabled)

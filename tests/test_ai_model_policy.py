import pytest
from pydantic import ValidationError

from app.ai.model_policy import (
    AiModelTier,
    get_model_name_for_task,
    get_model_name_for_tier,
    get_task_model_policy,
)
from app.core.config import Settings, settings


def test_receipt_and_voice_translation_start_on_luna():
    assert get_task_model_policy("RECEIPT_ANALYSIS").tier == AiModelTier.LUNA
    assert get_task_model_policy("VOICE_TRANSLATION").tier == AiModelTier.LUNA


def test_webtoon_model_uses_default_or_explicit_setting(monkeypatch: pytest.MonkeyPatch):
    """세 언어의 전송 모델만 교체하고 기본 등급과 기존 출력·시간 제한은 보존한다."""
    monkeypatch.delenv("OPENAI_MODEL_IMAGE_TRANSLATION", raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.OPENAI_MODEL_IMAGE_TRANSLATION == "gpt-5.4-mini-2026-03-17"

    # 환경 설정을 읽은 뒤 실제 공급자가 사용하는 모델 선택 함수로 검사한다.
    monkeypatch.setenv("OPENAI_MODEL_IMAGE_TRANSLATION", "image-test-model")
    selected = Settings(_env_file=None)
    assert selected.OPENAI_MODEL_IMAGE_TRANSLATION == "image-test-model"
    for config in (defaults, selected):
        model = config.OPENAI_MODEL_IMAGE_TRANSLATION
        monkeypatch.setattr(settings, "OPENAI_MODEL_IMAGE_TRANSLATION", model)
        for task in ("IMAGE_ja", "IMAGE_ko", "IMAGE_en"):
            assert get_model_name_for_task(task) == model
            assert get_task_model_policy(task) == get_task_model_policy("NEW_UNCLASSIFIED_TASK")

        # 언어가 다르거나 이름만 비슷한 항목과 음성 번역은 기존 등급을 사용한다.
        for task in ("IMAGE_fr", "IMAGE_KO", "IMAGE_ko_extra", "IMAGE_", "NEW_UNCLASSIFIED_TASK"):
            assert get_model_name_for_task(task) == get_model_name_for_tier(AiModelTier.MINI)
        assert get_model_name_for_task("VOICE_TRANSLATION") == get_model_name_for_tier(
            AiModelTier.LUNA
        )


@pytest.mark.parametrize("invalid", ["", "  ", "\t", " model ", "model name"])
def test_webtoon_model_rejects_blank_or_malformed_setting(invalid: str):
    """명시적으로 잘못 지정된 모델 이름을 다른 모델로 대체하지 않는다."""
    with pytest.raises(ValidationError, match="OPENAI_MODEL_IMAGE_TRANSLATION"):
        Settings(_env_file=None, OPENAI_MODEL_IMAGE_TRANSLATION=invalid)


def test_unknown_task_fails_quality_safe_to_mini():
    assert get_task_model_policy("NEW_UNCLASSIFIED_TASK").tier == AiModelTier.MINI


def test_purchase_context_work_uses_the_verified_coaching_model_only():
    # 준비 / 실행 / 검증: 가계부 생성·검토만 강화하고 일반 작업의 비용 정책은 보존한다.
    for name in ("ACCOUNT_BOOK_SPENDING_ANALYSIS", "ACCOUNT_BOOK_SPENDING_REVIEW"):
        assert get_task_model_policy(name).tier == AiModelTier.SPENDING_COACH
        assert get_task_model_policy(name).reasoning_effort == "medium"
        assert get_model_name_for_task(name) == "gpt-6.1-sol"
    assert get_task_model_policy("RECEIPT_ANALYSIS").tier == AiModelTier.LUNA

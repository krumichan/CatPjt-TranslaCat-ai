from app.core.config import Settings
from app.features.speech_to_text import FasterWhisperRuntime
from app.features.speech_to_text.runtime_policy import speaking_runtime


# 말하기 정책이 공유 음성 모델과 다르면 별도 런타임을 고르되, 선택 과정에서 어느 모델도 로드하지 않는지 확인한다.
def test_speaking_selected_runtime_is_scoped_and_lazy():
    # 준비
    config = Settings.model_construct(
        AI_VOICE_STT_MODEL_NAME="base", AI_SPEAKING_STT_MODEL_NAME="small"
    )
    shared = FasterWhisperRuntime(
        model_name="base", model_revision="", device="cpu", compute_type="int8", cpu_threads=2
    )

    # 실행
    selected = speaking_runtime(shared, config)

    # 검증
    assert selected is not shared
    assert (shared.model_name, shared.cpu_threads) == ("base", 2)
    assert (selected.model_name, selected.cpu_threads) == ("small", 4)
    assert not shared.ready and not selected.ready
    assert shared._model is None and selected._model is None


# 말하기와 공용 모델·스레드 설정이 같으면 기존 런타임을 재사용하는지 확인한다.
def test_equal_runtime_policy_reuses_existing_model_without_duplicate_load():
    # 준비
    config = Settings.model_construct(
        AI_SPEAKING_STT_MODEL_NAME="base", AI_SPEAKING_STT_CPU_THREADS=2
    )
    shared = FasterWhisperRuntime(
        model_name="base", model_revision="", device="cpu", compute_type="int8", cpu_threads=2
    )

    # 실행
    selected = speaking_runtime(shared, config)

    # 검증
    assert selected is shared


# 공용 음성 전사와 말하기 주입 경계가 각각 예정된 런타임을 받고, 음성 근거 수집도 활성 상태인지 점검한다.
def test_effective_di_preserves_other_features_runtime():
    # 준비: 업무 STT adapter가 제거돼도 기술 런타임 선택은 그대로 유지한다.
    from app.api import dependencies as d
    from app.api.internal.speech_transcription import get_speech_evidence_runtime

    # 실행 및 검증
    assert d._voice_stt_provider.runtime is d._speech_runtime
    assert d.get_speech_runtime() is d._speech_runtime
    assert d.get_speaking_speech_runtime() is d._speaking_speech_runtime
    assert get_speech_evidence_runtime().enabled

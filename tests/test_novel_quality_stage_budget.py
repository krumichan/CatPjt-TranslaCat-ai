import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts.novel_quality_verification import QualityLedger
from scripts.qa_campaign_budget import CampaignBudgetExceeded, Reservation, atomic_json


# 이전 단계의 완료 호출과 추가 예산 정책을 격리 파일에 저장하고 원장·정책 경로와 정책 지문을 반환한다.
def setup_guard(tmp_path, *, cap=1.0, starts=2, protected=0.0):
    # 준비: 이전 단계의 확정 장부와 별도 불변 admission을 연결한다.
    ledger_path = tmp_path / "ledger.json"
    ledger = QualityLedger(ledger_path)
    attempt = ledger.reserve("PRIOR", "gpt-6-luna", Reservation(usd=1), metadata={"phase": "final"})
    ledger.finish(attempt, status="COMPLETED", elapsed=0, accounted=Reservation(usd=1))

    # 이미 정산한 호출이 정책 지문과 비교 기준에 들어가야 다음 단계에서 과거 비용을 다시 계산하지 않는다.
    prior = ledger.snapshot()["calls"]
    path = tmp_path / "guard.json"
    atomic_json(
        path,
        {
            "stageId": "fresh-browser-80",
            "campaignId": ledger.campaign_id,
            "startAttempts": 1,
            "startUsd": 1.0,
            "priorCallsSha256": hashlib.sha256(
                json.dumps(prior, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "maxStarts": starts,
            "maxUsd": cap,
            "protectedRemainingUsd": protected,
            "allowedTasks": ["NOVEL_PROFILE", "NOVEL_LEGACY"],
            "allowedPhases": ["final"],
        },
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ledger_path, path, digest


# 같은 원장에 새 인스턴스로 연결하면서 시험용 정책 파일의 경로와 지문을 함께 전달한다.
def open_guard(binding):
    ledger_path, path, digest = binding
    return QualityLedger(ledger_path, stage_budget_path=path, stage_budget_sha256=digest)


# 지정 작업·단계의 달러 예산만 예약하고 생성된 시도 번호를 반환한다.
def reserve(ledger, usd=0.6, task="NOVEL_PROFILE", phase="final"):
    return ledger.reserve(task, "gpt-6.1-sol", Reservation(usd=usd), metadata={"phase": phase})


# 두 인스턴스가 같은 예산을 동시에 예약해도 하나만 성공하고 저장된 합계가 그 한 건을 반영하는지 확인한다.
def test_stage_concurrent_reservations_are_atomic(tmp_path):
    binding = setup_guard(tmp_path)

    # 스레드마다 원장을 다시 열어 같은 파일을 경쟁한다. 기대한 예산 거절만 None으로 바꾼다.
    def try_reserve(_):
        try:
            return reserve(open_guard(binding))
        except CampaignBudgetExceeded:
            return None

    # 실행 / 검증: 두 인스턴스가 경쟁해도 하나만 시작한다.
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(try_reserve, range(2)))
    assert sum(result is not None for result in results) == 1
    assert open_guard(binding).snapshot()["totalsIncludingReserved"]["usd"] == pytest.approx(1.6)


# 실패 사용량이 미확정이면 원장을 다시 열어도 기존 예약이 남아 추가 요청이 새 예산을 초과하는지 확인한다.
def test_stage_failed_unknown_and_restart_keep_full_hold(tmp_path):
    binding = setup_guard(tmp_path)
    ledger = open_guard(binding)
    attempt = reserve(ledger)
    ledger.finish(attempt, status="FAILED", elapsed=0, failure="TimeoutError")

    # 실행 / 검증: 재시도도 새 호출이며 실패의 미관측 예약을 지우지 않는다.
    resumed = open_guard(binding)
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_USD_LIMIT"):
        reserve(resumed)
    assert len(resumed.snapshot()["calls"]) == 2


# 첫 시도의 관측 비용을 정산한 뒤 두 번째가 남은 비용까지 쓰고 세 번째는 시작 횟수 한도로 거절되는지 확인한다.
def test_stage_settled_retry_and_exact_cap_then_stop(tmp_path):
    binding = setup_guard(tmp_path)
    ledger = open_guard(binding)
    first = reserve(ledger, 0.8)
    ledger.finish(first, status="FAILED", elapsed=0, accounted=Reservation(usd=0.4))

    # 실제 사용량 반영 뒤 재시도해야 이전 예약분과 관측 비용의 차이를 검사할 수 있다.
    reserve(open_guard(binding), 0.6)
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_START_LIMIT"):
        reserve(open_guard(binding), 0.0)
    assert len(ledger.snapshot()["calls"]) == 3


# 원장을 열고 나서 정책 파일이 없어지거나 변경돼도 다음 예약 전에 검증이 다시 이뤄지는지 확인한다.
@pytest.mark.parametrize("operation", ["missing", "changed"])
def test_stage_guard_file_missing_or_changed_fails_closed(tmp_path, operation):
    binding = setup_guard(tmp_path)
    ledger = open_guard(binding)
    if operation == "missing":
        binding[1].unlink()
    else:
        binding[1].write_text("{}", encoding="utf-8")

    # 파일을 변경한 뒤 이미 열려 있는 인스턴스를 사용해 예약할 때 검증하는지 확인한다.
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_ADMISSION"):
        reserve(ledger)
    assert len(ledger.snapshot()["calls"]) == 1


# 단계 시작 뒤 허용하지 않은 작업이 같은 원장에 들어오면 그 원장으로 단계 실행을 재개하지 않는지 확인한다.
def test_stage_foreign_call_after_start_is_rejected(tmp_path):
    binding = setup_guard(tmp_path)
    QualityLedger(binding[0]).reserve(
        "OTHER", "gpt-6-luna", Reservation(usd=0.1), metadata={"phase": "final"}
    )
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_FOREIGN_CALL"):
        open_guard(binding)


# 허용하지 않은 작업 또는 단계 요청은 원장에 새 호출을 쓰기 전에 거절하는지 확인한다.
@pytest.mark.parametrize("task,phase", [("OPENAI_TTS", "final"), ("NOVEL_PROFILE", "explore")])
def test_stage_scope_is_explicit(tmp_path, task, phase):
    ledger = open_guard(setup_guard(tmp_path))
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_SCOPE"):
        reserve(ledger, task=task, phase=phase)
    assert len(ledger.snapshot()["calls"]) == 1


# 현재 단계의 남은 비용으로 가능해도 다른 단계의 보호 예산을 침범하면 예약을 거절하는지 확인한다.
def test_stage_protected_other_budget_survives(tmp_path):
    ledger = open_guard(setup_guard(tmp_path, cap=10, protected=48.5))
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_OTHER_RESERVE"):
        reserve(ledger, 0.6)
    assert ledger.snapshot()["stoppedReason"] is None


# 이전 단계의 완료 기록이 진행 중 상태로 바뀌면 저장된 기준을 적용하는 원장 연결을 거절하는지 확인한다.
def test_stage_prefix_change_and_active_prior_are_rejected(tmp_path):
    binding = setup_guard(tmp_path)
    state = json.loads(binding[0].read_text())
    state["calls"][0]["status"] = "STARTED"
    atomic_json(binding[0], state)
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_PRIOR"):
        open_guard(binding)


# 정책 파일 경로만 지정하고 지문을 생략한 원장 연결이 유효하지 않은지 확인한다.
def test_stage_requires_both_path_and_hash(tmp_path):
    with pytest.raises(ValueError, match="Both"):
        QualityLedger(tmp_path / "ledger.json", stage_budget_path=tmp_path / "guard.json")


# 음성 단계용 작업·기간 범위를 정책에 쓰고 실제 저장한 파일로 지문을 다시 계산한다.
def speech_guard(tmp_path, *, tasks=None, phases=None):
    binding = setup_guard(tmp_path, cap=5, starts=10)
    guard = json.loads(binding[1].read_text())
    guard["stageId"] = "final-speech-only"
    guard["allowedTasks"] = ["OPENAI_TTS"] if tasks is None else tasks
    guard["allowedPhases"] = ["tts"] if phases is None else phases
    atomic_json(binding[1], guard)
    return binding[0], binding[1], hashlib.sha256(binding[1].read_bytes()).hexdigest()


# 음성 단계에서 동시 예약 11건 중 한도에 맞는 10건만 남고 캠페인 전체 중단은 생기지 않는지 확인한다.
def test_speech_only_stage_limits_concurrent_attempts_to_ten(tmp_path):
    # 준비: 음성만 허용하는 10회/5달러 예약을 여러 인스턴스가 공유한다.
    binding = speech_guard(tmp_path)

    # 각 스레드가 음성 예약 하나를 시도하고 한도 거절을 결과 목록에서 구분한다.
    def attempt(_):
        try:
            return reserve(open_guard(binding), 0.5, "OPENAI_TTS", "tts")
        except CampaignBudgetExceeded:
            return None

    # 실행 / 검증: 11번째 요청은 외부 호출 전에 거절한다.
    with ThreadPoolExecutor(max_workers=11) as pool:
        results = list(pool.map(attempt, range(11)))
    assert sum(result is not None for result in results) == 10
    state = open_guard(binding).snapshot()
    assert state["totalsIncludingReserved"]["usd"] == pytest.approx(6)
    assert state["stoppedReason"] is None


# 음성 전용 단계가 번역이나 다른 집행 단계의 비용을 받지 않는지 확인한다.
@pytest.mark.parametrize("task,phase", [("NOVEL_PROFILE", "final"), ("OPENAI_TTS", "final")])
def test_speech_stage_cannot_admit_translation_or_wrong_phase(tmp_path, task, phase):
    # 준비 / 실행 / 검증: 음성 단계가 기존 번역 허용 범위까지 넓히지 않는다.
    ledger = open_guard(speech_guard(tmp_path))
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_SCOPE"):
        reserve(ledger, 0.5, task, phase)
    assert len(ledger.snapshot()["calls"]) == 1


# 정책을 열 때 승인된 작업·단계의 조합을 검사하며 일부 값만 유효한 조합은 받아들이지 않는지 확인한다.
@pytest.mark.parametrize("tasks,phases", [
    (["NOVEL_PROFILE", "OPENAI_TTS"], ["tts"]),
    (["OPENAI_TTS"], ["final", "tts"]),
    (["NOVEL_PROFILE"], ["final"]),
])
def test_stage_rejects_unapproved_scope_combinations(tmp_path, tasks, phases):
    # 준비 / 실행 / 검증: 승인된 정확한 조합 밖의 admission은 거절한다.
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_ADMISSION_INVALID"):
        open_guard(speech_guard(tmp_path, tasks=tasks, phases=phases))


# 복구와 음성이 같은 원장 상한을 공유하고 관측되지 않은 음성 사용량까지 포함해 두 단계의 비용을 합산하는지 확인한다.
def test_recovery_and_speech_share_one_atomic_cap_and_preserve_unknown_usage(tmp_path):
    # 준비: 실제 읽기 중 명시 복구도 같은 추가 예산 안에서만 허용한다.
    binding = setup_guard(tmp_path, cap=1, starts=3)
    guard = json.loads(binding[1].read_text())
    guard["allowedPhases"] = ["final", "tts"]
    guard["allowedTasks"] = ["NOVEL_PROFILE", "NOVEL_LEGACY", "OPENAI_TTS"]
    atomic_json(binding[1], guard)
    binding = binding[0], binding[1], hashlib.sha256(binding[1].read_bytes()).hexdigest()
    ledger = open_guard(binding)

    # 실행: 사용량 미관측 음성의 예약은 복구 요청에도 합산된다.
    speech = reserve(ledger, 0.5, "OPENAI_TTS", "tts")
    ledger.finish(speech, status="COMPLETED", elapsed=0)
    reserve(open_guard(binding), 0.5)

    # 검증: 합계 상한과 task/phase 경계는 혼합 단계에서도 유지된다.
    with pytest.raises(CampaignBudgetExceeded, match="STAGE_USD_LIMIT"):
        reserve(open_guard(binding), 0.01)
    for task, phase in [("OPENAI_TTS", "final"), ("NOVEL_PROFILE", "tts")]:
        with pytest.raises(CampaignBudgetExceeded, match="STAGE_SCOPE"):
            reserve(open_guard(binding), 0, task, phase)
    assert open_guard(binding).snapshot()["totalsIncludingReserved"]["usd"] == pytest.approx(2)

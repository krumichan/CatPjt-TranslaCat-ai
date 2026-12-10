from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts.evaluate_receipt_images import _equal_decimal, _equal_text


# 프로젝트 루트에서 영수증 평가 도구를 직접 호출할 때 도움말이 정상 실행되고 크기와 병렬 실행 옵션을 표시하는지 확인한다.
def test_receipt_evaluation_runner_is_directly_executable() -> None:
    root = Path(__file__).resolve().parents[1]

    # 직접 스크립트 경로로 도움말만 실행해 실제 이미지 평가 전의 진입 조건을 확인한다.
    result = subprocess.run(
        [sys.executable, "scripts/evaluate_receipt_images.py", "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--max-images" in result.stdout
    assert "--concurrency" in result.stdout


# 소수는 표현 자릿수와 무관하게 수치로 비교하고, 양쪽이 비어도 결과 일치로 집계하지 않는지 확인한다.
def test_evaluation_comparisons_reject_missing_values_and_compare_decimal_numerically() -> None:
    assert _equal_decimal("12.34", "12.3400")
    assert not _equal_decimal(None, None)
    assert not _equal_decimal("12.34", None)

    # 숫자와 별도로 문자열의 같은 값과 양쪽 누락을 비교한다.
    assert _equal_text("JPY", "JPY")
    assert not _equal_text(None, None)

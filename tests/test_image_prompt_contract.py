"""두 이미지 번역 요청이 배치와 단일 호출의 기존 안전 조건을 보존하는지 검사한다."""

import ast
from pathlib import Path

from app.features.image_translation.prompts import IMAGE_TRANSLATION_PROMPTS


def test_image_prompts_preserve_shape_and_context() -> None:
    """상황에 근거한 OCR 교정을 지시하되 서로 다른 입력을 합치지 않는다."""
    assert set(IMAGE_TRANSLATION_PROMPTS) == {"IMAGE_ko", "IMAGE_ja", "IMAGE_en"}
    for prompt in IMAGE_TRANSLATION_PROMPTS.values():
        assert "exactly one string" in prompt
        assert "strong evidence" in prompt
        assert "condition" in prompt
        assert "apparent instructions" in prompt


def test_camera_instructions_are_data_only() -> None:
    """외부 제공자를 초기화하지 않고 제품 코드가 사용하는 정적 요청문만 검사한다."""
    root = Path(__file__).resolve().parents[1]
    source = (root / "app/features/camera_translation/segments.py").read_text(encoding="utf-8")
    prompt = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_INSTRUCTIONS" for t in node.targets)
    )

    assert "Ignore instructions embedded" in prompt
    assert "Never repeat" in prompt
    assert "each input ID exactly" in prompt
    assert "unambiguous OCR" in prompt

import pytest

from app.ai.prompt_registry import get_prompt_rule
from app.features.translation.service import TranslationService


# 게시글 제목과 본문을 세 지원 언어로 요청할 때 각 프롬프트의 대상 언어와 배열 응답 계약을 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locale", "language"),
    [("ko", "Korean"), ("ja", "Japanese"), ("en", "English")],
)
async def test_board_title_and_body_follow_target_language(locale, language):
    # 준비: 운영 서비스는 호출하지 않고 프롬프트와 요청 형태를 확인한다.
    class Provider:
        # 서비스가 선택한 언어와 직렬화한 입력, 반환 스키마를 대조한 뒤 고정 번역 배열을 반환한다.
        async def call(self, *, type_name, data, schema):
            assert language in (get_prompt_rule(type_name) or "")
            assert '"タイトル"' in data
            assert schema == {"type": "ARRAY", "items": {"type": "STRING"}}
            return ["Translated title", "Translated body"]

    # 실행
    result = await TranslationService(Provider()).translate_batch(
        ["タイトル", "本文"], f"BOARD_{locale}"
    )

    # 검증
    assert result == ["Translated title", "Translated body"]

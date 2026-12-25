"""활성화한 기능의 프롬프트만 공급자에 공개한다."""

from app.core.config import settings
from app.features.image_translation.prompts import IMAGE_TRANSLATION_PROMPTS
from app.features.translation.prompts import TRANSLATION_PROMPT_MAP
from app.features.voice_translation.meeting_notes import VOICE_MEETING_NOTES_PROMPT
from app.features.voice_translation.prompts import (
    VOICE_TRANSLATION_PREVIEW_SYSTEM_PROMPT,
    VOICE_TRANSLATION_SYSTEM_PROMPT,
    VOICE_TRANSLATION_TEXT_SYSTEM_PROMPT,
)

PROMPT_MAP = {
    **TRANSLATION_PROMPT_MAP,
    **IMAGE_TRANSLATION_PROMPTS,
    "VOICE_TRANSLATION": VOICE_TRANSLATION_SYSTEM_PROMPT,
    "VOICE_TRANSLATION_TEXT": VOICE_TRANSLATION_TEXT_SYSTEM_PROMPT,
    "VOICE_TRANSLATION_PREVIEW": VOICE_TRANSLATION_PREVIEW_SYSTEM_PROMPT,
    "VOICE_MEETING_NOTES": VOICE_MEETING_NOTES_PROMPT,
}

if settings.AI_ACCOUNT_BOOK_ENABLED:
    from app.features.receipt.prompts import RECEIPT_ANALYSIS_PROMPT
    from app.features.spending_analysis.prompts import SPENDING_ANALYSIS_PROMPT, SPENDING_REVIEW_PROMPT

    PROMPT_MAP.update({
        "RECEIPT_ANALYSIS": RECEIPT_ANALYSIS_PROMPT,
        "ACCOUNT_BOOK_SPENDING_ANALYSIS": SPENDING_ANALYSIS_PROMPT,
        "ACCOUNT_BOOK_SPENDING_REVIEW": SPENDING_REVIEW_PROMPT,
    })


def get_prompt_rule(type_name: str) -> str | None:
    return PROMPT_MAP.get(type_name)

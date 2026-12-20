from __future__ import annotations

import re

_REPEATED_CHARACTER = re.compile(r"([^\W\d_])\1{9,}", re.UNICODE)
_REPEATED_PHRASE = re.compile(r"(.{8,96}?)\1{3,}")
_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_JAPANESE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u3400-\u9fff]")
_HANGUL = re.compile(r"[\uac00-\ud7a3]")
_ENGLISH_EVIDENCE = re.compile(
    r"\b(?:the|this|that|we|our|you|your|they|their|it|is|are|have|will|can|would|"
    r"should|please|thank|thanks|hello|yes|no|okay|ok|not|don't|let's)\b",
    re.IGNORECASE,
)


def clean_transcript(text: str) -> str:
    """반복 인식과 깨진 문자를 정리한다. 복원할 수 있는 원문이 없으면 빈 문자열을 반환한다."""
    readable = text.replace("\ufffd", " ").strip()
    if not readable or _REPEATED_CHARACTER.fullmatch(readable.rstrip("。.!！？?")):
        return ""

    # 긴 반복은 1회만 남긴다. 짧은 의도적 반복이나 고유명사와 숫자는 유지한다.
    readable = _REPEATED_CHARACTER.sub(r"\1", readable)
    return _REPEATED_PHRASE.sub(r"\1", readable).strip()


def script_language(text: str) -> str | None:
    """충분한 가나 또는 한글이 지배적일 때만 언어의 문자 근거를 반환한다."""
    letters = sum(character.isalpha() for character in text)
    if not letters:
        return None

    kana_count = len(_KANA.findall(text))
    if kana_count >= 3 and len(_JAPANESE.findall(text)) / letters >= 0.65:
        return "ja"
    hangul_count = len(_HANGUL.findall(text))
    if hangul_count >= 4 and hangul_count / letters >= 0.65:
        return "ko"
    return None


def meeting_script_language(text: str, languages: tuple[str, ...] | None) -> str | None:
    """감지 언어가 없을 때 회의 언어를 근거로 짧은 답변의 방향을 보완한다. 확률은 만들지 않는다."""
    # 일반 자동 감지와 문자가 명확한 발화는 선택 목록 밖의 언어도 그대로 처리한다.
    detected = script_language(text)
    if detected or not languages:
        return detected

    # 짧은 '네', 'はい'도 역방향으로 번역하되 숫자나 한자만으로는 언어를 정하지 않는다.
    letters = "".join(character for character in text if character.isalpha())
    if not letters:
        return None
    if "ko" in languages and len(_HANGUL.findall(letters)) == len(letters):
        return "ko"
    if "ja" in languages and _KANA.search(letters) and len(_JAPANESE.findall(letters)) == len(letters):
        return "ja"

    # 약어나 다른 라틴 문자 언어를 영어로 단정하지 않도록 영어 어휘의 근거도 요구한다.
    if "en" in languages and letters.isascii() and _ENGLISH_EVIDENCE.search(text):
        return "en"
    return None

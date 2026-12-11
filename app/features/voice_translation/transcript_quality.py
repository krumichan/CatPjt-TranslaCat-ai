from __future__ import annotations

import re

_REPEATED_CHARACTER = re.compile(r"([^\W\d_])\1{9,}", re.UNICODE)
_REPEATED_PHRASE = re.compile(r"(.{8,96}?)\1{3,}")
_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_JAPANESE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u3400-\u9fff]")
_HANGUL = re.compile(r"[\uac00-\ud7a3]")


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

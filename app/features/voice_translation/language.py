from __future__ import annotations

import math
from dataclasses import dataclass

from app.features.voice_translation.errors import VoicePipelineException
from app.schemas.voice_translation import (
    SUPPORTED_VOICE_LANGUAGES,
    VoiceErrorCode,
    VoiceStage,
)


@dataclass(frozen=True)
class VoiceLanguageObservation:
    detected_language: str | None
    confidence: float | None
    locked_language: str | None


def utterance_target(
    default: str, meeting_languages: tuple[str, ...] | None, detected: str | None
) -> str:
    """자동 회의에서 기본 언어로 말한 경우만 두 번째 언어로 번역한다. 불명확하면 기본값을 쓴다."""
    return meeting_languages[1] if meeting_languages and detected == default else default


class LanguageStateManager:
    """Maintains one representative input language per channel connection."""

    # 채널의 수동 입력 언어 또는 이전 대표 언어를 설정하고 자동 전환에 사용할 임계값을 보관한다.
    def __init__(
        self,
        *,
        lock_confidence: float,
        switch_confidence: float,
        switch_consecutive_count: int,
        manual_language: str | None = None,
        initial_locked_language: str | None = None,
        minimum_detection_confidence: float = 0.50,
    ) -> None:
        self.lock_confidence = lock_confidence
        self.switch_confidence = switch_confidence
        self.switch_consecutive_count = switch_consecutive_count
        self.manual_language = normalize_voice_language(manual_language)
        self.minimum_detection_confidence = minimum_detection_confidence
        self._locked_language: str | None = self.manual_language or normalize_voice_language(
            initial_locked_language
        )
        self._switch_candidate: str | None = None
        self._switch_count = 0

    @property
    def locked_language(self) -> str | None:
        return self.manual_language or self._locked_language

    # 음성 감지 결과를 평가해 이번 입력의 언어와 채널 대표 언어를 함께 반환한다.
    # 비지원 언어나 수동 언어와 맞지 않는 결과는 언어 단계 오류로 전달한다.
    def observe(
        self,
        language: str | None,
        confidence: float | None,
        *,
        trusted_language: bool = False,
    ) -> VoiceLanguageObservation:
        # 알려진 비지원 언어를 감지 실패와 구분해 이전 언어로 번역하지 않는다.
        detected = _normalize_supported_observation(language)
        normalized_confidence = normalize_confidence(confidence)
        if detected is None:
            normalized_confidence = None
        trusted_detection = (
            trusted_language and detected is not None and normalized_confidence is None
        )

        if self.manual_language is not None:
            # 수동 선택은 언어 필터이며 STT 언어를 강제로 덮어쓰지 않는다.
            if (
                detected is None
                or (
                    not trusted_detection
                    and (
                        normalized_confidence is None
                        or normalized_confidence < self.minimum_detection_confidence
                    )
                )
            ):
                raise VoicePipelineException(
                    code=VoiceErrorCode.LANGUAGE_UNDETERMINED,
                    stage=VoiceStage.LANGUAGE,
                    message="선택한 입력 언어와 일치하는지 확인할 수 없습니다.",
                    retryable=False,
                )
            if detected != self.manual_language:
                raise VoicePipelineException(
                    code=VoiceErrorCode.LANGUAGE_MISMATCH,
                    stage=VoiceStage.LANGUAGE,
                    message="선택한 입력 언어와 실제 음성의 언어가 다릅니다.",
                    retryable=False,
                )
            return VoiceLanguageObservation(
                detected_language=detected,
                confidence=normalized_confidence,
                locked_language=self.manual_language,
            )

        # 수치 신뢰도가 없는 공급자 감지는 번역에만 사용하고 잠금/전환 점수를 만들지 않는다.
        if detected is None or normalized_confidence is None:
            return VoiceLanguageObservation(
                detected_language=detected,
                confidence=normalized_confidence,
                locked_language=self._locked_language,
            )

        # 처음 대표 언어를 잡을 때는 최초 잠금 기준으로만 판정한다.
        if self._locked_language is None:
            if normalized_confidence >= self.lock_confidence:
                self._locked_language = detected
            return VoiceLanguageObservation(
                detected_language=detected,
                confidence=normalized_confidence,
                locked_language=self._locked_language,
            )

        # 대표 언어가 있으면 다른 언어가 높은 신뢰도로 연속 관측된 경우에만 바꾼다.
        if detected == self._locked_language:
            self._reset_switch_candidate()
        elif normalized_confidence >= self.switch_confidence:
            if detected == self._switch_candidate:
                self._switch_count += 1
            else:
                self._switch_candidate = detected
                self._switch_count = 1

            if self._switch_count >= self.switch_consecutive_count:
                self._locked_language = detected
                self._reset_switch_candidate()
        else:
            self._reset_switch_candidate()

        return VoiceLanguageObservation(
            detected_language=detected,
            confidence=normalized_confidence,
            locked_language=self._locked_language,
        )

    # 현재 번역 요청에서 사용할 언어를 결정한다. 수동 모드에서는 감지 결과를 검증한다.
    # 자동 모드는 신뢰 가능한 이번 감지를 우선하고, 없으면 잠긴 언어를 사용하거나 오류를 반환한다.
    def resolve_translation_source(
        self,
        *,
        detected_language: str | None,
        confidence: float | None,
        trusted_language: bool = False,
    ) -> str:
        # 수동 선택을 쓰기 전 실제 감지를 확인한다. 선택값으로 감지 결과를 강제로 대체하지 않는다.
        if self.manual_language is not None:
            self.observe(detected_language, confidence, trusted_language=trusted_language)
            return self.manual_language

        # 지원하지 않는 것으로 확인된 언어는 즉시 오류다. 확인이 부족한 감지만 기존 잠금으로 보완한다.
        detected = _normalize_supported_observation(detected_language)
        normalized_confidence = normalize_confidence(confidence)
        if (
            detected is not None
            and (
                (trusted_language and normalized_confidence is None)
                or (
                    normalized_confidence is not None
                    and normalized_confidence >= self.minimum_detection_confidence
                )
            )
        ):
            return detected

        if self._locked_language is not None:
            return self._locked_language

        raise VoicePipelineException(
            code=VoiceErrorCode.LANGUAGE_UNDETERMINED,
            stage=VoiceStage.LANGUAGE,
            message="입력 언어를 신뢰할 수 있는 수준으로 확인하지 못했습니다.",
            retryable=False,
        )

    # 대표 언어를 유지한 채 새 언어 후보의 연속 관측만 초기화한다.
    def _reset_switch_candidate(self) -> None:
        self._switch_candidate = None
        self._switch_count = 0


# 결과가 없거나 미확정이면 None을 반환하고, 비지원 언어가 명시되면 언어 단계 오류를 던진다.
def _normalize_supported_observation(language: str | None) -> str | None:
    raw_language = language.strip().lower().split("-")[0] if language else None
    if raw_language and raw_language != "und" and raw_language not in SUPPORTED_VOICE_LANGUAGES:
        raise VoicePipelineException(
            code=VoiceErrorCode.UNSUPPORTED_LANGUAGE,
            stage=VoiceStage.LANGUAGE,
            message="지원하지 않는 입력 언어입니다. 한국어, 일본어, 영어를 사용해 주세요.",
            retryable=False,
        )
    return normalize_voice_language(language)


# 지역 표기를 제외한 기본 언어 코드가 지원 대상이면 반환한다. 빈 값·미확정·비지원 값은 None이다.
def normalize_voice_language(language: str | None) -> str | None:
    if not language:
        return None

    normalized = language.strip().lower().split("-")[0]
    if normalized == "und" or normalized not in SUPPORTED_VOICE_LANGUAGES:
        return None
    return normalized


# 신뢰도를 0~1로 제한해 반환한다. 누락되거나 실수로 해석할 수 없는 값은 None이다.
def normalize_confidence(confidence: float | None) -> float | None:
    if confidence is None:
        return None

    try:
        value = float(confidence)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, min(1.0, value))

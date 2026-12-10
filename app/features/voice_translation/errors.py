from __future__ import annotations

from openai import APIConnectionError, APITimeoutError

from app.schemas.voice_translation import VoiceError, VoiceErrorCode, VoiceStage


class VoicePipelineException(Exception):
    # 공개할 오류 코드·처리 단계·메시지·재시도 가능 여부를 보관한다. 같은 값으로 HTTP와 스트림 오류를 만든다.
    def __init__(
        self,
        *,
        code: VoiceErrorCode,
        stage: VoiceStage,
        message: str,
        retryable: bool,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.public_message = message
        self.retryable = retryable

    def as_error(self) -> VoiceError:
        return VoiceError(
            code=self.code,
            stage=self.stage,
            message=self.public_message,
            retryable=self.retryable,
        )


# 공급자 예외를 공개할 번역 오류로 바꾼다. 시간 초과를 따로 알리고 명시적인 재시도 금지를 보존한다.
def map_translation_provider_exception(exc: Exception) -> VoicePipelineException:
    # 공급자의 영구 실패 판정을 우선 보존하고 SDK 전송 오류를 구분한다.
    status_code = _read_status_code(exc)
    explicitly_permanent = getattr(exc, "retryable", None) is False
    if isinstance(exc, (TimeoutError, APITimeoutError)) or status_code in {408, 504}:
        return VoicePipelineException(
            code=VoiceErrorCode.TRANSLATION_TIMEOUT,
            stage=VoiceStage.TRANSLATION,
            message="번역 Provider 응답 시간이 초과되었습니다.",
            retryable=not explicitly_permanent,
        )

    # 시간 초과를 먼저 구분한 뒤 연결 오류와 일시 상태 코드에서만 재시도 가능 여부를 계산한다.
    retryable = not explicitly_permanent and (
        isinstance(exc, (ConnectionError, APIConnectionError))
        or status_code
        in {
            429,
            500,
            502,
            503,
        }
    )
    return VoicePipelineException(
        code=VoiceErrorCode.TRANSLATION_FAILED,
        stage=VoiceStage.TRANSLATION,
        message="확정 원문의 번역에 실패했습니다.",
        retryable=retryable,
    )


# 알려진 예외 속성의 정수 상태를 우선 반환한다. 없으면 첨부 응답의 상태 코드를 확인한다.
def _read_status_code(exc: Exception) -> int | None:
    for attribute in ("status_code", "status", "code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)

    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    return status_code if isinstance(status_code, int) else None

from typing import TYPE_CHECKING

from app.ai.provider_factory import (
    create_speech_synthesis_provider,
    create_text_generation_provider,
)
from app.ai.providers.openai.client import OpenAIService
from app.core.config import settings
from app.features.speech_to_text import FasterWhisperRuntime
from app.features.speech_to_text.runtime_policy import speaking_runtime
from app.features.translation.service import TranslationService
from app.features.voice_translation.final_translation import OpenAIVoiceFinalTranslationProvider
from app.features.voice_translation.hosted_stt import OpenAIWhisperVoiceSttProvider
from app.features.voice_translation.local_translation import LocalVoiceTranslationProvider
from app.features.voice_translation.preview_translation import OpenAIVoicePreviewTranslationProvider
from app.features.voice_translation.realtime_preview import LiveVoiceSttProvider, OpenAILivePreviewProvider
from app.features.voice_translation.speech_detector import SileroSpeechEvidenceGuard
from app.features.voice_translation.stream import VoiceProcessingProviders, VoiceStreamApplicationService
from app.features.voice_translation.stt import FasterWhisperVoiceSttProvider, VoiceSttProvider
from app.features.voice_translation.transcribe_stt import OpenAITranscribeVoiceSttProvider
from app.features.voice_translation.translation import VoiceTranslationService
from app.schemas.voice_translation import VoiceProcessingMode
from app.services.ocr_service import OCRService
from app.services.stt_service import STTService

_ai_provider = create_text_generation_provider()
_model_execution_provider = OpenAIService()
_speech_provider = create_speech_synthesis_provider()


def get_speech_execution_provider():
    return _speech_provider


_speech_runtime = FasterWhisperRuntime()
_speaking_speech_runtime = speaking_runtime(_speech_runtime, settings)
_stt_service = STTService(runtime=_speech_runtime)
_ocr_service = OCRService()

_translation_service = TranslationService(
    provider=_ai_provider,
)

# 비활성 배포에서는 가계부 서비스와 프롬프트를 불러오지 않는다.
if TYPE_CHECKING or settings.AI_ACCOUNT_BOOK_ENABLED:
    from app.features.receipt.service import ReceiptAnalysisService
    from app.features.spending_analysis.service import SpendingAnalysisService

_receipt_analysis_service = None
_spending_analysis_service = None
if settings.AI_ACCOUNT_BOOK_ENABLED:
    _receipt_analysis_service = ReceiptAnalysisService(
        ocr_service=_ocr_service,
        ai_provider=_ai_provider,
    )
    _spending_analysis_service = SpendingAnalysisService(provider=_model_execution_provider)

# 외부 음성 인식은 명시적 설정일 때만 선택하며 로컬 오류에 따라 자동 전환하지 않는다.
_voice_stt_provider: VoiceSttProvider
if settings.AI_VOICE_STT_PROVIDER == "openai-transcribe":
    _voice_stt_provider = OpenAITranscribeVoiceSttProvider()
elif settings.AI_VOICE_STT_PROVIDER == "openai":
    _voice_stt_provider = OpenAIWhisperVoiceSttProvider()
else:
    _voice_stt_provider = FasterWhisperVoiceSttProvider(_speech_runtime)
_voice_speech_evidence_guard = SileroSpeechEvidenceGuard()
# 운영 OpenAI 경로는 후리가나 출력 대기 없이 확정 번역을 전달한다. 다른 공급자는 보존한다.
_voice_translation_service = VoiceTranslationService(
    OpenAIVoiceFinalTranslationProvider(_model_execution_provider)
    if settings.AI_TEXT_PROVIDER == "openai" else _ai_provider
)
_voice_local_translator = LocalVoiceTranslationProvider(enabled=settings.AI_VOICE_LOCAL_TRANSLATION_ENABLED)
_voice_file_stt = (
    _voice_stt_provider
    if isinstance(_voice_stt_provider, OpenAITranscribeVoiceSttProvider)
    else OpenAITranscribeVoiceSttProvider()
)
_voice_mode_providers = {
    VoiceProcessingMode.FREE: VoiceProcessingProviders(
        stt=FasterWhisperVoiceSttProvider(_speech_runtime),
        translation=VoiceTranslationService(
            _voice_local_translator, max_retries=0, max_concurrency=1,
            timeout_seconds=8, total_timeout_seconds=8,
        ),
        supports_target=_voice_local_translator.supports_target,
    ),
    VoiceProcessingMode.FINAL: VoiceProcessingProviders(_voice_file_stt, _voice_translation_service),
}
if settings.OPENAI_API_KEY:
    _live_preview = OpenAILivePreviewProvider(settings.OPENAI_API_KEY)
    _live_stt = LiveVoiceSttProvider(_live_preview)
    _live_manual_language = (
        _voice_stt_provider
        if isinstance(_voice_stt_provider, OpenAIWhisperVoiceSttProvider)
        else OpenAIWhisperVoiceSttProvider()
    )
    _live_translation = VoiceTranslationService(
        OpenAIVoicePreviewTranslationProvider(_model_execution_provider),
        max_retries=0, max_concurrency=2, timeout_seconds=3, total_timeout_seconds=3,
    )
    _voice_mode_providers.update({
        VoiceProcessingMode.LIVE: VoiceProcessingProviders(
            _live_stt, _voice_translation_service, _live_preview, _live_manual_language, _live_translation,
        ),
        VoiceProcessingMode.LIVE_ENHANCED: VoiceProcessingProviders(
            _live_stt, _voice_translation_service, _live_preview, _live_manual_language, _live_translation,
            supplemental=_voice_file_stt,
        ),
    })

_voice_stream_service = VoiceStreamApplicationService(
    stt_provider=_voice_stt_provider,
    translation_service=_voice_translation_service,
    speech_evidence_guard=_voice_speech_evidence_guard,
    preview_provider=(
        OpenAILivePreviewProvider(settings.OPENAI_API_KEY)
        if settings.AI_VOICE_REALTIME_PREVIEW_ENABLED else None
    ),
    preview_language_provider=(
        OpenAITranscribeVoiceSttProvider()
        if settings.AI_VOICE_REALTIME_PREVIEW_ENABLED else None
    ),
    preview_translation_service=(
        VoiceTranslationService(
            OpenAIVoicePreviewTranslationProvider(_model_execution_provider),
            max_retries=0,
            max_concurrency=2,
            timeout_seconds=3,
            total_timeout_seconds=3,
        )
        if settings.AI_VOICE_REALTIME_PREVIEW_ENABLED else None
    ),
    processing_providers=_voice_mode_providers,
)


def get_ai_provider():
    return _ai_provider


def get_model_execution_provider() -> OpenAIService:
    return _model_execution_provider


def get_speech_synthesis_provider():
    return _speech_provider


def get_speech_runtime() -> FasterWhisperRuntime:
    return _speech_runtime


def get_speaking_speech_runtime() -> FasterWhisperRuntime:
    return _speaking_speech_runtime


def get_translation_service() -> TranslationService:
    return _translation_service


def get_stt_service() -> STTService:
    return _stt_service


def get_ocr_service() -> OCRService:
    return _ocr_service


def get_receipt_analysis_service() -> "ReceiptAnalysisService":
    """가계부 활성 배포에서만 공유 영수증 분석기를 반환한다."""
    if _receipt_analysis_service is None:
        raise RuntimeError("Account book is disabled")
    return _receipt_analysis_service


def get_spending_analysis_service() -> "SpendingAnalysisService":
    """가계부 활성 배포에서만 소비 분석기를 반환한다."""
    if _spending_analysis_service is None:
        raise RuntimeError("Account book is disabled")
    return _spending_analysis_service


def prepare_spending_analysis_provider() -> None:
    # 인증서·SDK 모듈의 최초 로컬 초기화를 사용자 분석 deadline 전에 끝낸다.
    # client/responses 준비만 하며 외부 요청이나 유료 생성은 실행하지 않는다.
    if _model_execution_provider.ready:
        _ = _model_execution_provider.client.responses


def get_voice_translation_service() -> VoiceTranslationService:
    return _voice_translation_service


def get_voice_stt_provider() -> VoiceSttProvider:
    return _voice_stt_provider


def get_voice_speech_evidence_guard() -> SileroSpeechEvidenceGuard:
    return _voice_speech_evidence_guard


def get_voice_stream_service() -> VoiceStreamApplicationService:
    return _voice_stream_service

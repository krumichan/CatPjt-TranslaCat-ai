"""QA-only audio admission wrappers. No production configuration is changed.

Root owns live execution. Missing receipts keep the full reservation, including
possible hidden Gemini network resends. Audio output tokens are dollar-accounted
separately from the campaign's text-output-token allowance.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import time
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

from scripts.qa_campaign_budget import (
    CampaignBudgetExceeded,
    CampaignLedger,
    Reservation,
    atomic_json,
    campaign_call_boundary,
    check_campaign_admission,
)


class BudgetedOpenAISpeechProvider:
    """One OpenAI Speech application start per reservation, without hidden SDK retries.

    The binary Speech response has no guaranteed usage receipt. Even after a
    valid WAV, its conservative reservation remains UNKNOWN_RESERVED; it is
    never settled to zero or inferred from a Gemini token multiplier.
    """

    # OpenAI 합성에만 적용할 비용 원장과 기한·증빙 위치를 설정한다. 다른 공급자는 처음에 거절한다.
    def __init__(
        self,
        upstream: Any,
        ledger: CampaignLedger,
        *,
        phase: str,
        call_seconds: float = 90,
        receipt_dir: Path | None = None,
    ) -> None:
        if getattr(upstream, "provider_name", None) != "openai":
            raise CampaignBudgetExceeded("GEMINI_GENERATION_DISABLED")
        self.upstream, self.ledger, self.phase = upstream, ledger, phase
        self.call_seconds = _call_seconds(call_seconds)
        self.receipt_dir = receipt_dir or ledger.path.parent / "audio-budget-receipts"

    @property
    def ready(self) -> bool:
        return bool(self.upstream.ready)

    async def warm_up(self) -> None:
        await self.upstream.warm_up()

    async def shutdown(self) -> None:
        await self.upstream.shutdown()

    # OpenAI 합성을 실행하기 전에 요청당 한 번 예약한다. 정상 음원의 세부 사용량 영수증이 없으므로 비용 예약을 유지한다.
    async def synthesize_speech(self, *, text: str, voice: str, language: str, speed: str):
        from app.ai.providers.openai.speech import OPENAI_SPEECH_INSTRUCTIONS
        from app.core.config import settings

        if settings.OPENAI_SPEECH_MODEL != "gpt-4o-mini-tts-2025-12-15":
            raise CampaignBudgetExceeded("UNPRICED_OPENAI_SPEECH_MODEL")
        if voice not in {"marin", "cedar"} or not 0 < len(text) <= 4096:
            raise CampaignBudgetExceeded("INVALID_OPENAI_SPEECH_INPUT")
        # Speech has no documented max output-token parameter or binary usage
        # receipt. This deliberately over-reserves short learning utterances;
        # unknown/cancelled calls retain the full amount across restarts.
        input_cap = len((text + OPENAI_SPEECH_INSTRUCTIONS).encode("utf-8")) + 512
        reserve = Reservation(
            input_tokens=input_cap, tts_characters=len(text), usd=max(0.50, len(text) * 0.01)
        )

        # 요청 허용 여부와 예상 비용을 먼저 기록해야 실제 음성 호출에 앞서 중단할 수 있다.
        check_campaign_admission(self.ledger)
        attempt = self.ledger.reserve(
            "OPENAI_TTS",
            settings.OPENAI_SPEECH_MODEL,
            reserve,
            metadata={
                "phase": self.phase,
                "voice": voice,
                "language": language,
                "speed": speed,
                "sdkMaxRetries": 0,
                "responseUsageReceipt": "not available on binary speech response",
                "pricing": "input $0.60/M text tokens; output $12/M audio tokens",
                "requestSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            },
        )
        receipt_path = self.receipt_dir / f"tts-{attempt:04d}.json"
        report = {
            "attempt": attempt,
            "status": "STARTED",
            "sentOrUnknown": True,
            "requestSha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        atomic_json(receipt_path, report)
        started = time.monotonic()
        try:
            async with campaign_call_boundary(self.ledger, self.call_seconds):
                response = await self.upstream.synthesize_speech(
                    text=text, voice=voice, language=language, speed=speed
                )
        except BaseException as exc:
            status = (
                "CANCELLED"
                if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
                else "FAILED"
            )
            self.ledger.finish(
                attempt,
                status=status,
                elapsed=time.monotonic() - started,
                failure=type(exc).__name__,
            )
            report.update(status=status, partial=True, errorType=type(exc).__name__)
            atomic_json(receipt_path, report)
            raise

        # 합성 완료와 미확정 비용을 함께 남긴다. 음원 해시와 길이만 증빙에 넣는다.
        self.ledger.finish(attempt, status="COMPLETED", elapsed=time.monotonic() - started)
        report.update(
            status="COMPLETED",
            partial=False,
            usageStatus="UNKNOWN_RESERVED",
            durationSeconds=response.duration_seconds,
            audioSha256=hashlib.sha256(response.audio_bytes).hexdigest(),
        )
        atomic_json(receipt_path, report)
        return response


GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_INPUT_CAP = 8192
GEMINI_AUDIO_OUTPUT_CAP = 16384
GEMINI_SERVICE_ATTEMPTS = 3
GEMINI_NETWORK_ATTEMPTS = 2
GEMINI_INPUT_USD_PER_MILLION = 0.5
GEMINI_AUDIO_USD_PER_MILLION = 10.0


# 한 번의 QA 음성 호출 제한을 검증해 반환한다. 허용 범위를 벗어나면 ValueError를 전달한다.
def _call_seconds(value: float) -> float:
    if not 0 < value <= 90:
        raise ValueError("QA audio call timeout must be within (0, 90] seconds")
    return value


# 공급자 사용량 중 양의 정수만 받아들이고 그 외 값은 미관측으로 반환한다.
def _positive_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


# 공급자 응답의 입력·음성 토큰 수를 관측한다. 정산에 필요한 항목이 빠지면 사용량 미확정 상태를 돌려준다.
def _receipt(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage_metadata", None)
    prompt = _positive_int(getattr(usage, "prompt_token_count", None))
    candidates = _positive_int(getattr(usage, "candidates_token_count", None))
    total = _positive_int(getattr(usage, "total_token_count", None))
    thoughts = getattr(usage, "thoughts_token_count", 0) or 0
    valid = (
        prompt is not None
        and candidates is not None
        and isinstance(thoughts, int)
        and not isinstance(thoughts, bool)
        and thoughts >= 0
    )

    # 두 사용량 필드가 유효한 뒤 음성 출력은 후보 합계와 전체 차이 중 큰 값을 계산에 사용한다.
    audio = None
    if valid and prompt is not None and candidates is not None:
        audio = max(candidates + thoughts, (total - prompt) if total is not None else 0)
    return {
        "inputTokens": prompt,
        "audioOutputTokens": audio,
        "totalTokens": total,
        "usageComplete": valid,
    }


# 관측 토큰과 문자 수를 QA 예약으로 바꾼다. 음성 출력은 달러 추정에만 반영한다.
def _tts_amount(input_tokens: int, audio_output_tokens: int, characters: int) -> Reservation:
    return Reservation(
        input_tokens=input_tokens,
        output_tokens=0,
        tts_characters=characters,
        usd=(
            input_tokens * GEMINI_INPUT_USD_PER_MILLION
            + audio_output_tokens * GEMINI_AUDIO_USD_PER_MILLION
        )
        / 1_000_000,
    )


class BudgetedSpeechProvider:
    """Wrap the existing GeminiService; preserve its model/SDK/empty-audio retries."""

    # Gemini 합성의 원장, 호출 제한, 증빙 경로와 SDK 관측용 잠금을 준비한다.
    def __init__(
        self,
        upstream: Any,
        ledger: CampaignLedger,
        *,
        phase: str,
        call_seconds: float = 90,
        receipt_dir: Path | None = None,
    ) -> None:
        self.upstream, self.ledger, self.phase = upstream, ledger, phase
        self.call_seconds = _call_seconds(call_seconds)
        self.receipt_dir = receipt_dir or ledger.path.parent / "audio-budget-receipts"
        self._lock = asyncio.Lock()

    @property
    def ready(self) -> bool:
        return bool(self.upstream.ready)

    async def warm_up(self) -> None:
        await self.upstream.warm_up()

    async def shutdown(self) -> None:
        await self.upstream.shutdown()

    # Gemini 합성에서 원래 재시도 흐름을 유지하면서 SDK 사용량을 수집한다. 모든 증빙이 완전한 경우에만 예약을 정산한다.
    async def synthesize_speech(self, *, text: str, voice: str, language: str, speed: str):
        from app.core.config import settings

        if settings.GEMINI_MODEL_TTS != GEMINI_TTS_MODEL:
            raise CampaignBudgetExceeded("UNPRICED_TTS_MODEL")
        multiplier = GEMINI_SERVICE_ATTEMPTS * GEMINI_NETWORK_ATTEMPTS
        reservation = _tts_amount(
            GEMINI_INPUT_CAP * multiplier,
            GEMINI_AUDIO_OUTPUT_CAP * multiplier,
            len(text) * multiplier,
        )
        check_campaign_admission(self.ledger)

        # SDK 관측은 같은 객체에서 한 요청씩 설치한다. 대기 중 기한이 지날 수 있어 잠금을 잡은 뒤 다시 검사한다.
        async with self._lock:
            check_campaign_admission(self.ledger)
            # Local client construction is lazy but makes no network request.
            models = self.upstream.client.aio.models
            api_client = getattr(models, "_api_client", None)
            http_options = getattr(api_client, "_http_options", None)
            if http_options is None or not hasattr(http_options, "retry_options"):
                raise CampaignBudgetExceeded("UNINSPECTABLE_GEMINI_RETRY_POLICY")
            if http_options.retry_options is not None:
                raise CampaignBudgetExceeded("UNPRICED_GEMINI_RETRY_POLICY")
            original = models.generate_content
            attempt = self.ledger.reserve(
                "GEMINI_TTS",
                GEMINI_TTS_MODEL,
                reservation,
                metadata={
                    "phase": self.phase,
                    "serviceAttemptCap": GEMINI_SERVICE_ATTEMPTS,
                    "networkAttemptMultiplier": GEMINI_NETWORK_ATTEMPTS,
                    "audioOutputTokenReservation": GEMINI_AUDIO_OUTPUT_CAP * multiplier,
                    "audioOutputExcludedFromTextOutputCap": True,
                    "ttsCharacterAccounting": "physical-attempt conservative multiplier",
                    "requestSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                },
            )
            receipt_path = self.receipt_dir / f"tts-{attempt:04d}.json"
            report: dict[str, Any] = {"attempt": attempt, "status": "STARTED", "receipts": []}
            atomic_json(receipt_path, report)

            # 실제 SDK 진입 직전에 시험 증빙을 쓰고 원래 호출에 위임한다. 시도별 사용량 또는 실패 상태를 저장한다.
            async def capture(*args, **kwargs):
                if len(report["receipts"]) >= GEMINI_SERVICE_ATTEMPTS:
                    raise CampaignBudgetExceeded("GEMINI_SERVICE_ATTEMPT_BOUND_CHANGED")
                entry: dict[str, Any] = {
                    "sequence": len(report["receipts"]) + 1,
                    "status": "STARTED",
                }
                report["receipts"].append(entry)
                atomic_json(receipt_path, report)
                try:
                    response = await original(*args, **kwargs)
                    entry.update(status="COMPLETED", **_receipt(response))
                    return response
                except BaseException as exc:
                    entry.update(
                        status="INTERRUPTED"
                        if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
                        else "FAILED",
                        errorType=type(exc).__name__,
                    )
                    raise
                finally:
                    atomic_json(receipt_path, report)

            # SDK 가로채기는 합성 중에만 활성화한다. 컨텍스트 종료 시 원래 메서드가 복구된다.
            started = time.monotonic()
            try:
                with patch.object(models, "generate_content", new=capture):
                    async with campaign_call_boundary(self.ledger, self.call_seconds):
                        response = await self.upstream.synthesize_speech(
                            text=text, voice=voice, language=language, speed=speed
                        )
            except BaseException as exc:
                status = (
                    "CANCELLED"
                    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
                    else "FAILED"
                )
                self.ledger.finish(
                    attempt,
                    status=status,
                    elapsed=time.monotonic() - started,
                    failure=type(exc).__name__,
                )
                report.update(status=status, partial=True, errorType=type(exc).__name__)
                atomic_json(receipt_path, report)
                raise

            # 합성 성공 뒤 모든 시도의 증빙이 완전한지 확인한다. 하나라도 누락되면 이미 저장한 예약을 유지한다.
            receipts = report["receipts"]
            charge = None
            if receipts and all(item.get("usageComplete") for item in receipts):
                charge = _tts_amount(
                    sum(item["inputTokens"] for item in receipts) * GEMINI_NETWORK_ATTEMPTS,
                    sum(item["audioOutputTokens"] for item in receipts) * GEMINI_NETWORK_ATTEMPTS,
                    len(text) * len(receipts) * GEMINI_NETWORK_ATTEMPTS,
                )
            self.ledger.finish(
                attempt, status="COMPLETED", elapsed=time.monotonic() - started, accounted=charge
            )
            report.update(
                status="COMPLETED",
                partial=False,
                usageStatus="OBSERVED_CONSERVATIVE" if charge else "UNKNOWN_RESERVED",
                networkMultiplier=GEMINI_NETWORK_ATTEMPTS,
            )
            atomic_json(receipt_path, report)
            return response


# 정규화된 WAV 헤더에서 실제 프레임 수와 표본율로 길이를 계산한다.
def _wav_seconds(audio: bytes) -> float:
    with wave.open(io.BytesIO(audio), "rb") as reader:
        if reader.getframerate() <= 0:
            raise ValueError("Invalid normalized WAV sample rate")
        return reader.getnframes() / reader.getframerate()


class BudgetedSttProvider:
    """Local STT uses no dollar charge; reserve the existing possible VAD fallback."""

    # 로컬 STT 모델, 기한, VAD 대체를 포함한 허용 추론 횟수를 정한다. 지원 범위 밖이면 초기화에서 거절한다.
    def __init__(
        self,
        upstream: Any,
        ledger: CampaignLedger,
        *,
        phase: str,
        model: str = "base",
        call_seconds: float = 90,
        inference_multiplier: int = 2,
    ) -> None:
        self.upstream, self.ledger, self.phase, self.model = upstream, ledger, phase, model
        self.call_seconds = _call_seconds(call_seconds)
        if inference_multiplier not in {1, 2}:
            raise ValueError("Unknown STT provider inference bound")
        self.inference_multiplier = inference_multiplier

    # 실제 WAV 길이를 바탕으로 로컬 추론 시간을 예약한 뒤 언어와 힌트를 넘긴다. 실패·취소는 원장에 기록해 전달한다.
    async def transcribe(self, wav_bytes: bytes, *, language: str, phrase_hints=None):
        duration = _wav_seconds(wav_bytes)
        reserve = Reservation(stt_seconds=duration * self.inference_multiplier)
        check_campaign_admission(self.ledger)
        attempt = self.ledger.reserve(
            "LOCAL_STT",
            self.model,
            reserve,
            metadata={
                "phase": self.phase,
                "audioSeconds": duration,
                "vadFallbackMultiplier": self.inference_multiplier,
                "audioSha256": hashlib.sha256(wav_bytes).hexdigest(),
                "paidApi": False,
                "nativeThreadCancellation": (
                    "Coroutine timeout does not preempt an already running native inference."
                ),
            },
        )

        # 원장이 저장된 이후에만 추론에 들어간다. 태스크 취소와 실제 native 처리 종료의 경계는 원장에도 남긴다.
        started = time.monotonic()
        try:
            async with campaign_call_boundary(self.ledger, self.call_seconds):
                response = await self.upstream.transcribe(
                    wav_bytes, language=language, phrase_hints=phrase_hints
                )
        except BaseException as exc:
            self.ledger.finish(
                attempt,
                status="CANCELLED"
                if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
                else "FAILED",
                elapsed=time.monotonic() - started,
                failure=type(exc).__name__,
            )
            raise
        self.ledger.finish(
            attempt, status="COMPLETED", elapsed=time.monotonic() - started, accounted=reserve
        )
        return response


# 현재 공유 STT 모델의 로컬 경로와 필수 파일 준비 상태를 보고한다. 모델을 로드하거나 다운로드하지 않는다.
def inspect_local_stt_cache() -> dict[str, Any]:
    """Check the shared DI runtime, not standalone Speaking/Listening defaults."""
    from app.features.speech_to_text import FasterWhisperRuntime

    # This constructor resolves settings only: no model load, worker, or network.
    runtime = FasterWhisperRuntime()
    report: dict[str, Any] = {
        "runtimePolicySource": "app/api/dependencies.py:_speech_runtime=FasterWhisperRuntime()",
        "configuredModel": runtime.model_name,
        "modelRevision": runtime.model_revision,
        "modelVersion": runtime.model_version,
        "device": runtime.device,
        "computeType": runtime.compute_type,
        "cpuThreads": runtime.cpu_threads,
        "numWorkers": runtime.num_workers,
        "maxConcurrency": runtime.max_concurrency,
        "queueCapacity": runtime.queue_capacity,
        "warmUpInference": runtime.run_warm_up_inference,
        "ready": False,
        "downloadRequired": False,
    }

    # 설정이 경로를 지정했으면 그대로 검사하고 모델 이름을 사용했으면 로컬 캐시에서만 찾는다.
    try:
        from faster_whisper.utils import download_model

        configured = Path(runtime.model_name)
        model_path = (
            configured
            if configured.is_dir()
            else Path(
                download_model(
                    runtime.model_name,
                    revision=runtime.model_revision,
                    local_files_only=True,
                )
            )
        )
        required = ["model.bin", "config.json", "tokenizer.json"]
        missing = [name for name in required if not (model_path / name).is_file()]
        if not list(model_path.glob("vocabulary.*")):
            missing.append("vocabulary.*")
        report.update(
            modelPath=str(model_path.resolve()),
            missingFiles=missing,
            cacheAvailable=not missing,
            downloadRequired=bool(missing),
        )
    except Exception as exc:
        report.update(
            cacheAvailable=False,
            errorType=type(exc).__name__,
            downloadRequired=type(exc).__name__ in {"LocalEntryNotFoundError", "FileNotFoundError"},
        )
    return report

from __future__ import annotations

import asyncio
import io
import json
import wave
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import httpx2 as httpx
import pytest
import pytest_asyncio
from openai import AsyncOpenAI

from app.core.config import Settings, settings
from app.features.voice_translation.errors import VoicePipelineException
from app.features.voice_translation.hosted_stt import OpenAIWhisperVoiceSttProvider
from app.features.voice_translation.language import LanguageStateManager
from app.schemas.voice_translation import VoiceErrorCode

PCM = b"\x01\x00" * 1600


# 메모리 전송을 사용하는 SDK 클라이언트의 등록 목록을 제공한다. 테스트가 끝나면 등록된 클라이언트를 닫는다.
@pytest_asyncio.fixture
async def clients() -> AsyncIterator[list[AsyncOpenAI]]:
    # 준비 / 정리: 합성 키와 메모리 HTTP transport만 사용한다.
    created: list[AsyncOpenAI] = []
    yield created
    for client in created:
        await client.close()


# 합성 키와 주입한 HTTP 응답을 쓰는 SDK를 등록하고, 지정한 동시성의 외부 STT 어댑터를 반환한다.
def provider_for(
    clients: list[AsyncOpenAI],
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
    *,
    max_concurrency: int = 4,
) -> OpenAIWhisperVoiceSttProvider:
    client = AsyncOpenAI(
        api_key="synthetic-test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=2,
    )
    clients.append(client)
    return OpenAIWhisperVoiceSttProvider(client=client, max_concurrency=max_concurrency)


# 고정 자막·언어·길이와 지정한 무발화 확률로 정상적인 상세 STT 응답을 구성한다.
def transcript(language: str = "english", probability: float = 0.1) -> dict[str, Any]:
    return {
        "text": "Synthetic spoken sentence.",
        "language": language,
        "duration": 0.1,
        "segments": [
            {
                "id": 0,
                "seek": 0,
                "start": 0,
                "end": 0.1,
                "text": "Synthetic spoken sentence.",
                "tokens": [1],
                "temperature": 0,
                "avg_logprob": -0.1,
                "compression_ratio": 1,
                "no_speech_prob": probability,
            }
        ],
    }


# 자동 언어 잠금 기준과 선택적 수동 언어를 사용하는 초기 상태를 반환한다.
def language_state(*, manual: str | None = None) -> LanguageStateManager:
    return LanguageStateManager(
        lock_confidence=0.8,
        switch_confidence=0.85,
        switch_consecutive_count=3,
        manual_language=manual,
    )


# 16kHz PCM 업로드와 언어·문맥 힌트 생략을 확인한다. 감지 언어의 수치 신뢰도는 만들어내지 않으며 지원 언어를 별도로 신뢰한다.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_language,expected", [("english", "en"), ("korean", "ko"), ("japanese", "ja")]
)
async def test_detected_language_has_no_invented_confidence_or_forced_language(
    clients: list[AsyncOpenAI], provider_language: str, expected: str
):
    # 준비: 응답 언어는 공급자가 독립적으로 감지한 값이다.
    captured: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.content)
        return httpx.Response(200, json=transcript(provider_language))

    provider = provider_for(clients, handler)

    # 실행: 수동 언어/이전 문맥 인자를 줘도 외부 요청에는 강제로 넣지 않는다.
    result = await provider.transcribe_pcm(
        PCM, language="ko", is_final=True, initial_prompt="must not bias language"
    )
    state = language_state()
    observation = state.observe(
        result.language, result.language_confidence, trusted_language=result.trusted_language
    )

    # 검증: 외부 호출은 하나이며 원본 PCM이 16kHz mono WAV로만 포장된다.
    assert len(captured) == 1
    request_body = captured[0]
    assert b'name="language"' not in request_body
    assert b'name="prompt"' not in request_body
    assert b"whisper-1" in request_body
    assert b"verbose_json" in request_body
    wav_start = request_body.index(b"RIFF")
    with wave.open(io.BytesIO(request_body[wav_start:]), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        assert wav.readframes(wav.getnframes()) == PCM

    # WAV 바이트가 원본과 일치함을 먼저 확인하고, 별도로 언어 판정이 신뢰도 숫자를 만들지 않는지 대조한다.
    assert result.language == expected
    assert result.language_confidence is None
    assert result.trusted_language
    assert observation.locked_language is None
    assert (
        state.resolve_translation_source(
            detected_language=result.language,
            confidence=None,
            trusted_language=result.trusted_language,
        )
        == expected
    )


# 이미 잠근 언어가 있어도 공급자가 비지원 언어를 반환하면 예전 언어로 대체하지 않고 거부하는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["fr", "french", "arbitrary unsupported language"])
async def test_unsupported_language_still_rejects_after_previous_lock(
    clients: list[AsyncOpenAI], language: str
):
    # 준비: 이전 영어 잠금이 있는 상태에 비지원 언어를 반환한다.
    provider = provider_for(clients, lambda _: httpx.Response(200, json=transcript(language)))
    state = language_state()
    state.observe("en", 0.99)

    # 실행
    result = await provider.transcribe_pcm(PCM, language=None, is_final=True)

    # 검증: 이전 영어 잠금으로 덮어쓰지 않는다.
    assert not result.trusted_language
    with pytest.raises(VoicePipelineException) as error:
        state.observe(result.language, None, trusted_language=result.trusted_language)
    assert error.value.code == VoiceErrorCode.UNSUPPORTED_LANGUAGE


# 신뢰 표시가 있는 감지 언어와 수동 선택이 다르면 거부하고, 신뢰 표시가 없는 수치 미제공 입력도 보류하는지 확인한다.
@pytest.mark.parametrize("manual,detected", [("ko", "en"), ("ja", "ko"), ("en", "ja")])
def test_manual_language_filter_preserves_mismatch_without_numeric_confidence(
    manual: str, detected: str
):
    # 준비
    state = language_state(manual=manual)

    # 실행 / 검증: 공급자 감지는 수동 선택 일치 여부를 검사하며 잘못된 언어는 거절한다.
    with pytest.raises(VoicePipelineException) as error:
        state.observe(detected, None, trusted_language=True)
    assert error.value.code == VoiceErrorCode.LANGUAGE_MISMATCH
    assert (
        state.resolve_translation_source(
            detected_language=manual, confidence=None, trusted_language=True
        )
        == manual
    )
    with pytest.raises(VoicePipelineException) as error:
        state.resolve_translation_source(detected_language=manual, confidence=None)
    assert error.value.code == VoiceErrorCode.LANGUAGE_UNDETERMINED


# 구간의 평균 무발화 확률이 높으면 응답의 자막과 언어의 신뢰 표시를 제거하는지 확인한다.
@pytest.mark.asyncio
async def test_mean_no_speech_probability_suppresses_text_and_language_trust(
    clients: list[AsyncOpenAI],
):
    # 준비: 여러 구간의 평균 확률이 무음 기준에 도달한다.
    payload = transcript(probability=0.9)
    payload["segments"].append({**payload["segments"][0], "no_speech_prob": 0.7})
    provider = provider_for(clients, lambda _: httpx.Response(200, json=payload))

    # 실행
    result = await provider.transcribe_pcm(PCM, language=None, is_final=True)

    # 검증
    assert result.text == ""
    assert result.no_speech_probability == pytest.approx(0.8)
    assert not result.trusted_language


# 겉보기에는 성공한 모델 응답이라도 구간·확률·언어·원문이 유효하지 않으면 재시도 불가 STT 오류로 처리하는지 확인한다.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformation",
    [
        "missing_segments",
        "empty_segments",
        "missing_probability",
        "invalid_probability",
        "invalid_language",
        "invalid_text",
        "empty_segment_text",
    ],
)
async def test_malformed_response_fails_without_trusting_language(
    clients: list[AsyncOpenAI], malformation: str
):
    # 준비: 겉으로는 문자열이 있지만 발화/언어 증거가 잘못된 공급자 응답이다.
    payload = transcript()
    if malformation == "missing_segments":
        payload.pop("segments")
    elif malformation == "empty_segments":
        payload["segments"] = []
    elif malformation == "missing_probability":
        payload["segments"][0].pop("no_speech_prob")
    elif malformation == "invalid_probability":
        payload["segments"][0]["no_speech_prob"] = 1.1
    elif malformation == "invalid_language":
        payload["language"] = None
    elif malformation == "invalid_text":
        payload["text"] = 123
    else:
        payload["segments"][0]["text"] = " "
    provider = provider_for(clients, lambda _: httpx.Response(200, json=payload))

    # 실행 / 검증
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(PCM, language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.STT_FAILED
    assert not error.value.retryable


# 부분 추론과 디지털 무음은 외부 모델로 전송하지 않고 비어 있는 결과를 반환하는지 확인한다.
@pytest.mark.asyncio
async def test_partial_and_digital_silence_never_upload_audio(clients: list[AsyncOpenAI]):
    # 준비: 업로드가 실행되면 테스트를 실패시킨다.
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Unexpected external transcription")

    provider = provider_for(clients, handler)

    # 실행 / 검증
    partial = await provider.transcribe_pcm(PCM, language=None, is_final=False)
    silence = await provider.transcribe_pcm(bytes(3200), language=None, is_final=True)
    assert partial.text == silence.text == ""
    assert not provider.supports_partial


# 활성 HTTP와 자리 대기에 같은 전체 제한을 적용한 뒤 취소된 자리에 새 요청을 받을 수 있는지 확인한다.
@pytest.mark.asyncio
async def test_deadline_includes_slot_wait_and_releases_request_capacity(
    clients: list[AsyncOpenAI], monkeypatch: pytest.MonkeyPatch
):
    # 준비: HTTP가 멈추면 호출과 자리 대기 모두 같은 짧은 기한을 적용한다.
    monkeypatch.setattr(settings, "AI_VOICE_STT_FINAL_TIMEOUT_SECONDS", 0.05)
    release = asyncio.Event()
    calls = 0

    # HTTP 호출 수를 기록한 다음 해제 신호를 기다린다. 해제가 없으면 호출이 지연되는 상태를 재현한다.
    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await release.wait()
        return httpx.Response(200, json=transcript())

    provider = provider_for(clients, handler, max_concurrency=1)

    # 실행
    results = await asyncio.gather(
        provider.transcribe_pcm(PCM, language=None, is_final=True),
        provider.transcribe_pcm(PCM, language=None, is_final=True),
        return_exceptions=True,
    )

    # 검증: 둘 다 timeout이며 취소가 끝나면 후속 요청을 받을 수 있다.
    assert all(
        isinstance(result, VoicePipelineException) and result.code == VoiceErrorCode.STT_TIMEOUT
        for result in results
    )
    assert calls <= 2

    # 두 요청의 기한이 끝난 뒤 보류를 풀고 새 요청을 보내 슬롯 반납을 확인한다.
    release.set()
    recovered = await provider.transcribe_pcm(PCM, language=None, is_final=True)
    assert recovered.text


# SDK 기본 재시도가 설정돼 있어도 HTTP 시간 초과를 한 번만 실행하고 STT 타임아웃으로 반환하는지 확인한다.
@pytest.mark.asyncio
async def test_sdk_timeout_has_no_retry_or_local_fallback(clients: list[AsyncOpenAI]):
    # 준비: 주입한 SDK 기본 재시도가 켜져 있어도 공급자 요청은 재시도하지 않는다.
    calls = 0

    # 가짜 읽기 타임아웃 직전에 호출 수를 기록한다. SDK가 같은 요청을 추가 실행했는지 검사할 수 있다.
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    provider = provider_for(clients, handler)

    # 실행 / 검증
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(PCM, language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.STT_TIMEOUT
    assert calls == 1


# 외부 요청 다섯 건을 한꺼번에 받았을 때 네 건만 먼저 진입하고, 자리가 생기면 마지막 요청까지 처리하는지 확인한다.
@pytest.mark.asyncio
async def test_hosted_http_concurrency_is_bounded_at_four(clients: list[AsyncOpenAI]):
    # 준비: 다섯 요청을 동시에 보내 실제 HTTP 동시 실행 수를 관찰한다.
    release = asyncio.Event()
    four_started = asyncio.Event()
    active = 0
    peak = 0
    calls = 0

    # 활성 요청이 네 건까지 들어오면 테스트에 알린다. 떠나는 호출은 finally에서 집계에 반영한다.
    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal active, peak, calls
        active += 1
        peak = max(peak, active)
        calls += 1
        if active == 4:
            four_started.set()
        try:
            await release.wait()
            return httpx.Response(200, json=transcript())
        finally:
            active -= 1

    provider = provider_for(clients, handler)
    tasks = [
        asyncio.create_task(provider.transcribe_pcm(PCM, language=None, is_final=True))
        for _ in range(5)
    ]
    try:
        # 실행 / 검증: 네 요청만 외부에 도달하며 이후 요청은 자리가 나면 처리한다.
        await asyncio.wait_for(four_started.wait(), 1)
        assert peak == calls == 4

        # 동시에 진입한 네 건을 확인한 뒤 응답을 풀어 기다리던 다섯 번째 건이 실행되는지 확인한다.
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), 1)
        assert len(results) == 5
        assert calls == 5
        assert peak == 4
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


# 설정을 명시하지 않으면 기존 로컬 STT를 선택하고 외부 키가 없으면 준비되지 않으며 한도 초과 설정은 거부하는지 확인한다.
def test_external_provider_is_opt_in_and_missing_key_is_not_ready():
    # 준비 / 실행: 로컬 설정 파일을 읽지 않고 기본값 자체를 확인한다.
    configuration = Settings.model_construct()
    provider = OpenAIWhisperVoiceSttProvider(api_key="")

    # 검증
    assert configuration.AI_VOICE_STT_PROVIDER == "faster-whisper"
    assert not provider.ready
    with pytest.raises(ValueError):
        OpenAIWhisperVoiceSttProvider(api_key="", max_concurrency=5)


# 공급자 500 응답을 한 번만 받고 사용자에게 보이는 오류에 원본 응답이 들어가지 않는지 확인한다.
@pytest.mark.asyncio
async def test_provider_http_failure_is_redacted_and_not_retried(clients: list[AsyncOpenAI]):
    # 준비: 공급자 응답 원문을 사용자 오류에 포함하지 않는다.
    calls = 0

    # 비공개 내용이 든 가짜 500 응답을 반환하고 공급자 호출 수를 기록한다.
    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, content=json.dumps({"error": "private provider detail"}))

    provider = provider_for(clients, handler)

    # 실행 / 검증
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(PCM, language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.STT_FAILED
    assert "private provider detail" not in error.value.public_message
    assert calls == 1


# 어댑터를 닫으면 새 요청을 거부하고, 직접 만든 SDK만 닫으며 주입받은 SDK의 수명은 호출자가 관리하는지 확인한다.
@pytest.mark.asyncio
async def test_shutdown_closes_owned_client_and_preserves_borrowed_client(
    clients: list[AsyncOpenAI],
):
    # 준비: 앱 생성 SDK와 외부에서 주입받은 SDK의 소유권을 구분한다.
    owned = OpenAIWhisperVoiceSttProvider(api_key="synthetic-test-key")
    borrowed = provider_for(clients, lambda _: httpx.Response(200, json=transcript()))
    assert owned.ready and borrowed.ready

    # 실행
    await owned.shutdown()
    await borrowed.shutdown()

    # 검증: 양쪽 모두 새 요청을 거절하지만 외부 주입 SDK는 호출자가 닫는다.
    assert not owned.ready and not borrowed.ready
    assert owned._client is not None and owned._client.is_closed()
    assert not clients[-1].is_closed()

    # 주입된 SDK를 보존하더라도 닫힌 어댑터를 통한 후속 전사는 거부해야 한다.
    with pytest.raises(VoicePipelineException) as error:
        await borrowed.transcribe_pcm(PCM, language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.MODEL_NOT_READY


# 전체가 0이어도 16비트 샘플이 완전하지 않으면 무음 처리로 우회하지 않고 업로드 전에 거부하는지 확인한다.
@pytest.mark.asyncio
async def test_malformed_pcm_never_uploads_even_when_all_bytes_are_zero(
    clients: list[AsyncOpenAI],
):
    # 준비
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("Invalid PCM was uploaded")

    provider = provider_for(clients, handler)

    # 실행 / 검증: 16bit 샘플의 일부만 들어온 무음은 유효한 입력으로 취급하지 않는다.
    with pytest.raises(VoicePipelineException) as error:
        await provider.transcribe_pcm(b"\x00", language=None, is_final=True)
    assert error.value.code == VoiceErrorCode.INVALID_AUDIO_FRAME


# 공급자 신뢰 표시가 있어도 실제 수치가 낮으면 언어를 확정하지 않는지 확인한다.
def test_trusted_provider_flag_does_not_override_an_actual_low_confidence_score():
    # 준비
    state = language_state(manual="ko")

    # 실행 / 검증: 신뢰도 없는 공급자를 위한 표시가 실제 낮은 점수를 우회하지 않는다.
    with pytest.raises(VoicePipelineException) as error:
        state.observe("ko", 0.1, trusted_language=True)
    assert error.value.code == VoiceErrorCode.LANGUAGE_UNDETERMINED

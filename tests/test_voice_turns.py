"""실시간 음성의 쉼, 발화 소유권과 확정 순서를 검증한다."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.features.voice_translation.audio import (
    PcmFrame,
    VadPartial,
    VadUtterance,
    VoiceActivityDetector,
)
from app.features.voice_translation.speech_detector import PassThroughSpeechEvidenceGuard
from app.features.voice_translation.stream import (
    VoiceChannelStreamContext,
    _preserves_transcript_coverage,
)
from app.features.voice_translation.stt import VoiceSttResult
from app.features.voice_translation.translation import VoiceTranslationService
from app.schemas.voice_translation import VoiceStreamOpen
from tests.test_voice_realtime_preview import PCM, FakeTranslation, cleanup, make_job
from tests.test_voice_stt_prefetch import finish
from tests.test_voice_translation import FakeTranslationProvider, pcm_frame, stream_open_payload


@pytest.mark.asyncio
@pytest.mark.parametrize("closed", [False, True])
async def test_live_waits_for_completion_or_retries_a_closed_stream(closed: bool) -> None:
    """진행 중인 연결은 확정 기한까지 유지하고, 끝난 연결만 같은 공급자로 재인식한다."""
    from types import SimpleNamespace

    from app.core.config import settings

    # 준비. 기존의 절반 시간 제한에서만 완료 직전의 원문을 놓치는 연결을 모사한다.
    async def final_source(timeout: float) -> str:
        """실제 대기 없이 확정 결과에 필요한 시간과 요청 기한을 대조한다."""
        if closed or timeout < settings.AI_VOICE_STT_FINAL_TIMEOUT_SECONDS * 0.75:
            return ""
        return "Do not send it."

    stt = AsyncMock(ready=True, model_version="live")
    stt.transcribe_pcm.return_value = VoiceSttResult("Retry.", "en", None, None, "test", "live")
    context = VoiceChannelStreamContext(
        VoiceStreamOpen.model_validate(stream_open_payload(processingMode="LIVE")),
        stt_provider=stt,
        speech_evidence_guard=PassThroughSpeechEvidenceGuard(),
        translation_service=VoiceTranslationService(FakeTranslationProvider()),
    )
    preview = SimpleNamespace(final_source=final_source, cancel=lambda: None)
    context._preview_jobs["one"] = preview

    # 실행
    job = SimpleNamespace(identity=SimpleNamespace(key="one"))
    result = await context._primary_transcript(job, PCM)

    # 검증. 늦게 완료된 부정문을 보존하고 반복 전송하지 않는다.
    assert result.text == ("Retry." if closed else "Do not send it.")
    assert stt.transcribe_pcm.await_count == int(closed)


def detector(*, phrases: bool = True) -> VoiceActivityDetector:
    """쉼 처리 이외의 발화 설정은 같게 둔다."""
    return VoiceActivityDetector(
        endpointing_silence_ms=300,
        minimum_utterance_ms=250,
        maximum_utterance_ms=10_000,
        start_evidence_ms=40,
        partial_interval_ms=200,
        pre_roll_ms=100,
        post_roll_ms=100,
        force_split_overlap_ms=100,
        prefer_phrase_boundaries=phrases,
    )


def feed(vad: VoiceActivityDetector, pattern: str) -> list[VadUtterance]:
    """100ms 단위의 발화와 무음을 순서대로 보내고 확정된 발화만 수집한다."""
    turns = []
    for token in pattern:
        voiced = token == "v"
        value = 4000 if voiced else 0
        result = vad.process(PcmFrame(pcm_frame(value), 100, value / 32768, 0.2, 0, voiced))
        if result.utterance:
            turns.append(result.utterance)
    return turns


def test_breath_is_preserved_without_trimming_next_clause():
    """중간의 400ms 쉼과 뒷부분 음성은 하나의 발화가 되고 끝 무음만 잘린다."""
    # 준비
    pattern = "vvvv----vvvvvv------"

    # 실행
    prior = feed(detector(phrases=False), pattern)
    turns = feed(detector(), pattern)

    # 검증
    assert len(prior) == 2
    assert len(turns) == 1
    assert turns[0].speech_duration_ms == 1400
    assert turns[0].pcm_bytes == (
        pcm_frame(4000) * 4 + pcm_frame(0) * 4 + pcm_frame(4000) * 6 + pcm_frame(0)
    )


@pytest.mark.parametrize("hint_ms,expected", [(700, 1), (400, 0), (800, 0)])
def test_only_current_punctuation_can_shorten_pause(hint_ms: int, expected: int):
    """현재 발화 이전이나 아직 보내지 않은 구간의 문장 끝은 무시한다."""
    # 준비
    vad = detector()
    feed(vad, "vvvvvvv")

    # 실행
    vad.observe_sentence_end(through_ms=hint_ms, complete=True)
    turns = feed(vad, "---")

    # 검증
    assert len(turns) == expected
    assert len(turns) + len(feed(vad, "---")) == 1


def test_speech_after_punctuation_invalidates_the_earlier_hint():
    """자막의 마침표 뒤로 발화가 더 들어왔을 때 새 쉼까지 합친다."""
    # 준비
    vad = detector()
    feed(vad, "vvvv")
    vad.observe_sentence_end(through_ms=400, complete=True)

    # 실행
    turns = feed(vad, "vvv---vv------")

    # 검증
    assert len(turns) == 1
    assert vad.flush().utterance is None


def test_background_after_loud_speech_closes_only_one_turn() -> None:
    """발화 뒤 일정한 바닥 소리는 쉼으로 처리하고 다음 목소리가 들리면 즉시 다시 연다."""
    # 준비: 무음 임계값보다 큰 소음은 음성 후보로 들어온다.
    vad = detector()
    background = PcmFrame(pcm_frame(33), 100, 0.001, 0.004, 0, True)
    feed(vad, "vvvvvv")

    # 실행: 2초 지속된 소음과 뒤따르는 새 발화를 수집한다.
    results = [vad.process(background) for _ in range(20)]
    next_turn = feed(vad, "vvvvvv------")

    # 검증: 약한 말끝도 보존하고 잡음만으로 재시작하지 않는다.
    turns = [item.utterance for item in results if item.utterance]
    assert len(turns) == 1 and len(turns[0].pcm_bytes) == 12 * 3200
    assert not any(item.speech_started_at_offset_ms is not None for item in results)
    assert len(next_turn) == 1 and next_turn[0].started_at_offset_ms == 2600


def test_quiet_start_and_varying_soft_speech_are_not_background() -> None:
    """작은 소리만 있는 구간과 크기가 변하는 말끝을 바닥 소리로 제거하지 않는다."""
    # 준비
    vad = detector()
    quiet = PcmFrame(pcm_frame(33), 100, 0.001, 0.003, 0, True)
    soft = PcmFrame(pcm_frame(66), 100, 0.002, 0.006, 0, True)

    # 실행
    start = [vad.process(quiet) for _ in range(12)]
    feed(vad, "vvvvvv")
    tail = [vad.process(frame) for frame in (quiet, soft) * 5]

    # 검증
    assert not any(item.utterance for item in start + tail)
    assert vad.flush().utterance is not None


def test_pause_near_limit_prevents_overlap_but_unbroken_speech_is_bounded():
    """긴 문장은 끝에 가까운 쉼에서 마치고 쉼이 없을 때만 한도에서 강제 분할한다."""
    # 준비
    vad = detector()

    # 실행
    natural = feed(vad, "v" * 90 + "--")
    continuous = feed(vad, "v" * 100)

    # 검증
    assert len(natural) == 1 and not natural[0].forced_split
    assert len(continuous) == 1 and continuous[0].forced_split
    assert continuous[0].started_at_offset_ms == 9200


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("Do not send the report.", "Do send the report."),
        ("오늘은 보내지 마세요.", "오늘은 보내 주세요."),
        ("明日は送りません。", "明日は送ります。"),
    ],
)
def test_supplement_cannot_erase_negation(source: str, candidate: str) -> None:
    """자동 보완 후보가 비슷한 분량이더라도 부정 표현을 잃으면 거절한다."""
    assert not _preserves_transcript_coverage(source, candidate)


@pytest.mark.asyncio
async def test_late_translation_does_not_move_an_old_sentence_end() -> None:
    """후속 음성까지 보낸 뒤 도착한 번역은 원문이 들어온 시점의 음성 범위를 유지한다."""
    # 준비
    translation = FakeTranslation()
    translation.release.clear()
    job, _, _, _, updates = make_job(translation=translation)
    try:
        # 실행: 새 PCM은 도착하지만 새 원문은 아직 없는 상태에서 번역 응답을 받는다.
        async with asyncio.timeout(2):
            await translation.started.get()
            job.offer(VadPartial(PCM * 22, 0, 2200))
            while job._ended_at != 2200:
                await asyncio.sleep(0)
            translation.release.set()
            while not updates[-1].translated_text:
                await asyncio.sleep(0)

        # 검증
        assert updates[-1].ended_at_offset_ms == updates[0].ended_at_offset_ms == 1800
    finally:
        await cleanup(job)


@pytest.mark.asyncio
async def test_live_prepares_one_ahead_while_first_recognition_is_pending():
    """첫 인식이 막혀도 다음 한 건만 미리 처리하고 대화 순서대로 한 번씩 확정한다."""
    # 준비: 첫 인식을 멈추고 다음 요청의 진입 시점을 관찰한다.
    release = asyncio.Event()
    second = asyncio.Event()
    calls = []

    async def recognize(pcm: bytes, **kwargs) -> VoiceSttResult:
        """발화 순번을 고정해 완료 순서가 바뀌어도 원문을 구별한다."""
        number = len(calls) + 1
        calls.append(number)
        if number == 1:
            await release.wait()
        elif number == 2:
            second.set()

        return VoiceSttResult(f"Speech {number}.", "en", 0.99, None, "test", "test")

    stt = AsyncMock(ready=True, supports_stt_prefetch=True, model_version="test")
    stt.transcribe_pcm.side_effect = recognize
    context = VoiceChannelStreamContext(
        VoiceStreamOpen.model_validate(stream_open_payload(processingMode="LIVE")),
        stt_provider=stt,
        speech_evidence_guard=PassThroughSpeechEvidenceGuard(),
        translation_service=VoiceTranslationService(FakeTranslationProvider()),
    )
    await context.start()
    try:
        # 실행: 각 발화의 쉼까지 입력한 다음 첫 인식을 해제한다.
        for _ in range(3):
            for value in [4000] * 5 + [0] * 6:
                await context.feed_audio(pcm_frame(value))
                await asyncio.sleep(0)
        await asyncio.wait_for(second.wait(), 1)
        assert calls == [1, 2]
        release.set()
        events = await finish(context)

        # 검증: 앞 발화 처리 중 먼저 끝난 결과도 뒤에서 확정된다.
        completed = [e.source_text for e in events if e.type == "VOICE_PIPELINE_COMPLETED"]
        assert completed == ["Speech 1.", "Speech 2.", "Speech 3."]
        assert calls == [1, 2, 3]
    finally:
        release.set()
        await context.abort()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_quiet_supplement_runs_once_and_keeps_the_original_on_conflict(failure: bool):
    """작은 음성의 보완은 주 인식과 겹쳐 동작하며 실패하거나 부정이 뒤집혀도 원문을 지킨다."""
    # 준비: 보완 요청이 들어와야 주 인식이 끝나도록 하여 직렬 호출 퇴행을 확인한다.
    entered = asyncio.Event()
    original = "Do not send the report."

    async def primary(pcm: bytes, **kwargs) -> VoiceSttResult:
        """보완 요청의 시작을 확인한 뒤에만 원문을 반환한다."""
        await asyncio.wait_for(entered.wait(), 1)
        return VoiceSttResult(original, "en", 0.99, None, "fake", "live")

    async def supplement(pcm: bytes, **kwargs) -> VoiceSttResult:
        """오류 또는 부정이 빠진 후보를 반환한다."""
        entered.set()
        if failure:
            raise RuntimeError("provider unavailable")
        return VoiceSttResult("Do send the report.", "en", 0.99, None, "fake", "file")

    stt = AsyncMock(ready=True, model_version="live", supports_stt_prefetch=True)
    stt.transcribe_pcm.side_effect = primary
    check = AsyncMock(ready=True, model_version="file")
    check.transcribe_pcm.side_effect = supplement
    context = VoiceChannelStreamContext(
        VoiceStreamOpen.model_validate(stream_open_payload(processingMode="LIVE_ENHANCED")),
        stt_provider=stt,
        supplemental_stt_provider=check,
        speech_evidence_guard=PassThroughSpeechEvidenceGuard(),
        translation_service=VoiceTranslationService(FakeTranslationProvider()),
    )
    await context.start()
    try:
        # 실행: 기본 감지 기준을 넘지만 보완 대상인 1.8% 음량의 발화를 보낸다.
        for value in [600] * 5 + [0] * 6:
            await context.feed_audio(pcm_frame(value))
        events = await finish(context)

        # 검증: 보완 실패가 최종 실패로 전파되거나 세션 종료가 호출을 반복해서는 안 된다.
        stt.transcribe_pcm.assert_awaited_once()
        check.transcribe_pcm.assert_awaited_once()
        assert [e.source_text for e in events if e.type == "VOICE_PIPELINE_COMPLETED"] == [original]
    finally:
        await context.abort()


# 저음량 한 구간의 주 인식과 보완 인식을 각각 추적할 수 있게 실제 스트림을 구성한다.
def _quiet_enhanced_context(
    primary: AsyncMock, supplement: AsyncMock, translation: FakeTranslationProvider
) -> VoiceChannelStreamContext:
    return VoiceChannelStreamContext(
        VoiceStreamOpen.model_validate(stream_open_payload(processingMode="LIVE_ENHANCED")),
        stt_provider=primary,
        supplemental_stt_provider=supplement,
        speech_evidence_guard=PassThroughSpeechEvidenceGuard(),
        translation_service=VoiceTranslationService(translation),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled", [False, True], ids=["provider-timeout", "no-response"])
async def test_quiet_supplement_survives_primary_timeout(
    monkeypatch: pytest.MonkeyPatch, stalled: bool
) -> None:
    """주 인식이 제한 시간을 넘겨도 이미 끝난 보완 원문은 한 번만 확정한다."""
    # 준비: 보완 인식 완료 직후의 공급자 오류와 응답이 아예 없는 경우를 각각 재현한다.
    monkeypatch.setattr("app.core.config.settings.AI_VOICE_STT_FINAL_TIMEOUT_SECONDS", 0.25)
    completed = asyncio.Event()
    cancelled = asyncio.Event()
    sentence = "Do not send the report."

    async def recognize(pcm: bytes, **kwargs) -> VoiceSttResult:
        """보완 원문이 준비될 때까지 기다리고, 응답 없는 요청의 취소 여부를 기록한다."""
        await completed.wait()
        if stalled:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
        raise TimeoutError

    async def recover(pcm: bytes, **kwargs) -> VoiceSttResult:
        """부정문 전체를 인식한 후에만 주 인식의 오류를 허용한다."""
        completed.set()
        return VoiceSttResult(sentence, "en", 0.99, None, "fake", "file")

    primary = AsyncMock(ready=True, model_version="live", supports_stt_prefetch=True)
    primary.transcribe_pcm.side_effect = recognize
    supplement = AsyncMock(ready=True, model_version="file")
    supplement.transcribe_pcm.side_effect = recover
    translation = FakeTranslationProvider()
    context = _quiet_enhanced_context(primary, supplement, translation)
    await context.start()
    try:
        # 실행: 작은 음성 한 구간을 닫고 대기 중인 확정 이벤트까지 읽는다.
        for value in [600] * 5 + [0] * 6:
            await context.feed_audio(pcm_frame(value))
        events = await finish(context)

        # 검증: 같은 음성을 다시 인식하거나 실패로 처리하지 않고 부정문을 한 번 번역한다.
        assert cancelled.is_set() is stalled
        primary.transcribe_pcm.assert_awaited_once()
        supplement.transcribe_pcm.assert_awaited_once()
        assert translation.calls == 1
        assert not any(e.type == "VOICE_PIPELINE_FAILED" for e in events)
        assert [e.source_text for e in events if e.type == "VOICE_PIPELINE_COMPLETED"] == [sentence]
    finally:
        await context.abort()


@pytest.mark.asyncio
async def test_quiet_enhanced_abort_cancels_both_recognizers() -> None:
    """세션을 중단하면 두 공급자의 인식도 취소하고 후속 번역을 시작하지 않는다."""
    # 준비: 실제로 두 요청이 대기 상태에 들어간 후에만 세션을 중단한다.
    started: asyncio.Queue[bool] = asyncio.Queue()
    cancelled: asyncio.Queue[bool] = asyncio.Queue()

    async def hold(pcm: bytes, **kwargs) -> VoiceSttResult:
        """각 공급자의 진입과 취소를 순서에 의존하지 않고 관찰한다."""
        started.put_nowait(True)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.put_nowait(True)
            raise
        raise AssertionError("취소되지 않은 인식이 반환되었습니다.")

    primary = AsyncMock(ready=True, model_version="live", supports_stt_prefetch=True)
    supplement = AsyncMock(ready=True, model_version="file")
    primary.transcribe_pcm.side_effect = supplement.transcribe_pcm.side_effect = hold
    translation = FakeTranslationProvider()
    context = _quiet_enhanced_context(primary, supplement, translation)
    await context.start()
    try:
        # 실행: 종료 요청과 달리 강제 중단은 인식 결과를 기다리지 않는다.
        for value in [600] * 5 + [0] * 6:
            await context.feed_audio(pcm_frame(value))
        async with asyncio.timeout(1):
            await started.get()
            await started.get()
            await context.abort()
            await cancelled.get()
            await cancelled.get()

        # 검증: 각 요청을 한 번씩 취소한 뒤 재시도나 번역은 발생하지 않는다.
        primary.transcribe_pcm.assert_awaited_once()
        supplement.transcribe_pcm.assert_awaited_once()
        assert translation.calls == 0
    finally:
        await context.abort()

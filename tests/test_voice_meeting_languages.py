"""자동 회의의 언어 선택과 발화별 미리보기·확정·실패 방향을 검증한다."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, call

import pytest
from pydantic import ValidationError

from app.features.voice_translation.audio import VadPartial
from app.features.voice_translation.errors import VoicePipelineException
from app.features.voice_translation.realtime_preview import VoicePreviewJob, VoicePreviewUpdate
from app.features.voice_translation.stream import (
    VoiceProcessingProviders,
    VoiceStreamApplicationService,
)
from app.features.voice_translation.stt import VoiceSttResult
from app.features.voice_translation.transcript_quality import meeting_script_language
from app.features.voice_translation.translation import VoiceTranslationResult
from app.schemas.voice_translation import (
    VoiceErrorCode,
    VoiceModelMetadata,
    VoiceProcessingMode,
    VoiceStreamOpen,
)
from tests.test_voice_realtime_preview import PCM, FakeGuard, FakeLiveProvider, cleanup
from tests.test_voice_translation import pcm_frame, stream_open_payload


@pytest.mark.parametrize(
    "languages,manual",
    [
        ([], False),
        (["ko"], False),
        (["ja", "ko"], False),
        (["ko", "ja", "ja"], False),
        (["ko", "de"], False),
        (["ko", "ja"], True),
    ],
)
def test_reject_invalid_meeting_languages(languages: list[str], manual: bool) -> None:
    """자동 감지, 순서, 유일성, 지원 언어 조건을 만족하지 않으면 스트림을 열지 않는다."""
    # 준비
    payload = stream_open_payload(
        targetLanguage="ko",
        meetingLanguages=languages,
        sourceLanguageMode="MANUAL" if manual else "AUTO",
        manualSourceLanguage="ja" if manual else None,
    )

    # 실행 및 검증
    with pytest.raises(ValidationError, match="meetingLanguages"):
        VoiceStreamOpen.model_validate(payload)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("네.", "ko"),
        ("はい。", "ja"),
        ("Please do not send it.", "en"),
        ("LG CNS", None),
        ("123", None),
        ("네, はい。", None),
        ("Bonjour à tous.", None),
    ],
)
def test_meeting_script_evidence(text: str, expected: str | None) -> None:
    """일반 감지의 짧은 원문과 회의에서 선택한 언어의 보조 근거를 구분한다."""
    # 준비
    languages = ("ko", "ja", "en")

    # 실행
    meeting = meeting_script_language(text, languages)
    normal = meeting_script_language(text, None)

    # 검증
    assert meeting == expected
    assert normal is None


@pytest.mark.asyncio
async def test_meeting_routes_each_utterance_without_restricting_auto_detection() -> None:
    """한 스트림에서 언어를 바꾸고 번역 실패 시에도 재시도의 올바른 대상이 남는지 확인한다."""
    # 준비: 채널에 잠긴 언어와 다른 짧은 답변, 세 번째 언어, 선택 밖의 언어를 차례로 공급한다.
    stt = AsyncMock(ready=True, model_version="test")
    stt.transcribe_pcm.side_effect = [
        VoiceSttResult(text, code, None, None, "fake", "test")
        for text, code in [
            ("네.", None),
            ("はい。", None),
            ("Do not send it.", "en"),
            ("Merci.", "fr"),
            ("이번에는 보내지 마세요.", "ko"),
        ]
    ]
    translator = AsyncMock(ready=True)
    result = VoiceTranslationResult(
        translated_text="test",
        translation_skipped=False,
        source_reading_tokens=[],
        warnings=[],
        latency_ms=1,
        model=VoiceModelMetadata(sttVersion="test", translationVersion="test", promptVersion="1"),
    )
    translator.translate.side_effect = [result, result, result, result, RuntimeError()]
    service = VoiceStreamApplicationService(
        stt_provider=stt,
        translation_service=translator,
        processing_providers={
            VoiceProcessingMode.FINAL: VoiceProcessingProviders(stt, translator),
        },
    )
    request = VoiceStreamOpen.model_validate(stream_open_payload(
        processingMode="FINAL",
        targetLanguage="ko",
        meetingLanguages=["ko", "ja", "en"],
        lastLockedLanguage="ja",
    ))

    # 실행: 한 발화의 처리 결과를 확인한 뒤 다음 발화를 보낸다.
    stream = await service.open_stream(request)
    results = []
    final_targets = []
    try:
        async with asyncio.timeout(5):
            for _ in range(5):
                for value in [4000] * 7 + [0] * 10:
                    await stream.feed_audio(pcm_frame(value))
                while (event := await stream.next_event()).type not in {
                    "VOICE_PIPELINE_COMPLETED", "VOICE_PIPELINE_FAILED",
                }:
                    if event.type == "TRANSCRIPT_FINAL":
                        final_targets.append(event.model_dump(by_alias=True)["targetLanguage"])
                results.append(event)
    finally:
        await service.release_stream(stream)

    # 검증: 번역 요청과 게시 방향이 일치하며 자동 입력은 발화별 감지 언어로 고정하지 않는다.
    assert [event.detected_language for event in results] == ["ko", "ja", "en", None, "ko"]
    targets = ["ja", "ko", "ko", "ko", "ja"]
    assert final_targets == targets
    assert [event.target_language for event in results] == targets
    assert all(event.type == "VOICE_PIPELINE_COMPLETED" for event in results[:-1])
    assert results[-1].error.code == VoiceErrorCode.TRANSLATION_FAILED
    requests = translator.translate.await_args_list
    assert [request.kwargs["target_language"] for request in requests] == targets
    assert all(request.kwargs["source_language"] == "auto" for request in requests)
    assert all(request.kwargs["language"] is None for request in stt.transcribe_pcm.await_args_list)


@pytest.mark.asyncio
async def test_meeting_preview_drops_translation_when_direction_changes() -> None:
    """인식 도중 앞부분이 같아도 언어 방향이 달라지면 낡은 번역을 게시하지 않는다."""
    # 준비: 한국어로 시작한 발화의 일본어 번역이 게시되면 다음 원문으로 확장한다.
    provider = FakeLiveProvider("네.")
    translator = AsyncMock()
    translator.translate.return_value.translated_text = "はい。"
    updates: asyncio.Queue[VoicePreviewUpdate] = asyncio.Queue()
    job = VoicePreviewJob(
        VadPartial(PCM * 18, 0, 1800),
        provider=provider,
        language_provider=None,
        translation_service=translator,
        speech_guard=FakeGuard(),
        target_language="ko",
        meeting_languages=("ko", "ja"),
        manual_language=None,
        emit=updates.put,
        slots=asyncio.Semaphore(1),
    )
    try:
        # 실행
        async with asyncio.timeout(3):
            while not (initial := await updates.get()).translated_text:
                pass
            await provider.publish("네. ご確認をお願いします。")
            changed = await updates.get()

        # 검증
        assert initial.detected_language == "ko"
        assert translator.translate.await_args_list[0].kwargs["target_language"] == "ja"
        assert changed.detected_language == "ja"
        assert changed.translated_text is None
    finally:
        await cleanup(job)


@pytest.mark.asyncio
async def test_free_requires_local_models_for_both_directions() -> None:
    """무료 회의에서 역방향 로컬 모델이 없으면 유료 경로로 넘어가지 않고 스트림을 거절한다."""
    # 준비
    external = AsyncMock(ready=True)
    local = AsyncMock(ready=True)
    supports_target = AsyncMock(side_effect=[True, False])
    service = VoiceStreamApplicationService(
        stt_provider=external,
        translation_service=external,
        processing_providers={
            VoiceProcessingMode.FREE: VoiceProcessingProviders(
                local, local, supports_target=supports_target
            ),
        },
    )
    request = VoiceStreamOpen.model_validate(stream_open_payload(
        processingMode="FREE", targetLanguage="ko", meetingLanguages=["ko", "ja"]
    ))

    # 실행
    with pytest.raises(VoicePipelineException) as failure:
        await service.open_stream(request)

    # 검증
    assert failure.value.code == VoiceErrorCode.MODEL_NOT_READY
    assert supports_target.await_args_list == [call("ko"), call("ja")]
    external.translate.assert_not_awaited()
    external.transcribe_pcm.assert_not_awaited()

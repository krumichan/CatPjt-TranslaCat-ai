import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.ai.ports import StructuredGenerationResult
from app.api.internal import voice
from app.features.voice_translation.meeting_notes import VoiceMeetingNotesRequest
from app.features.voice_translation.transcribe_stt import _TranscribeLanguage, _detected_language
from app.features.voice_translation.transcript_quality import clean_transcript


@pytest.mark.parametrize(
    "source, expected",
    [
        ("え" * 32 + "�", ""),
        ("ウェブ版のみ対応するというお話です。" * 7 + "結論は未定です。",
         "ウェブ版のみ対応するというお話です。結論は未定です。"),
        ("APIとUATは三月ですか？", "APIとUATは三月ですか？"),
    ],
)
def test_cleanup_retains_meaningful_text(source: str, expected: str) -> None:
    """合成データの認識繰り返しだけを取り除く。"""
    assert clean_transcript(source) == expected


def test_mixed_language_requires_script_and_candidate_evidence() -> None:
    """技術語の混在を処理する一方、純粋な非対応言語は保持する。"""
    candidates = [_TranscribeLanguage(code="ja"), _TranscribeLanguage(code="en")]
    assert _detected_language(candidates, "今月までにAPIを確認しましょう。") == "ja"
    assert _detected_language(candidates, "API and UAT") is None
    assert _detected_language([_TranscribeLanguage(code="fr")], "Bonjour") == "fr"


def test_notes_route_rejects_unauthorized_and_invalid_evidence() -> None:
    """内部ルートの認証と、生成された根拠番号を実入力へ制限する。"""
    request = VoiceMeetingNotesRequest.model_validate({
        "targetLanguage": "ko",
        "segments": [{
            "channel": "REMOTE", "offsetMs": 1200,
            "sourceText": "来月確認しましょう。", "uncertain": False,
        }],
    }).model_dump(by_alias=True, mode="json")
    seen: list[dict] = []
    result = {
        "overview": "다음 달 확인 제안입니다.",
        "topics": [{"title": "검토 일정", "detail": "다음 달 확인하자는 제안.", "firstSegment": 1}],
        "decisions": [], "followUps": [], "openQuestions": [], "uncertainties": [],
    }

    class FakeNotesProvider:
        async def call_with_metadata(self, type_name, data, schema=None):
            """固定応答を返し、実プロバイダーを呼ばない。"""
            assert type_name == "VOICE_MEETING_NOTES"
            assert schema is not None
            seen.append(json.loads(data))
            return StructuredGenerationResult(data=result, status="completed")

    app = FastAPI()
    app.include_router(voice.router)
    app.dependency_overrides[voice.get_model_execution_provider] = FakeNotesProvider
    with TestClient(app) as http:
        assert http.post("/voice/meeting-notes", json=request).status_code == 401
        assert not seen

        app.dependency_overrides[voice.verify_internal_service_api_key] = lambda: None
        response = http.post("/voice/meeting-notes", json=request)
        assert response.status_code == 200
        assert response.json()["decisions"] == []
        assert seen[0]["segments"] == [{"number": 1, **request["segments"][0]}]

        result["topics"][0]["firstSegment"] = 2
        assert http.post("/voice/meeting-notes", json=request).status_code == 502

from __future__ import annotations

import asyncio
import re

import httpx

from app.ai.ports import VoiceTranslationGenerationResult
from app.features.voice_translation.errors import VoicePipelineException
from app.schemas.voice_translation import VoiceErrorCode, VoiceStage

_CHUNK_BOUNDARY = re.compile(r"(?<=[!?。！？])\s*|(?<=\.)\s+|\n+")


class LocalVoiceTranslationProvider:
    """내부 Docker 네트워크의 LibreTranslate로만 번역하는 무료 모드 공급자다."""

    generates_source_reading_tokens = False

    def __init__(self, *, enabled: bool, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._enabled = enabled
        self._transport = transport

    @property
    def ready(self) -> bool:
        return self._enabled

    def model_name_for(self, type_name: str) -> str:
        return "libretranslate"

    # 내부 번역기의 언어 목록을 확인한다. 지원 모델이 부족하면 FREE 스트림을 시작하지 않는다.
    async def supports_target(self, target: str) -> bool:
        if not self.ready:
            return False
        try:
            async with self._client(timeout=2) as client:
                response = await client.get("/languages")
                response.raise_for_status()
                supported = {
                    row["code"]: set(row["targets"])
                    for row in response.json()
                }
        except (httpx.HTTPError, TypeError, KeyError, ValueError):
            return False
        return all(target == source or target in supported.get(source, set()) for source in ("ko", "ja", "en"))

    # 자동 모드에서는 문장별로 현지 번역기의 언어 감지를 적용하고 결과 순서를 유지한다.
    async def translate_voice_utterance(
        self,
        *,
        source_text: str,
        source_language: str,
        target_language: str,
        previous_source_text: str | None = None,
    ) -> VoiceTranslationGenerationResult:
        if not self.ready:
            raise self._failure()

        chunks = [part.strip() for part in _CHUNK_BOUNDARY.split(source_text) if part.strip()]
        if source_language != "auto" or len(chunks) > 8:
            chunks = [source_text]

        # 외부 프록시와 redirect를 비활성화해 음성에서 나온 텍스트가 내부 번역기 밖으로 나가지 않게 한다.
        try:
            async with self._client(timeout=5) as client:
                translated_parts = []
                for chunk in chunks:
                    response = await client.post("/translate", json={
                        "q": chunk,
                        "source": source_language,
                        "target": target_language,
                        "format": "text",
                    })
                    response.raise_for_status()
                    translated = response.json()["translatedText"]
                    if not isinstance(translated, str) or not translated.strip():
                        raise self._failure()
                    translated_parts.append(translated.strip())
        except (httpx.HTTPError, KeyError, TypeError, ValueError, asyncio.TimeoutError) as exc:
            raise self._failure() from exc

        return VoiceTranslationGenerationResult(
            translated_text=" ".join(translated_parts),
            source_reading_tokens=[],
            provider="local",
            model="libretranslate",
        )

    # 운용 시 내부 컨테이너 별칭만 사용한다. 요청 본문이나 세션 설정으로 주소를 바꿀 수 없다.
    def _client(self, *, timeout: int) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url="http://voice-local-translate:5000",
            follow_redirects=False,
            trust_env=False,
            timeout=timeout,
            transport=self._transport,
        )

    @staticmethod
    def _failure() -> VoicePipelineException:
        return VoicePipelineException(
            code=VoiceErrorCode.TRANSLATION_FAILED,
            stage=VoiceStage.TRANSLATION,
            message="로컬 번역을 완료하지 못했습니다.",
            retryable=False,
        )

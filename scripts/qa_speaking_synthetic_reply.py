"""One budgeted OpenAI TTS WAV for one distinct, context-aware QA learner reply.

The human-authored Japanese text and WAV remain in the owned private closure
directory. This is a synthesized microphone fixture, not real pronunciation.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.qa_campaign_budget import CampaignLedger, atomic_json
from scripts.qa_campaign_integration import _owned_manifest


# 소유한 QA 폴더에서 지정 일본어 한 문장을 예산 원장 범위로 WAV 하나로 합성한다. 기존 결과는 덮어쓰지 않으며 실행 상태를 기록한다.
async def synthesize(
    campaign: Path, text_file: Path, wav: Path, report_path: Path
) -> dict[str, Any]:
    if wav.exists() or report_path.exists():
        raise ValueError("One-shot fixture already exists")
    _owned_manifest(campaign / "integration-environment")
    closure = campaign / "closure-20260920-v1"
    if (
        text_file.parent != closure
        or wav.parent != closure
        or report_path.parent != closure
        or text_file.stem != wav.stem
        or report_path.stem != wav.stem
    ):
        raise ValueError("Only matching owned closure text/WAV/receipt stems allowed")

    # 캠페인, 폴더, 파일 이름을 먼저 확인해 소유 확인을 통과한 한 문장만 연다.
    text = text_file.read_text(encoding="utf-8").strip()
    if not 10 <= len(text) <= 160 or "\n" in text:
        raise ValueError("One context-aware Japanese learner response required")
    from app.ai.provider_factory import create_speech_synthesis_provider
    from scripts.qa_campaign_audio_budget import BudgetedOpenAISpeechProvider

    # 문장을 검증한 뒤 실제 공급자는 원장으로 감싼다. 실행 지문과 진행 상태는 예열과 요청보다 먼저 기록한다.
    provider = BudgetedOpenAISpeechProvider(
        create_speech_synthesis_provider(),
        CampaignLedger(campaign / "budget-ledger.json", campaign.name),
        phase="CLOSURE_BROWSER_SYNTHETIC_LEARNER_VOICE",
    )
    report: dict[str, Any] = {
        "status": "STARTED",
        "partial": True,
        "inputSha256": hashlib.sha256(text.encode()).hexdigest(),
        "inputCharacters": len(text),
        "syntheticAudio": True,
        "outputWav": str(wav),
    }
    atomic_json(report_path, report)
    try:
        await provider.warm_up()
        response = await provider.synthesize_speech(
            text=text, voice="marin", language="ja", speed="NORMAL"
        )

        # 응답의 WAV 형식을 확인한 뒤에만 비공개 폴더에 저장하고 최종 지문을 보고서에 남긴다.
        if response.content_type != "audio/wav" or not response.audio_bytes.startswith(b"RIFF"):
            raise ValueError("Provider did not return WAV")
        wav.write_bytes(response.audio_bytes)
        report.update(
            status="WAV_READY",
            partial=False,
            wavSha256=hashlib.sha256(response.audio_bytes).hexdigest(),
            durationSeconds=response.duration_seconds,
            bytes=len(response.audio_bytes),
            provider=response.provider,
            model=response.model,
        )
    except BaseException as error:
        report.update(status="FAILED", errorType=type(error).__name__)
    # 성공이나 오류 상태를 먼저 확정 기록한 뒤 공급자 자원을 정리한다.
    finally:
        atomic_json(report_path, report)
        await provider.shutdown()
    return report


# 경로 네 개를 받아 합성 작업을 한 번 실행하고 stdout에는 상태와 구조 정보만 출력한다.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(
        synthesize(
            args.campaign.resolve(),
            args.text_file.resolve(),
            args.wav.resolve(),
            args.report.resolve(),
        )
    )
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "status",
                    "errorType",
                    "durationSeconds",
                    "wavSha256",
                    "inputCharacters",
                )
            }
        )
    )


if __name__ == "__main__":
    main()

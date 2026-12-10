from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.dependencies import get_stt_service
from app.features.speech_to_text import (
    SpeechRuntimeClosed,
    SpeechRuntimeNotReady,
    SpeechRuntimeQueueFull,
)
from app.services.stt_service import AudioFileTooLarge, EmptyAudioFile, STTService

router = APIRouter(
    prefix="/stt",
    tags=["Speech to Text"],
)


# 업로드 파일을 전사해 텍스트를 반환한다. 빈 파일·용량 초과·런타임 수용 불가를 각각의 HTTP 코드로 매핑한다.
@router.post("/transcribe")
async def transcribe(
    file: Annotated[UploadFile, File()],
    service: Annotated[STTService, Depends(get_stt_service)],
):
    try:
        text = await service.transcribe_file(file)
        return {"text": text}
    except EmptyAudioFile as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AudioFileTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (
        SpeechRuntimeClosed,
        SpeechRuntimeNotReady,
        SpeechRuntimeQueueFull,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="음성 인식 Runtime이 요청을 처리할 수 없습니다.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="음성 인식 처리에 실패했습니다.",
        ) from exc

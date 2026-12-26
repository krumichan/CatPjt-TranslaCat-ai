"""Verify the approved production Voice model without logging credentials or content."""

from __future__ import annotations

import argparse
import json
import os
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


# 비활성 배치에만 등록되는 인증된 응답을 확인해 단순한 404와 구분한다.
def verify_voice_disabled() -> None:
    key = os.environ.get("SERVER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Cannot verify disabled Voice without service credentials")

    request = Request(
        "http://127.0.0.1:8000/internal/v1/voice/deployment-state",
        headers={"X-API-KEY": key},
    )
    with urlopen(request, timeout=3) as response:
        state = json.load(response)
    if not isinstance(state, dict) or state.get("enabled") is not False:
        raise RuntimeError("Disabled Voice was not confirmed by the running service")


# 인증된 준비 상태를 조회해 활성 스트림 수가 정수 0일 때만 정상 반환한다. 확인할 수 없거나 활성 연결이 있으면 예외를 낸다.
def verify_voice_idle() -> None:
    # 기존 이미지의 모델 정책과 관계없이 현재 진행 중인 Voice 연결을 먼저 보호한다.
    key = os.environ.get("SERVER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Cannot verify existing Voice streams without service credentials")

    # 자격 증명을 확인한 다음 제한 시간 안에서 실행 중 서버의 실제 연결 수를 읽는다.
    request = Request(
        "http://127.0.0.1:8000/internal/v1/voice/readiness",
        headers={"X-API-KEY": key},
    )
    try:
        with urlopen(request, timeout=3) as response:
            state = json.load(response)
    except HTTPError as error:
        if error.code != 404:
            raise
        error.close()
        verify_voice_disabled()
        return

    # 누락·잘못된 상태를 무음으로 간주하지 않는다. 사용 중이면 기존 서버를 중지하지 않는다.
    active = state.get("activeStreams") if isinstance(state, dict) else None
    if type(active) is not int or active != 0:
        raise RuntimeError(
            "Voice streams are active or could not be verified; retry deployment later"
        )


# 배포 Voice의 환경 설정과 실행 중 모델·수신 상태를 모두 검증한다. 환경이나 HTTP 응답의 계약이 다르면 예외를 전달한다.
def verify_voice_release() -> None:
    # 비밀 값은 인증 헤더로만 사용한다. 설정 누락은 실제 배포 성공으로 취급하지 않는다.
    if os.environ.get("AI_VOICE_STT_PROVIDER") != "openai":
        raise RuntimeError("Production Voice provider must be openai")
    if os.environ.get("AI_VOICE_REALTIME_PREVIEW_ENABLED") != "true":
        raise RuntimeError("Production Voice realtime preview must be enabled")
    key = os.environ.get("SERVER_API_KEY", "").strip()
    if not key or not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("Production Voice credentials are not configured")

    # 필수 환경과 두 키를 확인한 뒤 서버의 준비 상태는 서비스 인증으로 별도 조회한다.
    request = Request(
        "http://127.0.0.1:8000/internal/v1/voice/readiness",
        headers={"X-API-KEY": key},
    )
    with urlopen(request, timeout=3) as response:
        state = json.load(response)

    # 공개 HTTP health나 환경 문자열 대신 실행 중 서비스의 선택 모델을 검증한다.
    if not isinstance(state, dict) or (
        state.get("ready") is not True
        or state.get("acceptingStreams") is not True
        or state.get("sttModel") != "whisper-1@openai"
    ):
        raise RuntimeError("Production Voice readiness/model verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--require-idle", action="store_true")
    mode.add_argument("--require-disabled", action="store_true")
    args = parser.parse_args()
    try:
        if args.require_idle:
            verify_voice_idle()
        elif args.require_disabled:
            verify_voice_disabled()
        else:
            verify_voice_release()
    except Exception as error:
        print(f"Voice release verification failed ({type(error).__name__})", file=sys.stderr)
        raise SystemExit(1) from None
    if args.require_idle:
        print("Voice streams idle")
    elif args.require_disabled:
        print("Voice disabled verified")
    else:
        print("Voice release verified: whisper-1@openai")

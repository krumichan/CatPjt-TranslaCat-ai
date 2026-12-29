"""Failure-injection tests for deploy-release.sh; all Docker/Git/HTTP calls are fake.
Run: python scripts/check_deploy_release.py
No server connections, images, containers or credentials are used.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "deploy-release.sh"
NAME = re.search(r'^CONTAINER="([^"]+)"', SCRIPT.read_text(encoding="utf-8"), re.MULTILINE).group(1)
SHA = "1" * 40


# Windows 드라이브와 일반 절대 경로를 Bash에서 사용할 수 있는 경로로 변환한다.
def _bash_path(path: Path) -> str:
    # Git Bash의 PATH는 드라이브 콜론을 구분자로 해석하므로 POSIX 경로로 전달한다.
    absolute = path.resolve()
    if os.name == "nt":
        return "/" + absolute.drive[0].lower() + absolute.as_posix()[2:]
    return str(absolute)


FAKE = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
args = sys.argv[1:]
state_path = Path(os.environ["PROBE_STATE"])
state = json.loads(state_path.read_text())
fault = os.environ["PROBE_FAULT"]
container = os.environ["PROBE_CONTAINER"]
sha = os.environ["PROBE_SHA"]
with open(os.environ["PROBE_CALLS"], "a") as out:
    out.write(json.dumps([name, *args]) + "\n")
def end(code=0, output=""):
    state_path.write_text(json.dumps(state))
    if output: print(output)
    sys.exit(code)
if name == "git": end(0, "0" * 40 if fault == "checkout" else sha)
if name == "sleep": end()
if name == "curl": end(0, "503" if fault in ("health", "rollback_start") else "200")
if args[:2] == ["network", "inspect"]: end(1)
if args[:2] == ["network", "create"]: end(1 if fault == "network" else 0, "fake-network")
if args[0] == "build": end(7 if fault == "build" else 0)
if args[:2] == ["container", "ls"]: end(0, "a" * 64 if container in state else "")
if args[:2] == ["container", "inspect"]: end(0 if args[-1] in state else 1)
if args[0] == "inspect" and args[-1] == "a" * 64: end(0, ":")
if args[0] == "inspect":
    item = state.get(args[-1])
    if item is None: end(1)
    fmt = args[2]
    if "Running" in fmt: end(0, str(item["running"]).lower())
    if "Health" in fmt: end(0, "unhealthy" if fault in ("health", "rollback_start") else "healthy")
    end(0, "0" * 40 if fault == "revision" else item["sha"])
if args[0] == "stop":
    state[args[-1]]["running"] = False
    end(9 if fault == "stop" else 0)
if args[0] == "rename":
    old, new = args[1:]
    if fault == "rename" and old == container: end(10)
    if old not in state or new in state: end(1)
    state[new] = state.pop(old)
    end()
if args[0] == "run":
    if fault == "run": end(11)
    if fault.startswith("voice_disabled"):
        assert "AI_VOICE_TRANSLATION_ENABLED=false" in args
        assert not any(value.startswith("AI_VOICE_STT_PROVIDER=") for value in args)
    else:
        assert args[args.index("--env") + 1] == "AI_VOICE_STT_PROVIDER=openai"
        assert "AI_VOICE_REALTIME_PREVIEW_ENABLED=true" in args
    target = args[args.index("--name") + 1]
    state[target] = {"running": True, "sha": sha, "env": "new-env"}
    end(0, "new-container-id")
if args[0] == "start":
    if fault == "rollback_start": end(12)
    state[args[-1]]["running"] = True
    end()
if args[0] == "rm":
    state.pop(args[-1], None)
    end()
if args[0] == "logs": end(0, "simulated log")
if args[0] == "exec":
    if args[1:] == ["-i", container, "python", "-", "--require-idle"]:
        assert "def verify_voice_idle" in sys.stdin.read()
        busy = ("voice_busy", "voice_state_unavailable", "voice_disabled_legacy_busy")
        end(1 if fault in busy else 0)
    expected = [container, "python", "scripts/check_voice_release.py"]
    if fault.startswith("voice_disabled"):
        assert args[1:] == expected + ["--require-disabled"]
        end(1 if fault == "voice_disabled_candidate_unavailable" else 0)
    assert args[1:] == expected
    end(1 if fault == "voice_readiness" else 0, "verified" if fault != "voice_readiness" else "")
end(99, "unsupported probe call: " + repr(args))
"""


# 가짜 Docker·Git·HTTP 실행기로 배포 성공과 복구 경계를 비교한다. 기존 컨테이너 보존이나 임시 환경 정리가 달라지면 실패한다.
def main() -> None:
    bash = shutil.which("bash")
    if bash is None:
        raise SystemExit(
            "Bash is required (Linux/macOS or Git Bash/WSL). No live deployment is performed.",
        )
    results = []
    cases = [
        (name, True, True)
        for name in (
            "checkout",
            "environment",
            "voice_environment",
            "voice_disabled_success",
            "voice_disabled_no_key",
            "voice_disabled_duplicate",
            "voice_disabled_legacy_busy",
            "voice_disabled_candidate_unavailable",
            "network",
            "build",
            "voice_busy",
            "voice_state_unavailable",
            "stop",
            "rename",
            "run",
            "revision",
            "health",
            "voice_readiness",
            "success",
        )
    ]
    cases += [
        ("health", True, False),
        ("success", False, False),
        ("health", False, False),
        ("rollback_start", True, True),
    ]

    # 실패 지점과 이전 컨테이너 상태의 조합을 만들고 사례마다 별도 임시 상태로 검증한다.
    for fault, exists, running in cases:
        with tempfile.TemporaryDirectory(prefix="translacat-release-probe-") as directory:
            root = Path(directory)
            bins = root / "bin"
            bins.mkdir()
            # 준비: 실제 명령 대신 격리된 실행 파일과 컨테이너 상태 자료를 만든다.
            original = (
                {NAME: {"running": running, "sha": "old-sha", "env": "old-env"}} if exists else {}
            )
            (root / "state.json").write_text(json.dumps(original))
            (root / "calls.jsonl").write_text("")
            (root / "scripts").mkdir()
            shutil.copyfile(
                ROOT / "scripts" / "check_voice_release.py",
                root / "scripts" / "check_voice_release.py",
            )
            for command in ("git", "docker", "curl", "sleep"):
                executable = bins / command
                executable.write_text(
                    FAKE.replace(
                        "#!/usr/bin/env python3",
                        "#!" + _bash_path(Path(sys.executable)) + " -S",
                    ),
                    newline="\n",
                )
                executable.chmod(0o755)
            # 합성 환경으로 선택값 적용과 중복·누락 거부를 재현한다.
            retired_env = b"AI_VOICE_TRANSLATION_ENABLED=false\n"
            if fault != "voice_disabled_no_key":
                retired_env += b"SERVER_API_KEY=synthetic-retired-server\n"
            if fault == "voice_disabled_duplicate":
                retired_env += b"AI_VOICE_TRANSLATION_ENABLED=true\n"

            environment = os.environ | {
                "PATH": str(bins) + os.pathsep + os.environ["PATH"],
                "PROBE_STATE": str(root / "state.json"),
                "PROBE_CALLS": str(root / "calls.jsonl"),
                "PROBE_FAULT": fault,
                "PROBE_CONTAINER": NAME,
                "PROBE_SHA": SHA,
                "DEPLOY_ENV_B64": (
                    "%%%bad-base64"
                    if fault == "environment"
                    else base64.b64encode(
                        retired_env if fault.startswith("voice_disabled")
                        else b"FAKE=probe\n" if fault == "voice_environment"
                        else (
                            b"FAKE=probe\nOPENAI_API_KEY=synthetic\n"
                            b"AI_VOICE_STT_PROVIDER=faster-whisper\n"
                            b"AI_VOICE_REALTIME_PREVIEW_ENABLED=false\n"
                        )
                    ).decode()
                ),
                "DEPLOY_HEALTH_ATTEMPTS": "2",
                "DEPLOY_HEALTH_DELAY_SECONDS": "0",
            }
            # 실행: Windows의 System32 WSL shim 대신 확인한 Bash 실행 파일을 사용한다.
            process = subprocess.run(
                [
                    bash,
                    "-c",
                    'export PATH="$1:$PATH"; probe_script="$2"; shift 2; source "$probe_script"',
                    "release-probe",
                    _bash_path(bins),
                    _bash_path(SCRIPT),
                    SHA,
                ],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=20,
            )

            # 검증: 모든 외부 호출이 합성이며 실패 시 이전 상태와 비밀 파일 정리가 보존된다.
            after = json.loads((root / "state.json").read_text())
            calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
            assert calls, (fault, "fake commands were not reached", process.stderr)
            assert not list(root.glob(".deploy-env.*")), (fault, "temporary environment leaked")
            if fault in ("success", "voice_disabled_success"):
                assert process.returncode == 0, process.stderr
                assert after[NAME]["sha"] == SHA and after[NAME]["running"]
                if exists:
                    backups = [item for key, item in after.items() if key != NAME]
                    assert (
                        len(backups) == 1
                        and backups[0]["env"] == "old-env"
                        and not backups[0]["running"]
                    )
            else:
                assert process.returncode != 0, (fault, "failure reported success")
                if fault == "rollback_start":
                    assert "CRITICAL" in process.stderr and after[NAME]["env"] == "old-env"
                else:
                    assert after == original, (fault, original, after, process.stderr)
                if fault in (
                    "checkout",
                    "environment",
                    "voice_environment",
                    "voice_disabled_no_key",
                    "voice_disabled_duplicate",
                    "voice_disabled_legacy_busy",
                    "network",
                    "build",
                    "voice_busy",
                    "voice_state_unavailable"
                ):
                    assert not any(call[:2] == ["docker", "stop"] for call in calls), (fault, calls)
                if fault in ("voice_busy", "voice_state_unavailable", "voice_disabled_legacy_busy"):
                    assert not any(call[0] == "docker" and call[1] in
                                   {"stop", "rename", "run", "rm", "start"} for call in calls)
            results.append(
                {
                    "fault": fault,
                    "previous_exists": exists,
                    "previous_running": running,
                    "exit": process.returncode,
                    "assertions": "PASS",
                }
            )
            print(f"PASS {fault}: previous={exists}/{running}, exit={process.returncode}")
    print(
        f"{len(results)}/{len(results)} failure-injection scenarios passed. "
        "All external commands were fake."
    )


if __name__ == "__main__":
    main()

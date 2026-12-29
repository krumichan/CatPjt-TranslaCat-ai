#!/usr/bin/env bash
# Run only after checking out the exact reviewed commit. Does not delete untracked model/dictionary files.
set -Eeuo pipefail
umask 077

SHA="${1:?Pass the exact release commit SHA}"
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid release SHA" >&2; exit 2; }
[[ "$(git rev-parse HEAD)" == "$SHA" ]] || { echo "Checkout does not match release SHA" >&2; exit 2; }
: "${DEPLOY_ENV_B64:?Pass a base64 encoded environment file}"
IMAGE="translacat-ai:$SHA"
CONTAINER="fastapi-app"
# 운영에서 승인·검증한 인식 경로는 저장소 정책으로 유지한다.
# 비밀 환경 파일에서 누락되거나 오래된 값이 있어도 CPU 인식으로 되돌아가지 않는다.
VOICE_STT_PROVIDER="openai"
VOICE_REALTIME_PREVIEW_ENABLED="true"
BACKUP="${CONTAINER}-rollback-$(date -u +%Y%m%dT%H%M%S)-$$"
ENV_FILE="$(mktemp .deploy-env.XXXXXX)"
HAD_PREVIOUS=false
PREVIOUS_RUNNING=false
BACKED_UP=false
REPLACEMENT_ATTEMPTED=false

cleanup() { rm -f "$ENV_FILE"; }
trap cleanup EXIT

rollback() {
    local original_exit="$1"
    trap - ERR INT TERM
    set +e
    echo "Deployment failed (exit $original_exit); restoring the previous container." >&2
    if [ "$REPLACEMENT_ATTEMPTED" = true ]; then
        docker logs --tail 200 "$CONTAINER" >&2
        docker rm -f "$CONTAINER"
    fi
    if [ "$BACKED_UP" = true ]; then
        if docker rename "$BACKUP" "$CONTAINER"; then
            if [ "$PREVIOUS_RUNNING" = true ]; then
                docker start "$CONTAINER" || echo "CRITICAL: automatic rollback start failed" >&2
            fi
        else
            echo "CRITICAL: automatic rollback rename failed; preserved container: $BACKUP" >&2
        fi
    elif [ "$HAD_PREVIOUS" = true ] && [ "$PREVIOUS_RUNNING" = true ]; then
        # Stop may have succeeded just before rename failed.
        docker start "$CONTAINER" || echo "CRITICAL: could not restart existing container" >&2
    fi
    exit "$original_exit"
}
trap 'rollback $?' ERR
trap 'rollback 130' INT
trap 'rollback 143' TERM

printf '%s' "$DEPLOY_ENV_B64" | base64 --decode > "$ENV_FILE"
test -s "$ENV_FILE"
# 배포 입력의 명시적 단일 값을 사용한다. 모호한 설정은 컨테이너 교체 전에 거부한다.
VOICE_ENABLED="$(awk '
    /^AI_VOICE_TRANSLATION_ENABLED=/ {
        count++
        value = substr($0, index($0, "=") + 1)
        sub(/\r$/, "", value)
    }
    END {
        if (count > 1) exit 1
        print (count ? value : "true")
    }
' "$ENV_FILE")"
[[ "$VOICE_ENABLED" == "true" || "$VOICE_ENABLED" == "false" ]]
VOICE_ENV_ARGS=()
if [[ "$VOICE_ENABLED" == "true" ]]; then
    grep -Eq '^OPENAI_API_KEY=[^[:space:]]+' "$ENV_FILE" || {
        echo "Production Voice requires a configured OpenAI credential" >&2
        false
    }
    VOICE_ENV_ARGS+=(--env "AI_VOICE_STT_PROVIDER=$VOICE_STT_PROVIDER")
    VOICE_ENV_ARGS+=(--env "AI_VOICE_REALTIME_PREVIEW_ENABLED=$VOICE_REALTIME_PREVIEW_ENABLED")
else
    grep -Eq '^SERVER_API_KEY=[^[:space:]]+' "$ENV_FILE" || {
        echo "Voice-disabled AI requires a configured server credential" >&2
        false
    }
fi
VOICE_ENV_ARGS+=(--env "AI_VOICE_TRANSLATION_ENABLED=$VOICE_ENABLED")

docker network inspect translacat-network >/dev/null 2>&1 || docker network create translacat-network
# All potentially destructive steps are after a successful immutable-tag build.
docker build --label "org.opencontainers.image.revision=$SHA" -t "$IMAGE" .

# 전용 등록을 선택한 호스트만 보호 파일을 요구한다. 기존 세대가 사라지면 중단한다.
WEBTOON_ARGS=()
WEBTOON_ROOT=/etc/translacat-ai-webtoon
WEBTOON_DIR="$WEBTOON_ROOT/slot"
if [[ -e "$WEBTOON_ROOT" || -L "$WEBTOON_ROOT" ]]; then
    [[ -d "$WEBTOON_ROOT" && ! -L "$WEBTOON_ROOT" && -x "$WEBTOON_ROOT" ]]
    [[ "$(stat -c '%u:%g:%a' "$WEBTOON_ROOT")" == "0:$(id -g):750" ]]
fi
WEBTOON_PREVIOUS=""
CURRENT_AI="$(docker container ls -a --filter "name=^/${CONTAINER}$" --no-trunc --format '{{.ID}}')"
if [[ -n "$CURRENT_AI" ]]; then
    [[ "$CURRENT_AI" =~ ^[0-9a-f]{64}$ ]]
    WEBTOON_STATUS="$(docker inspect --format '{{with index .Config.Labels "io.translacat.webtoon.generation"}}{{.}}{{end}}:{{range .Config.Env}}{{if eq (index (split . "=") 0) "WEBTOON_SERVER_API_KEY"}}1{{end}}{{end}}' "$CURRENT_AI")"
    if [[ "$WEBTOON_STATUS" != ":" ]]; then
        [[ "$WEBTOON_STATUS" =~ ^[0-9a-f]{32}:1$ ]]
        WEBTOON_PREVIOUS="${WEBTOON_STATUS%:1}"
    fi
fi
if grep -Eiq '^[[:space:]]*WEBTOON_(SERVER_API_KEY|DEDICATED_TRANSLATION_KEY)[[:space:]]*(=|$)' "$ENV_FILE"; then
    echo 'Unexpected webtoon credential in shared environment' >&2
    false
else
    [[ $? == 1 ]]
fi
if [[ -e "$WEBTOON_DIR" || -L "$WEBTOON_DIR" ]]; then
    [[ -d "$WEBTOON_DIR" && ! -L "$WEBTOON_DIR" ]]
    # 관리자 소유의 같은 열린 파일에서 검증기 지문을 확인하고 실행한다.
    WEBTOON_CHECK="$WEBTOON_ROOT/webtoon_registration.py"
    [[ -f "$WEBTOON_CHECK" && ! -L "$WEBTOON_CHECK" ]]
    exec 8< "$WEBTOON_CHECK"
    [[ "$(stat -Lc '%u:%g:%a:%h' /proc/self/fd/8)" == "0:$(id -g):440:1" ]]
    WEBTOON_SHA="$(sha256sum /proc/self/fd/8)"
    [[ "${WEBTOON_SHA%% *}" == "8831b2172002cb860b475d2f4db085428ebbde97c12072a618578fb30283b85d" ]]
    exec 9< "$WEBTOON_DIR"
    WEBTOON_NEXT="$(python3 -IBS /proc/self/fd/8 "$WEBTOON_DIR" \
        "${WEBTOON_PREVIOUS:--}" "$ENV_FILE")"
    if [[ "$WEBTOON_NEXT" != "-" ]]; then
        [[ "$WEBTOON_NEXT" =~ ^[a-f0-9]{32}$ ]]
        WEBTOON_ARGS+=(--env-file "$WEBTOON_DIR/dedicated.env")
        WEBTOON_ARGS+=(--label "io.translacat.webtoon.generation=$WEBTOON_NEXT")
    fi
else
    [[ -z "$WEBTOON_PREVIOUS" ]]
fi

if docker container inspect "$CONTAINER" >/dev/null 2>&1; then
    PREVIOUS_RUNNING="$(docker inspect --format '{{.State.Running}}' "$CONTAINER")"
    if [ "$PREVIOUS_RUNNING" = true ]; then
        # 재생 중인 Voice가 있거나 상태 확인에 실패하면 중지 전에 배포를 실패시킨다.
        # 이전 이미지에도 최신 검사 코드를 stdin으로 전달하며 비밀 값은 컨테이너 안에서만 읽는다.
        docker exec -i "$CONTAINER" python - --require-idle < scripts/check_voice_release.py
    fi
    HAD_PREVIOUS=true
    docker stop --time 30 "$CONTAINER"
    docker rename "$CONTAINER" "$BACKUP"
    BACKED_UP=true
fi

REPLACEMENT_ATTEMPTED=true
docker run -d --name "$CONTAINER" --restart unless-stopped \
    --network translacat-network --env-file "$ENV_FILE" \
    "${VOICE_ENV_ARGS[@]}" \
    "${WEBTOON_ARGS[@]}" \
    -v translacat-ai-model-cache:/root/.cache/huggingface -p 8000:8000 "$IMAGE"

actual_revision="$(docker inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$CONTAINER")"
[[ "$actual_revision" == "$SHA" ]] || { echo "Running container revision mismatch" >&2; false; }

ATTEMPTS="${DEPLOY_HEALTH_ATTEMPTS:-60}"
DELAY="${DEPLOY_HEALTH_DELAY_SECONDS:-5}"
[[ "$ATTEMPTS" =~ ^[1-9][0-9]*$ && "$DELAY" =~ ^[0-9]+$ ]]
for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
    status="$(docker inspect --format '{{.State.Health.Status}}' "$CONTAINER" 2>/dev/null || true)"
    if [[ "$status" == "healthy" ]]; then
        # 활성 배치는 승인된 모델을, 비활성 배치는 인증된 비활성 응답을 확인한다.
        if [[ "$VOICE_ENABLED" == "true" ]]; then
            docker exec "$CONTAINER" python scripts/check_voice_release.py
        else
            docker exec "$CONTAINER" python scripts/check_voice_release.py --require-disabled
        fi
        echo "Released $SHA as $CONTAINER."
        if [ "$BACKED_UP" = true ]; then
            echo "Rollback container retained (stopped): $BACKUP"
        fi
        exit 0
    fi
    sleep "$DELAY"
done

echo "New container did not become ready" >&2
false # ERR trap rolls back and preserves a failing exit code for CI.

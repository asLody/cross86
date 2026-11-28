#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib-loader.sh"
loader="$(resolve_cross86_loader "$repo_root" "${1:-}")"
firefox="${CROSS86_FIREFOX_BIN:-/usr/lib/firefox/firefox}"
display="${CROSS86_FIREFOX_DISPLAY:-:177}"
timeout_seconds="${CROSS86_FIREFOX_TIMEOUT:-30}"
settle_seconds="${CROSS86_FIREFOX_SETTLE:-10}"
url="${CROSS86_FIREFOX_URL:-about:blank}"
profile="$(mktemp -d /tmp/cross86-firefox-smoke.XXXXXX)"
firefox_log="$profile/firefox.log"
xvfb_log="$profile/xvfb.log"
xvfb_pid=
firefox_pid=

cleanup() {
    if [[ -n "$firefox_pid" ]]; then
        kill -TERM -- "-$firefox_pid" >/dev/null 2>&1 || true
        sleep 0.2
        kill -KILL -- "-$firefox_pid" >/dev/null 2>&1 || true
        wait "$firefox_pid" >/dev/null 2>&1 || true
    fi
    if [[ -n "$xvfb_pid" ]]; then
        kill -TERM "$xvfb_pid" >/dev/null 2>&1 || true
        wait "$xvfb_pid" >/dev/null 2>&1 || true
    fi
    rm -rf "$profile"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

for command in Xvfb xwininfo setsid; do
    command -v "$command" >/dev/null ||
        { echo "missing required command: $command" >&2; exit 2; }
done
[[ -x "$loader" ]] || { echo "loader is not executable: $loader" >&2; exit 2; }
[[ -x "$firefox" ]] || { echo "Firefox is not executable: $firefox" >&2; exit 2; }

printf '%s\n' \
    'user_pref("media.cubeb.force_null_context", true);' \
    >"$profile/user.js"

Xvfb "$display" -screen 0 1280x900x24 -nolisten tcp >"$xvfb_log" 2>&1 &
xvfb_pid=$!
sleep 0.5
kill -0 "$xvfb_pid" 2>/dev/null ||
    { echo "Xvfb failed to start" >&2; tail -40 "$xvfb_log" >&2; exit 1; }

started="$(date +%s)"
setsid env \
    DISPLAY="$display" \
    MOZ_CRASHREPORTER_DISABLE=1 \
    MOZ_DISABLE_CONTENT_SANDBOX=1 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    "$loader" "$firefox" \
    --no-remote \
    --profile "$profile" \
    "$url" >"$firefox_log" 2>&1 &
firefox_pid=$!

check_firefox() {
    if ! kill -0 "$firefox_pid" 2>/dev/null; then
        echo "Firefox exited during the compatibility check" >&2
        tail -80 "$firefox_log" >&2
        exit 1
    fi
    if grep -Eiq \
        "unsupported instruction|panicked at|fatal runtime error|segmentation fault|sigsegv|tab just crashed|abnormalshutdown" \
        "$firefox_log"
    then
        echo "Firefox or cross86 reported an execution failure" >&2
        tail -80 "$firefox_log" >&2
        exit 1
    fi
}

window_ready=
while (( "$(date +%s)" - started < timeout_seconds )); do
    check_firefox

    geometry="$(
        DISPLAY="$display" xwininfo -root -tree 2>/dev/null |
            awk '/"Mozilla Firefox"/ {
                for (i = 1; i <= NF; i++) {
                    if ($i ~ /^[0-9]+x[0-9]+[+-]/) {
                        split($i, offset, /[+-]/)
                        print offset[1]
                        exit
                    }
                }
            }'
    )"
    if [[ -n "$geometry" ]]; then
        width="${geometry%x*}"
        height="${geometry#*x}"
        if (( width >= 640 && height >= 480 )); then
            window_ready="$(date +%s)"
            break
        fi
    fi
    sleep 0.25
done

if [[ -z "$window_ready" ]]; then
    echo "Firefox did not publish a normal-sized main window within ${timeout_seconds}s" >&2
    DISPLAY="$display" xwininfo -root -tree 2>/dev/null | tail -40 >&2 || true
    tail -80 "$firefox_log" >&2
    exit 1
fi

while (( "$(date +%s)" - window_ready < settle_seconds )); do
    check_firefox
    sleep 0.25
done

check_firefox
startup="$(( window_ready - started ))"
echo "firefox-smoke: PASS window=${width}x${height} startup=${startup}s settle=${settle_seconds}s url=${url}"

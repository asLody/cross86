#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib-loader.sh"
if [[ "${1:-}" == --launch-client ]]; then
    loader=""
else
    loader="$(resolve_cross86_loader "$repo_root" "${1:-}")"
fi
steam_root="${CROSS86_STEAM_ROOT:-$HOME/.steam/steam}"
display="${CROSS86_STEAM_DISPLAY:-:178}"
timeout_seconds="${CROSS86_STEAM_TIMEOUT:-60}"
settle_seconds="${CROSS86_STEAM_SETTLE:-5}"
full_mode="${CROSS86_STEAM_FULL:-0}"
guest_rootfs="${CROSS86_STEAM_GUEST_ROOTFS:-/}"
guest_lib_root="${CROSS86_STEAM_GUEST_LIB_ROOT:-$guest_rootfs}"
guest_libs="${CROSS86_STEAM_GUEST_LIBS:-${guest_lib_root%/}/lib/i386-linux-gnu:${guest_lib_root%/}/usr/lib/i386-linux-gnu:${guest_lib_root%/}/lib/x86_64-linux-gnu:${guest_lib_root%/}/usr/lib/x86_64-linux-gnu}"
guest_x64_root="${CROSS86_STEAM_GUEST_X64_ROOT:-}"

launch_client() {
    local client_loader="$1"
    local client_root="$2"
    local client_display="$3"
    local client_full_mode="$4"
    local client_guest_rootfs="$5"
    local client_guest_libs="$6"
    local runtime="$client_root/ubuntu12_32/steam-runtime"
    local runtime_bins
    local runtime_libs
    local guest_host_libs
    local -a cef_args

    runtime_bins="$("$runtime/setup.sh" --print-bin-path)"
    runtime_libs="$("$runtime/run.sh" --print-steam-runtime-library-paths)"
    # The runtime helper inspects the AArch64 host and therefore misses the
    # multiarch library roots used by cross86's x86 and x86-64 guests.
    guest_host_libs="$client_guest_libs"
    runtime_libs="$guest_host_libs:$runtime_libs"
    if [[ "$client_full_mode" == 1 ]]; then
        cef_args=()
    else
        cef_args=(
            -cef-single-process
            -cef-disable-gpu
            -cef-disable-gpu-compositing
        )
    fi

    exec dbus-run-session -- env \
        DISPLAY="$client_display" \
        CROSS86_ROOTFS="$client_guest_rootfs" \
        LIBGL_ALWAYS_SOFTWARE=1 \
        STEAM_RUNTIME="$runtime" \
        STEAM_RUNTIME_SCOUT="$runtime" \
        STEAM_RUNTIME_LIBRARY_PATH="$runtime_libs" \
        PATH="$runtime_bins:/usr/local/bin:/usr/bin:/bin" \
        LD_LIBRARY_PATH="$client_root/ubuntu12_32:$client_root/ubuntu12_32/panorama:$runtime_libs" \
        "$client_loader" \
        "$client_root/ubuntu12_32/steam" \
        -offline \
        -skipinitialbootstrap \
        -nobootstrapperupdate \
        -noverifyfiles \
        -foreground \
        -no-cef-sandbox \
        "${cef_args[@]}"
}

if [[ "${1:-}" == --launch-client ]]; then
    launch_client "$2" "$3" "$4" "$5" "$6" "$7"
fi

run_dir="$(mktemp -d /tmp/cross86-steam-smoke.XXXXXX)"
runtime_dir="$run_dir/runtime"
steam_log="$run_dir/steam.log"
xvfb_log="$run_dir/xvfb.log"
screenshot="$run_dir/steam.png"
launcher_pid=
xvfb_pid=
passed=

cleanup() {
    if [[ -n "$launcher_pid" ]]; then
        kill -TERM -- "-$launcher_pid" >/dev/null 2>&1 || true
        sleep 0.2
        kill -KILL -- "-$launcher_pid" >/dev/null 2>&1 || true
        wait "$launcher_pid" >/dev/null 2>&1 || true
    fi
    if [[ -n "$xvfb_pid" ]]; then
        kill -TERM "$xvfb_pid" >/dev/null 2>&1 || true
        wait "$xvfb_pid" >/dev/null 2>&1 || true
    fi
    pkill -KILL -x steamwebhelper >/dev/null 2>&1 || true
    pkill -KILL -x steam >/dev/null 2>&1 || true
    if [[ -n "$passed" && "${CROSS86_STEAM_KEEP:-0}" != 1 ]]; then
        rm -rf "$run_dir"
    else
        echo "steam-smoke artifacts: $run_dir" >&2
    fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

for command in Xvfb xwininfo import convert setsid sudo unshare ip mount runuser; do
    command -v "$command" >/dev/null ||
        { echo "missing required command: $command" >&2; exit 2; }
done
[[ -x "$loader" ]] || { echo "loader is not executable: $loader" >&2; exit 2; }
[[ -x "$steam_root/ubuntu12_32/steam" ]] ||
    { echo "Steam client is not executable under: $steam_root" >&2; exit 2; }
sudo -n true 2>/dev/null ||
    { echo "passwordless sudo is required for the isolated network namespace" >&2; exit 2; }

if pgrep -x steam >/dev/null || pgrep -x steamwebhelper >/dev/null; then
    echo "Steam is already running; stop it before the smoke test" >&2
    exit 2
fi

mkdir -m 700 "$runtime_dir"
Xvfb "$display" -screen 0 1280x900x24 -nolisten tcp >"$xvfb_log" 2>&1 &
xvfb_pid=$!
sleep 0.5
kill -0 "$xvfb_pid" 2>/dev/null ||
    { echo "Xvfb failed to start" >&2; tail -40 "$xvfb_log" >&2; exit 1; }

started_ns="$(date +%s%N)"
setsid sudo -n unshare -n --pid --fork --mount-proc bash -c '
    set -e
    ip link set lo up
    test -z "$(ip -4 route show default)"
    cache_env=()
    if [[ -n "${12}" ]]; then
        cache_env+=(CROSS86_SHARED_CODE_CACHE="${12}")
    fi
    if [[ -n "${13}" ]]; then
        cache_env+=(CROSS86_CACHE_SOCKET="${13}")
    fi
    if [[ -n "${14}" ]]; then
        cache_env+=(CROSS86_COMPILE_STATS="${14}")
    fi
    if [[ -n "${11}" ]]; then
        mount --bind "${11}/lib/x86_64-linux-gnu" /lib/x86_64-linux-gnu
    fi
    exec runuser -u "$1" -- env -i \
        HOME="$2" \
        USER="$1" \
        LOGNAME="$1" \
        PATH=/usr/local/bin:/usr/bin:/bin \
        DISPLAY="$3" \
        XDG_RUNTIME_DIR="$4" \
        "${cache_env[@]}" \
        "$5" --launch-client "$6" "$7" "$3" "$8" "$9" "${10}"
' bash \
    "$USER" \
    "$HOME" \
    "$display" \
    "$runtime_dir" \
    "${BASH_SOURCE[0]}" \
    "$loader" \
    "$steam_root" \
    "$full_mode" \
    "$guest_rootfs" \
    "$guest_libs" \
    "$guest_x64_root" \
    "${CROSS86_SHARED_CODE_CACHE:-}" \
    "${CROSS86_CACHE_SOCKET:-}" \
    "${CROSS86_COMPILE_STATS:-}" \
    >"$steam_log" 2>&1 &
launcher_pid=$!

check_client() {
    if ! kill -0 "$launcher_pid" 2>/dev/null; then
        if wait "$launcher_pid"; then
            launcher_status=0
        else
            launcher_status=$?
        fi
        launcher_pid=
        echo "Steam exited during the compatibility check (status $launcher_status)" >&2
        tail -80 "$steam_log" >&2
        exit 1
    fi
    if grep -Eiq \
        "unsupported instruction|panicked at|fatal runtime error|segmentation fault|sigsegv|double free|malloc.*corrupt" \
        "$steam_log"
    then
        echo "Steam or cross86 reported an execution failure" >&2
        tail -80 "$steam_log" >&2
        exit 1
    fi
}

find_window_geometry() {
    DISPLAY="$display" xwininfo -root -tree 2>/dev/null |
        awk 'tolower($0) ~ /steam/ {
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^[0-9]+x[0-9]+[+-]/) {
                    split($i, position, /[+-]/)
                    split(position[1], dimensions, "x")
                    if (dimensions[1] >= 640 && dimensions[2] >= 400) {
                        print position[1]
                        exit
                    }
                }
            }
        }'
}

window_ready_ns=
deadline="$(( $(date +%s) + timeout_seconds ))"
while (( $(date +%s) < deadline )); do
    check_client
    geometry="$(find_window_geometry)"
    if [[ -n "$geometry" ]]; then
        window_ready_ns="$(date +%s%N)"
        break
    fi
    sleep 0.25
done

if [[ -z "$window_ready_ns" ]]; then
    echo "Steam did not publish a normal-sized window within ${timeout_seconds}s" >&2
    DISPLAY="$display" xwininfo -root -tree 2>/dev/null | tail -40 >&2 || true
    tail -80 "$steam_log" >&2
    exit 1
fi

settle_deadline="$(( $(date +%s) + settle_seconds ))"
while (( $(date +%s) < settle_deadline )); do
    check_client
    sleep 0.25
done

geometry="$(find_window_geometry)"
[[ -n "$geometry" ]] ||
    { echo "Steam did not retain or recreate a normal-sized window" >&2; exit 1; }

DISPLAY="$display" import -window root "$screenshot"
colors="$(convert "$screenshot" -resize 160x112! -format '%k' info:)"
if (( colors < 4 )); then
    echo "Steam published a blank or nearly uniform window (${colors} colors)" >&2
    exit 1
fi

startup_ms="$(( (window_ready_ns - started_ns) / 1000000 ))"
mode=fast
[[ "$full_mode" == 1 ]] && mode=full
passed=1
echo "steam-smoke: PASS mode=$mode window=$geometry startup=${startup_ms}ms settle=${settle_seconds}s colors=$colors network=isolated"

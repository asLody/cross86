#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:-/Users/me/Documents/llvm-mingw-20260728-ucrt-macos-universal}"
host="${CROSS86_CACHE_BENCH_HOST:-guf296.local}"
user="${CROSS86_CACHE_BENCH_USER:-GUF296}"
targets="${CROSS86_CACHE_BENCH_TARGETS:-32768}"
output="$root/target/windows-arm64ec-bench/code-cache-bench.exe"
remote_dir='C:\cross86-cache-bench'
remote_exe="$remote_dir\code-cache-bench.exe"
config_off="$remote_dir\cache-off.json"
config_on="$remote_dir\cache-on.json"
wine='/opt/wine-arm64ec/bin/wine'
service_exe='C:\windows\system32\cross86-cache-service.exe'

remote() {
    ssh "$user@$host" "$@"
}

build() {
    mkdir -p "$(dirname "$output")"
    "$toolchain/bin/x86_64-w64-mingw32-clang" \
        -O2 -g0 -Wall -Wextra -Werror \
        -o "$output" \
        "$root/benchmarks/windows-arm64ec/code-cache-bench.c" \
        "$root/benchmarks/windows-arm64ec/code-cache-bench-x64.S"
    "$toolchain/bin/llvm-readobj" --file-headers "$output" | grep -q 'Format: COFF-x86-64'
    echo "built $output"
}

push() {
    [[ -f "$output" ]] || build
    remote "mkdir -p \"\$HOME/.wine/drive_c/cross86-cache-bench\""
    scp "$output" "$user@$host:.wine/drive_c/cross86-cache-bench/code-cache-bench.exe"
    remote "printf '%s\n' '{\"version\":1,\"defaults\":{\"shared_code_cache\":false}}' >\"\$HOME/.wine/drive_c/cross86-cache-bench/cache-off.json\"; printf '%s\n' '{\"version\":1,\"defaults\":{\"shared_code_cache\":true}}' >\"\$HOME/.wine/drive_c/cross86-cache-bench/cache-on.json\""
}

stop_service() {
    remote "pkill -f '[c]ross86-cache-service.exe' 2>/dev/null || true"
}

start_service() {
    remote "pgrep -f '[c]ross86-cache-service.exe' >/dev/null || { nohup setsid '$wine' '$service_exe' >\"\$HOME/code-cache-bench-service.log\" 2>&1 </dev/null & sleep 2; }"
}

clear_cache() {
    stop_service
    remote "rm -rf \"\$HOME/.wine/drive_c/users/steamuser/AppData/Local/cross86/code-cache\""
}

run_case() {
    local label="$1"
    local config="$2"
    remote "label='$label' config='$config' exe='$remote_exe' targets='$targets' wine='$wine' bash -s" <<'REMOTE'
set -euo pipefail
begin="$(date +%s%N)"
result="$(mktemp)"
env CROSS86_CONFIG="$config" "$wine" "$exe" "$targets" >"$result"
row="$(tr -d '\r' <"$result" | tail -1)"
rm -f "$result"
end="$(date +%s%N)"
process_ms="$(( (end - begin) / 1000000 ))"
printf '{"case":"%s","process_ms":%s,"guest":%s}\n' "$label" "$process_ms" "$row"
REMOTE
}

run_off() {
    stop_service
    run_case off "$config_off"
}

run_cold() {
    clear_cache
    start_service
    run_case cold "$config_on"
}

run_hot() {
    start_service
    run_case hot "$config_on"
}

usage() {
    echo "usage: $0 {build|push|off|cold|hot|all|clear}"
}

case "${1:-}" in
    build) build ;;
    push) push ;;
    off) run_off ;;
    cold) run_cold ;;
    hot) run_hot ;;
    all) run_off; run_cold; run_hot ;;
    clear) clear_cache ;;
    *) usage; exit 2 ;;
esac

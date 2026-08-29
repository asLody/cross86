#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:-/Users/me/Documents/llvm-mingw-20260728-ucrt-macos-universal}"
host="${CROSS86_CACHE_BENCH_HOST:-guf296.local}"
user="${CROSS86_CACHE_BENCH_USER:-GUF296}"
scenario="${CROSS86_CACHE_BENCH_SCENARIO:-heavy}"
targets="${CROSS86_CACHE_BENCH_TARGETS:-}"
samples="${CROSS86_CACHE_BENCH_SAMPLES:-5}"
guest_cpu="${CROSS86_CACHE_BENCH_GUEST_CPU:-7}"
service_cpu="${CROSS86_CACHE_BENCH_SERVICE_CPU:-6}"
race_cpus="${CROSS86_CACHE_BENCH_RACE_CPUS:-2,3,4,7}"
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
    remote "pids=\$(ps -eo pid=,comm=,args= | awk '\$2 == \"main\" && index(\$0, \"cross86-cache-service.exe\") { print \$1 }'); [[ -z \"\$pids\" ]] || kill \$pids 2>/dev/null || true"
}

start_service() {
    remote "if ! ps -eo comm=,args= | awk '\$1 == \"main\" && index(\$0, \"cross86-cache-service.exe\") { found=1 } END { exit !found }'; then nohup setsid taskset -c '$service_cpu' '$wine' '$service_exe' >\"\$HOME/code-cache-bench-service.log\" 2>&1 </dev/null & sleep 2; fi"
}

clear_cache() {
    stop_service
    remote "rm -rf \"\$HOME/.wine/drive_c/users/steamuser/AppData/Local/cross86/code-cache\""
}

run_case() {
    local label="$1"
    local config="$2"
    local cpu="${3:-$guest_cpu}"
    remote "label='$label' config='$config' exe='$remote_exe' scenario='$scenario' targets='$targets' wine='$wine' guest_cpu='$cpu' bash -s" <<'REMOTE'
set -euo pipefail
begin="$(date +%s%N)"
result="$(mktemp)"
error="$(mktemp)"
args=("$scenario")
if [[ -n "$targets" ]]; then
    args+=("$targets")
fi
env CROSS86_CONFIG="$config" taskset -c "$guest_cpu" "$wine" "$exe" "${args[@]}" >"$result" 2>"$error" &
runner=$!
row=""
for ((tick = 0; tick < 12000; ++tick)); do
    row="$(tr -d '\r' <"$result" | sed -n '/^{/p' | tail -1)"
    if [[ -n "$row" ]]; then
        break
    fi
    if ! kill -0 "$runner" 2>/dev/null; then
        wait "$runner" || true
        echo "benchmark exited without a result" >&2
        cat "$error" >&2
        exit 1
    fi
    sleep 0.005
done
if [[ -z "$row" ]]; then
    echo "benchmark timed out" >&2
    kill "$runner" 2>/dev/null || true
    cat "$error" >&2
    exit 1
fi
end="$(date +%s%N)"
kill "$runner" 2>/dev/null || true
wait "$runner" 2>/dev/null || true
rm -f "$result" "$error"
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

run_compare() {
    run_cold
    for ((sample = 1; sample <= samples; ++sample)); do
        run_case "off-$sample" "$config_off"
        run_case "hot-$sample" "$config_on"
    done
}

run_restart() {
    clear_cache
    start_service
    run_case cold "$config_on"
    remote "'/opt/wine-arm64ec/bin/wineserver' -k >/dev/null 2>&1 || true"
    run_case restart "$config_on"
}

run_race() {
    clear_cache
    start_service
    local work
    work="$(mktemp -d)"
    local -a cpus
    IFS=',' read -r -a cpus <<<"$race_cpus"
    local pids=()
    for index in "${!cpus[@]}"; do
        run_case "race-$((index + 1))" "$config_on" "${cpus[index]}" \
            >"$work/$index.json" &
        pids+=("$!")
    done
    local status=0
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    for index in "${!cpus[@]}"; do
        cat "$work/$index.json"
    done
    rm -rf "$work"
    (( status == 0 )) || return "$status"
    run_case hot-after-race "$config_on"
}

usage() {
    echo "usage: $0 {build|push|off|cold|hot|compare|race|restart|all|clear}"
}

case "${1:-}" in
    build) build ;;
    push) push ;;
    off) run_off ;;
    cold) run_cold ;;
    hot) run_hot ;;
    compare) run_compare ;;
    race) run_race ;;
    restart) run_restart ;;
    all) run_off; run_cold; run_hot ;;
    clear) clear_cache ;;
    *) usage; exit 2 ;;
esac

#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ssh_tool="$root/scripts/windows-arm64ec/windows-ssh.sh"
toolchain="${LLVM_MINGW_ROOT:-}"
host="${CROSS86_WINDOWS_SSH_HOST:-10.211.55.6}"
user="${CROSS86_WINDOWS_SSH_USER:-me}"
identity="${CROSS86_WINDOWS_SSH_KEY:-}"
remote_root="${CROSS86_WINDOWS_ROOT:-C:\cross86}"
image="translator-bench.exe"
native_image="translator-bench-native.dll"
remote_root_slash="${remote_root//\\//}"
remote_exe="$remote_root_slash/$image"
source="$root/benchmarks/windows-arm64ec/translator-bench.c"
x64_asm="$root/benchmarks/windows-arm64ec/translator-bench-x64.S"
native_source="$root/benchmarks/windows-arm64ec/translator-bench-native.c"
output="$root/target/windows-arm64ec-bench/$image"
native_output="$root/target/windows-arm64ec-bench/$native_image"
reference_dll="${XTAJIT64SE_REFERENCE:-/Users/me/Documents/xtajit/xtajit64se.dll}"
cross86_dll="${CROSS86_WINDOWS_DLL:-$root/target/arm64ec-pc-windows-msvc/release-dev/cross86-arm64ec.dll}"
remote_reference="$remote_root_slash/xtajit64se-reference.dll"
remote_cross86="$remote_root_slash/cross86-arm64ec-bench.dll"
remote_reference_win="$remote_root\xtajit64se-reference.dll"
remote_cross86_win="$remote_root\cross86-arm64ec-bench.dll"
system_slot='C:\Windows\System32\cross86-arm64ec.dll'
duration_ms="${CROSS86_BENCH_DURATION_MS:-1000}"
samples="${CROSS86_BENCH_SAMPLES:-7}"
warmups="${CROSS86_BENCH_WARMUPS:-2}"
threads="${CROSS86_BENCH_THREADS:-4}"
scenarios=(
  noop integer division callret indirect branch memory vector avx2-int avx-fma
  x87-arithmetic x87-stack x87-transcendental string atomic threads
  tsc cpuid winapi winapi-qpc winapi-threadid coldcode dispatch-wide
  native-leaf native-indirect native-exit native-stub-leaf native-stub-exit
  native-fp-control native-fp-status native-threaded
  native-args native-roundtrip native-callback-loop
  readfile readfile-code flush-data protect map smc
)

ssh_args=(-o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=2)
if [[ -n "$identity" ]]; then
  ssh_args+=(-i "$identity")
fi

require_toolchain() {
  [[ -n "$toolchain" ]] || {
    echo "set LLVM_MINGW_ROOT to the LLVM-MinGW installation" >&2
    exit 2
  }
}

build() {
  require_toolchain
  mkdir -p "$(dirname "$output")"
  "$toolchain/bin/x86_64-w64-mingw32-clang" \
    -O2 -g0 -Wall -Wextra -Werror \
    -o "$output" "$source" "$x64_asm"
  "$toolchain/bin/arm64ec-w64-mingw32-clang" \
    -shared -O2 -g0 -Wall -Wextra -Werror \
    -o "$native_output" "$native_source"
  "$toolchain/bin/llvm-readobj" --file-headers "$output" | \
    grep -q 'Format: COFF-x86-64'
  "$toolchain/bin/llvm-readobj" --file-headers "$native_output" | \
    grep -q 'Format: COFF-ARM64EC'
  echo "built $output and $native_output"
}

push() {
  [[ -f "$output" && -f "$native_output" ]] || build
  [[ -f "$reference_dll" ]] || {
    echo "missing xtajit reference DLL: $reference_dll" >&2
    exit 1
  }
  [[ -f "$cross86_dll" ]] || {
    echo "missing cross86 DLL: $cross86_dll" >&2
    exit 1
  }
  ssh "${ssh_args[@]}" "$user@$host" \
    "powershell.exe -NoLogo -NoProfile -NonInteractive -Command \"New-Item -ItemType Directory -Force '$remote_root' | Out-Null\""
  scp "${ssh_args[@]}" "$output" "$user@$host:$remote_exe"
  scp "${ssh_args[@]}" "$native_output" "$user@$host:$remote_root_slash/$native_image"
  scp "${ssh_args[@]}" "$reference_dll" "$user@$host:$remote_reference"
  scp "${ssh_args[@]}" "$cross86_dll" "$user@$host:$remote_cross86"
}

select_engine() {
  local source
  case "$1" in
    cross86) source="$remote_cross86_win" ;;
    xtajit) source="$remote_reference_win" ;;
    *) echo "unknown engine: $1" >&2; exit 2 ;;
  esac
  "$ssh_tool" ps "
    Copy-Item -Force '$source' '$system_slot'
    \$sourceHash = (Get-FileHash '$source').Hash
    \$installedHash = (Get-FileHash '$system_slot').Hash
    if (\$sourceHash -ne \$installedHash) { throw 'translator slot hash mismatch' }
  " >/dev/null
  "$ssh_tool" map "$image" >/dev/null
}

run_one() {
  local engine="$1"
  local scenario="$2"
  local iterations="${3:-}"
  local workload="--duration-ms $duration_ms"
  if [[ -n "$iterations" ]]; then
    workload="--iterations $iterations"
  fi
  "$ssh_tool" exec cmd.exe /d /s /c \
    "$remote_exe --engine $engine --scenario $scenario $workload --threads $threads"
}

json_iterations() {
  sed -n 's/.*"iterations":\([0-9][0-9]*\).*/\1/p'
}

write_metadata() {
  local path="$1"
  "$ssh_tool" ps "
    \$os = Get-CimInstance Win32_OperatingSystem
    \$cpu = Get-CimInstance Win32_ComputerSystem
    \$files = @(
      'C:\Windows\System32\xtajit64.dll',
      'C:\Windows\System32\xtajit64se.dll',
      'C:\Windows\System32\cross86-arm64ec.dll',
      'C:\cross86\xtajit64se-reference.dll',
      'C:\cross86\cross86-arm64ec-bench.dll'
    )
    [ordered]@{
      schema = 1
      timestamp_utc = [DateTime]::UtcNow.ToString('o')
      os_build = \$os.BuildNumber
      logical_processors = \$cpu.NumberOfLogicalProcessors
      duration_ms = $duration_ms
      samples = $samples
      warmups = $warmups
      threads = $threads
      dlls = @(\$files | Where-Object { Test-Path \$_ } | ForEach-Object {
        [ordered]@{ path = \$_; sha256 = (Get-FileHash \$_).Hash }
      })
    } | ConvertTo-Json -Depth 4 -Compress
  " | grep '^{' >"$path"
}

run_matrix() {
  local engine_filter="${1:-both}"
  local scenario_filter="${2:-all}"
  local timestamp
  local result_dir
  local output_file
  local calibration_file
  timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
  result_dir="$root/target/benchmarks/windows-arm64ec"
  output_file="$result_dir/$timestamp.jsonl"
  calibration_file="$result_dir/$timestamp.calibration.jsonl"
  mkdir -p "$result_dir"
  write_metadata "$result_dir/$timestamp.meta.json"

  restore_mapping() {
    select_engine cross86 >/dev/null 2>&1 || true
    "$ssh_tool" unmap "$image" >/dev/null 2>&1 || true
  }
  trap restore_mapping EXIT INT TERM

  local engines=(xtajit cross86)
  if [[ "$engine_filter" != both ]]; then
    engines=("$engine_filter")
  fi
  local selected=("${scenarios[@]}")
  if [[ "$scenario_filter" != all ]]; then
    selected=("$scenario_filter")
  fi

  for scenario in "${selected[@]}"; do
    local common_iterations=""
    for engine in "${engines[@]}"; do
      select_engine "$engine"
      row="$(run_one "$engine" "$scenario" | tr -d '\r' | grep '^{' | tail -1)"
      [[ -n "$row" ]] || { echo "missing calibration result for $engine/$scenario" >&2; exit 1; }
      printf '%s\n' "$row" >>"$calibration_file"
      iterations="$(printf '%s\n' "$row" | json_iterations)"
      [[ "$iterations" =~ ^[1-9][0-9]*$ ]] || {
        echo "invalid calibration iterations for $engine/$scenario" >&2
        exit 1
      }
      if [[ -z "$common_iterations" || "$iterations" -lt "$common_iterations" ]]; then
        common_iterations="$iterations"
      fi
    done

    for ((i = 0; i < warmups; ++i)); do
      local round_engines=("${engines[@]}")
      if [[ ${#engines[@]} -eq 2 && $((i % 2)) -eq 1 ]]; then
        round_engines=("${engines[1]}" "${engines[0]}")
      fi
      for engine in "${round_engines[@]}"; do
        select_engine "$engine"
        run_one "$engine" "$scenario" "$common_iterations" >/dev/null
      done
    done
    for ((i = 0; i < samples; ++i)); do
      local round_engines=("${engines[@]}")
      if [[ ${#engines[@]} -eq 2 && $((i % 2)) -eq 1 ]]; then
        round_engines=("${engines[1]}" "${engines[0]}")
      fi
      for engine in "${round_engines[@]}"; do
        select_engine "$engine"
        row="$(run_one "$engine" "$scenario" "$common_iterations" | tr -d '\r' | grep '^{' | tail -1)"
        [[ -n "$row" ]] || { echo "missing JSON result for $engine/$scenario" >&2; exit 1; }
        printf '%s\n' "$row" | tee -a "$output_file"
      done
    done
  done
  restore_mapping
  trap - EXIT INT TERM
  python3 "$root/scripts/windows-arm64ec/summarize-translator-bench.py" "$output_file"
  echo "calibration=$calibration_file"
  echo "results=$output_file"
}

usage() {
  cat <<EOF
usage: $0 <command> [args]

commands:
  build                         build the x64 benchmark payload
  push                          upload it to the Windows VM
  run [both|xtajit|cross86] [all|scenario]
  all [both|xtajit|cross86] [all|scenario]

environment:
  LLVM_MINGW_ROOT               LLVM-MinGW root (required for build)
  CROSS86_BENCH_DURATION_MS     target calibration duration (default: 1000)
  CROSS86_BENCH_SAMPLES         measured process samples (default: 7)
  CROSS86_BENCH_WARMUPS         warmup process samples (default: 2)
  CROSS86_BENCH_THREADS         worker count for threads scenario (default: 4)
  XTAJIT64SE_REFERENCE          exact xtajit DLL used for the xtajit engine
  CROSS86_WINDOWS_DLL           exact cross86 DLL used for the cross86 engine
EOF
}

command="${1:-}"
shift || true
case "$command" in
  build) build ;;
  push) push ;;
  run) run_matrix "${1:-both}" "${2:-all}" ;;
  all) build; push; run_matrix "${1:-both}" "${2:-all}" ;;
  *) usage; [[ -z "$command" ]] ;;
esac

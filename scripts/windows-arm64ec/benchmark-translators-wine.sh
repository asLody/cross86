#!/usr/bin/env bash
# Runs translator-bench under Wine (for example on macOS), one engine per
# invocation. The caller picks the engine through the Wine prefix and
# environment: an ARM64EC Wine with FEX or cross86 (cross86-arm64ec.dll / WINEDLLPATH
# and the prefix's system32/unix library links), or an x86_64 Wine under
# Rosetta with the x64 build of the native helper.
#
#   benchmark-translators-wine.sh build [arm64ec|x64]
#   benchmark-translators-wine.sh run ENGINE [SCENARIO...]
#
# run needs WINEPREFIX and WINE (the wine executable). It copies the images to
# $WINEPREFIX/drive_c/translator-bench, calibrates each scenario once and
# appends CROSS86_BENCH_SAMPLES measured rows per scenario to
# $CROSS86_BENCH_OUT/ENGINE.jsonl (calibration rows go to
# ENGINE.calibration.jsonl). Summarize several engines with
#   summarize-translator-bench.py --baseline ENGINE OUT/*.jsonl
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:-}"
build_dir="${CROSS86_BENCH_BUILD:-$root/target/windows-arm64ec-bench}"
out_dir="${CROSS86_BENCH_OUT:-$root/target/benchmarks/wine}"
native="${CROSS86_BENCH_NATIVE:-arm64ec}"
duration_ms="${CROSS86_BENCH_DURATION_MS:-1000}"
samples="${CROSS86_BENCH_SAMPLES:-5}"
threads="${CROSS86_BENCH_THREADS:-4}"
source="$root/benchmarks/windows-arm64ec/translator-bench.c"
x64_asm="$root/benchmarks/windows-arm64ec/translator-bench-x64.S"
native_source="$root/benchmarks/windows-arm64ec/translator-bench-native.c"
# Same order as benchmark-translators.sh.
scenarios=(
  noop integer division callret indirect branch memory vector avx2-int avx-fma
  x87-arithmetic x87-stack x87-transcendental string atomic threads
  tsc cpuid winapi winapi-qpc winapi-threadid coldcode dispatch-wide
  native-leaf native-indirect native-exit native-stub-leaf native-stub-exit
  native-fp-control native-fp-status native-threaded
  native-args native-roundtrip native-callback-loop
  readfile readfile-code flush-data protect map smc
)

build() {
  local kind="${1:-$native}"
  [[ -n "$toolchain" ]] || { echo "set LLVM_MINGW_ROOT to the LLVM-MinGW installation" >&2; exit 2; }
  mkdir -p "$build_dir/$kind"
  "$toolchain/bin/x86_64-w64-mingw32-clang" -O2 -g0 -Wall -Wextra -Werror \
    -o "$build_dir/$kind/translator-bench.exe" "$source" "$x64_asm"
  case "$kind" in
    arm64ec)
      "$toolchain/bin/arm64ec-w64-mingw32-clang" -shared -O2 -g0 -Wall -Wextra -Werror \
        -o "$build_dir/$kind/translator-bench-native.dll" "$native_source" ;;
    x64)
      "$toolchain/bin/x86_64-w64-mingw32-clang" -shared -O2 -g0 -Wall -Wextra -Werror \
        -DBENCH_NATIVE_X64_BASELINE -o "$build_dir/$kind/translator-bench-native.dll" "$native_source" ;;
    *) echo "unknown native helper kind: $kind" >&2; exit 2 ;;
  esac
  echo "built $build_dir/$kind"
}

# Runs one benchmark process; its JSONL row is appended to the Windows path $2.
bench() {
  local engine="$1" output="$2"
  shift 2
  "$WINE" 'C:\translator-bench\translator-bench.exe' --engine "$engine" --threads "$threads" \
    --output "$output" "$@" >>"$out_dir/$engine.wine.log" 2>&1
}

run() {
  local engine="${1:?engine name}"
  shift
  : "${WINEPREFIX:?set WINEPREFIX}" "${WINE:?set WINE to the wine executable}"
  export WINEPREFIX
  [[ -f "$build_dir/$native/translator-bench.exe" ]] || build "$native"
  local dest="$WINEPREFIX/drive_c/translator-bench"
  mkdir -p "$dest" "$out_dir"
  cp "$build_dir/$native/translator-bench.exe" "$build_dir/$native/translator-bench-native.dll" "$dest/"
  local selected=("$@")
  [[ ${#selected[@]} -gt 0 ]] || selected=("${scenarios[@]}")
  local scenario iterations i
  for scenario in "${selected[@]}"; do
    rm -f "$dest/calibration.jsonl" "$dest/samples.jsonl"
    if ! bench "$engine" 'C:\translator-bench\calibration.jsonl' --scenario "$scenario" --duration-ms "$duration_ms"; then
      echo "$engine $scenario: calibration failed (see $out_dir/$engine.wine.log)" >&2
      continue
    fi
    cat "$dest/calibration.jsonl" >>"$out_dir/$engine.calibration.jsonl"
    iterations="$(sed -n 's/.*"iterations":\([0-9][0-9]*\).*/\1/p' "$dest/calibration.jsonl")"
    for ((i = 0; i < samples; ++i)); do
      bench "$engine" 'C:\translator-bench\samples.jsonl' --scenario "$scenario" --iterations "$iterations" ||
        echo "$engine $scenario: sample $i failed" >&2
    done
    [[ -f "$dest/samples.jsonl" ]] && cat "$dest/samples.jsonl" >>"$out_dir/$engine.jsonl"
    echo "$engine $scenario: $iterations iterations, $(wc -l <"$dest/samples.jsonl" 2>/dev/null || echo 0) samples"
  done
}

case "${1:-}" in
  build) shift; build "$@" ;;
  run) shift; run "$@" ;;
  *) sed -n '2,17p' "$0" >&2; exit 2 ;;
esac

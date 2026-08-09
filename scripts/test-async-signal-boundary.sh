#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
loader="${CROSS86_LOADER:-$repo_root/target/release/loader-linux}"
source_file="$repo_root/scripts/guests/async-signal-boundary.c"
avx_source="$repo_root/scripts/guests/async-signal-avx.S"
output="${TMPDIR:-/tmp}/cross86-async-signal-boundary-x86_64"
runs="${CROSS86_SIGNAL_TEST_RUNS:-10}"

if [[ ! -x "$loader" ]]; then
  echo "loader not executable: $loader" >&2
  exit 1
fi

if [[ -n "${CC:-}" ]]; then
  compiler="$CC"
elif command -v x86_64-linux-gnu-gcc >/dev/null 2>&1; then
  compiler=x86_64-linux-gnu-gcc
elif [[ "$(uname -m)" == "x86_64" ]] && command -v gcc >/dev/null 2>&1; then
  compiler=gcc
else
  echo "set CC to an x86-64 Linux C compiler" >&2
  exit 1
fi

"$compiler" -O2 -static -no-pie -o "$output" "$source_file" "$avx_source"
for ((run = 1; run <= runs; run++)); do
  timeout 20s "$loader" "$output"
done

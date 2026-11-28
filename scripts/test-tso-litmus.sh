#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib-loader.sh"
loader="$(resolve_cross86_loader "$repo_root")"
source_file="$repo_root/scripts/guests/tso-litmus.c"
output="$(mktemp "${TMPDIR:-/tmp}/cross86-tso-litmus-x86_64.XXXXXX")"
mode="${1:-Relaxed}"
test_name="${2:-all}"
iterations="${3:-100000}"
cold="${4:-}"

cleanup() {
    rm -f "$output"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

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

"$compiler" \
    -std=c11 \
    -O2 \
    -static \
    -no-pie \
    -pthread \
    -o "$output" \
    "$source_file"

env \
    CROSS86_TSO_MODE="$mode" \
    ${cold:+TSO_LITMUS_COLD=1} \
    "$loader" \
    "$output" \
    "$test_name" \
    "$iterations"

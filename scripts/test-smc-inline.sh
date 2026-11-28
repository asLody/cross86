#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib-loader.sh"
loader="$(resolve_cross86_loader "$repo_root")"
guest="$(mktemp "${TMPDIR:-/tmp}/cross86-smc-inline-x86_64.XXXXXX")"
iterations="${1:-1000}"

cleanup() {
    rm -f "$guest"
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
    echo "set CC to an x86-64 Linux compiler" >&2
    exit 1
fi

"$compiler" -O2 -fno-pie -no-pie "$repo_root/scripts/guests/smc-inline-bench.c" -o "$guest"
if [[ "$(uname -m)" == "x86_64" ]]; then
    echo "native"
    "$guest" "$iterations"
fi
echo "cross86"
"$loader" "$guest" "$iterations"

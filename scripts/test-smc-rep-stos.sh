#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
loader="${CROSS86_LOADER:-$repo_root/target/release/loader-linux}"
source_file="$repo_root/scripts/guests/smc-rep-stos.c"
guest="${TMPDIR:-/tmp}/cross86-smc-rep-stos-x86_64"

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

"$compiler" -O2 -fno-pie -no-pie "$source_file" -o "$guest"
timeout 20s "$loader" "$guest"
echo "smc-rep-stos-ok"

#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_file="$repo_root/scripts/guests/tso-ordering.c"
guest="${CROSS86_TSO_GUEST:-$repo_root/target/tso-guests/tso-ordering-x86_64}"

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

mkdir -p "$(dirname "$guest")"
"$compiler" \
    -std=c11 \
    -O2 \
    -mavx \
    -static \
    -no-pie \
    -pthread \
    -Wall \
    -Wextra \
    -Werror \
    -o "$guest" \
    "$source_file"

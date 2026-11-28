#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$repo_root/scripts/lib-loader.sh"
loader="$(resolve_cross86_loader "$repo_root")"
guest="${CROSS86_TSO_GUEST:-$repo_root/target/tso-guests/tso-ordering-x86_64}"
source_file="$repo_root/scripts/guests/tso-ordering.c"
mode="${1:-Relaxed}"
test_name="${2:-all}"
slots="${3:-2000000}"

case "$mode" in
    Relaxed)
        expectation=relaxed
        ;;
    AcqRel|Barriered)
        expectation=tso
        ;;
    *)
        echo "unknown TSO mode: $mode" >&2
        exit 2
        ;;
esac

if [[ ! -x "$loader" ]]; then
    echo "loader not executable: $loader" >&2
    exit 1
fi

case "$(uname -m)" in
    aarch64|arm64)
        ;;
    *)
        echo "run TSO ordering tests from a native ARM64 host" >&2
        exit 1
        ;;
esac

if [[ ! -x "$guest" || "$source_file" -nt "$guest" ]]; then
    echo "TSO guest is missing or stale: $guest" >&2
    echo "run scripts/build-tso-ordering-guest.sh with an x86-64 compiler" >&2
    exit 1
fi

exec env \
    CROSS86_TSO_MODE="$mode" \
    "$loader" \
    "$guest" \
    "$test_name" \
    "$expectation" \
    "$slots"

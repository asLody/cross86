#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd)
BUILD_DIR=${BUILD_DIR:-"$REPO_ROOT/target/rockstar-ipc-path-hot"}
CROSS86_BIN=${CROSS86_BIN:-"$REPO_ROOT/target/release/loader-linux"}
FEX_BIN=${FEX_BIN:-$(command -v FEX || true)}

if [[ -z "$FEX_BIN" || ! -x "$FEX_BIN" ]]; then
  echo "Set FEX_BIN to the FEX executable" >&2
  exit 2
fi
if [[ ! -x "$CROSS86_BIN" ]]; then
  echo "cross86 loader not found: $CROSS86_BIN" >&2
  exit 2
fi
command -v nasm >/dev/null
command -v ld.lld >/dev/null

mkdir -p "$BUILD_DIR"
nasm -f elf64 \
  -o "$BUILD_DIR/rockstar_ipc_path_hot.o" \
  "$SCRIPT_DIR/rockstar_ipc_path_hot.asm"
ld.lld -m elf_x86_64 -static \
  -o "$BUILD_DIR/rockstar_ipc_path_hot" \
  "$BUILD_DIR/rockstar_ipc_path_hot.o"

expected="rockstar-ipc-path: ok"
cross_output=$(env \
  CROSS86_HOST_FEATURES="${CROSS86_HOST_FEATURES:-+AVX}" \
  "$CROSS86_BIN" "$BUILD_DIR/rockstar_ipc_path_hot")
fex_output=$("$FEX_BIN" "$BUILD_DIR/rockstar_ipc_path_hot")

printf 'cross86: %s\n' "$cross_output"
printf 'FEX:     %s\n' "$fex_output"

if [[ "$cross_output" != "$expected" || "$fex_output" != "$expected" ]]; then
  exit 1
fi

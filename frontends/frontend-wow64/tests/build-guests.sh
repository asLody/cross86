#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:?set LLVM_MINGW_ROOT to the LLVM-MinGW installation}"
out="${WOW64_TEST_BIN_DIR:-$root/target/wow64-tests}"
cc="$toolchain/bin/i686-w64-mingw32-clang"
guest="$root/frontends/frontend-wow64/tests/guest"

if [[ ! -x "$cc" ]]; then
  echo "missing i686 LLVM-MinGW compiler: $cc" >&2
  exit 2
fi

mkdir -p "$out"
"$cc" "$guest/config.c" -O2 -o "$out/config.exe"
"$cc" "$guest/hello.c" -O2 -o "$out/hello.exe"
"$cc" "$guest/thread-context.c" -O2 -o "$out/thread-context.exe"
"$cc" "$guest/exception.c" "$guest/exception.S" -O2 -o "$out/exception.exe"
"$cc" "$guest/smc.c" -O2 -o "$out/smc.exe"
"$cc" "$guest/smc-race.c" -O2 -o "$out/smc-race.exe"
"$cc" "$guest/unaligned.c" -O2 -o "$out/unaligned.exe"
"$cc" "$guest/x87-store.c" -O2 -o "$out/x87-store.exe"
"$cc" "$guest/x87-compare.c" -O2 -o "$out/x87-compare.exe"
"$cc" "$guest/processor.c" -O2 -o "$out/processor.exe"
"$cc" "$guest/features.c" -O2 -o "$out/features.exe"
"$cc" "$guest/tf.c" "$guest/tf.S" -O2 -o "$out/tf.exe"
"$cc" "$guest/guard-stack.c" -O2 -o "$out/guard-stack.exe"
"$cc" "$guest/xstate.c" -O2 -o "$out/xstate.exe"

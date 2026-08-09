#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:-$HOME/opt/llvm-mingw-20260616-ucrt-ubuntu-22.04-aarch64}"
profile="${PROFILE:-debug}"
target="arm64ec-pc-windows-msvc"
clang="$toolchain/bin/arm64ec-w64-mingw32-clang"
dlltool="$toolchain/bin/arm64ec-w64-mingw32-dlltool"
builtins="$("$clang" --print-libgcc-file-name)"

export CC_arm64ec_pc_windows_msvc="$clang"
export AR_arm64ec_pc_windows_msvc="$toolchain/bin/llvm-lib"
export ARFLAGS_arm64ec_pc_windows_msvc="/machine:arm64ec"

cargo build \
  --manifest-path "$root/Cargo.toml" \
  --package frontend-arm64ec \
  --target "$target" \
  ${CARGO_PROFILE_FLAG:-}

out="$root/target/$target/$profile"
"$clang" -c -O2 "$root/frontends/frontend-arm64ec/entry.S" -o "$out/arm64ec-entry.o"
"$clang" -c -O2 "$root/frontends/frontend-arm64ec/load-config.S" -o "$out/arm64ec-load-config.o"
"$dlltool" \
  -d "$root/frontends/frontend-arm64ec/ntdll.def" \
  -k \
  -l "$out/ntdll-arm64ec.lib"
"$clang" \
  -shared \
  -nostdlib \
  -nostartfiles \
  -nodefaultlibs \
  -o "$out/libarm64ecfex.dll" \
  "$out/arm64ec-entry.o" \
  "$out/arm64ec-load-config.o" \
  "$out/frontend_arm64ec.lib" \
  "$root/frontends/frontend-arm64ec/exports.def" \
  "$out/ntdll-arm64ec.lib" \
  -lntdll \
  "$builtins"

printf 'Wine builtin DLL\\0\\0\\0\\0\\0\\0\\0\\0\\0\\0\\0\\0\\0\\0\\0\\0' \
  | dd bs=32 count=1 seek=2 conv=notrunc of="$out/libarm64ecfex.dll" status=none

echo "$out/libarm64ecfex.dll"

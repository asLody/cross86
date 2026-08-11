#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:?set LLVM_MINGW_ROOT to llvm-mingw}"
profile="${PROFILE:-dev}"
target="aarch64-pc-windows-msvc"
clang="$toolchain/bin/aarch64-w64-mingw32-clang"
linker="$toolchain/bin/lld-link"
dlltool="$toolchain/bin/llvm-dlltool"
builtins="$("$clang" --print-libgcc-file-name)"

export CC_aarch64_pc_windows_msvc="$clang"
export AR_aarch64_pc_windows_msvc="$toolchain/bin/llvm-lib"
export ARFLAGS_aarch64_pc_windows_msvc="/machine:arm64"

cargo build \
  --manifest-path "$root/Cargo.toml" \
  --package frontend-wow64 \
  --target "$target" \
  --profile "$profile"

case "$profile" in
  dev) output_profile=debug ;;
  *) output_profile="$profile" ;;
esac
out="$root/target/$target/$output_profile"
mkdir -p "$out"
"$clang" -c -O2 "$root/frontends/frontend-wow64/entry.S" -o "$out/wow64-entry.o"
"$dlltool" -m arm64 \
  -d "$root/frontends/frontend-wow64/wow64.def" \
  -l "$out/libwow64.a"
"$linker" \
  /machine:arm64 \
  /dll \
  /noentry \
  /nodefaultlib \
  "/def:$root/frontends/frontend-wow64/exports.def" \
  "/out:$out/libwow64fex.dll" \
  "/map:$out/libwow64fex.map" \
  "$out/wow64-entry.o" \
  "$out/frontend_wow64.lib" \
  "$out/libwow64.a" \
  "$toolchain/aarch64-w64-mingw32/lib/libntdll.a" \
  "$builtins"

printf 'Wine builtin DLL\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0' \
  | dd bs=32 count=1 seek=2 conv=notrunc of="$out/libwow64fex.dll" status=none
cp "$out/libwow64fex.dll" "$out/xtajitse.dll"

echo "$out/libwow64fex.dll"

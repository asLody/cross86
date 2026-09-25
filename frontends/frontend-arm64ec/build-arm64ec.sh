#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:?set LLVM_MINGW_ROOT to an LLVM-MinGW toolchain with ARM64X support}"
profile="${PROFILE:-dev}"
target="arm64ec-pc-windows-msvc"
service_target="aarch64-pc-windows-gnullvm"
clang="$toolchain/bin/arm64ec-w64-mingw32-clang"
native_clang="$toolchain/bin/aarch64-w64-mingw32-clang"
arm64ec_dlltool="$toolchain/bin/arm64ec-w64-mingw32-dlltool"
linker="$toolchain/bin/lld-link"
builtins="$("$clang" --print-libgcc-file-name)"
ntdll_import="$("$clang" -print-file-name=libntdll.a)"
kernel32_import="$("$clang" -print-file-name=libkernel32.a)"
[[ -f "$ntdll_import" ]] || {
  echo "ARM64EC compiler did not provide libntdll.a: $ntdll_import" >&2
  exit 1
}
[[ -f "$kernel32_import" ]] || {
  echo "ARM64EC compiler did not provide libkernel32.a: $kernel32_import" >&2
  exit 1
}

export CC_arm64ec_pc_windows_msvc="$clang"
export AR_arm64ec_pc_windows_msvc="$toolchain/bin/llvm-lib"
export ARFLAGS_arm64ec_pc_windows_msvc="/machine:arm64ec"
export CC_aarch64_pc_windows_gnullvm="$native_clang"
export AR_aarch64_pc_windows_gnullvm="$toolchain/bin/llvm-ar"
export CARGO_TARGET_AARCH64_PC_WINDOWS_GNULLVM_LINKER="$native_clang"

cargo_args=(
  --manifest-path "$root/Cargo.toml" \
  --package frontend-arm64ec \
  --target "$target" \
  --profile "$profile"
)
cargo build "${cargo_args[@]}"
service_rustflags="${RUSTFLAGS:-}"
RUSTFLAGS="${service_rustflags:+$service_rustflags }-C target-feature=+crt-static" cargo build \
  --manifest-path "$root/Cargo.toml" \
  --package code-cache \
  --bin cross86-cache-service \
  --target "$service_target" \
  --profile "$profile"

case "$profile" in
  dev) output_profile=debug ;;
  *) output_profile="$profile" ;;
esac
out="$root/target/$target/$output_profile"
service_out="$root/target/$service_target/$output_profile/cross86-cache-service.exe"
mkdir -p "$out"
"$arm64ec_dlltool" \
  -d "$root/frontends/frontend-arm64ec/ntdll-cross86.def" \
  -k \
  -l "$out/libntdll-cross86.a"
"$clang" -c -O2 "$root/frontends/frontend-arm64ec/entry.S" -o "$out/arm64ec-entry.o"
"$clang" -c -O2 "$root/frontends/frontend-arm64ec/exports-arm64ec.S" -o "$out/arm64ec-exports.o"
"$clang" -c -O2 "$root/frontends/frontend-arm64ec/load-config.S" -o "$out/arm64ec-load-config.o"
"$native_clang" -c -O2 "$root/frontends/frontend-arm64ec/native-load-config.S" -o "$out/arm64-load-config.o"
"$linker" \
  /machine:arm64x \
  /dll \
  /noentry \
  /nodefaultlib \
  "/out:$out/xtajit64se.dll" \
  "/map:$out/xtajit64se.map" \
  "$out/arm64-load-config.o" \
  "$out/arm64ec-entry.o" \
  "$out/arm64ec-exports.o" \
  "$out/arm64ec-load-config.o" \
  "$out/frontend_arm64ec.lib" \
  "$out/libntdll-cross86.a" \
  "$ntdll_import" \
  "$kernel32_import" \
  "$builtins"

printf 'Wine builtin DLL\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0' \
  | dd bs=32 count=1 seek=2 conv=notrunc of="$out/xtajit64se.dll" status=none
cp "$out/xtajit64se.dll" "$out/libarm64ecfex.dll"
cp "$service_out" "$out/cross86-cache-service.exe"

# Wine on Darwin loads aarch64-unix/libarm64ecfex.so next to the builtin DLL.
if [[ "$(uname -s)" == Darwin ]]; then
  unixlib="$out/libarm64ecfex.so"
  xcrun clang -arch arm64 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET:-12.0}" \
    -O2 -Wall -Werror -dynamiclib -install_name @rpath/libarm64ecfex.so \
    -o "$unixlib" "$root/frontends/frontend-arm64ec/unixlib-darwin.c"
  nm -gU "$unixlib" | grep -q '___wine_unix_call_funcs' || {
    echo "Darwin unix library does not export __wine_unix_call_funcs: $unixlib" >&2
    exit 1
  }
  echo "$unixlib"
fi

echo "$out/xtajit64se.dll"

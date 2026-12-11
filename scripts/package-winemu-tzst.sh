#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
profile="${PROFILE:-release-dev}"
skip_build="${SKIP_BUILD:-0}"

if [[ "$skip_build" != "1" ]]; then
  : "${LLVM_MINGW_ROOT:?set LLVM_MINGW_ROOT to an LLVM-MinGW toolchain with ARM64X support}"
  PROFILE="$profile" bash "$root/frontends/frontend-wow64/build-wow64.sh"
  PROFILE="$profile" bash "$root/frontends/frontend-arm64ec/build-arm64ec.sh"
fi

case "$profile" in
  dev) output_profile=debug ;;
  *) output_profile="$profile" ;;
esac

arm64ec_dir="$root/target/arm64ec-pc-windows-msvc/$output_profile"
wow64_dir="$root/target/aarch64-pc-windows-msvc/$output_profile"
rev="${CROSS86_PACKAGE_VERSION:-$(git -C "$root" rev-parse --short=8 HEAD)}"
out_dir="${CROSS86_PACKAGE_OUT_DIR:-$root/target/packages}"
mkdir -p "$out_dir"
archive="${1:-$out_dir/cross86-$rev.tzst}"

stage="$(mktemp -d "${TMPDIR:-/tmp}/cross86-pack.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

cp "$arm64ec_dir/cross86-arm64ec.dll" "$stage/"
cp "$wow64_dir/cross86-wow64.dll" "$stage/"
if [[ "${INCLUDE_CACHE_SERVICE:-1}" == "1" && -f "$arm64ec_dir/cross86-cache-service.exe" ]]; then
  cp "$arm64ec_dir/cross86-cache-service.exe" "$stage/"
fi

entries=(cross86-arm64ec.dll cross86-wow64.dll)
if [[ -f "$stage/cross86-cache-service.exe" ]]; then
  entries+=(cross86-cache-service.exe)
fi

COPYFILE_DISABLE=1 tar --zstd -cf "$archive" -C "$stage" "${entries[@]}"
if command -v sha256sum >/dev/null 2>&1; then
  sha="$(sha256sum "$archive" | awk '{print $1}')"
else
  sha="$(shasum -a 256 "$archive" | awk '{print $1}')"
fi
printf 'archive=%s\nversion=%s\nsha256=%s\n' "$archive" "$rev" "$sha"

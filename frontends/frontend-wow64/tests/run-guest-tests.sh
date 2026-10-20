#!/usr/bin/env bash
set -euo pipefail

wine="${WINE_LOADER:?set WINE_LOADER to the native AArch64 Wine loader}"
wineserver="${WINESERVER:?set WINESERVER to the matching wineserver}"
prefix="${WINEPREFIX:?set WINEPREFIX to an isolated test prefix}"
dll="${CROSS86_WOW64_DLL:?set CROSS86_WOW64_DLL to libwow64fex.dll}"
bins="${WOW64_TEST_BIN_DIR:?set WOW64_TEST_BIN_DIR to the compiled guest directory}"
run="$(mktemp -d "${TMPDIR:-/tmp}/cross86-wow64-tests.XXXXXX")"

cleanup() {
  "$wineserver" -k >/dev/null 2>&1 || true
  rm -rf "$run"
}
trap cleanup EXIT

install -m 0644 "$dll" "$run/libwow64fex.dll"
export WINEDLLPATH="$run"
export WINEDEBUG="${WINEDEBUG:--all}"

if [[ ! -d "$prefix/drive_c" ]]; then
  "$wine" wineboot -i
fi

failed=0
for item in hello:42 thread-context:71 exception:72 smc:73 smc-race:77 unaligned:78 x87-store:79 x87-compare:80 processor:74 features:75 tf:76; do
  name="${item%%:*}"
  expected="${item##*:}"
  set +e
  "$wine" "$bins/$name.exe"
  status=$?
  set -e
  if [[ "$status" -ne "$expected" ]]; then
    printf '%s: expected %s, got %s\n' "$name" "$expected" "$status" >&2
    failed=1
  else
    printf '%s: ok\n' "$name"
  fi
done

exit "$failed"

#!/usr/bin/env bash
set -euo pipefail

wine="${WINE_LOADER:?set WINE_LOADER to the native AArch64 Wine loader}"
wineserver="${WINESERVER:?set WINESERVER to the matching wineserver}"
prefix="${WINEPREFIX:?set WINEPREFIX to an isolated test prefix}"
dll="${CROSS86_WOW64_DLL:?set CROSS86_WOW64_DLL to cross86-wow64.dll}"
bins="${WOW64_TEST_BIN_DIR:?set WOW64_TEST_BIN_DIR to the compiled guest directory}"
run="$(mktemp -d "${TMPDIR:-/tmp}/cross86-wow64-tests.XXXXXX")"

prefix_dll="$prefix/drive_c/windows/system32/cross86-wow64.dll"
installed=0
builtin_dll="${CROSS86_WOW64_BUILTIN_DIR:+$CROSS86_WOW64_BUILTIN_DIR/cross86-wow64.dll}"
builtin_installed=0

cleanup() {
  "$wineserver" -k >/dev/null 2>&1 || true
  if [[ "$builtin_installed" == 1 ]]; then
    mv -f "$run/original-builtin.dll" "$builtin_dll"
  fi
  if [[ "$installed" == 1 ]]; then
    rm -f "$prefix_dll"
    if [[ -e "$run/original.dll" || -L "$run/original.dll" ]]; then
      mv "$run/original.dll" "$prefix_dll"
    fi
  fi
  rm -rf "$run"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

install -m 0644 "$dll" "$run/cross86-wow64.dll"
export WINEDLLPATH="$run"
export WINEDEBUG="${WINEDEBUG:--all}"

if [[ ! -d "$prefix/drive_c" ]]; then
  "$wine" wineboot -i
fi

# Install the selected artifact in the prefix too: builtin/override rules may
# select a stale prefix copy. Restore the previous file or symlink on exit.
"$wineserver" -k >/dev/null 2>&1 || true
if [[ -e "$prefix_dll" || -L "$prefix_dll" ]]; then
  cp -a "$prefix_dll" "$run/original.dll"
fi
install -m 0644 "$dll" "$prefix_dll.next"
mv -f "$prefix_dll.next" "$prefix_dll"
installed=1
# Older Wine versions search their builtin directory before WINEDLLPATH.
# Only use this override with a private test runtime, never a shared install.
if [[ -n "$builtin_dll" ]]; then
  cp -a "$builtin_dll" "$run/original-builtin.dll"
  install -m 0644 "$dll" "$builtin_dll.next"
  mv -f "$builtin_dll.next" "$builtin_dll"
  builtin_installed=1
fi

failed=0
for item in hello:42 thread-context:71 exception:72 smc:73 smc-race:77 unaligned:78 x87-store:79 x87-compare:80 processor:74 features:75 tf:76 guard-stack:81 xstate:82; do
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

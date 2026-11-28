#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
toolchain="${LLVM_MINGW_ROOT:?set LLVM_MINGW_ROOT to the LLVM-MinGW installation}"
wine_root="${WINE_ARM64EC_ROOT:?set WINE_ARM64EC_ROOT to the ARM64EC Wine installation}"
prefix="${WINEPREFIX:?set WINEPREFIX to an isolated ARM64EC test prefix}"
profile="${PROFILE:-release-dev}"
cc="$toolchain/bin/x86_64-w64-mingw32-clang"
ec_cc="$toolchain/bin/arm64ec-w64-mingw32-clang"
wine="$wine_root/lib/wine/aarch64-unix/wine"
wineserver="$wine_root/bin/wineserver"
guest="$root/frontends/frontend-arm64ec/tests/guest"
out="$(mktemp -d "${TMPDIR:-/tmp}/cross86-arm64ec-tests.XXXXXX")"

cleanup() {
  "$wineserver" -k >/dev/null 2>&1 || true
  rm -rf "$out"
}
trap cleanup EXIT

if [[ ! -x "$cc" || ! -x "$wine" || ! -x "$wineserver" ]]; then
  echo "missing llvm-mingw or ARM64EC Wine toolchain" >&2
  exit 2
fi

if [[ "${CROSS86_ARM64EC_SKIP_BUILD:-0}" != 1 ]]; then
  PROFILE="$profile" "$root/frontends/frontend-arm64ec/build-arm64ec.sh" >/dev/null
fi

install -m 0644 \
  "$root/target/arm64ec-pc-windows-msvc/$profile/cross86-arm64ec.dll" \
  "$prefix/drive_c/windows/system32/cross86-arm64ec.dll"

"$cc" "$guest/hello.c" -O2 -o "$out/hello.exe"
"$cc" "$guest/hello.c" -O2 -c -o "$out/hybrid-entry-x64.o"
"$ec_cc" "$out/hybrid-entry-x64.o" -o "$out/hybrid-entry.exe"
"$cc" "$guest/hybrid-x64.c" -O2 -c -o "$out/hybrid-call-x64.o"
"$ec_cc" "$guest/hybrid-main.c" "$out/hybrid-call-x64.o" -O2 -o "$out/hybrid-call.exe"
"$ec_cc" "$guest/entry-alias.c" "$guest/entry-alias.S" "$out/hybrid-call-x64.o" \
  -O2 -o "$out/entry-alias.exe"
"$cc" "$guest/seh.c" -O2 -fms-extensions -o "$out/seh.exe"
"$cc" "$guest/vectored.c" -O2 -o "$out/vectored.exe"
"$cc" "$guest/tf-stress.c" "$guest/tf-stress.S" -O2 -o "$out/tf-stress.exe"
"$cc" "$guest/div.c" "$guest/div.S" -O2 -fms-extensions -o "$out/div.exe"
"$cc" "$guest/syscall.c" "$guest/syscall.S" -O2 -o "$out/syscall.exe"
"$cc" "$guest/smc.c" -O2 -o "$out/smc.exe"
"$cc" "$guest/smc-inline.c" -O2 -o "$out/smc-inline.exe"
"$cc" "$guest/smc-stress.c" -O2 -o "$out/smc-stress.exe"
"$cc" "$guest/tf-smc.c" -O2 -o "$out/tf-smc.exe"
"$cc" "$guest/smc-module.c" "$guest/smc-module.S" -O2 -o "$out/smc-module.exe"
"$cc" "$guest/smc-native.c" -O2 -o "$out/smc-native.exe"
"$cc" "$guest/read-file-smc.c" -O2 -o "$out/read-file-smc.exe"
"$cc" "$guest/cross-process-smc.c" -O2 -o "$out/cross-process-smc.exe"
"$cc" "$guest/module-reload-dll.c" -O2 -shared -DRESULT=0x11 \
  -Wl,--image-base,0x180000000 -Wl,--disable-dynamicbase -o "$out/reload-a.dll"
"$cc" "$guest/module-reload-dll.c" -O2 -shared -DRESULT=0x22 \
  -Wl,--image-base,0x180000000 -Wl,--disable-dynamicbase -o "$out/reload-b.dll"
"$cc" "$guest/module-reload.c" -O2 -o "$out/module-reload.exe"
"$cc" "$guest/callback.c" -O2 -o "$out/callback.exe"
"$cc" "$guest/abi-callback.c" "$guest/abi-callback.S" -O2 -o "$out/abi-callback.exe"
"$cc" "$guest/callback.c" -O2 -Wl,--image-base,0x700000000000 \
  -Wl,--disable-dynamicbase -o "$out/callback-alias.exe"
"$cc" "$guest/misaligned-call.c" "$guest/misaligned-call.S" -O2 -o "$out/misaligned-call.exe"
"$cc" "$guest/native-unaligned-critical.c" -O2 -o "$out/native-unaligned-critical.exe"
"$ec_cc" "$guest/native-ffs-sret-dll.c" -shared -O2 -o "$out/native-ffs-sret-dll.dll"
"$cc" "$guest/native-ffs-sret.c" "$guest/native-ffs-sret.S" -O2 \
  -o "$out/native-ffs-sret.exe"
"$ec_cc" "$guest/native-exit-suspend-dll.c" -shared -O2 \
  -o "$out/native-exit-suspend-dll.dll"
"$cc" "$guest/native-exit-suspend.c" "$guest/native-exit-suspend.S" -O2 \
  -o "$out/native-exit-suspend.exe"
"$cc" "$guest/xstate.c" "$guest/xstate.S" -O2 -o "$out/xstate.exe"
"$cc" "$guest/xsave-fault.c" "$guest/xsave-fault.S" -O2 -mavx \
  -o "$out/xsave-fault.exe"
"$cc" "$guest/xstate-only.c" "$guest/xstate-only.S" -O2 -mavx2 \
  -o "$out/xstate-only.exe" -lntdll
"$cc" "$guest/ymm-seh.c" "$guest/ymm-seh.S" -O2 -mavx2 -o "$out/ymm-seh.exe" -lntdll
"$cc" "$guest/context-resume.c" "$guest/context-resume.S" -O2 -mavx2 \
  -o "$out/context-resume.exe" -lntdll
"$cc" "$guest/suspend.c" -O2 -o "$out/suspend.exe"
"$cc" "$guest/suspend-transition.c" -O2 -o "$out/suspend-transition.exe"
"$cc" "$guest/terminate.c" -O2 -o "$out/terminate.exe"
"$cc" "$guest/process-term.c" -O2 -o "$out/process-term.exe"
"$cc" "$guest/rep-fault.c" "$guest/rep-fault.S" -O2 -o "$out/rep-fault.exe"
"$cc" "$guest/thread-callback.c" -O2 -o "$out/thread-callback.exe"
"$cc" "$guest/nested-recovery.c" "$guest/nested-recovery.S" -O2 \
  -o "$out/nested-recovery.exe"
"$cc" "$guest/memory-remap.c" -O2 -o "$out/memory-remap.exe"
"$cc" "$guest/suspend-flags.c" -O2 -o "$out/suspend-flags.exe"
"$cc" "$guest/suspend-ymm.c" -O2 -mavx2 -o "$out/suspend-ymm.exe"
"$cc" "$guest/processor.c" -O2 -o "$out/processor.exe" -lntdll
"$cc" "$guest/random.c" "$guest/random.S" -O2 -mrdrnd -o "$out/random.exe"
"$cc" "$guest/adx-chain.c" "$guest/adx-chain.S" -O2 -madx -mbmi2 -o "$out/adx-chain.exe"
"$cc" "$guest/call-fault.c" "$guest/call-fault.S" -O2 -o "$out/call-fault.exe"
"$cc" "$guest/execute-fault.c" "$guest/execute-fault.S" -O2 -fms-extensions \
  -o "$out/execute-fault.exe"
"$cc" "$guest/ret-execute-fault.c" "$guest/ret-execute-fault.S" -O2 \
  -o "$out/ret-execute-fault.exe"
"$cc" "$guest/sparse-code.c" -O2 -o "$out/sparse-code.exe"
"$cc" "$guest/imul-flags.c" "$guest/imul-flags.S" -O2 -o "$out/imul-flags.exe"
"$cc" "$guest/unaligned-memory.c" "$guest/unaligned-memory.S" -O2 \
  -o "$out/unaligned-memory.exe"
"$cc" "$guest/static-write-alias.c" "$guest/static-write-alias.S" -O2 \
  -o "$out/static-write-alias.exe"
"$cc" "$guest/dynamic-alias.c" -O2 -fms-extensions -o "$out/dynamic-alias.exe"

export WINEPREFIX="$prefix"
export WINESERVER="$wineserver"
export WINEDEBUG="${WINEDEBUG:--all}"

failed=0
cat >"$out/config.json" <<'EOF'
{
  "version": 1,
  "profiles": [
    {
      "match": { "executable": "hello.exe", "platform": "wine" },
      "options": { "engine": { "block_instruction_limit": 16, "block_limit": 2 } }
    }
  ]
}
EOF
config_dos="Z:${out//\//\\}\\config.json"
set +e
CROSS86_CONFIG="$config_dos" timeout 30s "$wine" "$out/hello.exe" \
  >"$out/config-profile.stdout" 2>"$out/config-profile.stderr"
status=$?
set -e
printf '%-14s status=%-3s expected=%s\n' config-profile "$status" 37
if [[ "$status" -ne 37 ]]; then
  failed=1
  sed -n '1,80p' "$out/config-profile.stdout" >&2
  sed -n '1,80p' "$out/config-profile.stderr" >&2
fi

for item in \
  hello:37 \
  hybrid-entry:37 \
  hybrid-call:57 \
  entry-alias:74 \
  seh:41 \
  vectored:59 \
  tf-stress:60 \
  div:42 \
  syscall:43 \
  smc:44 \
  smc-inline:45 \
  smc-stress:61 \
  tf-smc:62 \
  smc-module:46 \
  smc-native:47 \
  read-file-smc:63 \
  cross-process-smc:54 \
  module-reload:58 \
  callback:55 \
  abi-callback:76 \
  callback-alias:55 \
  misaligned-call:56 \
  native-unaligned-critical:83 \
  native-ffs-sret:94 \
  native-exit-suspend:95 \
  xstate:48 \
  xsave-fault:90 \
  xstate-only:92 \
  ymm-seh:53 \
  context-resume:78 \
  suspend:49 \
  suspend-transition:93 \
  terminate:50 \
  process-term:64 \
  rep-fault:65 \
  thread-callback:66 \
  nested-recovery:67 \
  memory-remap:68 \
  suspend-flags:51 \
  suspend-ymm:96 \
  processor:52 \
  random:69 \
  adx-chain:71 \
  call-fault:72 \
  execute-fault:79 \
  ret-execute-fault:81 \
  sparse-code:70 \
  imul-flags:75 \
  unaligned-memory:80 \
  static-write-alias:44 \
  dynamic-alias:82
do
  name="${item%:*}"
  expected="${item#*:}"

  set +e
  timeout 30s "$wine" "$out/$name.exe" \
    >"$out/$name.stdout" 2>"$out/$name.stderr"
  status=$?
  set -e
  printf '%-14s status=%-3s expected=%s\n' "$name" "$status" "$expected"
  if [[ "$status" -ne "$expected" ]]; then
    failed=1
    sed -n '1,80p' "$out/$name.stdout" >&2
    sed -n '1,80p' "$out/$name.stderr" >&2
  fi
done

exit "$failed"

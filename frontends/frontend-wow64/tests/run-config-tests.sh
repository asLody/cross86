#!/usr/bin/env bash
set -euo pipefail

wine="${WINE_LOADER:?set WINE_LOADER to the native AArch64 Wine loader}"
wineserver="${WINESERVER:?set WINESERVER to the matching wineserver}"
prefix="${WINEPREFIX:?set WINEPREFIX to an isolated test prefix}"
dll="${CROSS86_WOW64_DLL:?set CROSS86_WOW64_DLL to cross86-wow64.dll}"
bins="${WOW64_TEST_BIN_DIR:?set WOW64_TEST_BIN_DIR to the compiled guest directory}"
run="$(mktemp -d "${TMPDIR:-/tmp}/cross86-wow64-config.XXXXXX")"

prefix_dll="$prefix/drive_c/windows/system32/cross86-wow64.dll"
installed=0
builtin_dll="${CROSS86_WOW64_BUILTIN_DIR:+$CROSS86_WOW64_BUILTIN_DIR/cross86-wow64.dll}"
builtin_installed=0
configs_installed=0
system_config=""
user_config=""

cleanup() {
  "$wineserver" -k >/dev/null 2>&1 || true
  if [[ "$configs_installed" == 1 ]]; then
    rm -f "$system_config" "$user_config"
    if [[ -e "$run/original-system.json" || -L "$run/original-system.json" ]]; then mv "$run/original-system.json" "$system_config"; fi
    if [[ -e "$run/original-user.json" || -L "$run/original-user.json" ]]; then mv "$run/original-user.json" "$user_config"; fi
  fi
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

wine_path() { printf 'Z:%s' "${1//\//\\}"; }
install -m 0644 "$dll" "$run/cross86-wow64.dll"
export WINEDLLPATH="$run"
export WINEDEBUG="${WINEDEBUG:--all}"
unset CROSS86_CONFIG CROSS86_PROFILE CROSS86_PERF_MAP CROSS86_TRANSFER_LOG CROSS86_TELEMETRY SteamAppId
export ProgramData="$(wine_path "$run/system")"
export LOCALAPPDATA="$(wine_path "$run/user")"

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

check() {
  local name="$1" expected="$2" pattern="$3" status
  shift 3
  set +e
  "$@" > "$run/output.log" 2>&1
  status=$?
  set -e
  if [[ "$status" -ne "$expected" ]] || ! grep -Fq "$pattern" "$run/output.log"; then
    printf '%s: expected status %s and %s, got %s\n' "$name" "$expected" "$pattern" "$status" >&2
    cat "$run/output.log" >&2
    exit 1
  fi
  printf '%s: ok\n' "$name"
}

check baseline 81 'precision=Extended' "$wine" "$bins/config.exe" Extended raw

# Wine may replace the host ProgramData/LOCALAPPDATA values at startup. Obtain
# the actual guest paths, and keep all test changes inside this isolated prefix.
for variable in ProgramData LOCALAPPDATA; do
  value="$(sed -n "s/^config-env $variable=//p" "$run/output.log" | tr -d '\r')"
  case "$value" in
    [Cc]:\\*) native_path="$prefix/drive_c/${value:3}" ;;
    *) printf 'unexpected test directory %s=%s\n' "$variable" "$value" >&2; exit 1 ;;
  esac
  native_path="${native_path//\\//}"
  if [[ "$variable" == ProgramData ]]; then
    system_config="$native_path/cross86/config.json"
  else
    user_config="$native_path/cross86/config.json"
  fi
done
mkdir -p "$(dirname "$system_config")" "$(dirname "$user_config")"
if [[ -e "$system_config" ]]; then cp -a "$system_config" "$run/original-system.json"; fi
if [[ -e "$user_config" ]]; then cp -a "$user_config" "$run/original-user.json"; fi
configs_installed=1

if [[ -n "${CROSS86_PRESET_CONFIG:-}" ]]; then
  cp "$CROSS86_PRESET_CONFIG" "$run/modes.json"
else
cat > "$run/modes.json" <<'JSON'
{"version":1,"profiles":[
 {"name":"extreme","options":{"translation":{"x87_precision":"Double","tso_mode":"Relaxed","use_hardware_tso":false,"vector_tso_mode":"Relaxed"},"engine":{"block_instruction_limit":5000,"block_limit":64},"scale_small_tsc":true}},
 {"name":"performance","options":{"translation":{"x87_precision":"Double","vector_tso_mode":"Relaxed"},"engine":{"block_instruction_limit":5000,"block_limit":1},"scale_small_tsc":true}},
 {"name":"stable","options":{"translation":{"x87_precision":"Extended","vector_tso_mode":"MatchTso"},"engine":{"block_instruction_limit":5000,"block_limit":1},"scale_small_tsc":true}},
 {"name":"compatibility","options":{"translation":{"x87_precision":"Extended","vector_tso_mode":"Relaxed"},"engine":{"block_instruction_limit":5000,"block_limit":1},"scale_small_tsc":true}}
]}
JSON
fi
export CROSS86_CONFIG="$(wine_path "$run/modes.json")"
for mode in extreme performance stable compatibility; do
  export CROSS86_PROFILE="$mode"
  precision=Extended
  if [[ "$mode" == extreme || "$mode" == performance ]]; then precision=Double; fi
  check "profile-$mode" 81 "profile=$mode" "$wine" "$bins/config.exe" "$precision" scaled
done

export CROSS86_PROFILE=unknown
check unknown-profile 1 'unknown profile' "$wine" "$bins/config.exe" Extended raw
unset CROSS86_PROFILE

cat > "$run/modes.json" <<'JSON'
{"version":1,"defaults":{"translation":{"x87_precision":"Double"}},"profiles":[
 {"match":{"executable":"CONFIG.EXE","platform":"wine","steam_app_id":"105600"},"options":{"translation":{"x87_precision":"Extended"},"engine":{"block_linking":false,"block_instruction_limit":32,"block_limit":1,"max_cached_units":2},"code_heap":{"initial_capacity_bytes":65536,"max_capacity_bytes":1048576}}}
]}
JSON
export SteamAppId=105600
check automatic-rule 81 'linking=false heap=65536/1048576' "$wine" "$bins/config.exe" Extended raw
export SteamAppId=other
check rule-mismatch 81 'precision=Double' "$wine" "$bins/config.exe" Double raw
unset SteamAppId

# System and user files merge before the explicit launcher layer.
printf '%s\n' '{"version":1,"defaults":{"translation":{"x87_precision":"Double"}}}' > "$system_config"
printf '%s\n' '{"version":1,"defaults":{"translation":{"x87_precision":"Extended"}}}' > "$user_config"
unset CROSS86_CONFIG
check system-user-layers 81 'precision=Extended' "$wine" "$bins/config.exe" Extended raw
rm "$user_config"
check system-layer 81 'precision=Double' "$wine" "$bins/config.exe" Double raw
printf '%s\n' '{"version":1,"defaults":{"translation":{"x87_precision":"Extended"}}}' > "$run/modes.json"
export CROSS86_CONFIG="$(wine_path "$run/modes.json")"
check launcher-layer 81 'precision=Extended' "$wine" "$bins/config.exe" Extended raw
rm "$system_config"

cp "$run/modes.json" "$run/配置 space.json"
export CROSS86_CONFIG="$(wine_path "$run/配置 space.json")"
check unicode-path 81 'precision=Extended' "$wine" "$bins/config.exe" Extended raw

export CROSS86_CONFIG="$(wine_path "$run/missing.json")"
check missing-required-file 1 'configuration file not found' "$wine" "$bins/config.exe" Extended raw
export CROSS86_CONFIG=''
check empty-required-path 1 'CROSS86_CONFIG must not be empty' "$wine" "$bins/config.exe" Extended raw
export CROSS86_CONFIG="$(wine_path "$run/modes.json")"
printf '%s\n' '{invalid' > "$run/modes.json"
check malformed-file 1 'failed to parse configuration' "$wine" "$bins/config.exe" Extended raw
printf '%s\n' '{"version":1,"defaults":{"Multiblock":true}}' > "$run/modes.json"
check unknown-field-warns 81 'unknown field' "$wine" "$bins/config.exe" Extended raw
CROSS86_CONFIG_STRICT=1 check unknown-field-strict 1 'unknown field' "$wine" "$bins/config.exe" Extended raw
printf '%s\n' '{"version":1,"defaults":{"engine":{"block_limit":0}}}' > "$run/modes.json"
check invalid-limit 1 'block limits must be greater than zero' "$wine" "$bins/config.exe" Extended raw
printf '%s\n' '{"version":1,"defaults":{"shared_code_cache":true}}' > "$run/modes.json"
check unsupported-cache-warns 81 'shared_code_cache is not supported' "$wine" "$bins/config.exe" Extended raw
CROSS86_CONFIG_STRICT=1 check unsupported-cache-strict 1 'shared_code_cache is not supported' "$wine" "$bins/config.exe" Extended raw
printf '%s\n' '{"version":1,"defaults":{"diagnostics":{"telemetry":true}}}' > "$run/modes.json"
check unsupported-diagnostic-warns 81 'diagnostics.telemetry is not supported' "$wine" "$bins/config.exe" Extended raw
CROSS86_CONFIG_STRICT=1 check unsupported-diagnostic-strict 1 'diagnostics.telemetry is not supported' "$wine" "$bins/config.exe" Extended raw
printf '%s\n' '{"version":1}' > "$run/modes.json"
export CROSS86_TELEMETRY=1
check unsupported-environment-warns 81 'diagnostics.telemetry is not supported' "$wine" "$bins/config.exe" Extended raw
CROSS86_CONFIG_STRICT=1 check unsupported-environment-strict 1 'diagnostics.telemetry is not supported' "$wine" "$bins/config.exe" Extended raw
unset CROSS86_TELEMETRY
CROSS86_X87_PRECISION=Double check env-precision-override 81 'precision=Double' "$wine" "$bins/config.exe" Double raw
head -c 1048577 /dev/zero > "$run/modes.json"
check oversized-file 1 'TooLarge' "$wine" "$bins/config.exe" Extended raw

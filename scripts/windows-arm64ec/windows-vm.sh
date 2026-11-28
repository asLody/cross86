#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
vm="${CROSS86_WINDOWS_VM:-}"
toolchain="${LLVM_MINGW_ROOT:-}"
profile="${CROSS86_WINDOWS_PROFILE:-release-dev}"
remote_root="${CROSS86_WINDOWS_ROOT:-C:\\cross86}"
remote_dll="$remote_root\\cross86-arm64ec.dll"
remote_service="$remote_root\\cross86-cache-service.exe"
system_dll='C:\Windows\System32\cross86-arm64ec.dll'
system_service='C:\Windows\System32\cross86-cache-service.exe'
local_dll="$root/target/arm64ec-pc-windows-msvc/$profile/cross86-arm64ec.dll"
local_service="$root/target/arm64ec-pc-windows-msvc/$profile/cross86-cache-service.exe"

require_vm() {
  [[ -n "$vm" ]] || {
    echo "set CROSS86_WINDOWS_VM to the Parallels VM name or UUID" >&2
    exit 2
  }
  command -v prlctl >/dev/null || {
    echo "prlctl is required" >&2
    exit 127
  }
}

require_toolchain() {
  [[ -n "$toolchain" ]] || {
    echo "set LLVM_MINGW_ROOT to the LLVM-MinGW installation" >&2
    exit 2
  }
}

vm_exec() {
  require_vm
  prlctl exec "$vm" --current-user "$@"
}

ps() {
  vm_exec powershell -NoProfile -ExecutionPolicy Bypass -Command "\$ErrorActionPreference = 'Stop'; $1"
}

push_file() {
  require_vm
  command -v prlcopy >/dev/null || {
    echo "prlcopy is required" >&2
    exit 127
  }
  prlcopy upload --vm "$vm" "$1" "$remote_root"
}

build() {
  require_toolchain
  PROFILE="$profile" \
    CARGO_PROFILE_FLAG="--profile $profile" \
    LLVM_MINGW_ROOT="$toolchain" \
    "$root/frontends/frontend-arm64ec/build-arm64ec.sh"
}

push() {
  [[ -f "$local_dll" ]] || {
    echo "missing $local_dll; run '$0 build' first" >&2
    exit 1
  }
  [[ -f "$local_service" ]] || {
    echo "missing $local_service; run '$0 build' first" >&2
    exit 1
  }
  push_file "$local_dll"
  push_file "$local_service"
}

install() {
  ps "\
    Get-Process -Name 'cross86-cache-service' -ErrorAction SilentlyContinue | Stop-Process -Force; \
    Copy-Item -Force '$remote_dll' '$system_dll'; \
    Copy-Item -Force '$remote_service' '$system_service'; \
    \$source = (Get-FileHash '$remote_dll').Hash; \
    \$installed = (Get-FileHash '$system_dll').Hash; \
    if (\$source -ne \$installed) { throw 'installed DLL hash mismatch' }; \
    \$serviceSource = (Get-FileHash '$remote_service').Hash; \
    \$serviceInstalled = (Get-FileHash '$system_service').Hash; \
    if (\$serviceSource -ne \$serviceInstalled) { throw 'installed service hash mismatch' }; \
    Start-Process -WindowStyle Hidden '$system_service'; \
    Write-Output ('DLL=' + \$installed); \
    Write-Output ('SERVICE=' + \$serviceInstalled)"
}

map_image() {
  action="$1"
  image="$2"
  request_id="$(date +%s)-$$"
  ps "\
    Remove-Item -Force -ErrorAction SilentlyContinue '$remote_root\\map-result.json'; \
    @{ id = '$request_id'; action = '$action'; architecture = 'amd64'; image = '$image' } | ConvertTo-Json -Compress | Set-Content '$remote_root\\map-request.json'; \
    & schtasks.exe /run /tn Cross86TranslatorMap | Out-Null; \
    if (\$LASTEXITCODE -ne 0) { throw 'could not start Cross86TranslatorMap' }; \
    for (\$i = 0; \$i -lt 100 -and !(Test-Path '$remote_root\\map-result.json'); \$i++) { Start-Sleep -Milliseconds 50 }; \
    if (!(Test-Path '$remote_root\\map-result.json')) { throw 'mapping task timed out' }; \
    \$result = Get-Content -Raw '$remote_root\\map-result.json' | ConvertFrom-Json; \
    if (\$result.id -ne '$request_id') { throw 'stale mapping result' }; \
    if (!\$result.ok) { throw \$result.error }; \
    Write-Output (\$result.image + '=' + \$result.value)"
}

debug_rockstar() {
  pid="$1"
  [[ "$pid" =~ ^[1-9][0-9]*$ ]] || {
    echo "invalid process id: $pid" >&2
    exit 2
  }
  request_id="$(date +%s)-$$"
  ps "\
    Remove-Item -Force -ErrorAction SilentlyContinue '$remote_root\\debug-result.json'; \
    @{ id = '$request_id'; action = 'attach'; pid = $pid } | ConvertTo-Json -Compress | Set-Content '$remote_root\\debug-request.json'; \
    & schtasks.exe /run /tn Cross86Arm64xDebug | Out-Null; \
    if (\$LASTEXITCODE -ne 0) { throw 'could not start Cross86Arm64xDebug' }; \
    for (\$i = 0; \$i -lt 100 -and !(Test-Path '$remote_root\\debug-result.json'); \$i++) { Start-Sleep -Milliseconds 50 }; \
    if (!(Test-Path '$remote_root\\debug-result.json')) { throw 'debug task timed out' }; \
    \$result = Get-Content -Raw '$remote_root\\debug-result.json' | ConvertFrom-Json; \
    if (\$result.id -ne '$request_id') { throw 'stale debug result' }; \
    if (!\$result.ok) { throw \$result.error }; \
    \$result | ConvertTo-Json -Compress"
}

debug_rockstar_service() {
  request_id="$(date +%s)-$$"
  ps "\
    Remove-Item -Force -ErrorAction SilentlyContinue '$remote_root\\debug-result.json'; \
    @{ id = '$request_id'; action = 'attach-service' } | ConvertTo-Json -Compress | Set-Content '$remote_root\\debug-request.json'; \
    & schtasks.exe /run /tn Cross86Arm64xDebug | Out-Null; \
    if (\$LASTEXITCODE -ne 0) { throw 'could not start Cross86Arm64xDebug' }; \
    for (\$i = 0; \$i -lt 100 -and !(Test-Path '$remote_root\\debug-result.json'); \$i++) { Start-Sleep -Milliseconds 50 }; \
    if (!(Test-Path '$remote_root\\debug-result.json')) { throw 'debug task timed out' }; \
    \$result = Get-Content -Raw '$remote_root\\debug-result.json' | ConvertFrom-Json; \
    if (\$result.id -ne '$request_id') { throw 'stale debug result' }; \
    if (!\$result.ok) { throw \$result.error }; \
    \$result | ConvertTo-Json -Compress"
}

debug_cleanup() {
  request_id="$(date +%s)-$$"
  ps "\
    Remove-Item -Force -ErrorAction SilentlyContinue '$remote_root\\debug-result.json'; \
    @{ id = '$request_id'; action = 'cleanup' } | ConvertTo-Json -Compress | Set-Content '$remote_root\\debug-request.json'; \
    & schtasks.exe /run /tn Cross86Arm64xDebug | Out-Null; \
    if (\$LASTEXITCODE -ne 0) { throw 'could not start Cross86Arm64xDebug' }; \
    for (\$i = 0; \$i -lt 100 -and !(Test-Path '$remote_root\\debug-result.json'); \$i++) { Start-Sleep -Milliseconds 50 }; \
    if (!(Test-Path '$remote_root\\debug-result.json')) { throw 'debug task timed out' }; \
    \$result = Get-Content -Raw '$remote_root\\debug-result.json' | ConvertFrom-Json; \
    if (\$result.id -ne '$request_id') { throw 'stale debug result' }; \
    if (!\$result.ok) { throw \$result.error }; \
    \$result | ConvertTo-Json -Compress"
}

usage() {
  cat <<EOF
usage: $0 <command> [args]

environment:
  CROSS86_WINDOWS_VM    required Parallels VM name or UUID
  LLVM_MINGW_ROOT       required by build, deploy, and first-time setup
  CROSS86_WINDOWS_ROOT  guest workspace (default: C:\cross86)

  setup                 one-time elevated VM initialization
  build                 build the ARM64X DLL on macOS
  push                  upload the existing DLL
  install               install an uploaded DLL without UAC
  deploy                build, upload, and install
  map <image.exe>        select cross86 for one x64 image
  unmap <image.exe>      restore the system translator for one image
  hello                 run hello-x64.exe; expected exit code is 37
  status                show mapping, DLL hashes, and recent dumps
  pull-dumps [dir]       copy Windows crash dumps to macOS
  clean-dumps            remove Windows crash dumps
  debug-rockstar <pid>   attach the constrained elevated Rockstar debugger
  debug-rockstar-service start Rockstar Service and attach before clients connect
  debug-clean            stop Rockstar processes and the elevated debugger
EOF
}

command="${1:-}"
shift || true
case "$command" in
  setup)
    ps "New-Item -ItemType Directory -Force '$remote_root' | Out-Null"
    push_file "$root/scripts/windows-arm64ec/windows-setup.ps1"
    push_file "$root/scripts/windows-arm64ec/windows-map.ps1"
    push_file "$root/scripts/windows-arm64ec/windows-debug.ps1"
    push_file "$root/scripts/windows-arm64ec/rockstar-debug.cdb"
    [[ -f "$local_dll" ]] || build
    push
    echo "Approve the single Windows administrator prompt."
    ps "\
      Remove-Item -Force -ErrorAction SilentlyContinue '$remote_root\\setup.log'; \
      \$p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru \
        -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"$remote_root\\windows-setup.ps1\" -Root \"$remote_root\" -Translator \"$remote_dll\" -CacheService \"$remote_service\"'; \
      Get-Content -ErrorAction SilentlyContinue '$remote_root\\setup.log'; \
      if (\$p.ExitCode -ne 0) { throw ('VM setup exited ' + \$p.ExitCode) }"
    ps "if (!(Test-Path '$remote_root\\.cross86-ready')) { throw 'VM setup did not complete' }; Get-Content '$remote_root\\.cross86-ready'"
    ;;
  build)
    build
    ;;
  push)
    push
    ;;
  install)
    install
    ;;
  deploy)
    build
    push
    install
    ;;
  map)
    image="${1:?image name required}"
    map_image map "$image"
    ;;
  unmap)
    image="${1:?image name required}"
    map_image unmap "$image"
    ;;
  hello)
    ps "\$p = Start-Process -FilePath '$remote_root\\hello-x64.exe' -Wait -PassThru; Write-Output ('EXIT=' + \$p.ExitCode); if (\$p.ExitCode -ne 37) { exit 1 }"
    ;;
  status)
    ps "\
      Write-Output ('READY=' + (Test-Path '$remote_root\\.cross86-ready')); \
      Write-Output ('MAP=' + (Get-ItemPropertyValue -ErrorAction SilentlyContinue -Path 'Registry::HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Wow64\amd64' -Name 'hello-x64.exe')); \
      Write-Output ('STAGED=' + (Get-FileHash -ErrorAction SilentlyContinue '$remote_dll').Hash); \
      Write-Output ('SYSTEM=' + (Get-FileHash -ErrorAction SilentlyContinue '$system_dll').Hash); \
      Get-ChildItem -ErrorAction SilentlyContinue '$remote_root\\dumps' | Sort-Object LastWriteTime -Descending | Select-Object -First 5 -ExpandProperty Name"
    ;;
  pull-dumps)
    destination="${1:-/tmp/cross86-winarm-dumps}"
    mkdir -p "$destination"
    require_vm
    command -v prlcopy >/dev/null || {
      echo "prlcopy is required" >&2
      exit 127
    }
    prlcopy download --vm "$vm" "$remote_root\\dumps" "$destination"
    ;;
  clean-dumps)
    ps "Remove-Item -Force -ErrorAction SilentlyContinue '$remote_root\\dumps\\*'"
    ;;
  debug-rockstar)
    debug_rockstar "${1:?process id required}"
    ;;
  debug-rockstar-service)
    debug_rockstar_service
    ;;
  debug-clean)
    debug_cleanup
    ;;
  *)
    usage
    [[ -z "$command" ]]
    ;;
esac

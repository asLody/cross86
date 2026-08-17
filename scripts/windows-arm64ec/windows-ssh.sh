#!/usr/bin/env bash
set -euo pipefail

host="${CROSS86_WINDOWS_SSH_HOST:-10.211.55.6}"
user="${CROSS86_WINDOWS_SSH_USER:-me}"
identity="${CROSS86_WINDOWS_SSH_KEY:-}"
remote_root="${CROSS86_WINDOWS_ROOT:-C:\cross86}"
vm_name="${CROSS86_WINDOWS_VM_NAME:-Windows 11}"
target="$user@$host"

ssh_args=(
  -o BatchMode=yes
  -o ConnectTimeout=8
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=2
)
if [[ -n "$identity" ]]; then
  ssh_args+=(-i "$identity")
fi

usage() {
  cat <<'EOF'
usage: windows-ssh.sh <command> [args]

environment:
  CROSS86_WINDOWS_SSH_HOST  guest IP (default: 10.211.55.6)
  CROSS86_WINDOWS_SSH_USER  guest user (default: me)
  CROSS86_WINDOWS_SSH_KEY   optional private key path
  CROSS86_WINDOWS_ROOT      guest workspace (default: C:\cross86)
  CROSS86_WINDOWS_VM_NAME   Parallels VM name (default: Windows 11)

commands:
  vm-status                 show Parallels VM power state
  vm-start [seconds]        start the VM and wait for SSH (default: 120)
  vm-stop                   request a graceful shutdown over SSH
  vm-restart [seconds]      restart over SSH and wait for it to return
  wait [seconds]            wait for SSH (default: 120)
  status                    show SSH, cross86 DLL, mappings, and recent dumps
  exec <command...>         execute a raw Windows SSH command
  ps <script...>            execute PowerShell with UTF-16 encoded transport
  process <name>            show matching process details
  modules <name>            show modules loaded by matching processes
  map <image.exe>           map one x64 image to cross86jit64se.dll
  unmap <image.exe>         restore the system translator for one image
  dumps [count]             list recent cross86 crash dumps
  dump-analyze [path]       run cdb on a dump (defaults to newest non-empty dump)
EOF
}

ssh_run() {
  ssh "${ssh_args[@]}" "$target" "$@"
}

ssh_ready() {
  ssh_run exit >/dev/null 2>&1
}

wait_for_ssh() {
  local timeout="${1:-120}"
  local deadline
  [[ "$timeout" =~ ^[1-9][0-9]*$ ]] || {
    echo "invalid timeout: $timeout" >&2
    exit 2
  }
  deadline=$((SECONDS + timeout))
  until ssh_ready; do
    if (( SECONDS >= deadline )); then
      echo "SSH did not become ready at $target within ${timeout}s" >&2
      return 1
    fi
    sleep 2
  done
  echo "SSH ready: $target"
}

wait_for_ssh_down() {
  local deadline=$((SECONDS + 60))
  while ssh_ready; do
    if (( SECONDS >= deadline )); then
      echo "SSH did not stop within 60s" >&2
      return 1
    fi
    sleep 2
  done
}

ps_run() {
  local script="$1"
  local encoded
  script="\$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$script"
  encoded="$({ printf '%s' "$script" | iconv -f UTF-8 -t UTF-16LE | base64; } | tr -d '\r\n')"
  ssh_run powershell.exe -NoLogo -NoProfile -NonInteractive -EncodedCommand "$encoded"
}

ps_literal() {
  local value="$1"
  value=${value//\'/\'\'}
  printf "'%s'" "$value"
}

require_image() {
  local image="$1"
  [[ "$image" =~ ^[A-Za-z0-9_.-]+\.exe$ ]] || {
    echo "invalid image name: $image" >&2
    exit 2
  }
}

map_image() {
  local action="$1"
  local image="$2"
  local request_id
  require_image "$image"
  request_id="$(date +%s)-$$"
  ps_run "
    \$ErrorActionPreference = 'Stop'
    \$root = $(ps_literal "$remote_root")
    \$result = Join-Path \$root 'map-result.json'
    Remove-Item -Force -ErrorAction SilentlyContinue \$result
    @{ id = '$request_id'; action = '$action'; architecture = 'amd64'; image = '$image' } |
      ConvertTo-Json -Compress | Set-Content (Join-Path \$root 'map-request.json')
    schtasks.exe /run /tn Cross86TranslatorMap | Out-Null
    if (\$LASTEXITCODE -ne 0) { throw 'could not start Cross86TranslatorMap' }
    for (\$i = 0; \$i -lt 100 -and !(Test-Path \$result); \$i++) {
      Start-Sleep -Milliseconds 50
    }
    if (!(Test-Path \$result)) { throw 'mapping task timed out' }
    \$mapped = Get-Content -Raw \$result | ConvertFrom-Json
    if (\$mapped.id -ne '$request_id') { throw 'stale mapping result' }
    if (!\$mapped.ok) { throw \$mapped.error }
    Write-Output (\$mapped.image + '=' + \$mapped.value)
  "
}

command="${1:-}"
shift || true

case "$command" in
  vm-status)
    prlctl status "$vm_name"
    ;;
  vm-start)
    [[ $# -le 1 ]] || { usage >&2; exit 2; }
    if [[ "$(prlctl status "$vm_name")" != *running* ]]; then
      prlctl start "$vm_name"
    fi
    wait_for_ssh "${1:-120}"
    ;;
  vm-stop)
    [[ $# -eq 0 ]] || { usage >&2; exit 2; }
    ssh_run shutdown.exe /s /t 0 || true
    ;;
  vm-restart)
    [[ $# -le 1 ]] || { usage >&2; exit 2; }
    ssh_run shutdown.exe /r /t 0 || true
    wait_for_ssh_down
    wait_for_ssh "${1:-180}"
    ;;
  wait)
    [[ $# -le 1 ]] || { usage >&2; exit 2; }
    wait_for_ssh "${1:-120}"
    ;;
  status)
    ps_run "
      Write-Output ('USER=' + [System.Security.Principal.WindowsIdentity]::GetCurrent().Name)
      \$service = Get-Service sshd -ErrorAction SilentlyContinue
      if (\$service) { Write-Output ('SSHD=' + \$service.Status + '/' + \$service.StartType) }
      \$dll = 'C:\Windows\System32\cross86jit64se.dll'
      if (Test-Path \$dll) { Write-Output ('DLL=' + (Get-FileHash \$dll).Hash) }
      \$selector = 'Registry::HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Wow64\amd64'
      Get-ItemProperty \$selector -ErrorAction SilentlyContinue |
        Select-Object -Property 'GTAVLauncher.exe','GTA5.exe','MiSideFull.exe' |
        Format-List
      Get-ChildItem $(ps_literal "$remote_root\dumps") -Filter '*.dmp' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 5 Name,Length,LastWriteTime |
        Format-Table -AutoSize
    "
    ;;
  exec)
    [[ $# -gt 0 ]] || { usage >&2; exit 2; }
    ssh_run "$@"
    ;;
  ps)
    [[ $# -gt 0 ]] || { usage >&2; exit 2; }
    ps_run "$*"
    ;;
  process)
    [[ $# -eq 1 ]] || { usage >&2; exit 2; }
    name="$(ps_literal "$1")"
    ps_run "Get-Process -Name $name -ErrorAction SilentlyContinue |
      Select-Object Id,ProcessName,StartTime,Responding,MainWindowTitle,CPU,WorkingSet64 |
      Format-Table -AutoSize"
    ;;
  modules)
    [[ $# -eq 1 ]] || { usage >&2; exit 2; }
    name="$(ps_literal "$1")"
    ps_run "Get-Process -Name $name -ErrorAction Stop | ForEach-Object {
      Write-Output ('PID=' + \$_.Id)
      \$_.Modules | Select-Object ModuleName,FileName | Format-Table -AutoSize
    }"
    ;;
  map)
    [[ $# -eq 1 ]] || { usage >&2; exit 2; }
    map_image map "$1"
    ;;
  unmap)
    [[ $# -eq 1 ]] || { usage >&2; exit 2; }
    map_image unmap "$1"
    ;;
  dumps)
    count="${1:-10}"
    [[ "$count" =~ ^[1-9][0-9]*$ ]] || { echo "invalid count: $count" >&2; exit 2; }
    ps_run "Get-ChildItem $(ps_literal "$remote_root\dumps") -Filter '*.dmp' -ErrorAction SilentlyContinue |
      Sort-Object LastWriteTime -Descending | Select-Object -First $count Name,Length,LastWriteTime |
      Format-Table -AutoSize"
    ;;
  dump-analyze)
    dump="${1:-}"
    if [[ -n "$dump" ]]; then
      dump_expr="$(ps_literal "$dump")"
    else
      dump_expr="(Get-ChildItem $(ps_literal "$remote_root\dumps\*.dmp") |
        Where-Object Length -gt 0 | Sort-Object LastWriteTime -Descending |
        Select-Object -First 1 -ExpandProperty FullName)"
    fi
    ps_run "
      \$dump = $dump_expr
      if (!(Test-Path \$dump)) { throw 'dump not found' }
      \$cdb = 'C:\Program Files\cross86\debugger\cdb.exe'
      if (!(Test-Path \$cdb)) { throw 'cdb not found' }
      & \$cdb -z \$dump -c '.ecxr; r; kv 30; lm m cross86jit64se; q'
    "
    ;;
  -h|--help|help|'')
    usage
    ;;
  *)
    echo "unknown command: $command" >&2
    usage >&2
    exit 2
    ;;
esac

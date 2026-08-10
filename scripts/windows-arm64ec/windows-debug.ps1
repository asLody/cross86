param(
    [string]$Root = "C:\cross86"
)

# Runs only through the constrained elevated task installed by windows-setup.ps1.
$ErrorActionPreference = "Stop"

$requestPath = Join-Path $Root "debug-request.json"
$resultPath = Join-Path $Root "debug-result.json"
$resultTemp = "$resultPath.tmp"
$debugger = "C:\Program Files\cross86\debugger\cdb.exe"
$commands = "C:\Program Files\cross86\debugger\rockstar-debug.cdb"
$launcher = "C:\Program Files\Rockstar Games\Launcher\Launcher.exe"

try {
    $request = Get-Content -Raw $requestPath | ConvertFrom-Json
    $id = [string]$request.id
    $action = [string]$request.action

    if ($action -eq "cleanup") {
        $stopped = 0
        Get-Process Launcher, LauncherPatcher, RockstarErrorHandler, SocialClubHelper `
            -ErrorAction SilentlyContinue |
            ForEach-Object { Stop-Process -Id $_.Id -Force; $stopped++ }
        Get-Process cdb -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -eq $debugger } |
            ForEach-Object { Stop-Process -Id $_.Id -Force; $stopped++ }
        $result = @{ id = $id; ok = $true; stopped = $stopped }
    } elseif ($action -eq "attach") {
        $pidValue = [uint32]$request.pid
        if ($pidValue -eq 0) {
            throw "invalid process id"
        }

        $process = Get-Process -Id $pidValue -ErrorAction Stop
        if (![string]::Equals($process.Path, $launcher, [StringComparison]::OrdinalIgnoreCase)) {
            throw "process is not Rockstar Games Launcher"
        }

        $log = Join-Path $Root "rockstar-debug.txt"
        $pipe = "cross86-rockstar-$pidValue"
        Remove-Item -Force $log -ErrorAction SilentlyContinue
        $arguments = "-server npipe:pipe=$pipe -p $pidValue -logo `"$log`" -cf `"$commands`""
        $debugProcess = Start-Process -FilePath $debugger -ArgumentList $arguments -PassThru
        $result = @{
            id = $id
            ok = $true
            pid = $pidValue
            debugger_pid = $debugProcess.Id
            pipe = $pipe
            log = $log
        }
    } else {
        throw "invalid debug action"
    }
} catch {
    $result = @{ id = $id; ok = $false; error = $_.Exception.Message }
}

$result | ConvertTo-Json -Compress | Set-Content $resultTemp
Move-Item -Force $resultTemp $resultPath

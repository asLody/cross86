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
$service = "C:\Program Files\Rockstar Games\Launcher\RockstarService.exe"
$socialClubHelper = "C:\Program Files\Rockstar Games\Social Club\SocialClubHelper.exe"
$serviceName = "Rockstar Service"

function Start-RockstarDebugger([uint32]$pidValue) {
    $process = Get-Process -Id $pidValue -ErrorAction Stop
    $isLauncher = [string]::Equals(
        $process.Path, $launcher, [StringComparison]::OrdinalIgnoreCase)
    $isService = [string]::Equals(
        $process.Path, $service, [StringComparison]::OrdinalIgnoreCase)
    $isSocialClubHelper = [string]::Equals(
        $process.Path, $socialClubHelper, [StringComparison]::OrdinalIgnoreCase)
    if (!$isLauncher -and !$isService -and !$isSocialClubHelper) {
        throw "process is not a Rockstar Launcher component"
    }

    $log = Join-Path $Root "rockstar-debug.txt"
    $pipe = "cross86-rockstar-$pidValue"
    Remove-Item -Force $log -ErrorAction SilentlyContinue
    $arguments = "-server npipe:pipe=$pipe -p $pidValue -logo `"$log`" -cf `"$commands`""
    $debugProcess = Start-Process -FilePath $debugger -ArgumentList $arguments -PassThru
    return @{
        pid = $pidValue
        debugger_pid = $debugProcess.Id
        pipe = $pipe
        log = $log
    }
}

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
        Stop-Service -Name $serviceName -Force -ErrorAction SilentlyContinue
        $result = @{ id = $id; ok = $true; stopped = $stopped }
    } elseif ($action -eq "attach") {
        $pidValue = [uint32]$request.pid
        if ($pidValue -eq 0) {
            throw "invalid process id"
        }
        $result = Start-RockstarDebugger $pidValue
        $result.id = $id
        $result.ok = $true
    } elseif ($action -eq "attach-service") {
        Start-Service -Name $serviceName
        $serviceProcessId = 0
        for ($i = 0; $i -lt 100 -and $serviceProcessId -eq 0; $i++) {
            Start-Sleep -Milliseconds 50
            $serviceProcessId = [uint32](Get-CimInstance Win32_Service -Filter `
                "Name='$serviceName'").ProcessId
        }
        if ($serviceProcessId -eq 0) {
            throw "Rockstar Service did not start"
        }
        $result = Start-RockstarDebugger $serviceProcessId
        $result.id = $id
        $result.ok = $true
    } else {
        throw "invalid debug action"
    }
} catch {
    $result = @{ id = $id; ok = $false; error = $_.Exception.Message }
}

$result | ConvertTo-Json -Compress | Set-Content $resultTemp
Move-Item -Force $resultTemp $resultPath

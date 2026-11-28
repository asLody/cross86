param(
    [string]$Root = "C:\cross86",
    [string]$Translator = "",
    [string]$CacheService = ""
)

$ErrorActionPreference = "Stop"

$root = $Root
if ([string]::IsNullOrEmpty($Translator)) {
    $Translator = Join-Path $root "cross86-arm64ec.dll"
}
if ([string]::IsNullOrEmpty($CacheService)) {
    $CacheService = Join-Path $root "cross86-cache-service.exe"
}
$log = Join-Path $root "setup.log"
$target = "C:\Windows\System32\cross86-arm64ec.dll"
$cacheServiceTarget = "C:\Windows\System32\cross86-cache-service.exe"
$mapper = "C:\Windows\System32\cross86-translator-map.ps1"
$debugger = "C:\Program Files\cross86\debugger"
$debuggerScript = "C:\Windows\System32\cross86-arm64x-debug.ps1"
$selector = "Registry::HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Wow64\amd64"
$dumps = Join-Path $root "dumps"
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

New-Item -ItemType Directory -Force -Path $root, $dumps | Out-Null
Start-Transcript -Force -Path $log | Out-Null
if (!(Test-Path $Translator)) {
    throw "translator not found: $Translator"
}
if (!(Test-Path $CacheService)) {
    throw "cache service not found: $CacheService"
}

$translatorHash = (Get-FileHash $Translator).Hash
$targetHash = if (Test-Path $target) { (Get-FileHash $target).Hash } else { "" }
if ($translatorHash -ne $targetHash) {
    Copy-Item -Force $Translator $target
}
& icacls.exe $target /grant "${user}:(M)" | Out-Null

Get-Process -Name "cross86-cache-service" -ErrorAction SilentlyContinue | Stop-Process -Force
Copy-Item -Force $CacheService $cacheServiceTarget
& icacls.exe $cacheServiceTarget /grant "${user}:(M)" | Out-Null
Start-Process -WindowStyle Hidden $cacheServiceTarget

New-Item -Force -Path $selector | Out-Null
New-ItemProperty -Force -Path $selector -Name "hello-x64.exe" -Value "cross86-arm64ec.dll" | Out-Null

Copy-Item -Force (Join-Path $root "windows-map.ps1") $mapper
$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$mapper`" -Root `"$root`""
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 1) `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries
Register-ScheduledTask `
    -TaskName "Cross86TranslatorMap" `
    -Action $action `
    -Principal $principal `
    -Settings $settings `
    -Force | Out-Null

$debuggerSource = Join-Path $root "debugger"
if (!(Test-Path (Join-Path $debuggerSource "cdb.exe"))) {
    throw "Windows debugger not found: $debuggerSource"
}
if (!(Test-Path (Join-Path $debugger "cdb.exe"))) {
    New-Item -ItemType Directory -Force -Path $debugger | Out-Null
    Copy-Item -Recurse -Force (Join-Path $debuggerSource "*") $debugger
}
Copy-Item -Force (Join-Path $root "rockstar-debug.cdb") $debugger
Copy-Item -Force (Join-Path $root "windows-debug.ps1") $debuggerScript

$debugAction = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$debuggerScript`" -Root `"$root`""
Register-ScheduledTask `
    -TaskName "Cross86Arm64xDebug" `
    -Action $debugAction `
    -Principal $principal `
    -Settings $settings `
    -Force | Out-Null

$wer = "Registry::HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Windows\Windows Error Reporting"
$localDumps = Join-Path $wer "LocalDumps"
New-Item -Force -Path $wer, $localDumps | Out-Null
New-ItemProperty -Force -Path $wer -Name DontShowUI -PropertyType DWord -Value 1 | Out-Null
New-ItemProperty -Force -Path $localDumps -Name DumpFolder -PropertyType ExpandString -Value $dumps | Out-Null
New-ItemProperty -Force -Path $localDumps -Name DumpType -PropertyType DWord -Value 2 | Out-Null
New-ItemProperty -Force -Path $localDumps -Name DumpCount -PropertyType DWord -Value 10 | Out-Null

Set-Content -Path (Join-Path $root ".cross86-ready") -Value $user
Write-Output "cross86 ARM64X VM setup complete for $user"
Stop-Transcript | Out-Null

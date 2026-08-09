param(
    [string]$Root = "C:\cross86",
    [string]$Translator = ""
)

$ErrorActionPreference = "Stop"

$root = $Root
if ([string]::IsNullOrEmpty($Translator)) {
    $Translator = Join-Path $root "xtajit64se.dll"
}
$log = Join-Path $root "setup.log"
$target = "C:\Windows\System32\cross86jit64se.dll"
$mapper = "C:\Windows\System32\cross86-arm64x-map.ps1"
$selector = "Registry::HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Wow64\amd64"
$dumps = Join-Path $root "dumps"
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

New-Item -ItemType Directory -Force -Path $root, $dumps | Out-Null
Start-Transcript -Force -Path $log | Out-Null
if (!(Test-Path $Translator)) {
    throw "translator not found: $Translator"
}

Copy-Item -Force $Translator $target
& icacls.exe $target /grant "${user}:(M)" | Out-Null

New-Item -Force -Path $selector | Out-Null
New-ItemProperty -Force -Path $selector -Name "hello-x64.exe" -Value "cross86jit64se.dll" | Out-Null

Copy-Item -Force (Join-Path $root "windows-map.ps1") $mapper
$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$mapper`" -Root `"$root`""
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 1)
Register-ScheduledTask `
    -TaskName "Cross86Arm64xMap" `
    -Action $action `
    -Principal $principal `
    -Settings $settings `
    -Force | Out-Null

$wer = "Registry::HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps"
New-Item -Force -Path $wer | Out-Null
New-ItemProperty -Force -Path $wer -Name DumpFolder -PropertyType ExpandString -Value $dumps | Out-Null
New-ItemProperty -Force -Path $wer -Name DumpType -PropertyType DWord -Value 2 | Out-Null
New-ItemProperty -Force -Path $wer -Name DumpCount -PropertyType DWord -Value 10 | Out-Null

Set-Content -Path (Join-Path $root ".cross86-ready") -Value $user
Write-Output "cross86 ARM64X VM setup complete for $user"
Stop-Transcript | Out-Null

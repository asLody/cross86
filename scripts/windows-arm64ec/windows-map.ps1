param(
    [string]$Root = "C:\cross86"
)

# Runs only through the constrained elevated task installed by windows-setup.ps1.
$ErrorActionPreference = "Stop"

$root = $Root
$requestPath = Join-Path $root "map-request.json"
$resultPath = Join-Path $root "map-result.json"
$resultTemp = "$resultPath.tmp"

try {
    $request = Get-Content -Raw $requestPath | ConvertFrom-Json
    $id = [string]$request.id
    $image = [string]$request.image
    $action = [string]$request.action
    $architecture = [string]$request.architecture
    if ($image -notmatch '^[A-Za-z0-9_.-]+\.exe$') {
        throw "invalid image name"
    }
    if ($action -ne "map" -and $action -ne "unmap") {
        throw "invalid mapping action"
    }
    if ($architecture -ne "amd64") {
        throw "invalid guest architecture"
    }

    $registry = [Microsoft.Win32.RegistryKey]::OpenBaseKey(
        [Microsoft.Win32.RegistryHive]::LocalMachine,
        [Microsoft.Win32.RegistryView]::Default
    )
    $key = $registry.OpenSubKey("SOFTWARE\Microsoft\Wow64\amd64", $true)
    if ($null -eq $key) {
        throw "could not open the ARM64X image selector"
    }
    if ($action -eq "map") {
        $key.SetValue($image, "cross86-arm64ec.dll", [Microsoft.Win32.RegistryValueKind]::String)
        $value = "cross86-arm64ec.dll"
    } else {
        $key.DeleteValue($image, $false)
        $value = "system"
    }
    $key.Dispose()
    $registry.Dispose()
    $result = @{
        id = $id
        ok = $true
        architecture = $architecture
        image = $image
        value = $value
    }
} catch {
    $result = @{ id = $id; ok = $false; error = $_.Exception.Message }
}

$result | ConvertTo-Json -Compress | Set-Content $resultTemp
Move-Item -Force $resultTemp $resultPath

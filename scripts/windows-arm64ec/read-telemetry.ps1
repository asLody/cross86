param(
    [Parameter(Mandatory = $true)]
    [string]$ProcessName,
    [int]$DurationSeconds = 60,
    [int]$IntervalMilliseconds = 500,
    [Parameter(Mandatory = $true)]
    [UInt64]$TelemetryRva,
    [string]$OutputPath = 'C:\cross86\traces\cross86-telemetry.csv',
    [switch]$ReadOnly
)

$ErrorActionPreference = 'Stop'

Add-Type @'
using System;
using System.Runtime.InteropServices;

public static class Cross86TelemetryNative {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern IntPtr OpenProcess(uint access, bool inherit, uint processId);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool ReadProcessMemory(
        IntPtr process, IntPtr address, byte[] buffer, UIntPtr size, out UIntPtr read);

    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool WriteProcessMemory(
        IntPtr process, IntPtr address, byte[] buffer, UIntPtr size, out UIntPtr written);

    [DllImport("kernel32.dll")]
    public static extern bool CloseHandle(IntPtr handle);
}
'@

$names = @(
    'version',
    'enabled',
    'compile_unit_attempts',
    'compile_instruction_attempts',
    'compile_ephemeral_attempts',
    'compile_code_bytes',
    'compile_inserted',
    'compile_kept_existing',
    'compile_invalidated',
    'range_invalidate_requests',
    'range_invalidate_removed',
    'global_invalidate_requests',
    'global_invalidate_removed',
    'smc_events',
    'smc_removed',
    'code_mismatch_events',
    'code_mismatch_removed',
    'smc_reused',
    'heap_generation',
    'heap_retired_regions',
    'arm64ec_alloc_requests',
    'arm64ec_alloc_removed',
    'arm64ec_free_requests',
    'arm64ec_free_removed',
    'arm64ec_protect_requests',
    'arm64ec_protect_removed',
    'arm64ec_map_requests',
    'arm64ec_map_removed',
    'arm64ec_unmap_requests',
    'arm64ec_unmap_removed',
    'arm64ec_flush_requests',
    'arm64ec_flush_removed',
    'arm64ec_dirty_requests',
    'arm64ec_dirty_removed',
    'arm64ec_read_file_requests',
    'arm64ec_read_file_removed',
    'artifact_lookup_attempts',
    'artifact_hits',
    'artifact_leases',
    'artifact_unavailable',
    'artifact_decode_failures',
    'artifact_export_failures',
    'artifact_publish_attempts',
    'artifact_aborted',
    'artifact_range_rejections',
    'artifact_source_mismatches',
    'artifact_reject_attempts',
    'artifact_repair_attempts',
    'artifact_repair_leases',
    'artifact_image_cache_hits',
    'artifact_image_scans',
    'artifact_image_unavailable',
    'artifact_image_bytes_hashed',
    'dispatch_slow_entries',
    'dispatch_slow_return_sites',
    'dispatch_slow_function_entries',
    'recovery_units',
    'recovery_faults',
    'recovery_fault_bytes',
    'recovery_statepoint_bytes',
    'recovery_values',
    'recovery_value_bytes',
    'recovery_flag_recipes',
    'recovery_flag_bytes',
    'recovery_immediates',
    'recovery_immediate_bytes',
    'recovery_call_returns',
    'recovery_call_return_bytes',
    'recovery_source_map_bytes',
    'recovery_sites'
)
$counterFirst = 2
$counterLast = 17
$arm64ecCounterFirst = 20
$telemetryVersion = 8
$processAccess = 0x1038

function Read-Telemetry([IntPtr]$Handle, [IntPtr]$Address) {
    $bytes = [byte[]]::new($names.Count * 8)
    $read = [UIntPtr]::Zero
    if (![Cross86TelemetryNative]::ReadProcessMemory(
            $Handle, $Address, $bytes, [UIntPtr]::new($bytes.Length), [ref]$read) -or
        $read.ToUInt64() -ne $bytes.Length) {
        throw "ReadProcessMemory failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }
    $values = [UInt64[]]::new($names.Count)
    for ($index = 0; $index -lt $names.Count; $index++) {
        $values[$index] = [BitConverter]::ToUInt64($bytes, $index * 8)
    }
    $values
}

function Write-U64([IntPtr]$Handle, [IntPtr]$Address, [UInt64]$Value) {
    $bytes = [BitConverter]::GetBytes($Value)
    $written = [UIntPtr]::Zero
    if (![Cross86TelemetryNative]::WriteProcessMemory(
            $Handle, $Address, $bytes, [UIntPtr]::new(8), [ref]$written) -or
        $written.ToUInt64() -ne 8) {
        throw "WriteProcessMemory failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }
}

$target = Get-Process -Name $ProcessName |
    Sort-Object WorkingSet64 -Descending |
    Select-Object -First 1
$remoteModule = $target.Modules |
    Where-Object ModuleName -eq 'cross86-arm64ec.dll' |
    Select-Object -First 1
if ($null -eq $remoteModule) {
    throw "cross86-arm64ec.dll is not loaded in PID $($target.Id)"
}

$handle = [IntPtr]::Zero
$remoteTelemetry = $null
try {
    $remoteTelemetry = [IntPtr]::new(
        $remoteModule.BaseAddress.ToInt64() + [int64]$TelemetryRva)

    $handle = [Cross86TelemetryNative]::OpenProcess(
        $processAccess, $false, [uint32]$target.Id)
    if ($handle -eq [IntPtr]::Zero) {
        throw "OpenProcess failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }

    $initial = Read-Telemetry $handle $remoteTelemetry
    if ($initial[0] -ne $telemetryVersion) {
        throw "unsupported telemetry version at RVA 0x$($TelemetryRva.ToString('X')): $($initial[0])"
    }
    if ($ReadOnly) {
        if ($initial[1] -eq 0) {
            throw 'telemetry is disabled; launch with CROSS86_TELEMETRY=1'
        }
    } else {
        Write-U64 $handle ([IntPtr]::new($remoteTelemetry.ToInt64() + 8)) 0
        for ($index = $counterFirst; $index -lt $names.Count; $index++) {
            Write-U64 $handle ([IntPtr]::new($remoteTelemetry.ToInt64() + $index * 8)) 0
        }
        Write-U64 $handle ([IntPtr]::new($remoteTelemetry.ToInt64() + 8)) 1
    }

    $previous = Read-Telemetry $handle $remoteTelemetry
    $previousCpu = $target.CPU
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $previousTime = 0.0
    $rows = [Collections.Generic.List[object]]::new()

    while ($clock.Elapsed.TotalSeconds -lt $DurationSeconds) {
        Start-Sleep -Milliseconds $IntervalMilliseconds
        $target = Get-Process -Id $target.Id
        $values = Read-Telemetry $handle $remoteTelemetry
        $now = $clock.Elapsed.TotalSeconds
        $elapsed = $now - $previousTime
        $row = [ordered]@{
            seconds = [math]::Round($now, 3)
            cpu_percent = [math]::Round(($target.CPU - $previousCpu) / $elapsed * 100, 1)
            working_set_mb = [math]::Round($target.WorkingSet64 / 1MB)
            private_mb = [math]::Round($target.PrivateMemorySize64 / 1MB)
        }
        for ($index = $counterFirst; $index -le $counterLast; $index++) {
            $row[$names[$index]] = $values[$index] - $previous[$index]
        }
        for ($index = $arm64ecCounterFirst; $index -lt $names.Count; $index++) {
            $row[$names[$index]] = $values[$index] - $previous[$index]
        }
        $row['heap_generation'] = $values[18]
        $row['heap_retired_regions'] = $values[19]
        $rows.Add([pscustomobject]$row)
        $previous = $values
        $previousCpu = $target.CPU
        $previousTime = $now
    }

    $directory = Split-Path $OutputPath
    if ($directory) {
        New-Item -ItemType Directory -Force $directory | Out-Null
    }
    $rows | Export-Csv -NoTypeInformation -Encoding utf8 $OutputPath
    Write-Output "PID=$($target.Id) SAMPLES=$($rows.Count) OUTPUT=$OutputPath"
} finally {
    if ($handle -ne [IntPtr]::Zero) {
        if (!$ReadOnly -and $null -ne $remoteTelemetry) {
            Write-U64 $handle ([IntPtr]::new($remoteTelemetry.ToInt64() + 8)) 0
        }
        [Cross86TelemetryNative]::CloseHandle($handle) | Out-Null
    }
}

<#
.SYNOPSIS
    Per-PID RSS and process-exclusive VRAM slope telemetry harness for NexusFlow-GPU v0.2.0
    64-route hotplug stress verification (§3.5 acceptance criteria).

.DESCRIPTION
    1. Launches nexusflow_gpu_hotplug_stress.exe with specified parameters.
    2. Samples process RSS (WorkingSet64 & PrivateMemorySize64) AND process-exclusive VRAM
       via `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`
       filtered strictly by the child process PID.
    3. Skips the warmup window (`-WarmupSec`), then computes OLS linear regression slopes
       in MB / 10min (RSS) and MiB / 10min (Process VRAM).
    4. Checks thresholds from v0.2.0 §3.5:
       - RSS slope <= 1.0 MB / 10min
       - Process VRAM slope <= 2.0 MiB / 10min
       - Stress executable exit code == 0 (staleOutputs == 0, trackIdReset == 0, FrameRef == 0).

.EXAMPLE
    .\tools\hotplug_soak_telemetry.ps1 -DurationSec 60 -WarmupSec 10 -MinRandomOps 3000
#>
param(
    [int]$Routes = 64,
    [int]$MaxBatch = 16,
    [int]$DurationSec = 60,
    [int]$WarmupSec = 10,
    [int]$MinRandomOps = 3000,
    [int]$BurstRounds = 5,
    [int]$BurstSize = 16,
    [int]$SameRouteCycles = 500,
    [int]$FaultRoutes = 8,
    [int]$OpIntervalMs = 0,
    [double]$MaxHealthyFpsDeltaPct = 5.0,
    [double]$MaxRssSlopeMbPer10Min = 1.0,
    [double]$MaxVramSlopeMiBPer10Min = 2.0,
    [double]$MinVramCoveragePct = 90.0,
    [int]$SampleIntervalSec = 2,
    [string]$StressExe = "C:\Code\Nexusflow-gpu\build\tools\Release\nexusflow_gpu_hotplug_stress.exe",
    [string]$OutputDir = "C:\Code\Nexusflow-gpu\build\hotplug_stress_report"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $StressExe)) {
    throw "Stress executable not found: $StressExe"
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$csvPath = Join-Path $OutputDir "hotplug_soak_${Routes}r_${timestamp}.csv"
$logPath = Join-Path $OutputDir "hotplug_soak_${Routes}r_${timestamp}.log"
$errPath = "${logPath}.err"

$env:PATH = "C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48\lib;C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;C:\Tools\ffmpeg\bin;" + $env:PATH

function Compute-OlsSlopePer10Min([double[]]$xsSec, [double[]]$ys) {
    $n = $xsSec.Count
    if ($n -lt 2) { return 0.0 }
    $sumX = 0.0; $sumY = 0.0
    for ($i = 0; $i -lt $n; $i++) {
        $sumX += $xsSec[$i]
        $sumY += $ys[$i]
    }
    $meanX = $sumX / $n
    $meanY = $sumY / $n
    $num = 0.0; $den = 0.0
    for ($i = 0; $i -lt $n; $i++) {
        $dx = $xsSec[$i] - $meanX
        $dy = $ys[$i] - $meanY
        $num += $dx * $dy
        $den += $dx * $dx
    }
    if ($den -le 1e-9) { return 0.0 }
    $slopePerSec = $num / $den
    return $slopePerSec * 600.0
}

function Query-ProcessVramMiB([int]$targetPid) {
    # 1. Primary path: nvidia-smi --query-compute-apps=pid,used_memory (numeric on Linux & Windows TCC)
    try {
        $lines = & nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>$null
        foreach ($line in $lines) {
            if (-not $line) { continue }
            $parts = $line.Split(",")
            if ($parts.Count -ge 2) {
                $p = 0
                if ([int]::TryParse($parts[0].Trim(), [ref]$p) -and $p -eq $targetPid) {
                    $mem = 0.0
                    if ([double]::TryParse($parts[1].Trim(), [ref]$mem)) {
                        return @{ MiB = $mem; Source = "nvidia-smi" }
                    }
                }
            }
        }
    } catch {}

    # 2. Windows WDDM fallback: per-PID Dedicated GPU Memory via Windows PDH counter
    try {
        $samples = (Get-Counter "\GPU Process Memory(pid_${targetPid}_*)\Dedicated Usage" -ErrorAction Stop).CounterSamples
        if ($samples -and $samples.Count -gt 0) {
            $totalBytes = 0.0
            foreach ($s in $samples) {
                $totalBytes += [double]$s.CookedValue
            }
            return @{ MiB = [Math]::Round($totalBytes / 1MB, 2); Source = "pdh_gpu_process_memory" }
        }
    } catch {}

    return @{ MiB = -1.0; Source = "unavailable" }
}

$args = @(
    "--routes", "$Routes",
    "--max-batch", "$MaxBatch",
    "--duration-sec", "$DurationSec",
    "--min-random-ops", "$MinRandomOps",
    "--burst-rounds", "$BurstRounds",
    "--burst-size", "$BurstSize",
    "--same-route-cycles", "$SameRouteCycles",
    "--fault-routes", "$FaultRoutes",
    "--op-interval-ms", "$OpIntervalMs",
    "--max-healthy-fps-delta-pct", "$MaxHealthyFpsDeltaPct"
)

Write-Host "Launching $StressExe $($args -join ' ')"
$proc = Start-Process -FilePath $StressExe -ArgumentList $args -NoNewWindow -PassThru `
    -RedirectStandardOutput $logPath -RedirectStandardError $errPath
$null = $proc.Handle

"elapsed_sec,pid,rss_ws_mb,rss_private_mb,proc_vram_mib,vram_source" | Set-Content -Path $csvPath -Encoding ASCII
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$vramSourceUsed = "unavailable"

while (-not $proc.HasExited) {
    $elapsed = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
    $wsMb = 0.0
    $privMb = 0.0
    try {
        $p = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
        if ($p) {
            $wsMb = [Math]::Round($p.WorkingSet64 / 1MB, 2)
            $privMb = [Math]::Round($p.PrivateMemorySize64 / 1MB, 2)
        }
    } catch {}
    $vramInfo = Query-ProcessVramMiB $proc.Id
    if ($vramInfo.Source -ne "unavailable") {
        $vramSourceUsed = $vramInfo.Source
    }
    "$elapsed,$($proc.Id),$wsMb,$privMb,$($vramInfo.MiB),$($vramInfo.Source)" | Add-Content -Path $csvPath -Encoding ASCII
    Start-Sleep -Seconds $SampleIntervalSec
}

$proc.WaitForExit()
$exitCode = $proc.ExitCode

if ((Test-Path $errPath) -and (Get-Item $errPath).Length -gt 0) {
    Add-Content -Path $logPath -Value "`n=== STDERR ==="
    Get-Content $errPath | Add-Content -Path $logPath
}
Remove-Item $errPath -Force -ErrorAction SilentlyContinue

Write-Host "`n=== STRESS OUTPUT ==="
Get-Content $logPath

$rows = Import-Csv $csvPath
$steady = $rows | Where-Object { [double]$_.elapsed_sec -ge $WarmupSec -and [double]$_.rss_ws_mb -gt 0 }
$steadyVram = $steady | Where-Object { [double]$_.proc_vram_mib -ge 0 }

$rssGatePass = $false
$vramGatePass = $false
$stressGatePass = ($exitCode -eq 0)

$vramCoveragePct = if ($steady.Count -gt 0) {
    [Math]::Round(($steadyVram.Count / $steady.Count) * 100.0, 2)
} else {
    0.0
}

Write-Host "`n=== PER-PID TELEMETRY SUMMARY (total=$($rows.Count), steadyRss=$($steady.Count), steadyVram=$($steadyVram.Count)/$($steady.Count) [${vramCoveragePct}%], warmup=${WarmupSec}s) ==="
if ($steady.Count -ge 2) {
    $xs = [double[]]($steady | ForEach-Object { [double]$_.elapsed_sec })
    $ws = [double[]]($steady | ForEach-Object { [double]$_.rss_ws_mb })
    $priv = [double[]]($steady | ForEach-Object { [double]$_.rss_private_mb })
    $wsSlope = [Math]::Round((Compute-OlsSlopePer10Min $xs $ws), 3)
    $privSlope = [Math]::Round((Compute-OlsSlopePer10Min $xs $priv), 3)
    $rssGatePass = ($wsSlope -le $MaxRssSlopeMbPer10Min) -and ($privSlope -le $MaxRssSlopeMbPer10Min)
    $rssTag = if ($rssGatePass) { "PASS" } else { "FAIL" }
    Write-Host ("RSS WorkingSet (MB) : first={0} last={1} slope={2} MB/10min (gate <= {3})" -f $ws[0], $ws[-1], $wsSlope, $MaxRssSlopeMbPer10Min)
    Write-Host ("RSS Private    (MB) : first={0} last={1} slope={2} MB/10min (gate <= {3}) [{4}]" -f $priv[0], $priv[-1], $privSlope, $MaxRssSlopeMbPer10Min, $rssTag)
} else {
    Write-Host "RSS Telemetry       : FAIL (insufficient steady samples: $($steady.Count) < 2)"
}
if ($steadyVram.Count -ge 2 -and $vramCoveragePct -ge $MinVramCoveragePct) {
    $xv = [double[]]($steadyVram | ForEach-Object { [double]$_.elapsed_sec })
    $yv = [double[]]($steadyVram | ForEach-Object { [double]$_.proc_vram_mib })
    $vramSlope = [Math]::Round((Compute-OlsSlopePer10Min $xv $yv), 3)
    $vramGatePass = ($vramSlope -le $MaxVramSlopeMiBPer10Min)
    $vramTag = if ($vramGatePass) { "PASS" } else { "FAIL" }
    Write-Host ("Process VRAM  (MiB) : first={0} last={1} slope={2} MiB/10min (gate <= {3}, valid={4}/{5} [{6}% >= {7}%], source={8}) [{9}]" -f `
        $yv[0], $yv[-1], $vramSlope, $MaxVramSlopeMiBPer10Min, $steadyVram.Count, $steady.Count, $vramCoveragePct, $MinVramCoveragePct, $vramSourceUsed, $vramTag)
} else {
    Write-Host ("Process VRAM  (MiB) : FAIL (insufficient valid PID samples: {0}/{1} [{2}%], require >= 2 and >= {3}%, source={4})" -f `
        $steadyVram.Count, $steady.Count, $vramCoveragePct, $MinVramCoveragePct, $vramSourceUsed)
}

Write-Host ("=== FINAL GATES: stress={0} rss={1} vram={2} ===" -f `
    $(if ($stressGatePass) { "PASS" } else { "FAIL" }), `
    $(if ($rssGatePass) { "PASS" } else { "FAIL" }), `
    $(if ($vramGatePass) { "PASS" } else { "FAIL" }))
Write-Host "CSV : $csvPath"
Write-Host "Log : $logPath"

if (-not $stressGatePass) { exit $exitCode }
if (-not $rssGatePass -or -not $vramGatePass) { exit 3 }
exit 0

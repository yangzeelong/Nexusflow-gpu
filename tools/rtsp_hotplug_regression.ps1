<#
.SYNOPSIS
    16-route real RTSP dynamic add/remove 4-route performance regression benchmark
    (v0.2.0 §3.5 acceptance gate: throughput drop <= 3%, p99 regression <= 5%).

.DESCRIPTION
    1. Starts local MediaMTX RTSP server and publishes 16 live 1080p RTSP streams (cam0..cam15).
    2. Runs Mode A (baseline: static 16 routes, zero hotplug) and records steady aggregate FPS & p99 latency.
    3. Runs Mode B (hotplug: 16 routes with 2 rounds of removing 4 routes & re-adding 4 routes,
       then steady 16-route measurement) on the exact same 16 live RTSP streams.
    4. Enforces §3.5 gates with non-zero exit code if violated:
       - Throughput drop <= 3.0%
       - p99 latency regression <= 5.0%
       - Zero stale outputs, zero op failures.
#>
param(
    [int]$Routes = 16,
    [int]$MaxBatch = 16,
    [int]$WarmupSec = 15,
    [int]$MeasureSec = 45,
    [int]$HotplugRounds = 2,
    [int]$HotplugRoutes = 4,
    [int]$HotplugDownSec = 6,
    [int]$PostHotplugSettleSec = 10,
    [double]$MaxThroughputDropPct = 3.0,
    [double]$MaxP99RegressionPct = 5.0,
    [int]$RtspPort = 8556,
    [string]$MediaMtxPath = "C:\Tools\mediamtx\mediamtx.exe",
    [string]$FfmpegPath = "C:\Tools\ffmpeg\bin\ffmpeg.exe",
    [string]$SourceVideo = "C:\Code\Nexusflow-gpu\third_party\test_clip_1080p.mp4",
    [string]$EnginePath = "C:\Code\Nexusflow-gpu\third_party\yolov8n_dynamic.engine",
    [string]$BenchExe = "C:\Code\Nexusflow-gpu\build\tools\Release\nexusflow_gpu_rtsp_hotplug_regression.exe",
    [string]$OutputDir = "C:\Code\Nexusflow-gpu\build\rtsp_hotplug_report"
)

$ErrorActionPreference = "Stop"

foreach ($req in @($MediaMtxPath, $FfmpegPath, $SourceVideo, $EnginePath, $BenchExe)) {
    if (-not (Test-Path $req)) {
        throw "Required file not found: $req"
    }
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$mtxCfgPath = Join-Path $OutputDir "mediamtx_${timestamp}.yml"
$baseLogPath = Join-Path $OutputDir "rtsp_baseline_${timestamp}.log"
$hotplugLogPath = Join-Path $OutputDir "rtsp_hotplug_${timestamp}.log"

@"
logLevel: warn
rtsp: yes
rtspAddress: 127.0.0.1:$RtspPort
rtmp: no
hls: no
webrtc: no
srt: no
paths:
  all_others:
"@ | Set-Content -Path $mtxCfgPath -Encoding ASCII

$env:PATH = "C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48\lib;C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;C:\Tools\ffmpeg\bin;" + $env:PATH

$mtxProc = $null
$pubProcs = @{}

function Start-Publisher([int]$idx) {
    $url = "rtsp://127.0.0.1:$RtspPort/cam$idx"
    $args = @(
        "-nostdin", "-loglevel", "error",
        "-re", "-stream_loop", "-1",
        "-i", $SourceVideo,
        "-c", "copy", "-an",
        "-f", "rtsp", "-rtsp_transport", "tcp",
        $url
    )
    return Start-Process -FilePath $FfmpegPath -ArgumentList $args -NoNewWindow -PassThru
}

function Parse-KeyValues([string]$logFile) {
    $map = @{}
    foreach ($line in (Get-Content $logFile)) {
        foreach ($m in [regex]::Matches($line, '([A-Za-z0-9_]+)=([\-0-9\.]+)')) {
            $map[$m.Groups[1].Value] = [double]$m.Groups[2].Value
        }
    }
    return $map
}

function Run-Bench([string]$mode, [string]$logFile, [string[]]$uris) {
    $errFile = "${logFile}.err"
    $args = @()
    foreach ($u in $uris) {
        $args += @("--uri", $u)
    }
    $args += @(
        "--engine", $EnginePath,
        "--mode", $mode,
        "--max-batch", "$MaxBatch",
        "--warmup-sec", "$WarmupSec",
        "--measure-sec", "$MeasureSec",
        "--hotplug-rounds", "$HotplugRounds",
        "--hotplug-routes", "$HotplugRoutes",
        "--hotplug-down-sec", "$HotplugDownSec",
        "--post-hotplug-settle-sec", "$PostHotplugSettleSec"
    )
    $p = Start-Process -FilePath $BenchExe -ArgumentList $args -NoNewWindow -PassThru `
        -RedirectStandardOutput $logFile -RedirectStandardError $errFile
    $null = $p.Handle
    $p.WaitForExit()
    $code = $p.ExitCode
    if ((Test-Path $errFile) -and (Get-Item $errFile).Length -gt 0) {
        Add-Content -Path $logFile -Value "`n=== STDERR ==="
        Get-Content $errFile | Add-Content -Path $logFile
    }
    Remove-Item $errFile -Force -ErrorAction SilentlyContinue
    return $code
}

try {
    Write-Host "[1/4] Starting MediaMTX on 127.0.0.1:$RtspPort ..."
    $mtxProc = Start-Process -FilePath $MediaMtxPath -ArgumentList @($mtxCfgPath) -NoNewWindow -PassThru
    Start-Sleep -Milliseconds 1000
    if ($mtxProc.HasExited) {
        throw "MediaMTX exited prematurely with code $($mtxProc.ExitCode)"
    }

    Write-Host "[2/4] Starting $Routes live 1080p FFmpeg RTSP publishers ..."
    $uris = @()
    for ($i = 0; $i -lt $Routes; $i++) {
        $pubProcs[$i] = Start-Publisher $i
        $uris += "rtsp://127.0.0.1:$RtspPort/cam$i"
    }
    Start-Sleep -Seconds 4
    $alive = ($pubProcs.Values | Where-Object { -not $_.HasExited }).Count
    Write-Host "      Active publishers: $alive / $Routes"
    if ($alive -lt $Routes) {
        throw "Only $alive / $Routes FFmpeg publishers stayed alive"
    }

    Write-Host "[3/4] Running Mode A (16-route static RTSP baseline: warmup=${WarmupSec}s, measure=${MeasureSec}s) ..."
    $baseExit = Run-Bench "baseline" $baseLogPath $uris
    Write-Host "=== BASELINE OUTPUT (exit=$baseExit) ==="
    Get-Content $baseLogPath | Select-String -Pattern "===|routes=|minRouteFrames=|addOk=|staleOutputs|e2eSamples=|preRecent1024P99Ms=|interFrameP50Ms=|stopCode="

    Start-Sleep -Seconds 3

    Write-Host "[4/4] Running Mode B (16-route RTSP dynamic remove/add $HotplugRoutes routes x $HotplugRounds rounds + steady ${MeasureSec}s) ..."
    $hotplugExit = Run-Bench "hotplug" $hotplugLogPath $uris
    Write-Host "=== HOTPLUG OUTPUT (exit=$hotplugExit) ==="
    Get-Content $hotplugLogPath | Select-String -Pattern "===|routes=|minRouteFrames=|addOk=|staleOutputs|e2eSamples=|preRecent1024P99Ms=|interFrameP50Ms=|stopCode="

    $base = Parse-KeyValues $baseLogPath
    $hp = Parse-KeyValues $hotplugLogPath

    # Verify identical CUDA hardware decoder backend across all opens in both A and B.
    $baseCudaHwCount = @(Get-Content $baseLogPath | Select-String -SimpleMatch "Initialized FFmpeg hardware decoder (CUDA)").Count
    $baseSwFallbackCount = @(Get-Content $baseLogPath | Select-String -SimpleMatch "falling back to software CPU decode").Count
    $hpCudaHwCount = @(Get-Content $hotplugLogPath | Select-String -SimpleMatch "Initialized FFmpeg hardware decoder (CUDA)").Count
    $hpSwFallbackCount = @(Get-Content $hotplugLogPath | Select-String -SimpleMatch "falling back to software CPU decode").Count
    $expectedBaseOpens = $Routes
    $expectedHpOpens = $Routes + ($HotplugRounds * $HotplugRoutes)
    $gateDecodeParity = ($baseSwFallbackCount -eq 0) -and ($hpSwFallbackCount -eq 0) -and `
                        ($baseCudaHwCount -eq $expectedBaseOpens) -and ($hpCudaHwCount -eq $expectedHpOpens)

    $baseFps = $base["steadyAggregateFps"]
    $hpFps = $hp["steadyAggregateFps"]
    $fpsDropPct = if ($baseFps -gt 0) { [Math]::Round((($baseFps - $hpFps) / $baseFps) * 100.0, 3) } else { 100.0 }

    $baseE2eP99 = $base["e2eP99Ms"]
    $hpE2eP99 = $hp["e2eP99Ms"]
    $e2eP99RegPct = if ($baseE2eP99 -gt 0) { [Math]::Round((($hpE2eP99 - $baseE2eP99) / $baseE2eP99) * 100.0, 3) } else { 100.0 }

    $baseInterP99 = $base["interFrameP99Ms"]
    $hpInterP99 = $hp["interFrameP99Ms"]
    $interP99RegPct = if ($baseInterP99 -gt 0) { [Math]::Round((($hpInterP99 - $baseInterP99) / $baseInterP99) * 100.0, 3) } else { 100.0 }

    $gateRuns = ($baseExit -eq 0) -and ($hotplugExit -eq 0)
    $gateFps = ($baseFps -gt 0) -and ($fpsDropPct -le $MaxThroughputDropPct)
    $gateE2eP99 = ($baseE2eP99 -gt 0) -and ($e2eP99RegPct -le $MaxP99RegressionPct)
    $gateInterP99 = ($baseInterP99 -gt 0) -and ($interP99RegPct -le $MaxP99RegressionPct)
    $gateStale = ($hp["staleOutputsAtSink"] -eq 0) -and ($base["staleOutputsAtSink"] -eq 0)

    Write-Host "`n=== 16-ROUTE REAL RTSP A/B REGRESSION SUMMARY ==="
    Write-Host ("Decoder Backend Parity  : baseline=CUDA {0}/{1} (sw={2}) hotplug=CUDA {3}/{4} (sw={5}) [{6}]" -f `
        $baseCudaHwCount, $expectedBaseOpens, $baseSwFallbackCount, `
        $hpCudaHwCount, $expectedHpOpens, $hpSwFallbackCount, `
        $(if ($gateDecodeParity) { "PASS" } else { "FAIL" }))
    Write-Host ("Throughput (FPS)        : baseline={0} hotplug={1} drop={2}% (gate <= {3}%) [{4}]" -f `
        $baseFps, $hpFps, $fpsDropPct, $MaxThroughputDropPct, $(if ($gateFps) { "PASS" } else { "FAIL" }))
    Write-Host ("Full-Window E2E p99(ms) : baseline={0} (n={1}) hotplug={2} (n={3}) regression={4}% (gate <= {5}%) [{6}]" -f `
        $baseE2eP99, $base["e2eSamples"], $hpE2eP99, $hp["e2eSamples"], $e2eP99RegPct, $MaxP99RegressionPct, $(if ($gateE2eP99) { "PASS" } else { "FAIL" }))
    Write-Host ("Inter-Frame p99 (ms)    : baseline={0} hotplug={1} regression={2}% (gate <= {3}%) [{4}]" -f `
        $baseInterP99, $hpInterP99, $interP99RegPct, $MaxP99RegressionPct, $(if ($gateInterP99) { "PASS" } else { "FAIL" }))
    Write-Host ("Stale Outputs           : baseline={0} hotplug={1} [{2}]" -f `
        $base["staleOutputsAtSink"], $hp["staleOutputsAtSink"], $(if ($gateStale) { "PASS" } else { "FAIL" }))
    Write-Host "Baseline Log : $baseLogPath"
    Write-Host "Hotplug Log  : $hotplugLogPath"

    if (-not ($gateRuns -and $gateDecodeParity -and $gateFps -and $gateE2eP99 -and $gateInterP99 -and $gateStale)) {
        exit 2
    }
    exit 0
} finally {
    foreach ($p in $pubProcs.Values) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
    if ($mtxProc -and -not $mtxProc.HasExited) {
        Stop-Process -Id $mtxProc.Id -Force -ErrorAction SilentlyContinue
    }
    Remove-Item $mtxCfgPath -Force -ErrorAction SilentlyContinue
}

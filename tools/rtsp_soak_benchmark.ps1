<#
.SYNOPSIS
    Reproducible N-route live RTSP soak & fault-injection benchmark for NexusFlow-GPU.

.DESCRIPTION
    1. Starts a local MediaMTX RTSP server on 127.0.0.1:<RtspPort>.
    2. Publishes <Routes> independent 1080p RTSP streams (rtsp://127.0.0.1:<RtspPort>/cam0..cam{N-1})
       via FFmpeg (-re -stream_loop -1 -c copy -f rtsp -rtsp_transport tcp).
    3. Launches nexusflow_gpu_nexstream_demo.exe in headless mode against all <Routes> live RTSP URLs.
    4. Samples process RSS (MB), CPU time, and GPU VRAM / utilization (via nvidia-smi) every <SampleIntervalSec>s into CSV.
    5. Optionally injects camera disconnects mid-run by killing and restarting random FFmpeg publishers.
    6. Cleans up all child processes deterministically and writes a summary report.

.EXAMPLE
    .\tools\rtsp_soak_benchmark.ps1 -Routes 16 -DurationSec 120 -FaultInjections 2
#>
param(
    [int]$Routes = 16,
    [int]$MaxBatch = 16,
    [int]$SkipInterval = 1,
    [ValidateSet("osd", "raw", "both")]
    [string]$OutputMode = "both",
    [int]$DurationSec = 120,
    [int]$FaultInjections = 2,
    [int]$FaultDownSec = 3,
    [int]$SampleIntervalSec = 2,
    [int]$RtspPort = 8554,
    [string]$MediaMtxPath = "C:\Tools\mediamtx\mediamtx.exe",
    [string]$FfmpegPath = "C:\Tools\ffmpeg\bin\ffmpeg.exe",
    [string]$SourceVideo = "C:\Code\Nexusflow-gpu\third_party\test_clip_1080p.mp4",
    [string]$EnginePath = "C:\Code\Nexusflow-gpu\third_party\yolov8n_dynamic.engine",
    [string]$DemoExe = "C:\Code\Nexusflow-gpu\build\examples\Release\nexusflow_gpu_nexstream_demo.exe",
    [string]$OutputDir = "C:\Code\Nexusflow-gpu\build\rtsp_soak_report"
)

$ErrorActionPreference = "Stop"

foreach ($req in @($MediaMtxPath, $FfmpegPath, $SourceVideo, $EnginePath, $DemoExe)) {
    if (-not (Test-Path $req)) {
        throw "Required file not found: $req"
    }
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$csvPath = Join-Path $OutputDir "rtsp_soak_${Routes}r_${timestamp}.csv"
$demoLogPath = Join-Path $OutputDir "rtsp_soak_${Routes}r_${timestamp}.log"
$mtxCfgPath = Join-Path $OutputDir "mediamtx_${timestamp}.yml"

# Minimal MediaMTX config: RTSP TCP only, disable unused protocols to avoid port clashes.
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

$env:PATH = "C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48\lib;C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;C:\Tools\ffmpeg\bin;C:\Library\SDL3\bin;" + $env:PATH

$mtxProc = $null
$pubProcs = @{}
$demoProc = $null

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

try {
    Write-Host "[1/4] Starting MediaMTX on 127.0.0.1:$RtspPort ..."
    $mtxProc = Start-Process -FilePath $MediaMtxPath -ArgumentList @($mtxCfgPath) -NoNewWindow -PassThru
    Start-Sleep -Milliseconds 1000
    if ($mtxProc.HasExited) {
        throw "MediaMTX exited prematurely with code $($mtxProc.ExitCode)"
    }

    Write-Host "[2/4] Starting $Routes FFmpeg 1080p RTSP publishers ..."
    $uris = @()
    for ($i = 0; $i -lt $Routes; $i++) {
        $pubProcs[$i] = Start-Publisher $i
        $uris += "rtsp://127.0.0.1:$RtspPort/cam$i"
    }
    # Give MediaMTX + FFmpeg time to establish all publishers before connecting clients.
    Start-Sleep -Seconds 3

    $alivePubs = ($pubProcs.Values | Where-Object { -not $_.HasExited }).Count
    Write-Host "      Active publishers: $alivePubs / $Routes"
    if ($alivePubs -lt $Routes) {
        throw "Only $alivePubs / $Routes FFmpeg publishers stayed alive"
    }

    Write-Host "[3/4] Launching NexusFlow-GPU demo ($Routes routes, mode=$OutputMode, duration=${DurationSec}s, faults=$FaultInjections) ..."
    $demoArgs = @()
    foreach ($u in $uris) {
        $demoArgs += @("--uri", $u)
    }
    $demoArgs += @(
        "--engine", $EnginePath,
        "--routes", "$Routes",
        "--max-batch", "$MaxBatch",
        "--skip-interval", "$SkipInterval",
        "--output-mode", $OutputMode,
        "--headless",
        "--duration", "$DurationSec"
    )

    $demoErrLog = "${demoLogPath}.err"
    $demoProc = Start-Process -FilePath $DemoExe -ArgumentList $demoArgs -NoNewWindow -PassThru `
        -RedirectStandardOutput $demoLogPath -RedirectStandardError $demoErrLog
    # Access .Handle immediately so Windows PowerShell 5.1 populates .ExitCode after WaitForExit().
    $null = $demoProc.Handle

    "elapsed_sec,rss_mb,gpu_vram_mib,gpu_util_pct,mem_util_pct,fault_event" | Set-Content -Path $csvPath -Encoding ASCII

    # Compute fault-injection trigger times evenly spaced in the middle of the run.
    $faultTimes = @()
    if ($FaultInjections -gt 0 -and $DurationSec -ge 25) {
        $step = [Math]::Floor(($DurationSec - 15) / ($FaultInjections + 1))
        for ($f = 1; $f -le $FaultInjections; $f++) {
            $faultTimes += (10 + $f * $step)
        }
    }
    $nextFaultIdx = 0
    $sw = [System.Diagnostics.Stopwatch]::StartNew()

    while (-not $demoProc.HasExited) {
        $elapsed = [Math]::Round($sw.Elapsed.TotalSeconds, 1)
        $faultNote = ""

        if ($nextFaultIdx -lt $faultTimes.Count -and $elapsed -ge $faultTimes[$nextFaultIdx]) {
            $targetCam = ($nextFaultIdx * 3 + 1) % $Routes
            Write-Host "      [FAULT #$($nextFaultIdx + 1) @ ${elapsed}s] Killing publisher cam$targetCam for ${FaultDownSec}s ..."
            $faultNote = "kill_cam$targetCam"
            if ($pubProcs.ContainsKey($targetCam) -and -not $pubProcs[$targetCam].HasExited) {
                Stop-Process -Id $pubProcs[$targetCam].Id -Force -ErrorAction SilentlyContinue
            }
            Start-Sleep -Seconds $FaultDownSec
            if (-not $demoProc.HasExited) {
                $pubProcs[$targetCam] = Start-Publisher $targetCam
                Write-Host "      [FAULT #$($nextFaultIdx + 1)] Restarted publisher cam$targetCam"
                $faultNote = "restarted_cam$targetCam"
            }
            $nextFaultIdx++
        }

        $rssMb = 0
        try {
            $p = Get-Process -Id $demoProc.Id -ErrorAction SilentlyContinue
            if ($p) { $rssMb = [Math]::Round($p.WorkingSet64 / 1MB, 1) }
        } catch {}

        $vram = 0; $gpuUtil = 0; $memUtil = 0
        try {
            $smi = (& nvidia-smi --query-gpu=memory.used,utilization.gpu,utilization.memory --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
            if ($smi) {
                $parts = $smi.Split(",")
                $vram = $parts[0].Trim()
                $gpuUtil = $parts[1].Trim()
                $memUtil = $parts[2].Trim()
            }
        } catch {}

        "$elapsed,$rssMb,$vram,$gpuUtil,$memUtil,$faultNote" | Add-Content -Path $csvPath -Encoding ASCII
        Start-Sleep -Seconds $SampleIntervalSec
    }

    $demoProc.WaitForExit()
    $exitCode = $demoProc.ExitCode
    Write-Host "[4/4] Demo exited with code $exitCode in $([Math]::Round($sw.Elapsed.TotalSeconds, 2))s"

    # Merge stderr if non-empty
    if ((Test-Path $demoErrLog) -and (Get-Item $demoErrLog).Length -gt 0) {
        Add-Content -Path $demoLogPath -Value "`n=== STDERR ==="
        Get-Content $demoErrLog | Add-Content -Path $demoLogPath
    }
    Remove-Item $demoErrLog -Force -ErrorAction SilentlyContinue

    Write-Host "`n=== SUMMARY LINES ==="
    Get-Content $demoLogPath | Select-String -Pattern "Summary|StructuredOutput\.emittedTotal|Display\.renderedTotal|reconnected|totalLiveReconnects|placeholder|abandoning" | Select-Object -Last 30

    $rows = Import-Csv $csvPath
    if ($rows.Count -gt 0) {
        $rssVals = $rows | ForEach-Object { [double]$_.rss_mb }
        $vramVals = $rows | ForEach-Object { [double]$_.gpu_vram_mib }
        Write-Host "`n=== RESOURCE TELEMETRY ($($rows.Count) samples) ==="
        Write-Host ("RSS MB   : first={0} min={1} max={2} last={3}" -f $rssVals[0], ($rssVals | Measure-Object -Minimum).Minimum, ($rssVals | Measure-Object -Maximum).Maximum, $rssVals[-1])
        Write-Host ("VRAM MiB : first={0} min={1} max={2} last={3}" -f $vramVals[0], ($vramVals | Measure-Object -Minimum).Minimum, ($vramVals | Measure-Object -Maximum).Maximum, $vramVals[-1])
    }
    Write-Host "Logs: $demoLogPath"
    Write-Host "CSV : $csvPath"
    exit $exitCode
} finally {
    if ($demoProc -and -not $demoProc.HasExited) {
        Stop-Process -Id $demoProc.Id -Force -ErrorAction SilentlyContinue
    }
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

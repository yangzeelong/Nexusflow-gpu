#!/usr/bin/env bash
# Per-PID RSS and process-exclusive VRAM slope telemetry harness for Linux
# NexusFlow-GPU v0.2.0 64-route hotplug stress verification (§3.5).
#
# Usage:
#   ./tools/hotplug_soak_telemetry.sh --exe ./build/tools/nexusflow_gpu_hotplug_stress \
#       --duration-sec 1800 --warmup-sec 300 --routes 64 --max-batch 16
set -euo pipefail

ROUTES=64
MAX_BATCH=16
DURATION_SEC=1800
WARMUP_SEC=300
MIN_RANDOM_OPS=3000
BURST_ROUNDS=5
BURST_SIZE=16
SAME_ROUTE_CYCLES=500
FAULT_ROUTES=8
OP_INTERVAL_MS=0
MAX_DURATION_SEC=0
MAX_HEALTHY_FPS_DELTA_PCT=5.0
MAX_RSS_SLOPE_MB_PER_10MIN=1.0
MAX_VRAM_SLOPE_MIB_PER_10MIN=2.0
MIN_VRAM_COVERAGE_PCT=90.0
SAMPLE_INTERVAL_SEC=5
STRESS_EXE="./build/tools/nexusflow_gpu_hotplug_stress"
OUTPUT_DIR="./build/hotplug_stress_report"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --routes) ROUTES="$2"; shift 2 ;;
        --max-batch) MAX_BATCH="$2"; shift 2 ;;
        --duration-sec) DURATION_SEC="$2"; shift 2 ;;
        --warmup-sec) WARMUP_SEC="$2"; shift 2 ;;
        --min-random-ops) MIN_RANDOM_OPS="$2"; shift 2 ;;
        --burst-rounds) BURST_ROUNDS="$2"; shift 2 ;;
        --burst-size) BURST_SIZE="$2"; shift 2 ;;
        --same-route-cycles) SAME_ROUTE_CYCLES="$2"; shift 2 ;;
        --fault-routes) FAULT_ROUTES="$2"; shift 2 ;;
        --op-interval-ms) OP_INTERVAL_MS="$2"; shift 2 ;;
        --max-duration-sec) MAX_DURATION_SEC="$2"; shift 2 ;;
        --max-healthy-fps-delta-pct) MAX_HEALTHY_FPS_DELTA_PCT="$2"; shift 2 ;;
        --max-rss-slope) MAX_RSS_SLOPE_MB_PER_10MIN="$2"; shift 2 ;;
        --max-vram-slope) MAX_VRAM_SLOPE_MIB_PER_10MIN="$2"; shift 2 ;;
        --min-vram-coverage-pct) MIN_VRAM_COVERAGE_PCT="$2"; shift 2 ;;
        --sample-interval-sec) SAMPLE_INTERVAL_SEC="$2"; shift 2 ;;
        --exe) STRESS_EXE="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -x "$STRESS_EXE" ]]; then
    echo "Stress executable not found or not executable: $STRESS_EXE" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
CSV_PATH="${OUTPUT_DIR}/hotplug_soak_${ROUTES}r_${TS}.csv"
LOG_PATH="${OUTPUT_DIR}/hotplug_soak_${ROUTES}r_${TS}.log"

query_proc_vram_mib() {
    local target_pid="$1"
    if command -v nvidia-smi >/dev/null 2>&1; then
        local out
        out="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)"
        while IFS=',' read -r p mem; do
            p="$(echo "${p:-}" | tr -d '[:space:]')"
            mem="$(echo "${mem:-}" | tr -d '[:space:]')"
            if [[ "$p" == "$target_pid" && "$mem" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
                echo "${mem},nvidia-smi"
                return 0
            fi
        done <<< "$out"
    fi
    echo "-1.0,unavailable"
}

query_proc_rss_mb() {
    local target_pid="$1"
    if [[ -r "/proc/${target_pid}/status" ]]; then
        local kb
        kb="$(awk '/^VmRSS:/ {print $2}' "/proc/${target_pid}/status" 2>/dev/null || echo 0)"
        awk -v k="${kb:-0}" 'BEGIN { printf "%.2f", k / 1024.0 }'
    else
        echo "0.00"
    fi
}

if [[ "$MAX_DURATION_SEC" -le 0 ]]; then
    MAX_DURATION_SEC=$((DURATION_SEC + 300))
fi

SPID=""
cleanup_stress() {
    if [[ -n "$SPID" ]] && kill -0 "$SPID" 2>/dev/null; then
        kill -TERM "$SPID" 2>/dev/null || true
        sleep 1
        kill -KILL "$SPID" 2>/dev/null || true
    fi
}
trap cleanup_stress INT TERM

echo "Launching ${STRESS_EXE} (routes=${ROUTES}, duration=${DURATION_SEC}s, maxDuration=${MAX_DURATION_SEC}s, warmup=${WARMUP_SEC}s)..."
"$STRESS_EXE" \
    --routes "$ROUTES" \
    --max-batch "$MAX_BATCH" \
    --duration-sec "$DURATION_SEC" \
    --max-duration-sec "$MAX_DURATION_SEC" \
    --min-random-ops "$MIN_RANDOM_OPS" \
    --burst-rounds "$BURST_ROUNDS" \
    --burst-size "$BURST_SIZE" \
    --same-route-cycles "$SAME_ROUTE_CYCLES" \
    --fault-routes "$FAULT_ROUTES" \
    --op-interval-ms "$OP_INTERVAL_MS" \
    --max-healthy-fps-delta-pct "$MAX_HEALTHY_FPS_DELTA_PCT" \
    > "$LOG_PATH" 2>&1 &
SPID=$!

echo "elapsed_sec,pid,rss_mb,proc_vram_mib,vram_source" > "$CSV_PATH"
START_NS="$(date +%s%N)"

while kill -0 "$SPID" 2>/dev/null; do
    NOW_NS="$(date +%s%N)"
    ELAPSED="$(awk -v s="$START_NS" -v n="$NOW_NS" 'BEGIN { printf "%.2f", (n - s) / 1e9 }')"
    RSS_MB="$(query_proc_rss_mb "$SPID")"
    VRAM_CSV="$(query_proc_vram_mib "$SPID")"
    echo "${ELAPSED},${SPID},${RSS_MB},${VRAM_CSV}" >> "$CSV_PATH"
    sleep "$SAMPLE_INTERVAL_SEC"
done

set +e
wait "$SPID"
STRESS_EXIT=$?
set -e

echo ""
echo "=== STRESS OUTPUT (exit=${STRESS_EXIT}) ==="
cat "$LOG_PATH"

python3 - "$CSV_PATH" "$WARMUP_SEC" "$MAX_RSS_SLOPE_MB_PER_10MIN" "$MAX_VRAM_SLOPE_MIB_PER_10MIN" "$MIN_VRAM_COVERAGE_PCT" "$STRESS_EXIT" <<'PY'
import csv, sys

csv_path = sys.argv[1]
warmup = float(sys.argv[2])
max_rss_slope = float(sys.argv[3])
max_vram_slope = float(sys.argv[4])
min_vram_cov = float(sys.argv[5])
stress_exit = int(sys.argv[6])

def ols_slope_per_10min(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return 0.0 if den <= 1e-9 else (num / den) * 600.0

rows = []
with open(csv_path, "r", newline="") as f:
    for r in csv.DictReader(f):
        rows.append(r)

steady = [r for r in rows if float(r["elapsed_sec"]) >= warmup and float(r["rss_mb"]) > 0]
steady_vram = [r for r in steady if float(r["proc_vram_mib"]) >= 0]
cov_pct = (100.0 * len(steady_vram) / len(steady)) if steady else 0.0
vram_sources = sorted({r["vram_source"] for r in steady_vram}) or ["unavailable"]

rss_pass = False
vram_pass = False
stress_pass = (stress_exit == 0)

print(f"\n=== PER-PID TELEMETRY SUMMARY (total={len(rows)}, steadyRss={len(steady)}, steadyVram={len(steady_vram)}/{len(steady)} [{cov_pct:.2f}%], warmup={warmup:.0f}s) ===")
if len(steady) >= 2:
    xs = [float(r["elapsed_sec"]) for r in steady]
    ys = [float(r["rss_mb"]) for r in steady]
    slope = round(ols_slope_per_10min(xs, ys), 3)
    rss_pass = slope <= max_rss_slope
    print(f"RSS VmRSS (MB)      : first={ys[0]:.2f} last={ys[-1]:.2f} slope={slope:.3f} MB/10min (gate <= {max_rss_slope}) [{'PASS' if rss_pass else 'FAIL'}]")
else:
    print(f"RSS Telemetry       : FAIL (insufficient steady samples: {len(steady)} < 2)")

if len(steady_vram) >= 2 and cov_pct >= min_vram_cov:
    xv = [float(r["elapsed_sec"]) for r in steady_vram]
    yv = [float(r["proc_vram_mib"]) for r in steady_vram]
    vslope = round(ols_slope_per_10min(xv, yv), 3)
    vram_pass = vslope <= max_vram_slope
    print(f"Process VRAM (MiB)  : first={yv[0]:.2f} last={yv[-1]:.2f} slope={vslope:.3f} MiB/10min (gate <= {max_vram_slope}, valid={len(steady_vram)}/{len(steady)} [{cov_pct:.2f}% >= {min_vram_cov}%], source={','.join(vram_sources)}) [{'PASS' if vram_pass else 'FAIL'}]")
else:
    print(f"Process VRAM (MiB)  : FAIL (insufficient valid PID samples: {len(steady_vram)}/{len(steady)} [{cov_pct:.2f}%], require >= 2 and >= {min_vram_cov}%, source={','.join(vram_sources)})")

print(f"=== FINAL GATES: stress={'PASS' if stress_pass else 'FAIL'} rss={'PASS' if rss_pass else 'FAIL'} vram={'PASS' if vram_pass else 'FAIL'} ===")
print(f"CSV : {csv_path}")
if not stress_pass:
    sys.exit(stress_exit)
if not (rss_pass and vram_pass):
    sys.exit(3)
sys.exit(0)
PY

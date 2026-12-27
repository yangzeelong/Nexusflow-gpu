#!/usr/bin/env bash
# 16-route real RTSP dynamic add/remove 4-route performance regression benchmark for Linux
# (v0.2.0 §3.5 acceptance gates: CUDA decode parity, throughput drop <= 3%,
#  full-window E2E p99 regression <= 5%, inter-frame p99 regression <= 5%, stale == 0).
#
# Usage:
#   ./tools/rtsp_hotplug_regression.sh \
#       --bench-exe ./build/tools/nexusflow_gpu_rtsp_hotplug_regression \
#       --engine ./third_party/yolov8n_dynamic.engine \
#       --source-video ./third_party/test_clip_1080p.mp4
set -euo pipefail

ROUTES=16
MAX_BATCH=16
WARMUP_SEC=15
MEASURE_SEC=45
HOTPLUG_ROUNDS=2
HOTPLUG_ROUTES=4
HOTPLUG_DOWN_SEC=6
POST_HOTPLUG_SETTLE_SEC=10
MAX_THROUGHPUT_DROP_PCT=3.0
MAX_P99_REGRESSION_PCT=5.0
RTSP_PORT=8556
MEDIAMTX_PATH="mediamtx"
FFMPEG_PATH="ffmpeg"
SOURCE_VIDEO="./third_party/test_clip_1080p.mp4"
ENGINE_PATH="./third_party/yolov8n_dynamic.engine"
BENCH_EXE="./build/tools/nexusflow_gpu_rtsp_hotplug_regression"
OUTPUT_DIR="./build/rtsp_hotplug_report"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --routes) ROUTES="$2"; shift 2 ;;
        --max-batch) MAX_BATCH="$2"; shift 2 ;;
        --warmup-sec) WARMUP_SEC="$2"; shift 2 ;;
        --measure-sec) MEASURE_SEC="$2"; shift 2 ;;
        --hotplug-rounds) HOTPLUG_ROUNDS="$2"; shift 2 ;;
        --hotplug-routes) HOTPLUG_ROUTES="$2"; shift 2 ;;
        --hotplug-down-sec) HOTPLUG_DOWN_SEC="$2"; shift 2 ;;
        --post-hotplug-settle-sec) POST_HOTPLUG_SETTLE_SEC="$2"; shift 2 ;;
        --max-throughput-drop-pct) MAX_THROUGHPUT_DROP_PCT="$2"; shift 2 ;;
        --max-p99-regression-pct) MAX_P99_REGRESSION_PCT="$2"; shift 2 ;;
        --rtsp-port) RTSP_PORT="$2"; shift 2 ;;
        --mediamtx) MEDIAMTX_PATH="$2"; shift 2 ;;
        --ffmpeg) FFMPEG_PATH="$2"; shift 2 ;;
        --source-video) SOURCE_VIDEO="$2"; shift 2 ;;
        --engine) ENGINE_PATH="$2"; shift 2 ;;
        --bench-exe) BENCH_EXE="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

resolve_bin() {
    local bin="$1"
    if [[ -x "$bin" ]]; then
        echo "$bin"
        return 0
    fi
    if command -v "$bin" >/dev/null 2>&1; then
        command -v "$bin"
        return 0
    fi
    echo "Required executable not found: $bin" >&2
    exit 1
}

MEDIAMTX_BIN="$(resolve_bin "$MEDIAMTX_PATH")"
FFMPEG_BIN="$(resolve_bin "$FFMPEG_PATH")"
BENCH_BIN="$(resolve_bin "$BENCH_EXE")"

for req in "$SOURCE_VIDEO" "$ENGINE_PATH"; do
    if [[ ! -f "$req" ]]; then
        echo "Required file not found: $req" >&2
        exit 1
    fi
done

mkdir -p "$OUTPUT_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
MTX_CFG="${OUTPUT_DIR}/mediamtx_${TS}.yml"
BASE_LOG="${OUTPUT_DIR}/rtsp_baseline_${TS}.log"
HOTPLUG_LOG="${OUTPUT_DIR}/rtsp_hotplug_${TS}.log"

cat > "$MTX_CFG" <<EOF
logLevel: warn
rtsp: yes
rtspAddress: 127.0.0.1:${RTSP_PORT}
rtmp: no
hls: no
webrtc: no
srt: no
paths:
  all_others:
EOF

MTX_PID=""
PUB_PIDS=()

cleanup() {
    for pid in "${PUB_PIDS[@]:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    if [[ -n "$MTX_PID" ]] && kill -0 "$MTX_PID" 2>/dev/null; then
        kill -TERM "$MTX_PID" 2>/dev/null || true
    fi
    sleep 1
    for pid in "${PUB_PIDS[@]:-}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
    if [[ -n "$MTX_PID" ]] && kill -0 "$MTX_PID" 2>/dev/null; then
        kill -KILL "$MTX_PID" 2>/dev/null || true
    fi
    rm -f "$MTX_CFG"
}
trap cleanup EXIT INT TERM

run_bench() {
    local mode="$1"
    local log_file="$2"
    shift 2
    local err_file="${log_file}.err"
    local args=()
    for u in "$@"; do
        args+=(--uri "$u")
    done
    args+=(
        --engine "$ENGINE_PATH"
        --mode "$mode"
        --max-batch "$MAX_BATCH"
        --warmup-sec "$WARMUP_SEC"
        --measure-sec "$MEASURE_SEC"
        --hotplug-rounds "$HOTPLUG_ROUNDS"
        --hotplug-routes "$HOTPLUG_ROUTES"
        --hotplug-down-sec "$HOTPLUG_DOWN_SEC"
        --post-hotplug-settle-sec "$POST_HOTPLUG_SETTLE_SEC"
    )
    set +e
    "$BENCH_BIN" "${args[@]}" >"$log_file" 2>"$err_file"
    local rc=$?
    set -e
    if [[ -s "$err_file" ]]; then
        printf "\n=== STDERR ===\n" >> "$log_file"
        cat "$err_file" >> "$log_file"
    fi
    rm -f "$err_file"
    return "$rc"
}

echo "[1/4] Starting MediaMTX on 127.0.0.1:${RTSP_PORT} ..."
"$MEDIAMTX_BIN" "$MTX_CFG" >/dev/null 2>&1 &
MTX_PID=$!
sleep 1
if ! kill -0 "$MTX_PID" 2>/dev/null; then
    echo "MediaMTX exited prematurely" >&2
    exit 1
fi

echo "[2/4] Starting ${ROUTES} live 1080p FFmpeg RTSP publishers ..."
URIS=()
for ((i = 0; i < ROUTES; i++)); do
    url="rtsp://127.0.0.1:${RTSP_PORT}/cam${i}"
    "$FFMPEG_BIN" -nostdin -loglevel error -re -stream_loop -1 \
        -i "$SOURCE_VIDEO" -c copy -an -f rtsp -rtsp_transport tcp "$url" \
        >/dev/null 2>&1 &
    PUB_PIDS+=("$!")
    URIS+=("$url")
    # Stagger publisher launches (50 ms) to avoid synthetic 16-way MP4 loop-seam
    # thundering-herd bursts on high-res Linux timers.
    sleep 0.05
done
sleep 4

ALIVE=0
for pid in "${PUB_PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
        ALIVE=$((ALIVE + 1))
    fi
done
echo "      Active publishers: ${ALIVE} / ${ROUTES}"
if [[ "$ALIVE" -lt "$ROUTES" ]]; then
    echo "Only ${ALIVE} / ${ROUTES} FFmpeg publishers stayed alive" >&2
    exit 1
fi

echo "[3/4] Running Mode A (${ROUTES}-route static RTSP baseline: warmup=${WARMUP_SEC}s, measure=${MEASURE_SEC}s) ..."
set +e
run_bench "baseline" "$BASE_LOG" "${URIS[@]}"
BASE_EXIT=$?
set -e
echo "=== BASELINE OUTPUT (exit=${BASE_EXIT}) ==="
grep -E "===|routes=|minRouteFrames=|addOk=|staleOutputs|e2eSamples=|preRecent1024P99Ms=|interFrameP50Ms=|stopCode=" "$BASE_LOG" || true

sleep 3

echo "[4/4] Running Mode B (${ROUTES}-route RTSP dynamic remove/add ${HOTPLUG_ROUTES} routes x ${HOTPLUG_ROUNDS} rounds + steady ${MEASURE_SEC}s) ..."
set +e
run_bench "hotplug" "$HOTPLUG_LOG" "${URIS[@]}"
HOTPLUG_EXIT=$?
set -e
echo "=== HOTPLUG OUTPUT (exit=${HOTPLUG_EXIT}) ==="
grep -E "===|routes=|minRouteFrames=|addOk=|staleOutputs|e2eSamples=|preRecent1024P99Ms=|interFrameP50Ms=|stopCode=" "$HOTPLUG_LOG" || true

python3 - \
    "$BASE_LOG" "$HOTPLUG_LOG" "$BASE_EXIT" "$HOTPLUG_EXIT" \
    "$ROUTES" "$HOTPLUG_ROUNDS" "$HOTPLUG_ROUTES" \
    "$MAX_THROUGHPUT_DROP_PCT" "$MAX_P99_REGRESSION_PCT" <<'PY'
import re, sys

base_log, hp_log = sys.argv[1], sys.argv[2]
base_exit, hp_exit = int(sys.argv[3]), int(sys.argv[4])
routes = int(sys.argv[5])
hp_rounds = int(sys.argv[6])
hp_routes = int(sys.argv[7])
max_drop_pct = float(sys.argv[8])
max_p99_reg_pct = float(sys.argv[9])

def parse_log(path):
    kv = {}
    cuda_hw = 0
    sw_fb = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "Initialized FFmpeg hardware decoder (CUDA)" in line:
                cuda_hw += 1
            if "falling back to software CPU decode" in line:
                sw_fb += 1
            for m in re.finditer(r"([A-Za-z0-9_]+)=([\-0-9\.]+)", line):
                try:
                    kv[m.group(1)] = float(m.group(2))
                except ValueError:
                    pass
    return kv, cuda_hw, sw_fb

base, base_cuda, base_sw = parse_log(base_log)
hp, hp_cuda, hp_sw = parse_log(hp_log)

exp_base = routes
exp_hp = routes + hp_rounds * hp_routes
gate_decode = (base_sw == 0 and hp_sw == 0 and base_cuda == exp_base and hp_cuda == exp_hp)

base_fps = base.get("steadyAggregateFps", 0.0)
hp_fps = hp.get("steadyAggregateFps", 0.0)
fps_drop_pct = round(((base_fps - hp_fps) / base_fps) * 100.0, 3) if base_fps > 0 else 100.0

base_e2e = base.get("e2eP99Ms", 0.0)
hp_e2e = hp.get("e2eP99Ms", 0.0)
e2e_reg_pct = round(((hp_e2e - base_e2e) / base_e2e) * 100.0, 3) if base_e2e > 0 else 100.0

base_inter = base.get("interFrameP99Ms", 0.0)
hp_inter = hp.get("interFrameP99Ms", 0.0)
inter_reg_pct = round(((hp_inter - base_inter) / base_inter) * 100.0, 3) if base_inter > 0 else 100.0

gate_runs = (base_exit == 0 and hp_exit == 0)
gate_fps = (base_fps > 0 and fps_drop_pct <= max_drop_pct)
gate_e2e = (base_e2e > 0 and e2e_reg_pct <= max_p99_reg_pct)
gate_inter = (base_inter > 0 and inter_reg_pct <= max_p99_reg_pct)
gate_stale = (base.get("staleOutputsAtSink", -1) == 0 and hp.get("staleOutputsAtSink", -1) == 0)

def tag(ok): return "PASS" if ok else "FAIL"

print(f"\n=== {routes}-ROUTE REAL RTSP A/B REGRESSION SUMMARY ===")
print(f"Decoder Backend Parity  : baseline=CUDA {base_cuda}/{exp_base} (sw={base_sw}) hotplug=CUDA {hp_cuda}/{exp_hp} (sw={hp_sw}) [{tag(gate_decode)}]")
print(f"Throughput (FPS)        : baseline={base_fps} hotplug={hp_fps} drop={fps_drop_pct}% (gate <= {max_drop_pct}%) [{tag(gate_fps)}]")
print(f"Full-Window E2E p99(ms) : baseline={base_e2e} (n={int(base.get('e2eSamples', 0))}) hotplug={hp_e2e} (n={int(hp.get('e2eSamples', 0))}) regression={e2e_reg_pct}% (gate <= {max_p99_reg_pct}%) [{tag(gate_e2e)}]")
print(f"Inter-Frame p99 (ms)    : baseline={base_inter} hotplug={hp_inter} regression={inter_reg_pct}% (gate <= {max_p99_reg_pct}%) [{tag(gate_inter)}]")
print(f"Stale Outputs           : baseline={int(base.get('staleOutputsAtSink', -1))} hotplug={int(hp.get('staleOutputsAtSink', -1))} [{tag(gate_stale)}]")
print(f"Baseline Log : {base_log}")
print(f"Hotplug Log  : {hp_log}")

if not (gate_runs and gate_decode and gate_fps and gate_e2e and gate_inter and gate_stale):
    sys.exit(2)
sys.exit(0)
PY

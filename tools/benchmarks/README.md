# Pipeline benchmark driver

`nexusflow_gpu_pipeline_benchmark` is a reproducible single-configuration
pipeline measurement tool. It runs one real TensorRT/GPU pipeline for either
the staged modules or the fused `GpuModelInferModule` path:

- `staged`: PassiveSource -> Preprocess -> Batcher -> Infer -> Postprocess -> sink
- `fused`: PassiveSource -> GpuModelInferModule (standalone detection) -> sink

It does not use a mock engine, fake frames, or fabricated timings.

## Build

The driver is built as part of the normal project build:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 16
```

## Run directly

```powershell
build\tools\Release\nexusflow_gpu_pipeline_benchmark.exe `
  --mode staged `
  --model yolov8n `
  --task detection `
  --engine third_party\yolov8n_dynamic_b32.engine `
  --onnx third_party\yolov8n_dynamic_b32.onnx `
  --channels 16 --batch 16 --pattern steady `
  --warmup-sec 1 --measure-sec 10 `
  --threads 0 `
  --out-dir .tmp\run-staged
```

Environment fallbacks (CLI wins): `NF_AB_MODE`, `NF_AB_MODEL`, `NF_AB_TASK`,
`NF_AB_ENGINE`, `NF_AB_ONNX`, `NF_AB_CHANNELS`, `NF_AB_BATCH`, `NF_AB_PATTERN`,
`NF_AB_FORMAT`, `NF_AB_WARMUP_SEC`, `NF_AB_MEASURE_SEC`, `NF_AB_BURST_BUSY_MS`,
`NF_AB_BURST_IDLE_MS`, `NF_AB_THREADS`, `NF_AB_OUT_DIR`.

`--threads 0` keeps one worker thread per module; a positive value uses a
shared NexusFlow thread pool of that size for all modules. `--threads 1` is
useful for comparing staged and fused with the same worker budget.

## Outputs in `--out-dir`

- `results.csv`: `mode,model,task,pattern,channels,batch,exit_code,duration_ms,status,log,frames_in,frames_out`
- `pipeline_benchmark.log`: raw log (command line, env, engine SHA-256, GPU,
  match/probe shapes, stage counters, pipeline snapshot, exit code)
- `pipeline_benchmark.json`: structured metrics for the run
- `metrics.json`: compact `{frames_in, frames_out, drops, gpu_errors}` summary

## Reproducing an A/B comparison

Use `scripts/pipeline_stats.py`:

```powershell
python scripts\pipeline_stats.py run --mode staged --engine third_party\yolov8n_dynamic_b32.engine --channels 16 --batch 16 --warmup-sec 1 --measure-sec 10 --out-dir .tmp\staged
python scripts\pipeline_stats.py run --mode fused  --engine third_party\yolov8n_dynamic_b32.engine --channels 16 --batch 16 --warmup-sec 1 --measure-sec 10 --out-dir .tmp\fused
python scripts\pipeline_stats.py compare .tmp\staged\stats.json .tmp\fused\stats.json
```

For a comparison across two versions, run the same commands after building
each checkout separately, then pass both `stats.json` files to `compare`.
`run` reads `pipeline_benchmark.json` and records the driver's parsed actual
`format` (e.g. `yolov8`) and `engine_sha256`/`engine_size_bytes`/
`engine_max_batch_size` alongside the requested CLI values
(`requested_engine`/`requested_format`).

`compare` always prints the table and warnings, and exits non-zero when any
run is not `passed`, has a non-zero `exit_code`, or when configuration keys
differ across runs. Engine identity is compared by `engine_sha256` when
available, falling back to the canonical `engine` path for older stats files;
`format` is compared using the actual driver-parsed value. Config keys missing
from any input file are skipped with a warning instead of failing.

Defaults: warmup 1.0 s, measure 10.0 s, channels 16, batch 16, pattern steady,
threads 0, format auto.

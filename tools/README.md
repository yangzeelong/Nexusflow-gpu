# Tools

- `benchmarks/pipeline_benchmark.cpp` / `pipeline_benchmark_support.hpp`:
  reproducible single-stack `GpuInferModule` pipeline benchmark driver
  (`nexusflow_gpu_pipeline_benchmark`). See `benchmarks/README.md` and
  `scripts/pipeline_stats.py`.
- `model_export/`: TensorRT engine export/validation helpers and asset manifest
  utilities. See `model_export/README.md`.

The v0.2.0 RTSP/soak/hot-plug regression scripts and old benchmark programs
were removed from this branch; they remain available in the v0.2.0 tag.

# Nexusflow-gpu 性能基准记录

本文记录真实 GPU 流水线的端到端实测数据（所有数字均来自本机实测输出，附带完整复现命令与软硬件环境）。

---

## 1. YOLOv8n FP16 端到端视觉流水线（单流 Batch=1）

### 1.1 测试环境

| 项目 | 配置 |
| --- | --- |
| 日期 | 2026-12-19 |
| GPU | NVIDIA GeForce RTX 4070 SUPER (12282 MiB, SM 8.9) |
| NVIDIA 驱动 | 616.56 |
| CUDA Toolkit | 13.4.59 |
| TensorRT | 10.14.1.48 (`nvinfer_10.dll`, FP16, `builderOptimizationLevel=3`) |
| 编译器 | MSVC 19.40.33812.0 (Visual Studio 17 2022, Release x64) |
| NexusFlow 核心 | v2.0.0 (`a3b1029`) |
| 模型 | `yolov8n.onnx` → `yolov8n.engine` (8.38 MiB, input `[1,3,640,640]`, output `[1,84,8400]`) |
| 测试输入 | Ultralytics `bus.jpg` 经 FFmpeg 解码为 `640x640 RGB8`（1,228,800 bytes/frame，含每帧 H2D 拷贝） |
| 流水线拓扑 | `Source → Preprocess(GpuPreprocessModule) → Infer(TensorRT) → Postprocess(yolov8+NMS) → Sink`（YAML 声明，队列容量 16） |

### 1.2 复现命令

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release `
  -DNF_GPU_ENABLE_CUDA=ON -DNF_GPU_ENABLE_TENSORRT=ON
cmake --build build --config Release --parallel 16 --target nexusflow_gpu_yolov8_trt

$env:PATH = "$PWD\third_party\TensorRT-10.14.1.48\bin;$env:PATH"
.\build\examples\Release\nexusflow_gpu_yolov8_trt.exe `
  --yaml examples/yolov8_trt/pipeline.yaml `
  --image third_party/bus_640x640.rgb --width 640 --height 640 `
  --warmup 50 --frames 500
```

### 1.3 端到端性能结果（50 帧预热 + 500 帧稳态测量）

| 指标 | 实测值 |
| --- | --- |
| 稳态总耗时（500 帧） | **528.91 ms** |
| 端到端吞吐 | **945.34 FPS** |
| 端到端单帧均值 | **1.06 ms/frame** |
| TensorRT 引擎显存占用 | 22 MiB（权重+激活） |
| `GpuMemoryPool` 复用率 | 550 次获取中 18 次分配 / **532 次命中（96.7%）** / 550 次回收 / 停机残留 `inUse=0` / 峰值 36.00 MiB |

### 1.4 各阶段耗时拆解（`NexusFlow::Metrics` 稳态窗口）

| 阶段指标 | avg (ms) | p95 (ms) | p99 (ms) | items |
| --- | ---: | ---: | ---: | ---: |
| `Preprocess.preprocessMs` | 0.098 | 0.190 | 0.404 | 500 |
| `Infer.inferMs` | 1.045 | 1.364 | 1.768 | 500 |
| `Postprocess.postprocessMs` | 0.227 | 0.481 | 0.787 | 500 |
| `Preprocess.gpuProcessMs` | 0.099 | 0.190 | 0.405 | 500 |
| `Infer.gpuProcessMs` | 1.051 | 1.372 | 1.775 | 500 |
| `Postprocess.gpuProcessMs` | 0.228 | 0.482 | 0.787 | 500 |

> **观察**：串行总耗时约为 `0.099 + 1.051 + 0.228 = 1.378 ms`，而在 NexusFlow 异步流水线并行下，预处理与后处理完全重叠在推理阶段背后，端到端实测均值达到 **1.06 ms/frame（945.34 FPS）**，几乎贴近瓶颈算子 `Infer`（1.051 ms）的理论上限。

### 1.5 真实图像检测精度验证（`bus.jpg` Frame #51）

检测到 **5 个目标**（4 个 `person` + 1 个 `bus`，与标准 Ultralytics YOLOv8n 一致）：

| # | 类别 | 置信度 | 边界框 `(x1, y1, x2, y2)` |
| --- | --- | ---: | --- |
| 0 | `person` (id=0) | 0.891 | `(529.2, 229.8, 639.8, 519.8)` |
| 1 | `person` (id=0) | 0.887 | `(40.6, 236.1, 189.0, 536.9)` |
| 2 | `bus` (id=5) | 0.878 | `(4.5, 135.4, 636.0, 443.1)` |
| 3 | `person` (id=0) | 0.865 | `(176.0, 239.0, 271.5, 508.5)` |
| 4 | `person` (id=0) | 0.622 | `(0.0, 326.3, 61.2, 515.7)` |

---

## 2. 1080p (`1920×1080 RGB8`) vs `640×640 RGB8` 对比实测

同机、同模型（`yolov8n.engine` FP16，50 帧预热 + 500 帧稳态，含每帧 H2D 拷贝），仅将输入分辨率提升至 1080p（`6,220,800 bytes/frame`，像素量为 `640×640` 的 **5.06 倍**）：

```powershell
C:\Tools\ffmpeg\bin\ffmpeg.exe -y -i third_party/bus.jpg -vf "scale=1920:1080" -pix_fmt rgb24 -f rawvideo third_party/bus_1920x1080.rgb
$env:PATH = "$PWD\third_party\TensorRT-10.14.1.48\bin;$env:PATH"
.\build\examples\Release\nexusflow_gpu_yolov8_trt.exe `
  --yaml examples/yolov8_trt/pipeline.yaml `
  --image third_party/bus_1920x1080.rgb --width 1920 --height 1080 `
  --warmup 50 --frames 500
```

| 指标 | `640×640 RGB8` | `1920×1080 RGB8` |
| --- | ---: | ---: |
| 单帧输入大小 | 1.17 MiB | 5.93 MiB (5.06×) |
| 稳态总耗时（500 帧） | 528.91 ms | 688.02 ms |
| **端到端吞吐** | **945.34 FPS** | **726.72 FPS** |
| **端到端均值** | **1.06 ms/frame** | **1.38 ms/frame** |
| `Preprocess.preprocessMs` (avg / p95 / p99) | 0.098 / 0.190 / 0.404 ms | 0.348 / 0.583 / 0.722 ms |
| `Infer.inferMs` (avg / p95 / p99) | 1.045 / 1.364 / 1.768 ms | 1.359 / 1.958 / 2.264 ms |
| `Postprocess.postprocessMs` (avg / p95 / p99) | 0.227 / 0.481 / 0.787 ms | 0.571 / 1.119 / 1.392 ms |
| `GpuMemoryPool` 峰值 / 泄漏 | 36.00 MiB / `inUse=0` | 108.00 MiB / `inUse=0` |
| 检测结果（Frame #51） | 5 目标（4 `person` + 1 `bus`） | 5 目标（4 `person` + 1 `bus`） |

> **观察**：1080p 下每帧 H2D 传输数据量增至 5.93 MiB（吞吐折合 ~4.3 GB/s PCIe 带宽），即使包含逐帧主机到显存拷贝、`1920×1080 → 640×640` GPU 预处理、TensorRT FP16 推理与 YOLOv8 NMS，端到端仍保持 **726.72 FPS（1.38 ms/frame）**；且 `GpuMemoryPool` 命中率维持 96.7%（532/550），零显存泄漏。

---

## 3. 使用 NexusFlow 流水线 vs 不用 NexusFlow（单线程直连基线）

为排除算子差异，基线程序 [examples/yolov8_trt/raw_baseline.cpp](../examples/yolov8_trt/raw_baseline.cpp)（目标 `nexusflow_gpu_yolov8_raw`）直接在同一线程、同一条 `GpuStream` 上串行调用完全相同的 `GpuMemoryPool` + `LaunchPreprocess` + `TensorRtInferenceEngine::InferAsync` + `LaunchDecodeYoloV8` + `ApplyNms`，不经过任何 NexusFlow `Pipeline` / `Message` / 队列 / 多线程调度。

### 3.1 复现命令

```powershell
cmake --build build --config Release --parallel 16 --target nexusflow_gpu_yolov8_raw
$env:PATH = "$PWD\third_party\TensorRT-10.14.1.48\bin;$env:PATH"

.\build\examples\Release\nexusflow_gpu_yolov8_raw.exe --image third_party/bus_640x640.rgb --width 640 --height 640 --warmup 50 --frames 500
.\build\examples\Release\nexusflow_gpu_yolov8_raw.exe --image third_party/bus_1920x1080.rgb --width 1920 --height 1080 --warmup 50 --frames 500
```

### 3.2 同机同模型对比（50 帧预热 + 500 帧稳态）

| 分辨率 | 模式 | 总耗时 (500 帧) | 端到端吞吐 | 单帧均值 | 显存池峰值 | 检测结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **640×640 RGB8** | 不用 NexusFlow（单线程直连） | 539.58 ms | 926.66 FPS | 1.08 ms | 7.00 MiB | 5 目标 |
| **640×640 RGB8** | **NexusFlow 5 节点流水线** | **528.91 ms** | **945.34 FPS (+2.0%)** | **1.06 ms** | 36.00 MiB | 5 目标 |
| **1920×1080 RGB8** | 不用 NexusFlow（单线程直连） | 702.81 ms | 711.43 FPS | 1.41 ms | 11.00 MiB | 5 目标 |
| **1920×1080 RGB8** | **NexusFlow 5 节点流水线** | **688.02 ms** | **726.72 FPS (+2.1%)** | **1.38 ms** | 108.00 MiB | 5 目标 |

### 3.3 结论分析

1. **零框架拖累且吞吐反超 ~2%**：即使在单帧仅 ~1 ms 的极轻量 YOLOv8n 模型上，NexusFlow 的无锁 SPSC 队列 + 零拷贝 `shared_ptr<GpuBuffer>` 传递 + `cudaStreamWaitEvent` 跨流异步同步几乎没有引入可感知开销；反而因为 `H2D / Preprocess / Infer / Postprocess` 在不同流与线程间重叠并行，吞吐比手写单线程直连高出 **2.0%~2.1%**。
2. **显存换并行（可通过队列深度调节）**：直连模式同时只有 1 帧在飞（峰值 7~11 MiB），NexusFlow 默认配置 `messageQueueCapacity: 16` 允许最多 16 帧在队列中缓冲（1080p 峰值 108 MiB）；若需压低显存，只需在 YAML 中把 `messageQueueCapacity` 调小（如 `2`~`4`）即可。
3. **复杂图收益会更大**：当前测试只有单个轻量检测模型；当流水线扩展为「视频硬解 + 多阶段级联推理（如 detect → pose / track）+ 扇出多分支」时，NexusFlow 的多流/多线程重叠收益与声明式编排优势会进一步放大。

---

## 4. CPU/GPU NMS A/B

历史数据来源：v0.2.0 的 NMS CPU/GPU A/B 基准（已从 v0.3.0 仓库移除，可在 v0.2.0 tag 查看）。当前复现工具见 [tools/benchmarks/README.md](../tools/benchmarks/README.md)。

`scoreThreshold=0.25`、`nmsIouThreshold=0.45`，每配置预热 10 次后取平均；`parity` 为逐框、逐分数与 CPU 结果严格比对：

| config | kept | CPU(ms) | GPU kernel(ms) | GPU e2e(ms) | speedup(e2e) | parity |
| --- | --- | --- | --- | --- | --- | --- |
| N=1000 classes=80 maxDet=100 | 100 | 0.0622 | 0.2121 | 0.2631 | 0.24x | OK |
| N=8400 classes=80 maxDet=100 | 100 | 0.7117 | 0.3241 | 0.4571 | 1.56x | OK |
| N=8400 classes=1 maxDet=100 | 100 | 2.3660 | 3.2766 | 3.4913 | 0.68x | OK |
| N=20000 classes=80 maxDet=300 | 300 | 4.3858 | 1.1468 | 1.1396 | 3.85x | OK |

历史 v0.2.0 的复现工具 `nexusflow_gpu_nms_benchmark` 已从 v0.3.0 仓库移除（可在 v0.2.0 tag 查看）；当前 v0.3.0 可复现基准命令（`tools/benchmarks/README.md`）：

```powershell
build\tools\Release\nexusflow_gpu_pipeline_benchmark.exe `
  --mode staged --model yolov8n --task detection `
  --engine third_party\yolov8n_dynamic_b32.engine `
  --channels 16 --batch 16 --pattern steady `
  --warmup-sec 1 --measure-sec 10 --out-dir .tmp\run-staged
```

- 四组配置结果与 CPU 完全一致，GPU 解码路径语义正确。
- GPU 优势随候选量增长：N=20000/80 类达 **3.85x**；N=8400/80 类 kernel 加速 2.20x，但 e2e 只有 1.56x，差额来自 H2D/D2H 拷贝固定开销。
- N=1000 时 GPU 反而慢约 4 倍，纯 launch + 拷贝开销压过计算量，该场景保持默认 `nmsBackend: cpu` 即可。
- N=8400/classes=1 是唯一计算型负例：单类内 8400 候选做 O(n²) 抑制，CPU 2.37 ms、GPU 3.28 ms，单类大候选集合仍建议走 CPU。

---

## 5. TensorRT 后端验证

TensorRT 构建与运行前提：`TENSORRT_ROOT` 指向 SDK（见 README「TensorRT 后端」构建说明），并且**运行前需把 TensorRT 的 `bin` 目录加入 `PATH`**，否则进程加载 `nvinfer_10.dll` 会失败：

```powershell
$env:PATH = "$env:TENSORRT_ROOT\bin;$env:PATH"
```

### 5.1 测试引擎生成

`third_party/tiny_*.onnx` 是输入 `input:1x3x4x4` 的微模型（静态、动态 batch、双输出三种），用 `trtexec` 生成对应 engine：

```powershell
$trtexec = "$env:TENSORRT_ROOT\bin\trtexec.exe"
& $trtexec --onnx=third_party\tiny_static.onnx  --saveEngine=third_party\tiny_static.engine
& $trtexec --onnx=third_party\tiny_dynamic.onnx --saveEngine=third_party\tiny_dynamic.engine `
  --minShapes=input:1x3x4x4 --optShapes=input:2x3x4x4 --maxShapes=input:4x3x4x4
& $trtexec --onnx=third_party\tiny_multi.onnx   --saveEngine=third_party\tiny_multi.engine
```

### 5.2 环境变量与用例

测试通过以下环境变量定位引擎，未设置时对应 TensorRT 用例自动 `GTEST_SKIP`，不影响纯 CPU/CUDA 构建：

| 环境变量 | 用途 |
| --- | --- |
| `NF_GPU_TENSORRT_ENGINE` | 静态 engine，用于静态推理与 `GpuInferModule` 流水线用例 |
| `NF_GPU_TENSORRT_DYNAMIC_ENGINE` | 动态 batch engine，用于批量打包与非法输入校验用例 |
| `NF_GPU_TENSORRT_MULTI_ENGINE` | 双输出 engine，用于多输出命名张量用例 |

```powershell
$env:PATH = "$env:TENSORRT_ROOT\bin;$env:PATH"
$env:NF_GPU_TENSORRT_ENGINE         = "C:\Code\Nexusflow-gpu\third_party\tiny_static.engine"
$env:NF_GPU_TENSORRT_DYNAMIC_ENGINE = "C:\Code\Nexusflow-gpu\third_party\tiny_dynamic.engine"
$env:NF_GPU_TENSORRT_MULTI_ENGINE   = "C:\Code\Nexusflow-gpu\third_party\tiny_multi.engine"
.\build-trt\tests\Release\nexusflow_gpu_tests.exe
```

八个 TensorRT 检查用例覆盖：

| 用例 | 验证点 |
| --- | --- |
| `GpuTensorRtTest.StaticEngineRunsAsyncInference` | 静态 engine 异步推理结果与输入 ×2 对齐、`Unload()` 后状态复位 |
| `GpuTensorRtTest.DynamicBatchEnginePacksInputs` | 动态 batch 把多条 `GpuTensor` 打包成 `2x3x4x4` 输出 |
| `GpuTensorRtTest.RejectsInputShapeBufferMismatch` | 输入 shape 与 buffer 大小不匹配（含批量打包路径）时返回 `FAILURE` |
| `GpuTensorRtTest.RejectsBatchedItemWithMultipleFrames` | 打包模式拒绝 `shape[0] != 1` 的多帧输入 |
| `GpuTensorRtTest.RejectsBatchedItemsWithMismatchedExpectedBytes` | 打包模式拒绝条目间字节数不一致的输入 |
| `GpuTensorRtTest.RejectsUnshapedInputWithMismatchedDtype` | 空 shape 输入仍校验 dtype 与引擎绑定一致 |
| `GpuTensorRtTest.MultiOutputEngineProducesNamedTensors` | 双输出按名称（`mul_out`/`add_out`）分别校验 |
| `GpuTensorRtTest.GpuInferModulePipelineWithTensorRtBackend` | `GpuInferModule` 以 `backend=tensorrt` 在 Pipeline 中端到端流转 |

参考环境实测：TensorRT 10.14.1.48 + RTX 4070 SUPER，TensorRT 后端用例 8/8 通过；全量回归 35 个用例通过（无 SKIP）为 **v0.2.0 时期记录**。v0.3.0 当前全量单测为 **210 tests / 24 suites（210 passed，exit 0）**，见 `docs/v0.3.0/test-report.md`。

---

## 6. NexStream 多路实时流水线（16/32/64 路，`v0.4.0` vs `v0.2.0` 同口径对比）

### 6.1 测试环境与口径

- **日期与基线**：2026-12-30，`main @ 7d52f92` 修复前 vs 修复后（纯跨平台 C++14，无 Win32 专属时钟 API）vs `v0.2.0`（`2379917`），`NexusFlow @ 9611915`。
- **硬件与依赖**：RTX 4070 SUPER (12282 MiB, Driver 616.56)、28 逻辑核 CPU、CUDA 13.4、TensorRT 10.14.1.48、NexStream 0.4.1、SDL3 3.2.10。
- **统一负载**：引擎 `third_party/yolov8n_dynamic_b32.engine`（单 Optimization Profile、`--max-batch 16`、`numContexts=1`），片源 `third_party/test_clip_1080p.mp4`（1920×1080, 30 fps, 20.0 s）与 `third_party/bus_loop_720p.mp4`（1280×720, 30 fps, 10.0 s），每组 `--duration 15`（另加 1080p 25 s 跨 20 s EOF 验证）。
- **统计口径**：
  - `Agg FPS` = 实际推理完成帧数 / 耗时（`v0.4.0` 为 `Infer.framesOutTotal / elapsed`，`v0.2.0` 为 `Infer.inferItemsTotal / elapsed`）；
  - `Canvas FPS` = `Display.renderedTotal / elapsed`；
  - `稳态 VRAM` = 运行稳态与启动前 `nvidia-smi memory.used` 差值中位数；`CPU%` 为全机 28 核占比。

### 6.2 `test_clip_1080p.mp4`（1920×1080, 30 fps, 20 s）同口径对比

| 场景（15 s） | 版本 | Agg FPS | 单路 FPS | Canvas FPS | 单批推理延迟 avg/p95/p99 (ms) | `Display.gpuProcessMs` avg/p95/p99 (ms) | 跨 EOF / 连续性 | 稳态 VRAM (MiB) | 进程 RSS (MiB) | CPU% |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| **16 路 headless** | `main` 修复前 | 630.65 | 39.42 | 39.77 | 7.53 / 10.30 / 13.13 | 0.290 / 0.460 / 0.775 | 11 s EOF 冻屏（16 路） | 2135 | 1557.0 | 0.8% |
| **16 路 headless** | **`main` 修复后** | **469.55** | **29.35** | 32.11 | 21.94 / 29.26 / 29.61\* | 0.312 / 0.526 / 0.613 | 全程稳态（25 s 跨 EOF 无缝循环） | 3490 | 1544.7 | **1.1%** |
| **16 路 headless** | `v0.2.0` | 470.47 | 29.40 | 37.00 | Inf 2.39/4.02/5.60 + Post 4.34 | 0.319 / 0.726 / 0.823 | 全程稳态 | 3365 | 1561.1 | 1.7% |
| **16 路 窗口** | `main` 修复前 | 632.36 | 39.52 | 39.75 | 8.44 / 11.80 / 13.59 | 0.339 / 0.713 / 0.938 | 11 s EOF 冻屏（16 路） | — | 1619.0 | 1.9% |
| **16 路 窗口** | **`main` 修复后** | **477.93** | **29.87** | **44.68** | **6.36 / 9.03 / 9.93** | **0.289 / 0.485 / 0.632** | 全程稳态（Pinned 桥接 0.613 ms） | 3523 | 1630.3 | **1.4%** |
| **16 路 窗口** | `v0.2.0` | 478.99 | 29.94 | 39.36 | Inf 1.47/2.14/3.30 + Post 3.94 | 0.231 / 0.337 / 0.527 | 全程稳态 | — | 1617.0 | 1.7% |
| **32 路 headless** | `main` 修复前 | 794.80 | 24.84 | 51.47 | 8.23 / 12.54 / 13.78 | 0.280 / 0.482 / 0.631 | 无节流抢 NVDEC | 3947 | 2727.1 | 1.3% |
| **32 路 headless** | **`main` 修复后** | **807.86** | **25.25** | **52.10** | **7.41 / 11.20 / 12.12** | **0.294 / 0.525 / 0.705** | 全程稳态（NVDEC 上限） | **5582** | **2679.1** | **1.4%** |
| **32 路 headless** | `v0.2.0` | 640.71 | 20.02 | 45.70 | Inf 1.93/3.85/7.92 + Post 5.17 | 0.263 / 0.499 / 0.773 | 全程稳态 | 5653 | 2692.0 | 1.6% |
| **32 路 窗口** | `main` 修复前 | 754.12 | 23.57 | **12.10** | 7.88 / 10.51 / 11.98 | 0.033 / 0.118 / 0.192 | 严重偏斜（仅 182/720 批渲染） | — | 2742.0 | 1.3% |
| **32 路 窗口** | **`main` 修复后** | **808.96** | **25.28** | **52.59** | **7.73 / 10.40 / 11.80** | **0.290 / 0.507 / 0.682** | 全程稳态（Pinned 桥接 0.703 ms） | 5676 | 2739.9 | **1.8%** |
| **32 路 窗口** | `v0.2.0` | 467.84 | 14.62 | 47.71 | Inf 1.49/1.85/3.39 + Post 3.17 | 0.220 / 0.330 / 0.477 | 受窗口桥接拖累 | — | 2744.1 | 2.6% |

> \* Windows headless 无 SDL3 时维持 15.6 ms 默认时钟，`GpuInferModule` 批间空闲轮询 `pollIntervalMs=1` 被量化至 ~15.6 ms（窗口模式因 SDL3 默认 `SDL_HINT_TIMER_RESOLUTION="1"` 为 `6.36 ms`，Linux/macOS 原生高分辨率时钟无此问题）。

### 6.3 `bus_loop_720p.mp4`（1280×720, 30 fps, 10 s — 15 s 必跨 EOF）同口径对比

| 场景（15 s） | 版本 | Agg FPS | 单路 FPS | Canvas FPS | 单批推理延迟 avg/p95/p99 (ms) | `Display.gpuProcessMs` avg/p95/p99 (ms) | 跨 10 s EOF 连续性 | 稳态 VRAM (MiB) | 进程 RSS (MiB) | CPU% |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| **16 路 headless** | `main` 修复前 | 256.23 | 16.01 | 16.19 | 7.04 / 8.99 / 13.57 | 0.278 / 0.521 / 0.638 | 3.5 s 冻屏（后续 11 s 为 0） | 2220 | 1040.8 | 0.2% |
| **16 路 headless** | **`main` 修复后** | **464.53** | **29.03** | **42.33** | **5.56 / 8.34 / 9.64** | **0.493 / 0.344 / 0.494** | **10 s Seek(0) 无缝循环** | 2455 | **1002.1** | **1.2%** |
| **16 路 headless** | `v0.2.0` | 465.62 | 29.10 | 36.44 | Inf 2.80/4.11/8.72 + Post 4.58 | 0.228 / 0.574 / 0.661 | 10 s 无缝循环 | 2387 | 1009.2 | 1.7% |
| **32 路 headless** | `main` 修复前 | 411.86 | 12.87 | 25.92 | 8.05 / 11.78 / 14.37 | 0.205 / 0.499 / 1.184 | 6.5 s 冻屏（32 路停帧） | 3412 | 1699.7 | 0.9% |
| **32 路 headless** | **`main` 修复后** | **906.53** | **28.33** | **56.96** | **7.34 / 9.28 / 9.98** | **0.228 / 0.359 / 0.537** | **10 s Seek(0) 无缝循环** | **3466** | **1620.3** | **2.1%** |
| **32 路 headless** | `v0.2.0` | 898.13 | 28.07 | 59.67 | Inf 2.97/4.90/8.36 + Post 5.18 | 0.395 / 0.490 / 1.048 | 10 s 无缝循环 | 3715 | 1628.6 | 5.0% |
| **32 路 窗口** | `main` 修复前 | 313.83 | 9.81 | 19.35 | 7.24 / 10.36 / 12.73 | 0.186 / 0.355 / 0.559 | 6.5 s 冻屏（32 路停帧） | — | 1755.7 | 0.8% |
| **32 路 窗口** | **`main` 修复后** | **918.80** | **28.71** | **57.74** | **8.11 / 10.43 / 12.35** | **0.235 / 0.472 / 0.629** | **10 s Seek(0) 无缝循环** | 3274 | **1691.5** | **2.9%** |
| **32 路 窗口** | `v0.2.0` | 916.81 | 28.65 | 59.34 | Inf 1.96/2.10/8.37 + Post 5.96 | 0.170 / 0.323 / 0.570 | 10 s 无缝循环 | — | 1693.1 | 3.9% |

### 6.4 32 / 64 路复现命令

```powershell
$env:PATH = "C:\Tools\ffmpeg\bin;C:\Library\SDL3\lib\x64;$PWD\third_party\TensorRT-10.14.1.48\bin;$env:PATH"

# 32 路 1080p 窗口播放（4x4 分页，错峰 30ms）
.\build\examples\Release\nexusflow_gpu_nexstream_demo.exe `
  --uri third_party/test_clip_1080p.mp4 --engine third_party/yolov8n_dynamic_b32.engine `
  --width 1920 --height 1080 --routes 32 --page-size 16 --stagger-ms 30

# 64 路 720p 窗口播放（12 GiB 显卡推荐搭配 --skip-interval 2）
.\build\examples\Release\nexusflow_gpu_nexstream_demo.exe `
  --uri third_party/bus_loop_720p.mp4 --engine third_party/yolov8n_dynamic_b32.engine `
  --width 1280 --height 720 --routes 64 --page-size 16 --skip-interval 2 --stagger-ms 30
```



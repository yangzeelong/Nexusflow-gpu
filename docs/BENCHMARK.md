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



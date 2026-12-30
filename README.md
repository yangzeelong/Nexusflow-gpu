# Nexusflow-gpu

基于 [NexusFlow](https://github.com/yangzeelong/NexusFlow) 的 GPU 流水线扩展工程，采用**双模式构建设计**：

1. **独立仓库模式（默认）**：将 `NexusFlow` 作为子目录/Submodule（`NexusFlow/`），互不污染 Git 历史，零冲突同步上游。
2. **树内扩展模式**：也可直接挂载至 `NexusFlow/extensions/gpu`，通过 `-DNEXUSFLOW_EXTENSIONS=gpu` 构建。

## 目录结构

```text
Nexusflow-gpu/
├── NexusFlow/                     # 上游 NexusFlow 核心源码（只读 Submodule，禁止 GPU 专属修改）
├── include/nexusflow_gpu/         # 公开头文件
│   ├── core/                      #   GpuBuffer / GpuDevice / GpuEvent / GpuMemoryPool / GpuStream
│   ├── inference/                 #   ModelEngine / InferContext / IInferenceEngine / MockInferenceEngine / TensorRtInferenceEngine
│   ├── modules/                   #   GpuModuleBase / GpuModelInferModule / Preprocess / Infer / Batcher / Postprocess / StructuredOutput / TilingOsd / PosePostprocess / ByteTrack
│   ├── ops/                       #   PreprocessOp / PostprocessOp / PostprocessTypes / CascadeTypes（批处理算子）
│   ├── payload/                   #   GpuPayload（自定义 Payload：张量、批、检测结果）
│   ├── processing/                #   FrameBatcher（按 cameraId 组批）
│   ├── types/                     #   CoordTransform 等公共类型
│   └── GpuExtension.hpp           #   扩展注册入口（版本与后台上报）
├── src/                           # GPU 扩展实现
│   ├── core/                      #   显存池、流、事件、设备查询
│   ├── cuda/                      #   GpuKernels.cu/.hpp（预处理、YOLOv8 解码、NMS 内核）
│   ├── inference/                 #   ModelEngine / InferContext、TensorRT 引擎、Mock 引擎、后端工厂
│   ├── modules/                   #   各 GPU 模块实现
│   ├── ops/                       #   PreprocessOp / PostprocessOp 实现
│   ├── processing/                #   FrameBatcher 实现
│   ├── payload/                   #   GpuPayload 实现
│   └── GpuExtension.cpp
├── tests/                         # 单元测试（GoogleTest，目标 nexusflow_gpu_tests）
├── examples/                      # 示例程序
│   ├── hello_gpu/                 #   环境自检（打印版本与 CUDA 开关）
│   ├── nexstream_pipeline/        #   NexStream 多路硬解 + GpuInferModule + ByteTrack + GPU OSD/SDL3 实时演示（支持 1~64 路）
│   ├── vision_pipeline/           #   Preprocess → Batcher → Infer(demo) → Postprocess 声明式流水线
│   └── yolov8_trt/                #   YOLOv8n+TensorRT 端到端流水线与单线程直连基线
├── tools/                         # 工具程序
│   ├── benchmarks/                #   pipeline benchmark 驱动（nexusflow_gpu_pipeline_benchmark）
│   ├── model_export/              #   模型导出脚本与说明
│   ├── export_yolov8_pose.py      #   动态/静态 YOLOv8 Pose ONNX/engine 导出
│   └── export_yolov8_trt.py       #   YOLOv8 ONNX → TensorRT engine 导出（封装 trtexec）
├── docs/                          # 文档（BENCHMARK.md：端到端实测数据与复现命令）
│   └── v0.3.0/                    #   v0.3.0 验收/测试报告/级联/实现说明（acceptance、test-report、cascade、gpu-model-infer-module、development-plan）
├── third_party/                   # 本地 SDK/模型/测试数据（.gitignore 排除）
│   ├── TensorRT-10.14.1.48/       #   TensorRT SDK（include/lib/bin/trtexec/python）
│   └── *.onnx / *.engine / bus*   #   tiny 微模型、YOLOv8n 引擎、基准输入帧
├── build/                         # 构建产物（build-cuda / build-trt 分别为 CUDA、CUDA+TRT 配置）
├── CMakeLists.txt                 # 支持独立构建与 extensions 挂载双模式
├── AGENTS.md                      # 扩展开发规则（核心契约、构建与测试要求）
├── .gitmodules                    # NexusFlow 子模块声明
└── README.md
```

## 快速构建

```powershell
# Windows (MSVC)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 16
.\build\tests\Release\nexusflow_gpu_tests.exe
```

```bash
# Linux / WSL2
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 16
./build/tests/nexusflow_gpu_tests
```

### 可选开关

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `NF_GPU_ENABLE_CUDA` | `OFF` | 启用 CUDA Toolkit 与 GPU 内核（预处理/后处理解码；默认 `CMAKE_CUDA_ARCHITECTURES=native`，可覆盖） |
| `NF_GPU_ENABLE_TENSORRT` | `OFF` | 启用 TensorRT 推理后端（依赖 `NF_GPU_ENABLE_CUDA=ON`） |
| `NF_GPU_BUILD_TESTS` | `ON` | 构建单元测试 `nexusflow_gpu_tests` |
| `NF_GPU_BUILD_EXAMPLES` | `ON` | 构建示例程序 |
| `NF_GPU_BUILD_TOOLS` | `ON` | 构建工具程序（`nexusflow_gpu_pipeline_benchmark`，见 `tools/benchmarks/README.md`） |
| `NEXUSFLOW_SOURCE_DIR` | `./NexusFlow` | NexusFlow 源码路径（缺省时回退 `find_package(Nexusflow)`） |

`GpuPostprocessModule` 的 `nmsBackend` 配置项支持 `cpu`、`gpu`（默认 `cpu`；配置 `gpu` 后 CUDA 构建下 device tensor 在 GPU 执行，非 CUDA 或非 device buffer 自动回退 CPU）。旧 v0.2.0 的 `nexusflow_gpu_nms_benchmark` 已从 v0.3.0 移除（NMS 数据见 `docs/BENCHMARK.md` 历史记录）；当前可复现基准为 `nexusflow_gpu_pipeline_benchmark`：

```powershell
build\tools\Release\nexusflow_gpu_pipeline_benchmark.exe `
  --mode staged --model yolov8n --task detection `
  --engine third_party\yolov8n_dynamic_b32.engine `
  --channels 16 --batch 16 --pattern steady `
  --warmup-sec 1 --measure-sec 10 --out-dir .tmp\run-staged
```

## TensorRT 推理后端

### 安装与构建

1. 下载 TensorRT 10.x Windows 包并解压到 `third_party/TensorRT-10.14.1.48`（SDK 体积较大，不纳入版本库）。目录需包含 `include/NvInfer.h`、`lib/nvinfer_10.lib`、`bin/nvinfer_10.dll`，`bin/` 内自带 `trtexec.exe`。
2. 启用 CUDA + TensorRT 构建：

   ```powershell
   $env:TENSORRT_ROOT = "C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48"
   cmake -S . -B build-trt -G "Visual Studio 17 2022" -A x64 `
     -DCMAKE_BUILD_TYPE=Release -DNF_GPU_ENABLE_CUDA=ON -DNF_GPU_ENABLE_TENSORRT=ON
   cmake --build build-trt --config Release --parallel 16
   ```

CMake 通过 `TENSORRT_ROOT` 定位头文件与 `nvinfer_10.lib`；未找到时直接 `FATAL_ERROR` 提示设置该变量。

3. 运行前把 SDK 的 `bin` 目录加入 `PATH`，否则进程加载 `nvinfer_10.dll` 会失败：

   ```powershell
   $env:PATH = "$env:TENSORRT_ROOT\bin;$env:PATH"
   ```

### 测试引擎生成

`third_party/tiny_*.onnx` 是输入 `input:1x3x4x4` 的微模型（静态、动态 batch、双输出三种），用 `trtexec` 生成对应 engine：

```powershell
$trtexec = "$env:TENSORRT_ROOT\bin\trtexec.exe"
& $trtexec --onnx=third_party\tiny_static.onnx  --saveEngine=third_party\tiny_static.engine
& $trtexec --onnx=third_party\tiny_dynamic.onnx --saveEngine=third_party\tiny_dynamic.engine `
  --minShapes=input:1x3x4x4 --optShapes=input:2x3x4x4 --maxShapes=input:4x3x4x4
& $trtexec --onnx=third_party\tiny_multi.onnx   --saveEngine=third_party\tiny_multi.engine
```

### 验证

```powershell
$env:PATH = "$env:TENSORRT_ROOT\bin;$env:PATH"
$env:NF_GPU_TENSORRT_ENGINE         = "C:\Code\Nexusflow-gpu\third_party\tiny_static.engine"
$env:NF_GPU_TENSORRT_DYNAMIC_ENGINE = "C:\Code\Nexusflow-gpu\third_party\tiny_dynamic.engine"
$env:NF_GPU_TENSORRT_MULTI_ENGINE   = "C:\Code\Nexusflow-gpu\third_party\tiny_multi.engine"
.\build-trt\tests\Release\nexusflow_gpu_tests.exe
```

未设置对应环境变量时，TensorRT 用例自动 `GTEST_SKIP`，不影响纯 CPU/CUDA 构建。八个检查用例覆盖：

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

参考环境实测：TensorRT 10.14.1.48 + RTX 4070 SUPER，`GpuTensorRtTest` 8/8 通过；全量回归 35 个用例通过（无 SKIP）为 **v0.2.0 时期记录**。v0.3.0 当前全量单测为 **210 tests / 24 suites（210 passed，exit 0）**，见 `docs/v0.3.0/test-report.md`。

### NexStream 多路实时演示（1~64 路）

启用 `NF_GPU_ENABLE_CUDA=ON`、`NF_GPU_ENABLE_TENSORRT=ON` 并检测到 NexStream（>= 0.4.1）时会自动构建 `nexusflow_gpu_nexstream_demo`（检测到 SDL3 时启用跨平台窗口显示）。演示程序自动区分本地文件（无损同步解码 + `Seek(0)` 无限循环 + PTS 平滑节流）与直播流（`rtsp://` 等强制 `liveDropOldFrames=true` 可中断热插拔模式），同时展示画布刷新率（Canvas FPS）与多路聚合帧率（Aggregate FPS）：

```powershell
# Windows 运行前将 FFmpeg / SDL3 / TensorRT bin 加入 PATH
$env:PATH = "C:\Tools\ffmpeg\bin;C:\Library\SDL3\lib\x64;$PWD\third_party\TensorRT-10.14.1.48\bin;$env:PATH"

# 32 路 1080p 实时窗口（4x4 分页；←/→ 翻页、左键放大、右键返回）
.\build\examples\Release\nexusflow_gpu_nexstream_demo.exe `
  --uri third_party/test_clip_1080p.mp4 --engine third_party/yolov8n_dynamic_b32.engine `
  --width 1920 --height 1080 --routes 32 --page-size 16 --stagger-ms 30

# 64 路 720p 实时窗口（搭配 --skip-interval 2 适配 12 GiB 显卡显存与吞吐）
.\build\examples\Release\nexusflow_gpu_nexstream_demo.exe `
  --uri third_party/bus_loop_720p.mp4 --engine third_party/yolov8n_dynamic_b32.engine `
  --width 1280 --height 720 --routes 64 --page-size 16 --skip-interval 2 --stagger-ms 30
```

详细 16/32 路同口径性能对比见 [docs/BENCHMARK.md](docs/BENCHMARK.md)。

### CPU/GPU NMS A/B 结论

`scoreThreshold=0.25`、`nmsIouThreshold=0.45`，每配置预热 10 次后取平均；`parity` 为逐框、逐分数与 CPU 结果严格比对：

| config | kept | CPU(ms) | GPU kernel(ms) | GPU e2e(ms) | speedup(e2e) | parity |
| --- | --- | --- | --- | --- | --- | --- |
| N=1000 classes=80 maxDet=100 | 100 | 0.0622 | 0.2121 | 0.2631 | 0.24x | OK |
| N=8400 classes=80 maxDet=100 | 100 | 0.7117 | 0.3241 | 0.4571 | 1.56x | OK |
| N=8400 classes=1 maxDet=100 | 100 | 2.3660 | 3.2766 | 3.4913 | 0.68x | OK |
| N=20000 classes=80 maxDet=300 | 300 | 4.3858 | 1.1468 | 1.1396 | 3.85x | OK |

- 四组配置结果与 CPU 完全一致，GPU 解码路径语义正确。
- GPU 优势随候选量增长：N=20000/80 类达 **3.85x**；N=8400/80 类 kernel 加速 2.20x，但 e2e 只有 1.56x，差额来自 H2D/D2H 拷贝固定开销。
- N=1000 时 GPU 反而慢约 4 倍，纯 launch + 拷贝开销压过计算量，该场景保持默认 `nmsBackend: cpu` 即可。
- N=8400/classes=1 是唯一计算型负例：单类内 8400 候选做 O(n²) 抑制，CPU 2.37 ms、GPU 3.28 ms，单类大候选集合仍建议走 CPU。

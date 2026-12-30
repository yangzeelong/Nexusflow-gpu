# Nexusflow-gpu

基于 [NexusFlow](https://github.com/yangzeelong/NexusFlow) 的 GPU 视频分析与多路实时推理扩展工程（当前版本 `0.4.0`），采用**双模式构建设计**：

1. **独立仓库模式（默认）**：将 `NexusFlow` 作为只读 Git Submodule（`NexusFlow/`），互不污染 Git 历史，零冲突同步上游。
2. **树内扩展模式**：可直接挂载至 `NexusFlow/extensions/gpu`，通过 `-DNEXUSFLOW_EXTENSIONS=gpu` 构建。

## 目录结构

```text
Nexusflow-gpu/
├── NexusFlow/                     # 上游 NexusFlow 核心源码（只读 Submodule，禁止 GPU 专属修改）
├── include/nexusflow_gpu/         # 公开扩展入口头文件
│   └── GpuExtension.hpp           #   版本查询与内置 GPU 模块/后端/算子注册入口
├── src/                           # GPU 扩展核心实现（C++14）
│   ├── app/                       #   YAML 运行时 CLI（nexusflow_gpu_app：AppCli / AppRunner）
│   ├── core/                      #   GpuBuffer / GpuDevice / GpuEvent / GpuImageOps / GpuMemoryPool / GpuOsd / GpuStream / StreamSignal
│   ├── cuda/                      #   GpuKernels.cu/.hpp（GPU 预处理、YOLOv8 解码、GPU NMS、GPU OSD 内核）
│   ├── geometry/                  #   BoxOps（边界框坐标与交并比运算）
│   ├── inference/                 #   ModelEngine / InferContext / ModelBackendFactory
│   │   └── backends/              #     TensorRtModelBackend / MockModelBackend
│   ├── ops/                       #   IPreprocessor / IPostprocessor 及工厂
│   │                              #     ResizeNormPreprocessor / YoloV8Det / YoloV8Pose / Xyxy6Det / Classification
│   ├── payload/                   #   GpuPayload / FrameIdentity / ObjectInfoTypes（零拷贝显存载荷与跨路由控制信号）
│   ├── pipeline/                  #   五大正式流水线模块与执行框架
│   │   ├── framework/             #     GpuModuleBase / GpuModuleSchema / ConfigReader
│   │   ├── source/                #     MultiStreamSourceModule / MultiStreamSourceConfig（多路动态热插拔、本地循环/PTS 节流、直播可中断拉流）
│   │   ├── infer/                 #     GpuInferModule（统一异步批推理、目标裁剪级联、在线热切换）
│   │   ├── tracker/               #     ByteTrackModule（多路目标追踪与 routeEpoch 隔离）
│   │   └── sink/                  #     GpuTilingOsdModule（GPU 拼图/分页/OSD）、GpuStructuredOutputModule（JSONL/UDP/回调）
│   ├── processing/                #   ByteTracker / FrameBatcher
│   └── GpuExtension.cpp           #   模块与工厂自注册实现
├── examples/                      # 示例程序
│   ├── hello_gpu/                 #   环境自检（打印版本与 CUDA 开关）
│   ├── vision_pipeline/           #   最小 YAML 视觉流水线（Mock 后端）
│   ├── yolov8_trt/                #   YOLOv8n + TensorRT 端到端示例与单线程直连基线
│   └── nexstream_pipeline/        #   NexStream 多路硬解 + 推理 + ByteTrack + GPU OSD/SDL3 实时演示（1~64 路，支持标准 NexusFlow graph YAML）
│       └── configs/               #     16ch_1080p.yaml / 32ch_1080p.yaml / 64ch_1080p.yaml / multi_uri_map.yaml
├── scripts/                       # 辅助与启动脚本（跨平台 Python 3）
│   ├── run_nexstream_demo.py      #   多路演示一键启动脚本（支持 --config xxx.yaml，自动配置动态库路径）
│   ├── pipeline_stats.py          #   基准统计采集与对比脚本
│   └── clang_format.py            #   全仓 clang-format 检查/格式化脚本
├── tools/                         # 基准与模型导出工具
│   ├── benchmarks/                #   nexusflow_gpu_pipeline_benchmark（压测驱动，见 tools/benchmarks/README.md）
│   ├── model_export/              #   多 Profile TRT 导出与资产清单校验脚本
│   ├── export_yolov8_trt.py       #   YOLOv8 检测 ONNX → TensorRT engine 导出
│   └── export_yolov8_pose.py      #   YOLOv8 Pose ONNX → TensorRT engine 导出
├── tests/                         # GoogleTest 全量单元测试（目标 nexusflow_gpu_tests）
├── docs/                          # 设计文档与基准记录
│   ├── BENCHMARK.md               #   单路、16/32 路（v0.4.0 vs v0.2.0）实测数据与复现命令
│   ├── adr/                       #   架构决策记录（ADR-0001 / ADR-0002）
│   └── v0.3.0/                    #   v0.3.0 设计、级联、验收与测试报告归档
├── .github/workflows/ci.yml       # CI 流水线（格式检查、构建与单测）
├── third_party/                   # 本地 SDK / 模型 / 测试片源（.gitignore 排除）
├── build/                         # 默认构建目录（build-cpu/ 可用于纯 CPU 构建验证）
├── CMakeLists.txt                 # 独立仓库与 NexusFlow 扩展双模式构建配置
├── AGENTS.md                      # 扩展开发契约、构建与测试规范
└── README.md
```

## 快速构建

### 纯 CPU 构建与单元测试

```powershell
# Windows (MSVC)
cmake -S . -B build-cpu -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --config Release --parallel 16
.\build-cpu\tests\Release\nexusflow_gpu_tests.exe
```

```bash
# Linux / WSL2
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 16
./build/tests/nexusflow_gpu_tests
```

### CUDA + TensorRT（+ NexStream / SDL3）构建

```powershell
# Windows (MSVC)
$env:TENSORRT_ROOT = "C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48"
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release `
  -DNF_GPU_ENABLE_CUDA=ON -DNF_GPU_ENABLE_TENSORRT=ON
cmake --build build --config Release --parallel 16
```

```bash
# Linux
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNF_GPU_ENABLE_CUDA=ON -DNF_GPU_ENABLE_TENSORRT=ON \
  -DTENSORRT_ROOT=/path/to/TensorRT
cmake --build build --parallel 16
```

### 主要 CMake 开关

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `NF_GPU_ENABLE_CUDA` | `OFF` | 启用 CUDA Toolkit 与 GPU 内核（预处理/解码/NMS/OSD；默认 `CMAKE_CUDA_ARCHITECTURES=native`） |
| `NF_GPU_ENABLE_TENSORRT` | `OFF` | 启用 TensorRT 推理后端（依赖 `NF_GPU_ENABLE_CUDA=ON`） |
| `NF_GPU_BUILD_APP` | `ON` | 构建通用 YAML 运行时 CLI `nexusflow_gpu_app` |
| `NF_GPU_BUILD_TESTS` | `ON` | 构建单元测试 `nexusflow_gpu_tests` |
| `NF_GPU_BUILD_EXAMPLES` | `ON` | 构建示例程序（含 `nexusflow_gpu_nexstream_demo`，需 NexStream >= 0.4.1） |
| `NF_GPU_BUILD_TOOLS` | `ON` | 构建基准工具 `nexusflow_gpu_pipeline_benchmark` |
| `NEXUSFLOW_SOURCE_DIR` | `./NexusFlow` | NexusFlow 源码路径（缺省时回退 `find_package(Nexusflow)`） |

---

## 快速运行（`--config xxx.yaml`）

### 1. 多路 NexStream 实时演示（标准 NexusFlow `graph:` YAML）

`nexusflow_gpu_nexstream_demo` 与跨平台启动脚本 [scripts/run_nexstream_demo.py](scripts/run_nexstream_demo.py) 直接通过 `NexusFlow::Pipeline::CreateFromYaml()` 加载标准 `graph:` YAML，自由编排任意模块与连接（串行、扇出、多级目标裁剪级联等）；启动脚本自动注入 FFmpeg / SDL3 / TensorRT / NexStream 动态库路径，并支持叠加 `--headless`、`--duration` 参数覆盖。

- **`MultiStreamSourceModule` 支持两种简洁的 YAML 路由写法**：
  - 同源批量展开：`uri: "third_party/test_clip_1080p.mp4"` + `routeCount: 32`
  - 异构字典映射（`routeId -> URI` 或 `routeId -> 单路覆盖配置`，见 [multi_uri_map.yaml](examples/nexstream_pipeline/configs/multi_uri_map.yaml)）：
    ```yaml
    uri:
      0: third_party/test_clip_1080p.mp4
      1:
        uri: rtsp://127.0.0.1:8554/cam1
        skipInterval: 2
    ```
- **本地文件 vs 直播流自动适配**：本地文件自动无损同步解码 + `Seek(0)` 循环 + PTS 平滑节流；直播流（`rtsp://` / `rtmp://` / `srt://` 等）自动强制 `liveDropOldFrames=true` 可中断热插拔。
- **窗口交互**：图内包含 `SdlWindowSink` 时自动打开 SDL3 窗口（传 `--headless` 时自动零拷贝跳过渲染），`←/→` 或 `PgUp/PgDn` 翻页，左键单路放大、右键返回、`ESC` 退出。

```powershell
# 16 路 1080p 实时窗口
python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/16ch_1080p.yaml

# 32 路 1080p 实时窗口（4x4 分页 x 2 页）
python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/32ch_1080p.yaml

# 64 路 1080p 实时窗口（4x4 分页 x 4 页，需 >= 11 GiB 空闲显存）
python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/64ch_1080p.yaml

# 多源 dict/map 路由 + 双分支扇出（OSD 窗口 + StructuredOutput）
python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/multi_uri_map.yaml

# 同一份 graph YAML 叠加无窗口压测参数
python scripts/run_nexstream_demo.py --config examples/nexstream_pipeline/configs/32ch_1080p.yaml --headless --duration 15
```

也可以直接调用编译产物（需自行保证动态库在 `PATH` / `LD_LIBRARY_PATH` 中）：

```powershell
.\build\examples\Release\nexusflow_gpu_nexstream_demo.exe --config examples/nexstream_pipeline/configs/32ch_1080p.yaml
```

### 2. 通用 DAG 运行时 CLI（`nexusflow_gpu_app`）

对于不含 `SdlWindowSink` 的纯服务端/无窗口 DAG YAML（`MultiStreamSourceModule -> GpuInferModule -> ByteTrackModule -> GpuStructuredOutputModule` 或多级级联），可直接通过正式运行时启动：

```powershell
.\build\Release\nexusflow_gpu_app.exe --config <pipeline.yaml> --log-level info --duration-sec 0
```

### 3. 流水线性能压测工具

详细多路与单路实测对比数据见 [docs/BENCHMARK.md](docs/BENCHMARK.md)，压测驱动用法见 [tools/benchmarks/README.md](tools/benchmarks/README.md)：

```powershell
.\build\tools\Release\nexusflow_gpu_pipeline_benchmark.exe `
  --mode staged --model yolov8n --task detection `
  --engine third_party\yolov8n_dynamic_b32.engine `
  --channels 16 --batch 16 --pattern steady `
  --warmup-sec 1 --measure-sec 10 --out-dir .tmp\run-staged
```

---

## TensorRT 推理后端与单测验证

1. 将 TensorRT 10.x SDK 解压至 `third_party/TensorRT-10.14.1.48`（或设置环境变量 `TENSORRT_ROOT`），确保包含 `include/NvInfer.h`、`lib/nvinfer_10.lib`（Linux 为 `libnvinfer.so`）与 `bin/nvinfer_10.dll`。
2. 如需运行真机 TensorRT 单元测试，用 `trtexec` 从 `third_party/tiny_*.onnx` 生成对应 engine 并通过环境变量注入：

```powershell
$env:PATH = "$PWD\third_party\TensorRT-10.14.1.48\bin;$env:PATH"
$env:NF_GPU_TENSORRT_ENGINE         = "$PWD\third_party\tiny_static.engine"
$env:NF_GPU_TENSORRT_DYNAMIC_ENGINE = "$PWD\third_party\tiny_dynamic.engine"
$env:NF_GPU_TENSORRT_MULTI_ENGINE   = "$PWD\third_party\tiny_multi.engine"
.\build\tests\Release\nexusflow_gpu_tests.exe
```

未设置上述环境变量时，对应 TensorRT 用例自动 `GTEST_SKIP`，不影响纯 CPU/CUDA 回归测试。

### 代码格式化

```powershell
python scripts/clang_format.py --check
```

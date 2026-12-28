# v0.3.0｜测试报告｜最小闭环验收

> 状态：**最终（2026-12-29，最小闭环口径）**。只记录实际执行的命令、环境、证据路径、退出码与结果；未执行项明确列出，不写成通过。
> 仓库：`C:\Code\Nexusflow-gpu`，分支 `feat/v0.3.0`，基线 `main@8713af4`；上游 `NexusFlow/` 保持只读 `70c56a7` 未修改。
> 本次最小闭环不跑：1152 全矩阵、长稳 5×7200s、RTSP、TSAN/valgrind、SDL 实机、逐框 golden、跨平台全量测试重编。

## 1. 环境

| 项目 | 值 |
|---|---|
| Windows | Windows 11 AMD64；VS2022 Release x64；CMake 3.31.4；CUDA 13.4；TensorRT 10.14.1.48 |
| GPU | NVIDIA RTX 4070 SUPER，12282 MiB |
| WSL2 Linux | `Ubuntu-20.04`（Kali Rolling），g++-11 11.4.0，CMake 4.5.1，CUDA 12.6.20，TensorRT 10.7.0.23（`/root/opt/TensorRT-10.7.0.23`），GPU 直通 RTX 4070 SUPER sm_89 |
| 原生 Ubuntu 22.04（192.168.1.17） | GTX 960M 4GB sm_50，无 TensorRT，不能做 TRT A/B；本次仅环境探测 |
| NexStream | Windows/WSL 实际 0.4.1（非 v0.5.0） |

Windows 测试 PATH 前缀：
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64;C:\Windows\System32\DriverStore\FileRepository\nvmdsi.inf_amd64_0e1506ba4a3e59af;C:\Code\Nexusflow-gpu\third_party\TensorRT-10.14.1.48\bin;C:\Code\Nexus Hub\NexusStream\build\examples\Release`

真实 fixture env（6 个）：
`NF_GPU_TENSORRT_ENGINE=third_party\tiny_static.engine`、`NF_GPU_TENSORRT_DYNAMIC_ENGINE=third_party\tiny_dynamic.engine`、`NF_GPU_TENSORRT_MULTI_ENGINE=third_party\tiny_multi.engine`、`NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE=third_party\yolov8n-pose_dynamic.engine`、`NF_GPU_TENSORRT_POSE_STATIC_ENGINE=third_party\yolov8n-pose.engine`、`NF_GPU_TENSORRT_POSE_TEST_IMAGE=third_party\bus_640x640.rgb`。

## 2. 构建与全量单测（最终代码，已执行）

| 步骤 | 命令/说明 | 退出码 | 证据 |
|---|---|---:|---|
| Windows 增量重建 | `cmake --build build --config Release --parallel 16` | 0 | `.tmp/p2p3-build.log`（此前 `.tmp/p1-fix-build.log`、`.tmp/build-after-cleanup.log`） |
| 全量 gtest（真实 fixture env） | `build\tests\Release\nexusflow_gpu_tests.exe --gtest_output=xml:.tmp\p2p3-tests.xml` | 0 | `.tmp/p2p3-tests.log`、`.tmp/p2p3-tests.xml`（此前 `.tmp/p1-fix-tests.log/.xml`、`.tmp/review2-fix-tests.log/.xml`、`.tmp/fixer-tests.log/.xml`） |
| WSL driver 构建 | `cmake --build build-linux-ab --target nexusflow_gpu_pipeline_benchmark -j 28` | 0 | `.tmp/verify-reports/final/linux/build.log`、`configure.log` |

结果：**213 tests / 24 suites，213 passed，0 failed，exit 0**（移除 Task7 专用测试后为 206；第一轮交叉评审修复新增 `ThreadsEnvironmentFallbackAndCliOverride` 后为 207；第二轮交叉评审修复新增 `IdleDeadlineAdvancesWhenPartialBatchDueButAllContextsBusy` 后为 208；P1 修复新增 `GpuModelInferModuleTest.PreprocessSubmitValidationFailureSyncsBeforeReleasingFrames` 与 `GpuModelInferCascadeTest.PreprocessSubmitValidationFailureSyncsBeforeReleasingFrames` 后为 210；P2/P3 修复新增 `GpuWave3M1ModulesTest.GpuTilingOsdCascadeSlotReleasesFrameRef`、`GpuModelInferCascadeTest.ControlSignalDoesNotStarveReloadSwitch` 与 `GpuModelInferHotSwitchTest.ReloadUsesCandidateMaxBatchSize` 后为 213）。日志中的 `ERROR` 行是负向配置/错误路径测试的预期输出。`scripts/pipeline_stats.py` 冒烟（旧 `stats.json` 兼容、`engine_sha256`/`format` 不匹配与 failed 状态返回非零、`build_stats` 读取 `pipeline_benchmark.json` 实际字段）exit 0，见 `.tmp/review2-fix-smoke.log`；P1 修复后用当前脚本重新执行 Windows `staged`/`fused` `run`（均 exit 0）与 `compare`（exit 0，`compare: OK`），`stats.json` 已包含实际 `format=yolov8`、`engine_sha256`、`engine_size_bytes`、`engine_max_batch_size`。

## 3. 代表性 A/B 对照（已执行）

统一配置：`yolov8n`、detection、`channels=16`、`batch=16`、`pattern=steady`、`--warmup-sec 1`、`--measure-sec 10`、`nmsBackend=gpu`、阈值 0.25/0.45/100。驱动：`nexusflow_gpu_pipeline_benchmark`（`staged` = `GpuPreprocessModule → GpuBatcherModule(单路 FIFO) → GpuInferModule(TRT) → GpuPostprocessModule(GPU NMS) → StagedSink`；`fused` = `GpuModelInferModule(standalone, numContexts=1) → FusedSink`）。

### 3.1 Windows（RTX 4070 SUPER，CUDA 13.4 + TensorRT 10.14.1.48）

执行：通过 `scripts/pipeline_stats.py run` 调用新驱动；engine=`third_party\yolov8n_dynamic_b32.engine`，onnx=`third_party\yolov8n_dynamic_b32.onnx`。P1 修复后（review3）用当前脚本复跑，证据目录 `.tmp/verify-reports/final/win/`：

| 臂 | exit | status | duration_ms | frames_in/out | fps | drops/errors |
|---|---:|---|---:|---|---:|---:|
| staged | 0 | passed | 10554.369 | 24594/24594 | ≈2330.2 | 0/0 |
| fused | 0 | passed | 10569.847 | 22850/22850 | ≈2161.8 | 0/0 |

Windows 各目录含 `results.csv`、`metrics.json`、`pipeline_benchmark.json`、`pipeline_benchmark.log`、`stats.json`（当前脚本生成，含实际 `format=yolov8` 与 `engine_sha256` 等字段）、`stdout.log`、`stderr.log`、`command.log`，另保留上一轮旧脚本生成的 `stats.pre-review3.json`（缺少 `format`/`engine_sha256`/`requested_*` 字段；旧数值 22498/21058 对应目录备份在 `.tmp/verify-reports/final/win-pre-review3/`）。

### 3.2 WSL2 Linux（RTX 4070 SUPER，CUDA 12.6 + TensorRT 10.7.0.23）

源码同步到 `/root/work/nfgpu-v030-linux`（排除 `.git`、`build*`、`.tmp`、`third_party`、`verify-reports`），CMake 参数：
`-G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-11 -DCMAKE_CUDA_HOST_COMPILER=g++-11 -DCMAKE_CUDA_ARCHITECTURES=89 -DNF_GPU_ENABLE_CUDA=ON -DNF_GPU_ENABLE_TENSORRT=ON -DTENSORRT_ROOT=/root/opt/TensorRT-10.7.0.23 -DNF_GPU_BUILD_TESTS=OFF -DNF_GPU_BUILD_EXAMPLES=OFF -DNF_GPU_BUILD_TOOLS=ON`，构建目标 `nexusflow_gpu_pipeline_benchmark`。engine=`/root/work/trt_engines/yolov8n_dynamic.engine`（10,280,524 bytes，SHA256 `7f9c30b50e307bc0ede59097bbae9c7a302c3de6834ec47c5ae55fcb01cba17c`，max batch 16）。证据目录 `.tmp/verify-reports/final/linux/`：

| 臂 | exit | status | duration_ms | frames_in/out | fps | drops/errors |
|---|---:|---|---:|---|---:|---:|
| staged | 0 | passed | 10550.945 | 23154/23154 | ≈2194.5 | 0/0 |
| fused | 0 | passed | 10195.736 | 18594/18594 | ≈1823.7 | 0/0 |

Linux 各目录（`.tmp/verify-reports/final/linux/{staged,fused}/`）只含 `results.csv`、`metrics.json`、`pipeline_benchmark.json`、`pipeline_benchmark.log`，无 `stats.json`/stdout/stderr/command 日志（`linux/` 顶层另有 `configure.log`、`build.log`、`staged.console.log`、`fused.console.log`）。

### 3.3 结果解读

- 两平台四臂均真实通过 TensorRT/GPU 执行，帧计数一致、0 drop / 0 GPU error；验证的是功能与计数闭环，不是全量性能矩阵通过。
- 默认多线程下 staged 略高：Windows fused/staged ≈ 92.8%（review3 复跑），Linux ≈ 83.1%；staged 为 6 个模块（默认 6 条模块执行线程，pre/infer/post 3 个 GPU 处理阶段 + CPU 侧 batch 组批可流水并行），fused 为 3 个模块（GPU 处理在 infer 模块的 1 条模块执行线程内串行，`numContexts=1`）。
- 同线程预算历史实测：`--threads 1` 下 staged ≈1668 fps、fused ≈1915 fps（fused 更快，省掉跨模块队列/调度开销）；`--threads 2/4` staged 在共享线程池下出现严重卡慢/超时，未作为对照结论。
- Linux/Windows 使用不同 TensorRT 版本及各自平台重建引擎（同一 ONNX/GPU 架构/IO 形状），不能直接横向比较 engine 性能。
- 合成帧 `detections_total=0`；未做逐检测框 golden 对比。

## 4. 未执行 / 环境限制项

| 项目 | 状态 | 说明 |
|---|---|---|
| 1152 格全矩阵（3 模型 × 1/16/64 路 × B=1..32 × steady/burst） | 未跑 | 本次范围外 |
| 长稳 5 × ≥7200s | 未执行 | 范围外 |
| 真实 16 路 RTSP | 未执行 | 范围外 |
| TSAN / valgrind memcheck | 未通过/未执行 | 早先 WSL g++-11 TSAN exit 66 未确认；valgrind 未跑 |
| Linux 全量单测 / ASAN（最终代码） | 未重跑 | 本次 Linux 只构建 driver + A/B |
| 原生 Ubuntu 22.04 | 仅探测 | GTX 960M sm_50 + 无 TRT |
| 真实 TRT primary→secondary 级联 | 未验证 | 额外真实 TRT 测试已撤销；级联 E2E 以 mock engine 覆盖 |
| 旧 NexusStream sink SDL 实机 | 未执行 | 仅编译 + helper 单测 |
| 逐检测框 golden | 未做 | A/B 只证明真实执行与计数 |
| NexStream v0.5.0 | 未满足 | 实际 0.4.1 |
| 方案 A 生命周期钩子（Stop 等 GPU / Stop→Start 复用） | 未采用 | 为保持 `NexusFlow/` 只读，采用方案 B：Stop 不等 GPU，DeInit 等待并释放 |

## 5. 结论

在最小闭环范围内：Windows 构建 exit 0；全量单测 213/213（24 suites，exit 0）；Windows 与 WSL Linux 代表格 staged/fused 四臂均 exit 0/passed/帧计数一致/0 drop/0 error；`NexusFlow/` 未修改。全量性能矩阵、长稳、RTSP、TSAN/valgrind、SDL 实机、逐框 golden 为明确未验证项。

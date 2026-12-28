# v0.3.0｜验收结论（最小闭环）

> 状态：**最终（2026-12-29，最小闭环口径）**。本文件只基于实际执行证据给出结论；未执行/失败/环境限制项明确列出，不写成通过。
> 仓库：`C:\Code\Nexusflow-gpu`，分支 `feat/v0.3.0`，基线 `main@8713af4`；上游 `NexusFlow/` 保持只读 `70c56a7` 未修改。
> 生命周期方案：**方案 B**。`Pipeline::Stop()` 只保证停止接收并使模块工作线程退出，**不等 GPU 在途完成**；GPU 在途等待与清理由 `GpuModelInferModule::DeInit()` 负责（`DrainGroupForDeInit` 等事件完成并释放资源）。安全关闭路径为 `Stop → DeInit`；不承诺 `Stop → Start` 复用已加载引擎。未改 `MessageMeta`、未新增队列/后台销毁线程/epoch/lease/双 Bank，保持 ADR-0004 单次 Process 单逻辑输出。

## 1. 验收范围

按项目负责人确认采用**最小闭环**：
- Windows Release 构建、真实 fixture env 全量单测；
- 代表性 A/B：`yolov8n / 16 路 / B=16 / steady / 1s warmup + 10s measure / GPU NMS / 0.25-0.45-100`，Windows 与 WSL2 Linux 各跑 `staged`（拆分多模块流水线）+ `fused`（融合单模块）；
- 复现工具收敛为 `tools/benchmarks/pipeline_benchmark.cpp`（可执行 `nexusflow_gpu_pipeline_benchmark`）+ 单文件 `scripts/pipeline_stats.py`（`run` / `compare`）；
- **明确不做**：1152 格全矩阵、长稳 5×7200s、RTSP、TSAN/valgrind、SDL 实机、逐框 golden、跨平台全量测试重编、安装新工具链。

## 2. 结论摘要

| 项目 | 结论 | 依据 |
|---|---|---|
| Task 1/2/3/4/6（历史独立验收） | PASS | 本地历史证据（`.tmp/verify-reports/`） |
| Task 5（历史独立验收） | PASS WITH CONCERNS（无 must-fix） | 本地历史证据 |
| Windows 构建（最终代码） | PASS（exit 0） | `.tmp/p2p3-build.log`（此前 `.tmp/p1-fix-build.log`、`.tmp/build-after-cleanup.log`） |
| Windows 全量单测（真实 6 个 fixture env） | **PASS：213 tests / 24 suites，213 passed，0 failed，exit 0** | `.tmp/p2p3-tests.log/.xml`（此前 `.tmp/p1-fix-tests.log/.xml`、`.tmp/review2-fix-tests.log/.xml`、`.tmp/fixer-tests.log/.xml`） |
| Windows 代表格 A/B | **PASS**：staged 24594/24594（10554.369 ms，≈2330 fps）、fused 22850/22850（10569.847 ms，≈2162 fps，为 staged 的 92.8%），exit 0/passed/0 drop/0 error | `.tmp/verify-reports/final/win/{staged,fused}/`（review3 复跑，旧 `stats.json` 备份为 `stats.pre-review3.json`） |
| WSL Linux 构建/代表格 A/B | **PASS**：configure/build exit 0；staged 23154/23154（10550.945 ms，≈2195 fps）、fused 18594/18594（10195.736 ms，≈1824 fps，为 staged 的 83.1%），exit 0/passed/0 drop/0 error | `.tmp/verify-reports/final/linux/` |
| 同线程数资源对照（历史实测） | `--threads 1`：staged ≈1668 fps、fused ≈1915 fps（fused 更快）；`--threads 2/4` 下 staged 共享线程池兼容性异常，不作对照 | 本地历史运行日志 |
| Task7 验收脚手架 | **已从 v0.3.0 仓库移除**（脚本/矩阵/证据契约/文档），不再作为交付或验收入口 | `git ls-files scripts` 仅 `scripts/pipeline_stats.py` |
| 全量 1152 格矩阵、长稳、RTSP、TSAN/valgrind、SDL、逐框 golden | **未验证（本次范围外）** | 见 §4 |
| `NexusFlow/` 子模块 | 干净、未修改（`70c56a7`，`git status` 0 行） | 只读核对 |

## 3. 验收判定

- **功能验收：通过（最小闭环口径）**。构建、全量单测、两平台代表格 A/B 均有真实日志、`results.csv`、`metrics.json` 与退出码。证据目录内容：Windows `.tmp/verify-reports/final/win/{staged,fused}/` 由 `scripts/pipeline_stats.py run` 生成，含 `results.csv`、`metrics.json`、`pipeline_benchmark.json`、`pipeline_benchmark.log`、`stats.json`、`stdout.log`、`stderr.log`、`command.log`（外加上一轮旧脚本生成的 `stats.pre-review3.json` 备份）；Linux `.tmp/verify-reports/final/linux/{staged,fused}/` 只含 `results.csv`、`metrics.json`、`pipeline_benchmark.json`、`pipeline_benchmark.log`，未生成 `stats.json`/stdout/stderr/command 日志（Linux 顶层另有 `configure.log`、`build.log`、`staged.console.log`、`fused.console.log`）。
- **全量性能矩阵：未验证**。本次未跑 1152 格及长稳/RTSP/sanitizer/SDL/golden；单窗口数值不作正式性能矩阵结论。
- 四臂均真实走 TensorRT/GPU 链路并满足 `frames_out == frames_in > 0`、0 drop / 0 GPU error；`staged` 与 `fused` 架构不等价：staged 为 **6 个模块**（`src → pre → batch → infer → post → sink`；默认 `--threads 0` 时 6 条模块执行线程，其中 pre/infer/post 为 **3 个 GPU 处理阶段**，batch 为 CPU 侧组批模块），`fused` 为 **3 个模块**（`src → GpuModelInferModule → sink`；默认 3 条模块执行线程，GPU 处理全部在 infer 模块的 1 条模块执行线程内串行完成，`numContexts=1`）。
- **资源控制结论补充**：默认多线程下 staged 因多模块线程流水线并行吞吐更高；在**相同模块执行线程预算**（`--threads 1`，全部模块共享 1 条 `ThreadPool` 工作线程）下 fused（≈1915 fps）高于 staged（≈1668 fps），说明 fused 在单线程预算下资源开销更低。v0.3.0 资源控制包括模块执行线程数（共享线程池 `--threads N`）、`numContexts`、`maxBufferedFramesPerCamera`、`Block/DropOldest`、超时/级联积压上限，以及 GPU 完成事件驱动等待（去掉 Windows 1ms sleep 被 tick 放大的性能塌陷与 idle 空转）。
- Linux 使用 TensorRT 10.7.0.23 + `/root/work/trt_engines/yolov8n_dynamic.engine`（max batch 16），Windows 使用 TensorRT 10.14.1.48 + `third_party/yolov8n_dynamic_b32.engine`；同一 ONNX/GPU 架构/输入输出形状，但不是同一 engine 二进制。

## 4. 未验证项与已知限制

- 未执行：1152 格全矩阵、长稳 5×7200s、16 路真实 RTSP、TSAN（早先 WSL exit 66 疑似 glibc 2.40 不匹配）、valgrind memcheck、Linux 最终代码全量单测/ASAN 重跑、旧 NexusStream sink SDL 实机渲染、逐检测框 golden、真实 TRT primary→secondary 级联。
- 生命周期限制：`Pipeline::Stop()` 不等 GPU；GPU 模块安全释放必须调用 `DeInit()`；`Stop → Start` 不保证复用（在途 GPU 可能仍在运行）；`DeInit()` 会等待在途 GPU 完成，不设超时（若 GPU 卡死可能阻塞）。
- 版本缺口：NexStream 实际 0.4.1（非设计基线 v0.5.0）。
- 历史已知项：旧全矩阵约 20 个 staged 格因桌面 GPU 争用 + staged 多次小拷贝出现 exit 6 drain timeout，同参数复测通过；本次代表格未复现。旧 `ab-full-*`/旧 `verify-reports/ab-driver/runs/` 等历史证据不作本次交付结论。
- A/B 使用合成帧，`detections_total=0`；只证明真实执行与计数闭环，不证明逐框等价或检测精度。
- 本地证据位于 `.tmp/verify-reports/`（不提交）。

## 5. 本次最终收尾变更

- `GpuModelInferModule` 等待改为 CUDA host callback + condition variable 事件驱动，修复 Windows `sleep_until(1ms)` 被系统 tick 放大约 15.6ms 导致的 fused 性能塌陷；修复 `ActivePartialDue`/`NextIdleDeadline` idle 忙等。
- 交叉评审修复：`StreamCompletionNotifier::Arm()` 增加 stream device guard 并在 `cudaLaunchHostFunc` 失败时记录告警；基准驱动补回 `NF_AB_THREADS` 环境变量采集与失败路径真实耗时；`scripts/pipeline_stats.py compare` 校验 engine/format/process_exit_code 并在非 passed/配置不一致时返回非零，兼容旧 stats 中把请求 `auto` 写入 `format` 的文件；清理过期文档/旧工具命令引用与根 CMake 临时测试挂载。
- 第二轮交叉评审修复：`gpu-model-infer-module.md` 的 `pollIntervalMs` 与 Block 等待流程改为 CUDA host callback + `condition_variable` 事件驱动描述；`scripts/pipeline_stats.py run` 读取 `pipeline_benchmark.json` 记录驱动解析的实际 `format`、`engine_sha256`/`engine_size_bytes`/`engine_max_batch_size` 及 `requested_*`，`compare` 按 `engine_sha256`（旧文件回退 canonical engine path）与实际 `format` 比较并对缺失字段告警跳过；新增 `IdleDeadlineAdvancesWhenPartialBatchDueButAllContextsBusy` 回归测试（208 tests）。
- P1 修复（交叉评审第三轮）：`PreprocessOp`（`RunSingle`/`RunBatchDirect`/`RunRoiBatch`）在提交 GPU 工作前绑定 `stream.DeviceId()` 对应的设备（`ScopedDeviceGuard`），`GpuModelInferModule` 的 `Process()`/`OnIdleTimeout()` 也绑定配置的 `deviceId`，修复 `deviceId != 0` 时在错误设备上下文提交/分配的问题；错误路径（standalone 预处理提交失败、级联/独立路径丢弃批次）在释放仍被引用的源帧前先同步相关 context stream，避免在途 kernel 访问已释放缓冲；新增 `GpuModelInferModuleTest.PreprocessSubmitValidationFailureSyncsBeforeReleasingFrames` 与 `GpuModelInferCascadeTest.PreprocessSubmitValidationFailureSyncsBeforeReleasingFrames` 两个回归测试，全量单测更新为 **210 tests / 24 suites**（`.tmp/p1-fix-tests.log/.xml`），并用当前 `scripts/pipeline_stats.py` 复跑 Windows staged/fused 代表格（见 §2）。
- P2/P3 修复（交叉评审第三轮）：`GpuTilingOsdModule` 槽位保存级联属性时释放 `FrameRef`，并在槽位复用、路由移除、`DeInit` 时清理 `cascadeAttrs`，避免长生命周期槽位持有帧缓冲；`GpuModelInferModule` 的级联 `GpuRouteControlSignal` 分支在广播控制信号（本次调用唯一逻辑输出）前仍执行 `ApplyPendingSwitch`/`PollAll`/`SubmitAll`，避免控制消息洪峰饿死热切换与完成回收；`ReloadModel` 使用候选 `ModelConfig.maxBatchSize` 配置候选 `FrameBatcher`、校验引擎/静态 batch 并按组记录批大小，不再忽略传入值；新增 `GpuWave3M1ModulesTest.GpuTilingOsdCascadeSlotReleasesFrameRef`、`GpuModelInferCascadeTest.ControlSignalDoesNotStarveReloadSwitch` 与 `GpuModelInferHotSwitchTest.ReloadUsesCandidateMaxBatchSize`，全量单测更新为 **213 tests / 24 suites**（`.tmp/p2p3-tests.log/.xml`）。
- A/B 臂名统一为 `staged` / `fused`；驱动新增 `--threads N` / `NF_AB_THREADS`。
- C++ 驱动由 `nexusflow_gpu_ab_benchmark` 改名为 `nexusflow_gpu_pipeline_benchmark`（`tools/benchmarks/pipeline_benchmark.cpp`、`pipeline_benchmark_support.hpp`、`tests/GpuPipelineBenchmarkTest.cpp`），移除 Task7 evidence/nonce/ab_report 契约输出。
- 从仓库及历史移除：`scripts/validation/**`、`scripts/benchmarks/**`、旧 v0.2.0 RTSP/长稳/热插拔脚本与 C++ 基准（保留在 v0.2.0 tag）、`docs/v0.3.0/validation-plan.md`、`docs/v0.3.0/benchmark-driver.md`、`docs/v0.3.0/resume-state.md`（历史临时恢复状态文件）。
- 新增单文件 `scripts/pipeline_stats.py`（`run` / `compare`）；更新 `AGENTS.md` 去掉“同步 Stop() 可中断 / GPU 等待不可无限死等”约束；文档按方案 B 与最小闭环更新。

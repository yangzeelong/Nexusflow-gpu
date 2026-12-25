# ADR-0001：16 路 1080p 实时视觉管线稳定性修复与 GPU Tiling 架构收敛

| 字段 | 内容 |
| --- | --- |
| **编号** | ADR-0001 |
| **状态** | 已实施并验收通过（Phase 1 + Phase 2 独立测试 PASS / 独立评审 PASS） |
| **日期** | 2026-12-25 |
| **代码基线** | 分支 `feat/multi-route-16ch-realtime`（PR #2 → `main`），起始提交 `c3bfd4abc7142038f8329e152f8ffc0d4c3512b3` |
| **关联约束** | `AGENTS.md`（`NexusFlow/` 只读边界、零拷贝、不改 `MessageMeta`、ADR-0004 单消息单输出、同步 `Stop()` 可中断、指标规范） |

---

## 1. 背景与问题陈述

在 `examples/nexstream_pipeline/` 的多路实时视觉 demo 中，开启 16 路 1080p @ 30fps（目标聚合吞吐 **480 FPS**，即每批 33.3 ms 预算）共享单个 TensorRT YOLOv8n 引擎时，先后暴露出两类问题：

1. **原始问题（`c3bfd4a` 之前）**：
   - 串行 `OpenReader()` 导致启动黑屏 10+ 秒；
   - 16 路每帧各自 1080p D2H（~100 MB/批）+ 16 次 `stream.Synchronize()` 拖慢至 17 FPS；
   - `FrameCache(8)` 溢出导致持续 `frame N is not in route cache` 黑屏。
2. **基线 `c3bfd4a` 之后的深层遗留与新引入缺陷（经多 Agent 独立源码核查与实测确认）**：
   - **P0-1（CPU 100% 空转自旋）**：`NexStreamSourceModule::ProcessGpu()` 未在 `m_queueCv` 上阻塞等待，队列空时直接调用 `ReportBlockedWaitEnded()`，导致 `ModuleExecutor::RunLoop()` 跳过 idle backoff，16 个 Source 线程 100% 空转挤占解码、推理与 UI 线程。
   - **P0-2（`m_reader` 并发 UAF 与停机崩溃）**：离线同步模式（`liveDropOldFrames=false`）下，`nexstream::VideoReader::Close()` 与 `ReadFrame()` 非线程安全；主线程在 `join()` 前跨线程调用 `Close()` 触发 `0xC0000005` 空指针写崩溃与 FFmpeg `Assertion fctx->async_lock failed` (`0xC0000409`)。
   - **P0-3（异步 D2H 显存提前释放 UAF）**：`MultiDisplaySink` 循环局部变量 `GpuFrame` 在 `stream.Synchronize()` 之前析构归还 NVDEC surface。
   - **P0-4（单路故障/慢帧/EOF 拖死全盘）**：`GpuBatcherModule` 严格要求 16 路全部就绪才发射 batch，单路失败或 EOF 重建会导致其余 15 路永久黑屏或频繁溢出。
   - **P1 性能瓶颈**：
     - `MultiDisplaySink` 使用 Pageable `std::vector` 导致 `cudaMemcpyAsync` 退化为同步/staging 拷贝，且每批分配 ~39 MB 堆内存；
     - `GpuPostprocessModule` 多路默认走 CPU NMS（每批回传 3.23 MB，为 GPU NMS 的 84 倍）；
     - CUDA Runtime 默认 Primary Context 标志与 FFmpeg `AV_CUDA_USE_PRIMARY_CONTEXT` 冲突，导致 16 路全部回退 CPU 软解；
     - 52 个独立模块线程（含 16 个 `RouteTagModule` + 16 个 `GpuPreprocessModule`）带来显著调度与流竞争开销；
     - 16 路硬编码 `640×640` 压扁 16:9 画面，且 Win32 24bpp DIB 缺少 4 字节行对齐保护。

---

## 2. 架构演进决策

我们采用**两阶段渐进式演进**（方案 A → 方案 B），在严守 `NexusFlow/` 只读边界与既有测试向后兼容的前提下彻底解决问题：

### 拓扑演进对比

```text
[改造前: 52 模块线程 + 16 路软解 + 16 次 Pageable D2H + 16 次 GDI HALFTONE 软缩放]
16× Source (空转) ─► 16× RouteTag ─► 16× Preprocess ─► Batcher (死等16路)
  ─► Infer ─► Postprocess (CPU NMS 3.23MB) ─► MultiDisplaySink (16× D2H) ─► Win32 16× StretchDIBits

[改造后: 21 模块线程 + 16/16 NVDEC 硬解 + GPU 4×4 拼图 + 1 次 Pinned D2H + 1 次直贴]
16× Source (wait_for + streamId + Seek(0) + 单线程 Close)
  ─► 1× Shared Preprocess (syncInputs=false, 0.08ms/帧)
  ─► 1× Batcher (maxWaitMs=20ms 动态部分批)
  ─► 1× Infer (TensorRT dynamic batch [1..16])
  ─► 1× Postprocess (GPU NMS, 38.4KB)
  ─► 1× MultiDisplaySink (GPU ResizeBlitBgr24 4×4 拼图 → 1× 6.2MB Pinned D2H → 1× Sync)
  ─► Win32 1× SetDIBitsToDevice / StretchDIBits (4字节行对齐 + 缓存 HPEN)
```

### 备选方案与取舍

| 决策点 | 选定方案 | 放弃的备选方案 | 取舍理由 |
| --- | --- | --- | --- |
| 多路渲染合成 | **GPU 4×4 Tiling (`ResizeBlitBgr24`) + 1 次 Pinned D2H** | 保留 16 路独立 D2H + CPU 缩放 | 显存内拼图将 D2H 降至固定 6.2 MB/批（1080p），与路数解耦，且消灭 UI 线程 16 次 GDI 软缩放 |
| 单路慢/断流容错 | **`GpuBatcherModule` 可选 `maxWaitMs` 部分批发射 + Source 故障占位兜底** | 仅靠 Source 占位帧维持固定 batch=16 | 占位帧在 Windows 定时器粒度下仅 ~22 FPS，会拖慢正常 30 FPS 路并溢出 Batcher；动态部分批可让健康路保持 30.00 FPS 满速 |
| 离线解码器关闭 | **离线模式 `ReaderLoop` 退出前单线程 `Close()`，主线程 `join()` 后兜底** | 所有模式统一在 `join()` 前跨线程 `Close()` | NexStream 离线模式 `VideoReader::Close()` 与 `ReadFrame()` 非线程安全，跨线程调用实测触发 `0xC0000005` / `0xC0000409` |
| NVDEC 硬解激活 | **`main()` 入口在 CUDA 初始化前调用 `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)`** | 修改 NexStream 或 FFmpeg 源码 | 零侵入第三方库，一次性匹配 `AV_CUDA_USE_PRIMARY_CONTEXT` 标志，16/16 路立即恢复 CUDA 硬解 |

---

## 3. 具体代码修改清单

### 3.1 `NexStreamSourceModule`：消除忙等、线程安全退出、内置 `streamId` 与 `Seek(0)` 循环
- **文件**：
  - `examples/nexstream_pipeline/NexStreamSourceModule.hpp`
  - `examples/nexstream_pipeline/NexStreamSourceModule.cpp`
- **关键改动**：
  1. **有界条件变量等待（消除 100% CPU 自旋）**：`ProcessGpu()` 使用 `m_queueCv.wait_for(lock, 5ms, predicate)` 等待新帧或停止/失败事件，仅在真正阻塞超时且未停止时调用 `ReportBlockedWaitEnded()`。
  2. **离线/直播分离的安全停机**：`m_reader` 改为 `std::shared_ptr<nexstream::VideoReader>` + `m_readerMutex`。`StopAndJoinReader()` 置 `m_stopping = true` 并唤醒 `m_queueCv` / `m_stopCv`；仅 `m_liveDropOldFrames == true` 时在 `join()` 前调用 `InterruptReader()`；离线模式由 `ReaderLoop()` 退出前单线程关闭 `ownedReader->Close()`，主线程 `join()` 后兜底清理；同时配置 `openTimeoutMs = 3000`、`readTimeoutMs = 2000`。
  3. **可中断节拍与 `Seek(0)` 防死循环**：PTS 节拍与重试等待全部改用 `m_stopCv.wait_until` / `wait_for`；本地循环优先 `reader->Seek(0)`，配合 `decodedSinceReset` + `consecutiveEmptyEofs` 状态机防止 0 帧/损坏文件空转，连续 3 次 0 帧 EOF 触发 `markReaderFailed()`。
  4. **单路故障兜底与内置 `streamId`**：新增 `streamId`（移除 `RouteTagModule`）与 `fallbackPlaceholderOnFailure` 配置；推迟 `--stagger-ms` 计时至首次 `ProcessGpu()`（`m_delayClockStarted`）；`OnGpuDeInit()` 在 `join()` 后清空 `m_cache`。

### 3.2 `GpuImageOps` & CUDA Kernel：新增 GPU 双线性拼图算子
- **文件**：
  - 新增 `include/nexusflow_gpu/core/GpuImageOps.hpp`
  - 新增 `src/core/GpuImageOps.cpp`
  - 修改 `src/cuda/GpuKernels.hpp`、`src/cuda/GpuKernels.cu`、`CMakeLists.txt`
- **关键改动**：
  1. 实现 `LaunchResizeBlitBgr24` / `ResizeBlitBgr24Kernel`（16×16 线程块，双线性插值 + 边界钳制，支持任意 `srcPitch`/`dstPitch`，全异步运行在指定 `GpuStream`）。
  2. 实现 `ResizeBlitBgr24()` 与 `ClearBufferZero()`（含设备一致性校验、矩形越界与 `size_t` 乘法溢出校验），并在非 CUDA 构建或非 Device 内存时提供同语义 CPU 双线性回退路径。

### 3.3 `MultiDisplaySink` & `DisplaySink`：Pinned Host 复用、GPU Tiling 合成、RAII 防 UAF 与 DIB 对齐
- **文件**：
  - `examples/nexstream_pipeline/MultiDisplaySink.hpp`
  - `examples/nexstream_pipeline/MultiDisplaySink.cpp`
  - `examples/nexstream_pipeline/DisplaySink.cpp`
- **关键改动**：
  1. **Pinned Host 机制**：通过 `GpuBuffer::Allocate(bytes, GetDeviceId(), MemoryType::kPinnedHost)`（底层 `cudaMallocHost` / `cudaFreeHost`）分配页锁定主机内存；在多路拼图模式下 `OnGpuInit()` 一次性分配并复用 `m_gpuCanvas`（`kDevice`）与 `m_pinnedCanvas`（`kPinnedHost`），单批仅执行 1 次 `m_gpuCanvas->CopyToHost(m_pinnedCanvas->Data(), m_canvasBytes, &stream)` + 1 次 `stream.Synchronize()`；在独立路由模式下复用每路 `m_pinnedBuffers[routeId]`。
  2. **RAII `StreamSyncGuard` 根治异步 UAF**：在 `ProcessComposite()` 中将 `StreamSyncGuard` 声明于 `std::vector<BlitItem> blitted` 之后，确保任何早退（如 `CopyToHost` 失败）或异常展开均先 `stream.Synchronize()` 再销毁 `item.deviceBuffer`；正常同步后 `Dismiss()` 避免重复同步。
  3. **部分批平滑显示**：保留未更新格子的画布像素与每路缓存的画布坐标检测框/trackId，避免部分批刷新时闪烁；新增原子计数 `GetRouteFrameCounts()` / `GetTotalDisplayedFrames()` 与 `<module>.cacheMissTotal` 指标。
  4. **Win32 24bpp DIB 4 字节行对齐**：统一按 `dibStride = ((width * 3u) + 3u) & ~3u` 分配和拷贝，显式拒绝 `frame.pitch < 0`，杜绝非 4 字节对齐宽度下的画面斜切与堆越界读。

### 3.4 `GpuBatcherModule`：支持多路超时部分批发射
- **文件**：
  - `include/nexusflow_gpu/modules/GpuBatcherModule.hpp`
  - `src/modules/GpuBatcherModule.cpp`
- **关键改动**：
  1. 新增可选配置 `maxWaitMs`（默认 `0` = 保持严格全路就绪语义；`> 0` 时启用多路超时部分批发射）。
  2. 维护 `m_hasPartialWaitStart` / `m_partialWaitStart` 状态机：全路就绪立即满批发射；未满批超过 `maxWaitMs` 或收到 `GpuFlushSignal` 时按 `route` 升序打包当前所有非空路由，精准保留 `routeIds` 与 `frameIds`，并递增指标 `<module>.partialBatchesTotal`。

### 3.5 `TensorRtInferenceEngine` & `GpuPostprocessModule`：校验顺序与异常安全加固
- **文件**：
  - `src/inference/TensorRtInferenceEngine.cpp`
  - `src/modules/GpuPostprocessModule.cpp`
- **关键改动**：
  1. `TensorRtInferenceEngine::Load()` 校验静态/动态 profile `kMAX` batch 维度；`InferAsync()` 先完成 shape 一致性、`MemoryType::kDevice`、溢出校验与 `setInputShape()`，再扩容 `stagingInput`（扩容前先 `cudaStreamSynchronize`）并入队 `cudaMemcpyAsync`；输出先构造至 `localOutputs`，`enqueueV3` 成功后才赋给 `outputs`，失败路径不污染调用方。
  2. `GpuPostprocessModule::SynchronizeAndGetError()` 无论错误码是否成功均先 `stream.Synchronize()`，防止异常路径提前回收 `m_scratchPool`；packed 多路模式同步还原 `streamId` 与 `frameId`（且 `hasFrameIds` 不再强耦合 `routeIds`）。

### 3.6 `examples/nexstream_pipeline/main.cpp`：硬解激活、拓扑收敛与自动化压测 CLI
- **关键改动**：
  1. CLI 解析完成后、`RegisterBuiltinGpuModules()` / `Pipeline::Init()` 之前调用 `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` 激活 16/16 NVDEC 硬解。
  2. 删除 `RouteTagModule`，16 个 `GpuPreprocessModule` 收敛为 1 个共享 `Preprocess`（`syncInputs=false`），`Batcher` 配置 `maxWaitMs=20`，`Postprocess` 开启 `nmsBackend="gpu"`，队列深度 `16`，`FrameCache(48)`，多路源按源宽高比缩放到长边 `<= 640`（`1920×1080 → 640×360`）。
  3. GUI 侧缓存 8 色 `HPEN`/`HBRUSH`、`VK_ESCAPE` 改走 `DestroyWindow(hwnd)`、绘制前 `HasValidDib24Buffer()` 校验、单次 `SetDIBitsToDevice` / `StretchDIBits` 上屏。
  4. 新增 `--help`、`--headless`、`--duration <sec>` 与 `ParseStrictInt` 严格 CLI 解析（拒绝缺参、未知参数、非法后缀、非有限浮点数及 `route * staggerMs` 溢出），结束汇总打印 `std::fflush(stdout)`。

### 3.7 单元测试补齐
- **文件**：`tests/GpuPhase3Test.cpp`、`tests/GpuTensorRtTest.cpp`
- **新增 6 个用例**：
  - `GpuPhase3Test.GpuBatcherModule16RoutesOutOfOrderOverflowAndOrderPreservation`
  - `GpuPhase3Test.PostprocessGpuNmsRestoresPackedBatch16Identity`
  - `GpuPhase3Test.GpuBatcherModuleMultiRoutePartialBatchOnTimeout`
  - `GpuPhase3Test.GpuImageOpsResizeBlitBgr24TilesIntoCanvas`（含 2×2 非均匀双线性精度、CUDA/CPU 一致性、`1x1` 边界与越界拒绝）
  - `GpuTensorRtTest.RejectsDynamicBatchItemsWithMismatchedShapes`
  - `GpuTensorRtTest.RejectsBatchExceedingProfileMaxBatchWithoutClobberingOutputs`

---

## 4. 验证证据与实测数据

- **环境**：Windows x64 / NVIDIA GeForce RTX 4070 SUPER (12 GB) / CUDA 13.4 / TensorRT 10.14.1.48 / NexStream 0.3.0 / 片源 `third_party/test_clip_1080p.mp4` (H.264, 1920×1080, 30fps, 600 frames, 20s) + `third_party/yolov8n_dynamic.engine` (`maxBatch=16`)。
- **构建与单测**：
  - `build-trt` 与 `build` 均编译 `EXIT_CODE=0`，全量 `nexusflow_gpu_tests.exe` 均为 **47/47 PASSED（0 skipped，0 failed）**。
- **16 路 1080p Headless 压测结果**：
  - **5× 12s 连续压测**：5/5 `EXIT_CODE=0`，16/16 CUDA NVDEC 硬解，冷启动 ~352–380 ms，聚合 FPS **473.21–475.03 FPS**（均值 **474.12 FPS**，单路 29.63 FPS），`cacheMissTotal=0`，`droppedItemsTotal=0`；各阶段均值：`Preprocess` 0.08 ms、`Infer` 3.93 ms、`Postprocess` 4.16 ms、`Display (GPU Tiling + D2H)` 3.27 ms。
  - **5× 1s 快速启停**：5/5 `EXIT_CODE=0`，无崩溃无挂起。
  - **1× 42s 跨 2 轮 EOF 长跑**：`EXIT_CODE=0`，总耗时 43.08s，显示 19,842 帧（均速 **472.42 FPS**），跨 20s/40s 两次 EOF 无报错、`cacheMissTotal=0`、`droppedItemsTotal=0`。
  - **单路无效 URI 异常容错（2 路 4s）**：`EXIT_CODE=0`，正常路达 **30.00 FPS 满速**，Batcher 溢出 **0 帧**，`partialBatchesTotal=33`。
  - **独立代码评审**：Phase 1 PASS；Phase 2 首轮检出 3 P1 / 2 P2 / 4 Low 并结合测试定位的 1 P0 停机崩溃全部修复后，复核评审 **PASS**。

---

## 5. 后果与剩余边界

- **正面后果**：16 路 1080p 达到 30fps 实时处理能力、CPU 占用与线程数大幅下降、GPU 拼图使 D2H 带宽与路数解耦、异步显存生命周期与停机路径安全闭环。
- **已知边界**：
  1. 跨 EOF 时 NexStream `VideoReader::Seek(0)` 内部会重新初始化 FFmpeg CUDA 解码器，导致跨 EOF 瞬间（~0.4s）FPS 短暂波动至 ~360–415 FPS 后立刻恢复 475+ FPS，无丢帧无卡死；
  2. 真实 RTSP 直播流断连重连场景与多路 `--pose` 仍待后续专项验证与扩展。

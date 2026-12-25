# ADR-0002：跨平台 GPU OSD、双出口解耦（SDL3 / 结构化元数据）与 32/64 路实时扩展

| 字段 | 内容 |
| --- | --- |
| **编号** | ADR-0002 |
| **状态** | 已实施并验收通过（Phase 1 + Phase 2 独立测试 PASS / 独立评审 PASS） |
| **日期** | 2026-12-25 |
| **代码基线** | 分支 `main`，起始提交 `11e3238`（PR #2 合并后） |
| **关联文档** | [ADR-0001](./ADR-0001-multi-route-16ch-realtime-architecture.md)、`AGENTS.md` |

---

## 1. 背景与目标

在 ADR-0001 将 16 路 1080p 推进到 **~475 FPS（16/16 NVDEC 硬解 + GPU 4×4 拼图）** 之后，面向跨平台部署与大规模路数（32 路 / 64 路）仍存在三项核心制约：

1. **OSD 与窗口强耦合 Win32 GDI**：检测框、骨架和文字目前在 `examples/nexstream_pipeline/main.cpp` 的 `WM_PAINT` 中用 GDI 绘制，无法跨平台到 Linux/Jetson，且无法直接输出带框的成品帧用于无头推流/录像。
2. **单一显示出口无法兼顾“无损原图+元数据”下游**：外部业务系统（WebRTC 前端叠框、Qt/Electron 客户端、二次 ReID/取证）需要不被 OSD 像素污染的原图与结构化检测/跟踪结果。
3. **32/64 路扩展受限**：
   - `GpuBatcherModule` 当前要求 `batchSize == routeCount`，且 `main.cpp` 硬限制 `routes <= 16`；
   - 64 路下若每路缓存 48 帧且全部塞入单张 1080p 画布，既会显著膨胀显存，也会让每格仅剩 `240×135` 无法观看；
   - 单卡 RTX 4070 SUPER 仅 1 个 NVDEC 引擎（1080p 硬解上限约 600–850 FPS），32/64 路需通过子码流（如 720p）与 NexStream 0.4.0 解码侧输出跳帧（`skipInterval`）协同调度。

---

## 2. 架构决策

### 2.1 跨平台 GPU OSD（下沉至 `Nexusflow::gpu` 核心库）

- 新增 `include/nexusflow_gpu/core/GpuOsd.hpp`、`src/core/GpuOsd.cpp` 及 CUDA Kernel（`src/cuda/GpuKernels.cu`）：
  - **字形图集抽象（`OsdGlyphAtlas`）**：单通道 alpha 位图图集 + Unicode 码点查找表（`uint32_t -> OsdGlyphMetric`）。
    - 一期零外部依赖内置 `8×16` ASCII 完整字模（`OsdGlyphAtlas::CreateBuiltinAscii()`）；
    - 二期接入中文仅需新增 FreeType 字形提供器填充同一套图集接口，**CUDA 贴字 Kernel 与 `GpuOsdRenderer` 零改动**。
  - **纯 CUDA 批量绘制算子**（附 `NF_GPU_HAS_CUDA=0` 同语义 CPU 回退）：
    - `LaunchDrawOsdRects`：批量绘制边框矩形与半透明标签底框；
    - `LaunchDrawOsdLines`：批量绘制网格分隔线与 Pose 骨架连线；
    - `LaunchDrawOsdGlyphs`：批量查表 alpha 混合贴字。
  - `GpuOsdRenderer` 持有预上传的 GPU 图集与复用命令 staging buffer，单批在指定 `GpuStream` 上异步绘制全部 OSD（1080p 画布数百目标耗时 `< 0.1 ms`）。

### 2.2 双出口解耦（模式 2.1 GPU OSD + SDL3 与模式 2.2 无损原图 + 元数据）

利用 NexusFlow 零拷贝广播，`Postprocess` 下游支持按 `--output-mode <osd|raw|both>` 灵活挂载：

```text
[Sources (N 路, NexStream skipInterval)]
  ─► [Shared Preprocess (每 16 路分组 1 个)]
  ─► [GpuBatcher (解耦 routeCount 与 maxBatchSize，轮转满批/超时部分批)]
  ─► [GpuInfer (TensorRT batch <= 16)]
  ─► [GpuPostprocess (GPU NMS)]
        │ (零拷贝广播)
        ├──► 【模式 2.1】MultiDisplaySink (GPU 拼图当前可见页 + GpuOsdRenderer → 1× Pinned D2H)
        │        └─► SdlDisplayWindow (SDL3 跨平台轻量贴图 + 翻页/焦点交互) / Headless
        └──► 【模式 2.2】StructuredOutputSink (零拷贝原图 GpuFrame + ByteTrack 元数据回调)
                 └─► 可选 --meta-jsonl / --meta-udp 调试导出
```

- **SDL3 轻量跨平台显示**：`examples/CMakeLists.txt` 通过 `find_package(SDL3 CONFIG QUIET)` 可选启用（支持 `-DSDL3_DIR=...`）；仅使用 `SDL_CreateTexture(SDL_PIXELFORMAT_BGR24, SDL_TEXTUREACCESS_STREAMING)` + `SDL_UpdateTexture` + `SDL_RenderTexture` 贴图成品画布，彻底剥离 Win32 GDI OSD 绘制代码；未检测到 SDL3 时仍可干净编译 Headless 模式。

### 2.3 32 / 64 路扩展设计

1. **`GpuBatcherModule` 解耦 `routeCount` 与 `maxBatchSize`**：
   - 允许 `routeCount > maxBatchSize`（如 32/64 路共享 `batch=16` TensorRT 引擎）。
   - 维护轮转游标 `m_roundRobinCursor`：每次最多采集 `min(routeCount, maxBatchSize)` 条非空路由（当非空路由数 `>= maxBatchSize` 立即满批发射；未满但超过 `maxWaitMs` 时发射当前非空子集）。
   - `routeCount <= maxBatchSize` 且 `maxWaitMs == 0` 保持 100% 向后兼容。
2. **解码侧输出跳帧（`skipInterval`）与浅环缓存**：
   - `NexStreamSourceModule` 透传 `skipInterval`（默认 `1`）至 NexStream 0.4.0 `VideoReaderConfig::skipInterval`，在解码完成后、`VideoConverter`（NPP 色彩转换/缩放）之前直接丢弃被跳过帧并释放 surface，同时保持 H.264/HEVC 参考链不花屏，降低转换与全链路推理负载。
   - 多路 `routes > 16` 时采用更浅的每路 `FrameCache`（如 `16` 帧）控制总显存占用，并按每 16 路分组配置 `GpuPreprocessModule` 避免 64 条边挤爆单个模块输入轮询。
3. **分页 / 焦点视图（O(1) 显示开销）**：
   - `MultiDisplaySink` 支持 `pageSize`（默认 `16`，即 4×4）与线程安全翻页/单路焦点切换（`NextPage()` / `PrevPage()` / `SetFocusedRoute(int)`）。
   - 后台 32/64 路全速推理与跟踪，GPU 拼图与 GPU OSD **仅渲染当前可见页（≤16 格）或焦点单路**，显示与 D2H 带宽恒定为单张 1080p 画布（6.2 MB）。

---

## 3. 分阶段实施计划

- **阶段 1（GPU OSD + 双出口 + SDL3 轻量显示）**：
  1. 实现 `GpuOsd`（`OsdGlyphAtlas` + CUDA 矩形/线段/贴字 Kernel + CPU 回退）与单元测试；
  2. 实现 `StructuredOutputSink`（C++ 零拷贝回调 + 可选 JSONL/UDP 元数据导出）；
  3. `MultiDisplaySink` 接入 `GpuOsdRenderer` 产出带 OSD 成品画布；
  4. 新增 `SdlDisplayWindow`（SDL3）替换 Win32 GDI OSD，支持 `--output-mode <osd|raw|both>`，完成构建、单测、Headless 实测与独立代码评审。
- **阶段 2（32 / 64 路扩展与压测）**：
  1. `GpuBatcherModule` 支持 `routeCount > maxBatchSize` 轮转分批 + 单元测试；
  2. `NexStreamSourceModule` 集成 NexStream 0.4.0 `skipInterval`；`MultiDisplaySink` 增加分页/焦点视图 + SDL3 翻页/点击交互；
  3. `main.cpp` 放开 `--routes` 至 64、分组共享 `Preprocess`、浅环缓存，完成 32 路 / 64 路实测压测与独立代码评审。

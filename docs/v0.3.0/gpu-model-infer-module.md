# GpuModelInferModule（Task 3/4 实现说明）

`GpuModelInferModule` 直接继承 `nexusflow::Module`，在单一 worker 线程内完成：接收 `GpuFrame`、`FrameBatcher` 累积、`PreprocessOp`、向 N 个 `InferContext` 提交 batch、事件驱动等待/收割完成（CUDA host callback 唤醒）、`PostprocessOp` 解码与结果发射。一个 `ModelGroup` 内只加载一份 `ModelEngine` 权重，N 个 `InferContext` 各自拥有独立 stream、IO 缓冲、内存池与完成事件。`standalone` 保持 Task 3/4 单级行为；`primary`/`secondary` 复用同一组引擎与调度资源完成 Task 5 级联。

## 1. 配置键

| 键 | 默认值 | 说明 |
|---|---|---|
| `backend` | `"tensorrt"` | `ModelEngineConfig.backend`（测试可用 `"mock"`） |
| `modelPath` | `""` | 模型路径，`Init` 时必填 |
| `modelVersion` | `""` | 只作为结果/日志/身份标签，不参与排序或过滤 |
| `deviceId` | `0` | 设备号；reload 不允许更换 device |
| `backendOption.<name>` | — | 字符串参数，写入 `backendOptions` |
| `maxBatchSize` | `4` | 引擎与 `FrameBatcher` 的 batch 上限 |
| `numContexts` | `1` | 每组的并发 `InferContext` 数量 |
| `maxBufferedFramesPerCamera` | `0` | 0 表示取 `maxBatchSize` |
| `bufferPolicy` | `"dropOldest"` | `dropOldest` 或 `block` |
| `blockWaitTimeoutMs` | `1000` | Block 模式下从首次 `kFull` 起算的超时上限 |
| `maxBatchWaitMs` | `5` | 未满 batch 的最长等待；0 表示不按时间触发 partial flush |
| `pollIntervalMs` | `1` | 非阻塞完成轮询周期；Block/级联等待由 CUDA host callback + `condition_variable`（`StreamCompletionNotifier`）事件驱动唤醒，`pollIntervalMs` 仅作为回调未触发/不可用时的回退超时粒度 |
| `idleWakeMs` | `10` | 健康空闲时最长 idle 唤醒间隔（保证 reload 能被观察到） |
| `reloadSwitchTimeoutMs` | `5000` | loader 等待 worker claim/完成切换的上限 |
| `targetWidth`/`targetHeight` | `640`/`640` | 预处理目标尺寸 |
| `swapRB`/`scale`/`meanR/G/B`/`stdR/G/B`/`outputName` | `false`/`1/255`/0/1/`"input"` | `PreprocessConfig` |
| `postprocessKind` | `"detection"` | `detection`、`pose`、`classification` |
| `format`/`scoreThreshold`/`nmsIouThreshold`/`maxDetections`/`nmsBackend` | `"xyxy6"`/`0.25`/`0.45`/`100`/`"cpu"` | `PostprocessConfig` |
| `cascadeRole` | `"standalone"` | `standalone`、`primary`、`secondary`；`primary` 只允许 `postprocessKind=detection` |
| `maxPendingCascadeBatches` | `4` | 二级批次聚合槽位上限，必须 `>= 1`；只增加 worker 内簿记，不新增线程/队列 |

`Init`/`ReloadModel` 校验引擎成功加载、`MaxBatchSize() >= maxBatchSize`、**恰好一个输入与一个输出**（多个输出明确拒绝；`PostprocessOp` 保持单 tensor 输入）、N 个 context 全部创建成功。失败时按 context→event→engine 顺序销毁候选。

## 2. 输入、输出与身份

- `standalone`/`primary` 输入 payload 为 `GpuFrame`；`cameraId` 取 `frame.EffectiveStamp().key.sourceId`（保留 `ResolveFrameStamp` 的 legacy fallback）。**`cameraId == 0` 是合法唯一 ID，不拒绝**；只有无效 `GpuFrame`、错误 payload 类型才计入 `framesDroppedInvalidTotal`。`secondary` 只接 `DetectBatchResult`，由每条结果的 `frameRef` 恢复临时 `GpuFrame`，不新增原帧输入边，也不使用 `FrameBatcher` 的丢旧帧策略。
- 每帧只保留一个待接收帧 `pendingFrame`；`FrameBatcher` 是唯一累积队列（无新 SPSC/GPU 接收队列）。
- 完成按 worker 观察到 postprocess 完成的顺序入单一 FIFO 发射；无全局重排、无 ReorderBuffer、无 epoch/lease/双 bank。输出携带 `cameraId`、`modelVersion`、`transform`（检测/姿态）以及保留的 `frameId`/`streamId`/`stamp`/`frameRef`。
- `standalone` 的 `postprocessKind` 决定输出 payload：`DetectBatchResult`、`PoseBatchResult` 或 `ClassifyBatchResult`（均为 vector alias）；`primary` 固定输出 `DetectBatchResult`；`secondary` 固定输出最终 `DetectionAttrBatch`。每次 `Process()` / `OnIdleTimeout()` 至多一次 `Broadcast`，即 ADR-0004 的一条逻辑输出；一个 batch 结果在一个 Message 内。

### 2.1 坐标回映与 metadata 扩展

`CoordTransform` 移到 `include/nexusflow_gpu/types/CoordTransform.hpp`，字段/布局不变，新增：

```cpp
void MapBoxToSource(float& x1, float& y1, float& x2, float& y2) const; // src = dst * scale
void MapPointToSource(float& x, float& y) const;                        // 无 clamp
```

`PostprocessTypes.hpp` 仅向三个结果结构尾部追加字段：

- `DetectResult` / `PoseResult`：`cameraId`、`modelVersion`、`CoordTransform transform`；
- `ClassifyResult`：`cameraId`、`modelVersion`（无 transform 字段）。

**只有本模块**在 `TryComplete` 之后对检测框、姿态框与关键点执行全帧 stretch 回映（`src = dst * scale`，不 clamp），并保留原始 `frameRef/stamp/streamId`；既有 staged 链的坐标行为不变。

## 3. 状态机

### 3.1 组与 slot

- 模块状态：`Uninitialized` → `Running` → `TerminalError`。`TerminalError` 跨 `Stop()`→`Start()` 保持，只有 `DeInit()` + `Init()` 才能重建。
- 组状态：`active`（接收新帧、提交、发射）与至多一个 `draining`（不再接收新帧，只 force-flush 其已累积帧并完成/发射旧结果）。任何时刻最多一个 active 组和一个 draining 组。
- 每个 `ContextSlot`：`Idle` → `InferPending`（持有 preprocess tensor、源帧与推理输出引用）→ `PostPending`（持有 `PostprocessJob`）→ `Idle`；完成结果进入 `completed` FIFO，slot 可立即复用，但结果按每次调用至多一条发射。
- 轮询只用非阻塞 `InferContext::Status()` / `PostprocessJob::Status()` / `TryComplete()`；`InferContext::Wait()` 与阻塞完成只在 `DeInit` 清理路径使用。候选切换顺序为 active slots 升序、draining slots 升序，同一轮内按该顺序入 FIFO。

### 3.2 正常 `Process()`

1. 处理 deferred error；若已 terminal，消费并释放输入、计数丢弃后返回（不阻塞上游）。
2. 若存在 `pendingSwitch`，在接收当前消息 **之前** 执行切换；此前已接收的帧全部留在旧组。
3. 轮询 active/draining，尝试提交 full batch / 到期 partial / draining force-flush。
4. 若 completed FIFO 非空且本次尚未发射，弹出一条并 `Broadcast`（唯一输出）。
5. 校验并保存当前帧到 `pendingFrame`。
6. `dropOldest`：直接 `FrameBatcher::Push`，`kDroppedOldestAccepted` 计入 `framesDroppedOldestTotal`；`block`：进入等待循环。
7. 接受后尝试提交，再尝试发射（仍受单输出保护），检查 draining 释放条件。

### 3.3 Block 模式（无新线程/队列）

1. 首次 `Push` 返回 `kFull` 时记录 `blockDeadline = now + blockWaitTimeoutMs`（只设一次）。
2. 循环：非阻塞轮询 active/draining → `SubmitAll`（提交 full/到期 partial）→ 允许时发射一条已就绪结果 → 重试 `Push` → 若仍满且到达 deadline 则超时；否则在 `StreamCompletionNotifier` 上等待：每次提交后在 stream 尾部挂 CUDA host callback，完成时递增 generation 并通过 `condition_variable` 立即唤醒，等待上限 `wake = min(now + pollIntervalMs, pendingDeadline)`，`pollIntervalMs` 只作为回调未触发/不可用时的回退超时粒度。
3. 正在阻塞的 `Process` 不返回，worker 不再拉取后续消息；上游边队列填满后由已有 `kBlock` 策略向上游传播背压。
4. 正常 Block 模式不丢帧：pending 帧只通过 `Push` 成功进入 batcher，或显式超时/错误计数路径离开；batcher/slot/completed 中的帧不被丢弃。
5. 超时是**显式软错误并进入 terminal**：`blockWaitTimeoutsTotal++`，pending 帧计入 `framesDroppedOnBlockTimeoutTotal`；其余保留帧在错误清理时计入 `framesDroppedAfterErrorTotal`。已在本调用真正发射输出时，错误延迟到下一次 `Process`/`OnIdleTimeout` 抛出（`GetNextIdleDeadline` 返回 now 立即触发）；否则本调用直接抛出，由框架写入 `PipelineSnapshot::code=FAILURE`/`msg` 并触发 `OnError`。若输出已 staged 后直接 throw 会被 `Module` 清除 staged 输出，因此采用 deferred 机制。下一次调用交付失败前若运行被 Stop 终止，该错误只在日志/指标中记录（限制见 §6）。
6. `OnIdleTimeout()` 永不阻塞：只做 deferred error、切换、轮询、full/到期 partial/draining 提交、至多一次发射与 draining 释放；不 `Push`、不等待、不调用 `Wait`。`GetNextIdleDeadline()` 在 deferred error/pending switch 存在时返回 now，否则返回最早到期时间（bounded by `idleWakeMs`）。

### 3.4 失败与恢复

- 硬错误触发：推理事件 `Status()==kError`/`IsFailed()`、`InferContext::Submit != SUCCESS`、preprocess 异常或无效 tensor、postprocess Submit 异常、postprocess 事件 `kError`、`TryComplete` 异常、输出个数不为 1、结果 kind/数量不匹配、dropOldest 模式意外 `kFull`、不变量破坏。
- 任一 active 或 **draining 旧组**硬错误都会使整个模块进入 `TerminalError`：停止所有提交/预处理/后处理；立即丢弃已完成 FIFO 与未提交 batcher 帧并释放 `FrameRef`（计入 `framesDroppedAfterErrorTotal`）；在飞 GPU job 保留其 tensor 引用直到观察到完成或 `DeInit` 等待后释放。错误写入日志、指标（`instanceErrorsTotal`、`errorsTotal`）与异常（deferred 规则同上）。
- `TerminalError` 下模块继续消费并立即丢弃后续输入、释放 `FrameRef`，避免 `kBlock` 上游死锁；不静默重用失败 context/group，`ReloadModel` 返回 `kInvalidState`。必须 Stop + `DeInit` + `Init`（或新实例）才能恢复，无自动重试/自愈。

## 4. ReloadModel（运行期热切换）

```cpp
enum class ReloadStatus { kOk, kBusy, kLoadFailed, kTimeout, kInvalidState, kError };
ReloadStatus ReloadModel(const ModelEngineConfig& cfg, std::string* errorMessage = nullptr);
```

1. 锁下检查：非 Running/DeInit 中 → `kInvalidState`；已有 reload 进行中或存在 draining 组 → 立即 `kBusy`（不加载、不等待）。置 `reloadInProgress`，解锁。
2. 锁外加载新 `ModelEngine`、校验 spec（含恰好一个输出）、创建 N 个 `InferContext` 与独立 `FrameBatcher`/事件。期间旧 active 继续接收并处理帧。
3. 加载/校验失败：锁外销毁候选（contexts 先于 engine），清 `reloadInProgress`；`kLoadFailed`，旧组完全不中断、不丢帧、非 terminal。
4. 锁下发布 `pendingSwitch`；等待条件使用谓词 `switchAcked || timeout || abortReload || deinitRequested`。`DeInit` 设置 `abortReload` 并 notify 后，loader 立即撤回未 claim 的候选并清 `reloadInProgress`，**不死等 `reloadSwitchTimeoutMs`**；若 worker 已 claim，则 loader 按 ack 协议等待结果。
5. `kTimeout`（未 claim）时撤回并销毁候选，旧组继续；**不静默丢弃旧帧**。
6. worker 在 `Process` 取消息前 / `OnIdleTimeout` 轮询前执行切换：取走候选→将旧 active 的全部保留帧（含未满 batch、已提交 job、已完成结果）移到 `draining`→安装新 active→立即对 draining 做 `TakeBatch(true)` force-flush 并提交到空闲旧 context（不等 batch 满或 `maxBatchWaitMs`）→ack。新帧走新 active 的 context（旧 context 满时旧剩余帧继续留在 draining batcher，待旧 context 空闲时提交），无需等旧组全部完成；旧结果版本仍为旧组 `modelVersion`。
7. 旧组仅在 batcher 空、所有旧 slot 空闲、且 `completed` 中无旧组结果（即旧帧全部已发射并释放）后销毁，顺序为 contexts/events/jobs 先于 engine。之后才允许下一次 reload。
8. 级联模式下，属于旧组的待聚合或待发射二级批次同样视为旧组保留工作，未清空前不释放旧组，下一次 reload 返回 `kBusy`；新接收的二级批次绑定当时 active 组。
9. 切换已安装但 force-flush 发生硬错误时无法回滚：模块 terminal，ack `kError`，旧帧显式计数丢弃；不会静默复用。

无 epoch、无跨帧重排、无 lease/双 bank 流水线、无后台销毁线程。`modelVersion` 只用于身份/日志/结果字段。

## 5. Stop / DeInit 限制（Option B）

- 不修改 `NexusFlow/`。`Pipeline::Stop()` 只停止 intake、关闭边队列、等待 worker 退出；模块没有 Stop 回调。**Stop 不等待 GPU 在飞任务，也不释放模块内 GPU 资源；不得声称 Stop 等待 GPU。**
- 若 `Stop()` 时 worker 处于 Block 等待，Stop 会等待该 `Process()` 返回：最多等待从首次 `kFull` 起算的剩余 `blockWaitTimeoutMs`（加少量轮询/处理时间），然后因接受帧、超时或硬错误返回。Stop 不能提前唤醒等待。
- 所有 GPU 在飞任务等待/释放、完成 FIFO/未提交帧清理发生在 `DeInit()`（consumer/worker 已停止后）：先 abort 并发 reload、等 loader 退出；对每个槽等待/清理推理与后处理（异常记录后继续）；释放全部 `FrameRef`；最后按 contexts→events→engine 销毁组。
- Stop 丢弃的帧在 `DeInit()` 统一计入 `framesDroppedOnStopTotal`，与 `framesDroppedOldestTotal`、`framesDroppedAfterErrorTotal`、`framesDroppedOnBlockTimeoutTotal` 分开。按方案 B：`Pipeline::Stop()` 只停止 worker，**不等 GPU 在途完成**；`DeInit()` 会等待 active/draining 组的在途推理/后处理完成再释放，因此 GPU 模块安全关闭路径为 `Stop → DeInit`，**不承诺 `Stop → Start` 复用引擎**（可能仍有在途 GPU 工作）。terminal 状态跨 Stop/Start 保持（框架语义）。
- Deferred error 限制：若在输出已 staged 后发生错误则延迟到下一次调用抛出；若运行在此之前被 Stop 终止，错误不会进入 pipeline snapshot，只在日志/指标中记录。调用方不能依赖 Stop 触发该异常。

## 6. 指标与测试

模块前缀指标：`batchesSubmittedTotal`、`batchesCompletedTotal`、`batchesEmittedTotal`、`partialBatchesSubmittedTotal`、`framesSubmittedTotal`、`framesEmittedTotal`、`framesDroppedOldestTotal`、`framesDroppedInvalidTotal`、`framesDroppedOnBlockTimeoutTotal`、`framesDroppedAfterErrorTotal`、`framesDroppedOnStopTotal`、`blockWaitTimeoutsTotal`、`instanceErrorsTotal`、`errorsTotal`、`reloadAttemptsTotal`、`reloadSuccessTotal`、`reloadBusyTotal`、`reloadLoadFailuresTotal`、`reloadTimeoutsTotal`、`reloadSwitchFailuresTotal`；级联扩展 `cascadeBatchesAcceptedTotal`、`cascadeBatchesEmittedTotal`、`cascadeBatchesDroppedInvalidTotal`、`cascadeBatchesDroppedAfterErrorTotal`、`cascadeBatchesDroppedOnStopTotal`、`cascadeRoisSkippedInvalidTotal`、`cascadeChunksSubmittedTotal`、`cascadeRoisSubmittedTotal`、`cascadeChunksCompletedTotal`；样本 `blockWaitMs`；gauge `batchesInFlight`、`batchesCompletedPending`、`framesBuffered`、`cascadeBatchesPending`。

测试文件：`tests/GpuModelInferModuleTest.cpp`、`tests/GpuModelInferHotSwitchTest.cpp`、`tests/GpuModelInferCascadeTest.cpp`、`tests/GpuPipelineBenchmarkTest.cpp`（通过 `GetTestActiveCompletionEvent`/`GetTestGroupCounts` 在锁下复制观察 active/draining 组与事件，用 mock `SetTestStatusOverride` 制造 pending/error，不借出内部 group 指针）。A/B 资产清单与基准用法见 `tools/model_export/README.md`、`tools/benchmarks/README.md`、`scripts/pipeline_stats.py`；未实际运行基准前不填写任何性能数字。

Pose 独立测试见 `tests/GpuPosePostprocessTest.cpp`。动态 Pose golden 使用 `third_party/yolov8n-pose_dynamic.engine`（或 `NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE`），静态 Pose 对照使用 `third_party/yolov8n-pose.engine`（或 `NF_GPU_TENSORRT_POSE_STATIC_ENGINE`）；通用 `NF_GPU_TENSORRT_ENGINE` 不得当作 Pose 引擎。测试图像优先 `NF_GPU_TENSORRT_POSE_TEST_IMAGE`，未设置时回退 `third_party/bus_640x640.rgb`；缺少 GPU、引擎或图像时对应测试跳过。导出命令、资产约定和环境变量见 `tools/model_export/README.md` 第 4 节。

## 7. 级联模式（Task 5）

### 7.1 一级与二级

- 一级只接收 `GpuFrame`，`cascadeRole=primary` 配置校验要求检测后处理，输出 `DetectBatchResult`。一条 `DetectResult` 对应一个原帧，不改变旧的单级输出字段。
- 二级只接收 `DetectBatchResult`。对每条结果校验 `frameRef` 非空、`FrameRecord::IsValid()`、尺寸/格式/步长/缓冲足够，并验证结果携带的 `FrameStamp`/`frameId` 与 `FrameRef::stamp` 一致；`streamId` 可作为路由 ID，不强制等于 `sourceId`。缺失、失效或身份矛盾均触发整批硬错误并进入 terminal，不广播部分结果。
- 每个一级检测框先按源帧尺寸裁剪；非有限坐标、`x2<=x1`/`y2<=y1`、或裁剪取整后无面积时跳过该 ROI，保留一级检测并令该 `DetectionAttr` 的 `hasSecondary=false`、`kind=kNone`，同时记录告警和 `cascadeRoisSkippedInvalidTotal`。有效 ROI 以半开整数矩形交给 GPU 预处理，结果以 `CoordTransform` 只映射一次到源帧坐标。
- 有检测的帧按每个检测输出一条 `DetectionAttr`；零检测帧保留一条 `hasPrimary=false` 标记。二级成功但返回空分类/姿态/子检测数组时仍保留 `hasPrimary=true`、`hasSecondary=true`，数组为空。`subDetections` 是源帧坐标子检测结果；`poses` 是源帧坐标姿态；分类保留 `classId`/`score`/`classScores`，所有结果带一级/二级模型版本和 ROI 变换。

### 7.2 分块、聚合与背压

- 一个二级一级批次的全部有效 ROI 按 `maxBatchSize` 切 chunk，可分布到该组多个 `InferContext` 并乱序完成；每个 `InferenceJob` 记录所属 `CascadeBatch` 序号和属性下标，完成后回写对应结果。只有该批所有 chunk 完成才置 ready。
- 输出严格按一级批次接收顺序；每次 `Process`/`OnIdleTimeout` 至多一条逻辑输出。零有效 ROI 不调用 `RunRoiBatch`、不占用 stream/pool/event，直接标记批次 ready，但仍发射一条结果（可为空）。
- 待聚合批次达到 `maxPendingCascadeBatches` 时，`Process` 只在有界循环中轮询、提交剩余 chunk、尝试发射并等待，不丢弃输入。等待超时进入 terminal；`OnIdleTimeout` 永不阻塞。次要输入不进入 `FrameBatcher`，也不套用其 `dropOldest`/`block` 策略。
- 级联输入批次在接收时绑定 active `ModelGroup`；热切换后旧组的待聚合、在飞和待发射结果均阻止释放，旧组未清空前再次 `ReloadModel` 返回 `kBusy`。`GpuRouteControlSignal` 在两级都原样转发，不产生额外数据输出。

### 7.3 外部 sink

外部 sink 只分派 `DetectionAttrBatch`。`GpuStructuredOutputModule` 在 `StructuredFrameResult` 中保留完整 `detectionAttrs`（`cascade=true`）；JSONL 的 `attrs` 包含原帧身份、`primaryIndex`（对应 `DetectionAttr::detectionIndex`）、版本、`classScores`、姿态 keypoints、子检测和 `transform`。旧检测/姿态/分类/控制 sink 对内部 `DetectBatchResult`、原始 Pose/Classify 结果及未知类型告警并丢弃，不输出中间载荷。同类型多消费者须使用独立 sink 实例或显式业务标签，不按 `messageId`/`sourceName` 路由，不跨独立 pipeline 共享 sink 实例。

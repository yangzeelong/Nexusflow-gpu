# v0.3.0 级联（Task 5）

状态：基础类型、GPU ROI 预处理、`GpuModelInferModule` 的一级/二级编排、分块聚合、热切换归属和核心 sink 分派均已实现。2026-12-28 在固定 `build/` 的 CUDA 13.4 + TensorRT 10.14.1.48 Release 构建中首次验证；当前最新全量 XML（`.tmp/p1-fix-tests.xml`，2026-12-29）中 `GpuModelInferCascadeTest` 16 项、`GpuCascadeSinkTest` 8 项、`GpuCascadeTypesTest` 6 项均通过（P1 修复后 `GpuModelInferCascadeTest` 由 15 项增至 16 项）。完整结果见 `docs/v0.3.0/test-report.md` 与 `.tmp/p1-fix-tests.xml`。

## 1. 约束与命名

- 外部名称保持 `GpuModelInferModule`、`FrameBatcher`、`ModelEngine`、`InferContext`、`CoordTransform`、`DetectResult`/`DetectBatchResult`、`PoseResult`/`PoseBatchResult`、`ClassifyResult`/`ClassifyBatchResult`、`DetectionAttr`/`DetectionAttrBatch`。
- `DetectBatchResult`、`PoseBatchResult`、`ClassifyBatchResult`、`DetectionAttrBatch` 都是精确的 `std::vector` 别名，不新增批次包装类。
- 一级只做检测并输出 `DetectBatchResult`；二级只接 `DetectBatchResult`，由每条 `DetectResult::frameRef` 恢复 `GpuFrame`，以 GPU ROI 预处理运行分类、姿态或子检测，不增加第二条原帧边。外部 sink 只接最终 `DetectionAttrBatch`，由 C++ 载荷类型分派；旧 sink 需显式增加新载荷分支并对未知类型告警。
- 同一类型多实例不依赖 `messageId`/`sourceName` 区分，不跨独立 Pipeline 共用 sink 实例；须用独立 sink 或显式业务标签。旧 `GpuRouteControlSignal` 语义必须兼容。
- 不使用 `Embedding`，不新增 epoch、`ReorderBuffer`、lease 或消息队列；使用 `GpuModelInferModule` 的 1 条模块执行线程、现有 `FrameBatcher` 与现有同步机制。

## 2. `DetectionAttr` 与最终结果

`include/nexusflow_gpu/ops/CascadeTypes.hpp` 定义：

- `DetectionAttrKind`：`kNone`、`kClassification`、`kPose`、`kSubDetection`。
- `DetectionAttr`：原帧身份（`frameId`、`cameraId`、`streamId`、`FrameStamp`、`FrameRef`），一级版本与检测（`primaryModelVersion`、`hasPrimary`、`detectionIndex`、`Detection primary`），至多一个 ROI 的二级结果（`hasSecondary`、`kind`、`classId`、`score`、`classScores`、`poses`、`subDetections`、`secondaryModelVersion`），以及 ROI→原帧的 `CoordTransform transform`。`ReleaseImageRef()` 只释放图像引用。
- `using DetectionAttrBatch = std::vector<DetectionAttr>;`

结果顺序固定为一级帧顺序、帧内一级检测顺序。零检测帧用一条 `hasPrimary=false` 的标记元素保留帧身份与版本信息；有检测的帧对每个一级检测输出一条 `DetectionAttr`。二级成功但没有分类/姿态/子检测对象时保留该一级检测并设置 `hasSecondary=true`，对应结果数组为空。帧身份字段只在 `FrameRef` 与轻量 `FrameStamp` 之间传播，不从帧号推算缺失身份。

## 3. `CoordTransform`

`CoordTransform` 在原有缩放字段后追加 `offsetX`/`offsetY`，默认均为 0，兼容全帧旧调用。`MapBoxToSource` 与 `MapPointToSource` 对输入结果坐标执行：

```text
src = offset + dst * scale
```

映射不做 clamp；模型结果空间仅应用一次变换。ROI 的 `srcWidth/srcHeight` 是完整原帧尺寸，`scaleX/scaleY` 是 ROI 到目标尺寸的缩放比，偏移是裁剪左上角。

## 4. GPU ROI 预处理

`PreprocessOp::RunRoiBatch(frames, crops, outputPool, stream)`：

- `RoiCrop{frameIndex, x, y, width, height}` 是原帧像素坐标的半开矩形，由调用方裁剪并转换检测框；算子拒绝越界或非正矩形，不隐式取整/裁剪。
- 输出是一个打包的 `[R, 3, targetHeight, targetWidth]` FP32 NCHW tensor；`transforms` 与 crops 一一对应，按上述 ROI 语义填写。张量沿用预处理器的身份字段规则（取首个引用帧），每个 ROI 的精确几何以对应 transform 为准。
- 非空调用复用 `RunBatchDirect` 的最近邻采样、通道交换和归一化语义，不产生逐 ROI 中间 tensor。CUDA 且引用帧/输出均为设备内存时在调用方 stream 上逐个 ROI 直接写入打包切片；host fallback 每个被引用帧只读取一次，再一次性上传打包结果。输入就绪事件在 stream 上等待，只等待被引用的帧；算子不记录完成事件。
- `crops.empty()` 在访问帧、pool、stream 或就绪事件之前立即返回空 `PreprocessOutput`，因此 0 ROI 不提交 GPU 工作。非空调用的校验发生在分配输出缓冲之前。

全帧 `RunSingle`/`RunBatchDirect` 保持原有接口、输出布局与零偏移行为；CUDA 全帧路径与 ROI 路径共用同一预处理 kernel。

## 5. 模块编排与配置

`GpuModelInferModule` 不新增模块名或公共类，只增加两个配置键：

- `cascadeRole = standalone | primary | secondary`，默认 `standalone`。`primary` 强制 `postprocessKind=detection`；`secondary` 的输出类型由 `postprocessKind` 决定：`detection` 生成子检测，`classification` 生成分类，`pose` 生成姿态。
- `maxPendingCascadeBatches`，默认 `4`，必须 `>= 1`。它限制二级模块内待聚合的一级批次数量，只增加 worker 内的状态簿记，不新增线程、SPSC 或 GPU 接收队列。

`standalone` 的输入、输出和旧行为不变。`primary` 只接收 `GpuFrame`，仍复用现有全帧预处理/分块推理/后处理链路，但只输出 `DetectBatchResult`。`secondary` 只接收 `DetectBatchResult`；它不是 `FrameBatcher` 的帧消费者，也不套用丢旧帧策略。

二级接收时把批次绑定到当前 active `ModelGroup`，批次内所有分块只使用该组的引擎/上下文/后处理配置。每个一级 `DetectResult` 恢复一个临时 `GpuFrame`，校验：

- 每条结果必须有有效 `FrameRef`；`FrameRef` 的 `FrameStamp` 必须与结果携带的帧身份一致，`frameId` 不得与引用记录矛盾。缺失、失效或矛盾均为整批硬错误，模块进入 `TerminalError`，不广播部分结果。
- 单个检测框坐标非有限、`x2 <= x1`/`y2 <= y1`，或按源帧尺寸裁剪取整后无有效面积时，不提交该 ROI；对应一级 `Detection` 仍保留在输出中，`hasSecondary=false`、`kind=kNone`，并累计 `cascadeRoisSkippedInvalidTotal`、记录告警。非空有效 ROI 使用裁剪后的整数半开矩形。
- 零检测帧保留一条 `hasPrimary=false` 标记。`0` 个有效 ROI 或 `0` 个检测时完全不调用 `RunRoiBatch`、不申请流/上下文/事件、不提交 GPU 工作，仍在所属一级批次聚合完成时发射一条逻辑输出（可为空 `DetectionAttrBatch`）。

有效 ROI 按 `maxBatchSize` 分成多个 chunk，可分布到同一 `ModelGroup` 的多个 `InferContext` 并乱序完成；每个 chunk 的结果回写到其 `DetectionAttr`。原始 ROI→源帧 `CoordTransform` 保存在 `item.transform`，后处理结果只在 `FinalizeCompleted` 做一次源帧映射，然后写入 `poses`/`subDetections` 或分类字段；不进行第二次缩放。一个二级批次只有全部分块完成（包括 success 但数组为空的成功结果）才成为 ready，按一级批次接收顺序发射一次 `DetectionAttrBatch`。因此一次 `Process` 或 `OnIdleTimeout` 在真正发射之后不会额外发射第二条数据输出。

待聚合批次达到 `maxPendingCascadeBatches` 时，新的 `Process` 调用在有界循环中轮询完成、提交剩余 chunk、尝试发射并轮询等待槽位；不丢弃输入。等待从首次观察满槽开始使用 `blockWaitTimeoutMs`，超时是显式错误并进入 terminal。`OnIdleTimeout` 和 idle 调度不会阻塞等待。

热切换时，旧 active 组转为 draining 的条件包含未发射的二级聚合批次；在旧组的全部 chunk 和待聚合/待发射批次清空前不释放组。新批次绑定新组；旧组未释放时再次 `ReloadModel` 仍返回 `kBusy`。一级/二级遇到 `GpuRouteControlSignal` 都原样转发，且该次调用不额外发数据输出；不重映射 routeId，不改变取消语义。

## 6. Sink 与兼容

- 外部 sink 只分派最终 `DetectionAttrBatch`。核心 `GpuStructuredOutputModule` 将其转为既有 `StructuredFrameResult`（`cascade=true`，保留 `detectionAttrs`）并在启用 JSONL/UDP 时输出完整属性：一级/二级版本、`primaryIndex`（即 `DetectionAttr::detectionIndex`）、`classScores`、姿态及其 keypoints、子检测、`transform`、原帧身份。
- 旧检测/姿态/分类/级联控制 sink 保持旧载荷分支；遇到过内的 `DetectBatchResult`、原始 Pose/Classify 结果以及未知类型要告警并丢弃，不能让内部载荷进入外部输出。
- 同一 C++ 类型在一个 pipeline 中需要多个消费者时必须使用独立 sink 实例或调用方显式业务标签；模块不按 `messageId`/`sourceName` 路由，也不支持跨独立 pipeline 共享一个 sink 实例。`nexstream_pipeline` 的 MultiDisplay 分组使用当前 `[first,last)` 属性切片查找 `FrameRef`，不能调用整批查找；DisplaySink 在 `DisplayFrame` 中保留完整 `detectionAttrs`。

## 7. 验证与限制

- `tests/GpuCascadeTypesTest.cpp`：vector 别名、`DetectionAttr` 字段/标记、图像引用释放、`CoordTransform` 与半开 ROI 语义。
- `tests/GpuRoiPreprocessTest.cpp`：0 ROI 不触碰 pool/stream/事件、非法索引/矩形在分配前拒绝、多帧多 ROI 像素/步长/通道/布局/transform，以及 CUDA ROI 路径与参考全帧路径对照。
- `tests/GpuModelInferCascadeTest.cpp`：角色校验、一级输出、二级输入输出/零检测标记、分类/姿态/子检测与成功空结果、单帧多 ROI、多帧混批、非法框跳过、坐标只映射一次、缺失/矛盾 `FrameRef` 硬错误、0 ROI 无 GPU 提交、多 context 乱序分块、控制信号（含控制信号流下热切换不被饿死）、`maxPendingCascadeBatches` 等待与超时、热切换旧批归属。
- `tests/GpuCascadeSinkTest.cpp`：最终载荷分派、源坐标保持、`streamId`/`cameraId` 路由、0 ROI 主检测/标记、缺失 `FrameRef` 告警、内部及未知载荷告警、同类型多 sink 实例、分组 `FrameRef` 回归、完整 cascade JSONL 字段。

限制：Stop 仍遵守既有 Option B（不等待 GPU 在飞任务，资源在 DeInit 回收）；`maxPendingCascadeBatches` 等待只能由 `Process` 轮询，不新增取消/唤醒线程；一级输入本身仍需带可用的 `FrameRef` 才能形成后续可消费的二级帧；子检测/姿态/分类结果不支持多级递归，也不向 `Detection` 增加跟踪 ID。未运行基准前不给出性能数字。

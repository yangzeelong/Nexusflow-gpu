#ifndef NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Aggregates incoming GpuFrame or GpuTensor messages into a single GpuBatch
/// message, honouring NexusFlow's single-output-per-Process contract (ADR-0004).
///
/// Config keys:
/// - `maxBatchSize` (int, default 4, must be >= 1; alias: `batchSize`)
/// - `routeCount` (int, default 0, must be >= 0)
/// - `maxWaitMs` (int, default 0, must be >= 0): multi-route partial batch timeout.
///   When 0 (default), a multi-route batch is emitted only when every route is ready.
///   When > 0, if at least one route has pending items for >= `maxWaitMs`, a partial
///   batch containing all currently ready routes (ordered by route index) is emitted
///   on the next arrival, and `GpuFlushSignal` also flushes any non-empty subset.
/// - `deviceId` (int, default 0)
/// - `enableGpuTiming` (bool, default false)
///
/// Supported input payload types:
/// - `GpuFrame`: waits on `readyEvent`, buffers until `maxBatchSize`, then emits one `GpuBatch`.
/// - `GpuTensor`: waits on `readyEvent`, buffers until `maxBatchSize`, then emits one `GpuBatch`.
/// - `GpuFlushSignal`: immediately emits any buffered frames/tensors as a partial `GpuBatch`.
///
/// In single-route mode (`routeCount == 0`) or multi-route mode with
/// `maxWaitMs == 0`, a partial (not yet full) batch is never emitted on its own;
/// in multi-route mode with `maxWaitMs > 0`, a partial batch of ready routes is
/// emitted once any route has waited `>= maxWaitMs` on the next arrival. When
/// the module is stopped/de-initialized, any frames/tensors still buffered are
/// discarded: a warning is logged and the dropped count is reported as
/// `<moduleName>.droppedItemsTotal`.
///
/// ### Single-route mode (`routeCount == 0`, default)
/// Items are aggregated purely by count: the first `maxBatchSize` items form one
/// `GpuBatch` and `GpuBatch::routeIds` is left empty.
///
/// ### Multi-route mode (`routeCount > 0`)
/// Enables N video streams to share one batched inference engine. Each item is
/// routed by `GpuFrame::streamId` / `GpuTensor::streamId`, which producers must
/// set to the route index in `[0, routeCount)`. Items whose `streamId` is out of
/// range are logged and dropped.
///
/// Every route owns one pending queue capped at `max(maxBatchSize, 4)` items; on
/// overflow the oldest item of that route is dropped (and counted). A `GpuBatch`
/// is emitted only when *every* route has at least one pending item: one item is
/// taken from each route, so `tensors` (or `frames`) are ordered by route index
/// `0..N-1` and `GpuBatch::routeIds` is filled with `0..N-1`, parallel to the
/// items. `GpuBatch::frameIds` carries each item's source frameId, because a
/// batched engine only reports the first input's frameId on its output. This
/// keeps the batch dimension equal to `routeCount`, as a batched engine expects.
///
/// `frames` and `tensors` are never mixed in one multi-route batch: when both are
/// ready, `tensors` win and the buffered `frames` wait for the next emission.
///
/// In multi-route mode, `GpuFlushSignal` behavior depends on `maxWaitMs`:
/// - `maxWaitMs == 0`: emits a batch only when all routes are ready; otherwise
///   it is ignored so the engine's fixed batch dimension (`routeCount`) is
///   preserved.
/// - `maxWaitMs > 0`: immediately flushes any non-empty subset of ready routes
///   as a partial batch (counting toward `<moduleName>.partialBatchesTotal`).
///
/// Dropped items (multi-route queue overflow, out-of-range `streamId`, and items
/// still buffered on deinit) are reported as `<moduleName>.droppedItemsTotal`.
class GpuBatcherModule : public GpuModuleBase {
public:
    explicit GpuBatcherModule(std::string name, std::size_t maxBatchSize = 4, int defaultDeviceId = 0);
    ~GpuBatcherModule() override = default;

    ErrorCode Configure(const Config& config) override;

    std::size_t GetMaxBatchSize() const { return m_maxBatchSize; }
    std::size_t GetRouteCount() const { return m_routeCount; }
    int GetMaxWaitMs() const { return m_maxWaitMs; }

protected:
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void EmitPendingBatch();

    // --- Multi-route mode helpers (routeCount > 0) ---
    void ProcessMultiRoute(Message& inputMessage);
    void TryEmitMultiRouteBatch(bool forcePartialOnFlush = false);
    bool AllRoutesReady(const std::vector<std::deque<GpuTensor>>& queues) const;
    bool AllRoutesReady(const std::vector<std::deque<GpuFrame>>& queues) const;
    bool AnyRouteNonEmpty(const std::vector<std::deque<GpuTensor>>& queues) const;
    bool AnyRouteNonEmpty(const std::vector<std::deque<GpuFrame>>& queues) const;
    bool HasAnyPendingMultiRoute() const;
    void RefreshPartialWaitTimer(std::chrono::steady_clock::time_point now);
    void EmitMultiRouteTensorBatch();
    void EmitMultiRouteFrameBatch();
    void ReportDroppedItems(std::uint64_t count);

    /// Per-route queue depth in multi-route mode. Decoupled from the batch width:
    /// a route that decodes faster than the batch is consumed must be able to
    /// buffer a few frames instead of overflowing on every message.
    std::size_t RouteQueueCapacity() const;

    std::size_t m_maxBatchSize = 4;
    std::uint64_t m_nextBatchId = 0;

    std::vector<GpuFrame> m_pendingFrames;
    std::vector<GpuTensor> m_pendingTensors;

    /// 0 = single-route (count-based) mode; > 0 = multi-route aggregation.
    std::size_t m_routeCount = 0;
    int m_maxWaitMs = 0;
    bool m_hasPartialWaitStart = false;
    std::chrono::steady_clock::time_point m_partialWaitStart;
    std::vector<std::deque<GpuFrame>> m_routeFrames;
    std::vector<std::deque<GpuTensor>> m_routeTensors;

    std::string m_metricBatchesTotal;
    std::string m_metricPartialBatchesTotal;
    std::string m_metricItemsTotal;
    std::string m_metricDroppedItemsTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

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
///   batch containing all currently ready routes (starting from the round-robin cursor) is emitted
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
/// Enables N video streams to share one batched inference engine, including when
/// `routeCount > maxBatchSize` (e.g., 32 or 64 routes sharing a batch-16 engine).
/// Each item is routed by `GpuFrame::streamId` / `GpuTensor::streamId`, which
/// producers must set to the route index in `[0, routeCount)`. Items whose
/// `streamId` is out of range are logged and dropped.
///
/// Every route owns one pending queue capped at `max(maxBatchSize, 4)` items; on
/// overflow the oldest item of that route is dropped (and counted). The target
/// full batch size is `targetBatch = min(routeCount, maxBatchSize)`.
///
/// - When at least `targetBatch` routes have pending items, a full `GpuBatch` of
///   `targetBatch` items is emitted immediately by scanning clockwise from the
///   round-robin cursor `m_roundRobinCursor` (wrapping modulo `routeCount`),
///   taking 1 item from each of the first `targetBatch` non-empty routes, and
///   advancing `m_roundRobinCursor = (lastTakenRoute + 1) % routeCount`. This
///   guarantees strict fairness and zero starvation when `routeCount > maxBatchSize`,
///   while preserving ascending `0..routeCount-1` order when `routeCount <= maxBatchSize`.
/// - When `0 < readyCount < targetBatch`:
///   - `maxWaitMs == 0`: waits until `targetBatch` routes are ready.
///   - `maxWaitMs > 0`: once any route has waited `>= maxWaitMs` (on the next
///     arrival) or upon `GpuFlushSignal`, emits a partial batch of all currently
///     ready routes starting from `m_roundRobinCursor`, advances the cursor, and
///     increments `<moduleName>.partialBatchesTotal`.
/// - `GpuBatch::routeIds` and `GpuBatch::frameIds` are filled parallel to the
///   emitted items so downstream stages can recover per-route identity even when
///   a batched engine only reports the first input's metadata.
///
/// `frames` and `tensors` are never mixed in one multi-route batch: when both are
/// ready, `tensors` win and the buffered `frames` wait for the next emission.
///
/// Dropped items (multi-route queue overflow, out-of-range `streamId`, and items
/// still buffered on deinit) are reported as `<moduleName>.droppedItemsTotal`.
class GpuBatcherModule : public GpuModuleBase {
public:
    explicit GpuBatcherModule(std::string name, std::size_t maxBatchSize = 4, int defaultDeviceId = 0);
    ~GpuBatcherModule() override = default;

    ErrorCode Configure(const Config& config) override;
    bool GetNextIdleDeadline(std::chrono::steady_clock::time_point& outDeadline) const override;
    void OnIdleTimeout() override;

    std::size_t GetMaxBatchSize() const { return m_maxBatchSize; }
    std::size_t GetRouteCount() const { return m_routeCount; }
    int GetMaxWaitMs() const { return m_maxWaitMs; }

protected:
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void EmitPendingBatch(bool countPartial = false);

    // --- Multi-route mode helpers (routeCount > 0) ---
    void ProcessMultiRoute(Message& inputMessage);
    void TryEmitMultiRouteBatch(bool forcePartial = false);
    std::size_t TargetMultiRouteBatchSize() const;
    std::size_t CountReadyRoutes(const std::vector<std::deque<GpuTensor>>& queues) const;
    std::size_t CountReadyRoutes(const std::vector<std::deque<GpuFrame>>& queues) const;
    bool HasAnyPendingMultiRoute() const;
    void RefreshPartialWaitTimer(std::chrono::steady_clock::time_point now);
    void EmitMultiRouteTensorBatch(std::size_t maxItems);
    void EmitMultiRouteFrameBatch(std::size_t maxItems);
    void ReportDroppedItems(std::uint64_t count);
    void ReportAbandonedItems(std::uint64_t count);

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
    std::size_t m_roundRobinCursor = 0;
    bool HasPendingFlushTensors() const;
    bool HasPendingFlushFrames() const;
    bool HasPendingFlush() const { return HasPendingFlushTensors() || HasPendingFlushFrames(); }

    int m_maxWaitMs = 0;
    bool m_hasPartialWaitStart = false;
    std::size_t m_singleFlushTensors = 0;
    std::size_t m_singleFlushFrames = 0;
    std::chrono::steady_clock::time_point m_partialWaitStart;
    std::vector<std::deque<GpuFrame>> m_routeFrames;
    std::vector<std::deque<GpuTensor>> m_routeTensors;
    std::vector<std::size_t> m_routeFlushFrames;
    std::vector<std::size_t> m_routeFlushTensors;
    std::vector<bool> m_routeEos;
    std::size_t m_activeRouteCount = 0;

    std::string m_metricBatchesTotal;
    std::string m_metricPartialBatchesTotal;
    std::string m_metricItemsTotal;
    std::string m_metricDroppedItemsTotal;
    std::string m_metricAbandonedOnStopTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

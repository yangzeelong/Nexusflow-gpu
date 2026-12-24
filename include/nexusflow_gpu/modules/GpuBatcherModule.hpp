#ifndef NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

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
/// - `deviceId` (int, default 0)
/// - `enableGpuTiming` (bool, default false)
///
/// Supported input payload types:
/// - `GpuFrame`: waits on `readyEvent`, buffers until `maxBatchSize`, then emits one `GpuBatch`.
/// - `GpuTensor`: waits on `readyEvent`, buffers until `maxBatchSize`, then emits one `GpuBatch`.
/// - `GpuFlushSignal`: immediately emits any buffered frames/tensors as a partial `GpuBatch`.
///
/// A partial (not yet full) batch is only emitted in response to `GpuFlushSignal`;
/// the module never flushes on its own. When the module is stopped/de-initialized,
/// any frames/tensors still buffered are discarded: a warning is logged and the
/// dropped count is reported as `<moduleName>.droppedItemsTotal`.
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
/// In multi-route mode `GpuFlushSignal` emits a batch only when all routes are
/// ready; otherwise it is ignored (a half-filled batch would break the engine's
/// fixed batch dimension).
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

protected:
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void EmitPendingBatch();

    // --- Multi-route mode helpers (routeCount > 0) ---
    void ProcessMultiRoute(Message& inputMessage);
    void TryEmitMultiRouteBatch();
    bool AllRoutesReady(const std::vector<std::deque<GpuTensor>>& queues) const;
    bool AllRoutesReady(const std::vector<std::deque<GpuFrame>>& queues) const;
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
    std::vector<std::deque<GpuFrame>> m_routeFrames;
    std::vector<std::deque<GpuTensor>> m_routeTensors;

    std::string m_metricBatchesTotal;
    std::string m_metricItemsTotal;
    std::string m_metricDroppedItemsTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

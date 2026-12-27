#ifndef NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Aggregates incoming GpuFrame or GpuTensor messages into a single GpuBatch
/// message, honouring NexusFlow's single-output-per-Process contract (ADR-0004).
///
/// Supports static single-route mode (`routeCount == 0`, `dynamicRoutes == false`),
/// static multi-route mode (`routeCount > 0`), and dynamic route hotplug via
/// in-band `GpuRouteControlSignal` (`kRouteAdded` / `kRouteRemoved`) using an
/// `unordered_map` of active routes, a round-robin rotation table, and a
/// persistent `closedEpochs` tombstone table (`RouteEpochTracker`).
///
/// Config keys:
/// - `maxBatchSize` (int, default 4, must be >= 1; alias: `batchSize`)
/// - `routeCount` (int, default 0, must be >= 0)
/// - `dynamicRoutes` (bool, default false): start directly in dynamic multi-route
///   mode even when `routeCount == 0` (also auto-enabled upon first
///   `GpuRouteControlSignal`).
/// - `maxWaitMs` (int, default 0, must be >= 0): partial batch timeout driven by
///   `OnIdleTimeout()`.
/// - `deviceId` (int, default 0)
/// - `enableGpuTiming` (bool, default false)
///
/// Supported input payload types:
/// - `GpuFrame`: waits on `readyEvent`, buffers per-route (or single-route), emits `GpuBatch`.
/// - `GpuTensor`: waits on `readyEvent`, buffers per-route (or single-route), emits `GpuBatch`.
/// - `GpuFlushSignal`: immediately flushes any buffered frames/tensors as partial `GpuBatch`.
/// - `GpuEosSignal`: marks route EOS and shrinks `effectiveTargetBatch`.
/// - `GpuRouteControlSignal`:
///   - `kRouteAdded(r, E)`: registers active route with `activeEpoch = E`, updates
///     `effectiveTargetBatch`, and forwards the signal downstream.
///   - `kRouteRemoved(r, E)`: immediately purges all unbatched frames/tensors of
///     `(r, routeEpoch <= E)` (releasing `FrameRef`s immediately without flushing
///     them into inference), updates `effectiveTargetBatch`, records persistent
///     tombstone `closedEpochs[r] = max(closedEpochs[r], E)`, and forwards the
///     signal downstream.
class GpuBatcherModule : public GpuModuleBase {
public:
    explicit GpuBatcherModule(std::string name, std::size_t maxBatchSize = 4, int defaultDeviceId = 0);
    ~GpuBatcherModule() override = default;

    ErrorCode Configure(const Config& config) override;
    bool GetNextIdleDeadline(std::chrono::steady_clock::time_point& outDeadline) const override;
    void OnIdleTimeout() override;

    std::size_t GetMaxBatchSize() const { return m_maxBatchSize; }
    std::size_t GetRouteCount() const { return m_routeCount; }
    std::size_t GetActiveRouteCount() const { return m_activeRouteCount; }
    int GetMaxWaitMs() const { return m_maxWaitMs; }

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    struct RouteSlot {
        std::uint64_t activeEpoch = 0;
        std::deque<GpuFrame> frames;
        std::deque<GpuTensor> tensors;
        std::size_t flushFrames = 0;
        std::size_t flushTensors = 0;
        bool eos = false;
    };

    void ResetRouteStateFromConfig();
    void EmitPendingBatch(bool countPartial = false);

    // --- Multi-route / dynamic-route helpers ---
    void ProcessMultiRoute(Message& inputMessage);
    void HandleRouteControl(const GpuRouteControlSignal& ctrl);
    RouteSlot* ResolveRouteForIncomingFrame(std::uint32_t routeId,
                                            std::uint64_t routeEpoch,
                                            const char* payloadTypeName);
    void RegisterRouteSlot(std::uint32_t routeId, std::uint64_t routeEpoch);
    void RemoveRouteSlot(std::uint32_t routeId);
    void TryEmitMultiRouteBatch(bool forcePartial = false);
    std::size_t TargetMultiRouteBatchSize() const;
    std::size_t CountReadyTensorRoutes() const;
    std::size_t CountReadyFrameRoutes() const;
    bool HasReadyFullBatch() const;
    bool HasAnyPendingMultiRoute() const;
    void RefreshPartialWaitTimer(std::chrono::steady_clock::time_point now);
    void EmitMultiRouteTensorBatch(std::size_t maxItems);
    void EmitMultiRouteFrameBatch(std::size_t maxItems);
    void ReportDroppedItems(std::uint64_t count);
    void ReportAbandonedItems(std::uint64_t count);
    void ReportStaleDropped(std::uint64_t count);
    void ReportImplicitAdvance(std::uint64_t count);
    void ReportPurgedItems(std::uint64_t count);

    bool HasPendingFlushTensors() const;
    bool HasPendingFlushFrames() const;
    bool HasPendingFlush() const { return HasPendingFlushTensors() || HasPendingFlushFrames(); }

    /// Per-route queue depth in multi-route mode. Decoupled from the batch width:
    /// a route that decodes faster than the batch is consumed must be able to
    /// buffer a few frames instead of overflowing on every message.
    std::size_t RouteQueueCapacity() const;

    std::size_t m_maxBatchSize = 4;
    std::uint64_t m_nextBatchId = 0;

    std::vector<GpuFrame> m_pendingFrames;
    std::vector<GpuTensor> m_pendingTensors;

    /// Initial static route count (0 = single-route unless dynamicRoutes or control signal arrives).
    std::size_t m_routeCount = 0;
    bool m_dynamicRoutes = false;
    bool m_multiRouteMode = false;

    std::unordered_map<std::uint32_t, RouteSlot> m_activeRoutes;
    std::vector<std::uint32_t> m_routeOrder;
    std::size_t m_roundRobinCursor = 0;
    std::size_t m_activeRouteCount = 0;
    RouteEpochTracker m_epochTracker;

    int m_maxWaitMs = 0;
    bool m_hasPartialWaitStart = false;
    std::size_t m_singleFlushTensors = 0;
    std::size_t m_singleFlushFrames = 0;
    std::chrono::steady_clock::time_point m_partialWaitStart;

    std::string m_metricBatchesTotal;
    std::string m_metricPartialBatchesTotal;
    std::string m_metricItemsTotal;
    std::string m_metricDroppedItemsTotal;
    std::string m_metricAbandonedOnStopTotal;
    std::string m_metricStaleRouteEpochDroppedTotal;
    std::string m_metricImplicitRouteEpochAdvanceTotal;
    std::string m_metricPurgedRouteItemsTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

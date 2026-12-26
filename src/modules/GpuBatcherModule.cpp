#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>

namespace nexusflow {
namespace gpu {

namespace {

enum class RouteEnqueueResult {
    kEnqueued,
    kOutOfRange,
    kOverflow,
};

/// Pushes @p item into the per-route queue selected by @p streamId.
/// Returns kOutOfRange when @p streamId does not address a route (item is not
/// queued), kOverflow when the oldest item of that route had to be evicted.
template <typename T>
RouteEnqueueResult EnqueueRouteItem(std::vector<std::deque<T>>& queues,
                                    std::uint32_t streamId,
                                    const T& item,
                                    std::size_t capacity) {
    if (streamId >= queues.size()) {
        return RouteEnqueueResult::kOutOfRange;
    }
    std::deque<T>& queue = queues[streamId];
    RouteEnqueueResult result = RouteEnqueueResult::kEnqueued;
    if (queue.size() >= capacity) {
        queue.pop_front();
        result = RouteEnqueueResult::kOverflow;
    }
    queue.push_back(item);
    return result;
}

} // namespace

GpuBatcherModule::GpuBatcherModule(std::string name, std::size_t maxBatchSize, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_maxBatchSize(maxBatchSize),
      m_metricBatchesTotal(GetModuleName() + ".batchesEmittedTotal"),
      m_metricPartialBatchesTotal(GetModuleName() + ".partialBatchesTotal"),
      m_metricItemsTotal(GetModuleName() + ".batchedItemsTotal"),
      m_metricDroppedItemsTotal(GetModuleName() + ".droppedItemsTotal"),
      m_metricAbandonedOnStopTotal(GetModuleName() + ".abandonedOnStopTotal") {}

ErrorCode GpuBatcherModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    const int currentBatchSize = static_cast<int>(m_maxBatchSize);
    const bool hasMaxBatchSize = config.GetConfigMap().find("maxBatchSize") != config.GetConfigMap().end();
    int batchSize = hasMaxBatchSize
                        ? config.GetValueOrDefault<int>("maxBatchSize", currentBatchSize)
                        : config.GetValueOrDefault<int>("batchSize", currentBatchSize);
    if (batchSize <= 0) {
        LOG_ERROR("GpuBatcherModule '{}': invalid batchSize {}", GetModuleName(), batchSize);
        return ErrorCode::FAILURE;
    }
    m_maxBatchSize = static_cast<std::size_t>(batchSize);

    const int routeCount = config.GetValueOrDefault<int>("routeCount", static_cast<int>(m_routeCount));
    if (routeCount < 0) {
        LOG_ERROR("GpuBatcherModule '{}': invalid routeCount {}", GetModuleName(), routeCount);
        return ErrorCode::FAILURE;
    }
    const int maxWaitMs = config.GetValueOrDefault<int>("maxWaitMs", m_maxWaitMs);
    if (maxWaitMs < 0) {
        LOG_ERROR("GpuBatcherModule '{}': invalid maxWaitMs {}", GetModuleName(), maxWaitMs);
        return ErrorCode::FAILURE;
    }
    m_maxWaitMs = maxWaitMs;
    m_hasPartialWaitStart = false;
    m_flushPending = false;
    m_flushRemainingItems = 0;
    m_roundRobinCursor = 0;
    m_routeCount = static_cast<std::size_t>(routeCount);
    m_activeRouteCount = m_routeCount;
    if (m_routeCount > 0) {
        m_routeFrames.assign(m_routeCount, std::deque<GpuFrame>());
        m_routeTensors.assign(m_routeCount, std::deque<GpuTensor>());
        m_routeEos.assign(m_routeCount, false);
    } else {
        m_routeFrames.clear();
        m_routeTensors.clear();
        m_routeEos.clear();
    }
    return ErrorCode::SUCCESS;
}

bool GpuBatcherModule::GetNextIdleDeadline(std::chrono::steady_clock::time_point& outDeadline) const {
    if (m_flushPending) {
        const bool hasPending = (m_routeCount > 0)
                                    ? HasAnyPendingMultiRoute()
                                    : (!m_pendingFrames.empty() || !m_pendingTensors.empty());
        if (hasPending) {
            outDeadline = std::chrono::steady_clock::time_point::min();
            return true;
        }
    }
    if (m_maxWaitMs <= 0 || !m_hasPartialWaitStart) {
        return false;
    }
    outDeadline = m_partialWaitStart + std::chrono::milliseconds(m_maxWaitMs);
    return true;
}

void GpuBatcherModule::OnIdleTimeout() {
    if (!m_flushPending && m_maxWaitMs <= 0) {
        return;
    }
    if (m_routeCount > 0) {
        TryEmitMultiRouteBatch(/*forcePartial=*/true);
        if (m_flushPending && (m_flushRemainingItems == 0 || !HasAnyPendingMultiRoute())) {
            m_flushPending = false;
            m_flushRemainingItems = 0;
        }
        return;
    }
    if (!m_pendingFrames.empty() || !m_pendingTensors.empty()) {
        EmitPendingBatch(/*countPartial=*/true);
        if (m_flushPending &&
            (m_flushRemainingItems == 0 || (m_pendingFrames.empty() && m_pendingTensors.empty()))) {
            m_flushPending = false;
            m_flushRemainingItems = 0;
        }
    } else {
        m_hasPartialWaitStart = false;
        m_flushPending = false;
        m_flushRemainingItems = 0;
    }
}

std::size_t GpuBatcherModule::CountTotalPendingItems() const {
    std::size_t total = m_pendingFrames.size() + m_pendingTensors.size();
    for (const auto& queue : m_routeFrames) {
        total += queue.size();
    }
    for (const auto& queue : m_routeTensors) {
        total += queue.size();
    }
    return total;
}

ErrorCode GpuBatcherModule::OnGpuDeInit() {
    std::size_t pendingCount = m_pendingFrames.size() + m_pendingTensors.size();
    for (const auto& queue : m_routeFrames) {
        pendingCount += queue.size();
    }
    for (const auto& queue : m_routeTensors) {
        pendingCount += queue.size();
    }
    if (pendingCount > 0) {
        LOG_WARN("GpuBatcherModule '{}': abandoning {} buffered item(s) on stop/deinit",
                 GetModuleName(), pendingCount);
        ReportAbandonedItems(static_cast<std::uint64_t>(pendingCount));
    }
    m_pendingFrames.clear();
    m_pendingTensors.clear();
    for (auto& queue : m_routeFrames) {
        queue.clear();
    }
    for (auto& queue : m_routeTensors) {
        queue.clear();
    }
    m_routeEos.assign(m_routeCount, false);
    m_activeRouteCount = m_routeCount;
    m_hasPartialWaitStart = false;
    m_flushPending = false;
    m_flushRemainingItems = 0;
    m_roundRobinCursor = 0;
    return ErrorCode::SUCCESS;
}

void GpuBatcherModule::ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) {
    if (m_routeCount > 0) {
        ProcessMultiRoute(inputMessage);
        return;
    }

    if (inputMessage.HasType<GpuFrame>()) {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        RequireInputReady(frame.readyEvent);
        if (m_pendingFrames.empty() && m_pendingTensors.empty() && m_maxWaitMs > 0) {
            m_hasPartialWaitStart = true;
            m_partialWaitStart = std::chrono::steady_clock::now();
        }
        m_pendingFrames.push_back(frame);
        if (m_flushPending) {
            EmitPendingBatch(/*countPartial=*/true);
        } else if (m_pendingFrames.size() >= m_maxBatchSize) {
            EmitPendingBatch(false);
        }
        return;
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        RequireInputReady(tensor.readyEvent);
        if (m_pendingFrames.empty() && m_pendingTensors.empty() && m_maxWaitMs > 0) {
            m_hasPartialWaitStart = true;
            m_partialWaitStart = std::chrono::steady_clock::now();
        }
        m_pendingTensors.push_back(tensor);
        if (m_flushPending) {
            EmitPendingBatch(/*countPartial=*/true);
        } else if (m_pendingTensors.size() >= m_maxBatchSize) {
            EmitPendingBatch(false);
        }
        return;
    }

    if (inputMessage.HasType<GpuFlushSignal>() || inputMessage.HasType<GpuEosSignal>()) {
        const std::size_t pendingBefore = CountTotalPendingItems();
        if (pendingBefore > 0) {
            m_flushPending = true;
            m_flushRemainingItems = pendingBefore;
            EmitPendingBatch(true);
        }
        return;
    }

    LOG_WARN("GpuBatcherModule '{}': ignoring unsupported message payload ({})",
             GetModuleName(), inputMessage.ToString());
}

void GpuBatcherModule::ProcessMultiRoute(Message& inputMessage) {
    if (inputMessage.HasType<GpuFrame>()) {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        RequireInputReady(frame.readyEvent);
        const RouteEnqueueResult result =
            EnqueueRouteItem(m_routeFrames, frame.streamId, frame, RouteQueueCapacity());
        if (result == RouteEnqueueResult::kOutOfRange) {
            LOG_WARN("GpuBatcherModule '{}': dropping GpuFrame with streamId {} (routeCount {})",
                     GetModuleName(), frame.streamId, m_routeCount);
            ReportDroppedItems(1);
            return;
        }
        if (m_routeEos[frame.streamId]) {
            m_routeEos[frame.streamId] = false;
            ++m_activeRouteCount;
        }
        if (result == RouteEnqueueResult::kOverflow) {
            LOG_WARN("GpuBatcherModule '{}': route {} queue overflow (capacity {}), dropping oldest GpuFrame",
                     GetModuleName(), frame.streamId, RouteQueueCapacity());
            ReportDroppedItems(1);
            if (m_flushPending && m_flushRemainingItems > 0) {
                --m_flushRemainingItems;
            }
        }
        // If a prior Flush/EOS is still draining pre-flush items, force emission
        // on arrival too so continuous inputs never starve OnIdleTimeout() drain.
        TryEmitMultiRouteBatch(/*forcePartial=*/m_flushPending);
        return;
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        RequireInputReady(tensor.readyEvent);
        const RouteEnqueueResult result =
            EnqueueRouteItem(m_routeTensors, tensor.streamId, tensor, RouteQueueCapacity());
        if (result == RouteEnqueueResult::kOutOfRange) {
            LOG_WARN("GpuBatcherModule '{}': dropping GpuTensor with streamId {} (routeCount {})",
                     GetModuleName(), tensor.streamId, m_routeCount);
            ReportDroppedItems(1);
            return;
        }
        if (m_routeEos[tensor.streamId]) {
            m_routeEos[tensor.streamId] = false;
            ++m_activeRouteCount;
        }
        if (result == RouteEnqueueResult::kOverflow) {
            LOG_WARN("GpuBatcherModule '{}': route {} queue overflow (capacity {}), dropping oldest GpuTensor",
                     GetModuleName(), tensor.streamId, RouteQueueCapacity());
            ReportDroppedItems(1);
            if (m_flushPending && m_flushRemainingItems > 0) {
                --m_flushRemainingItems;
            }
        }
        TryEmitMultiRouteBatch(/*forcePartial=*/m_flushPending);
        return;
    }

    if (inputMessage.HasType<GpuFlushSignal>()) {
        // ADR-001: GpuFlushSignal unconditionally flushes all buffered subsets
        // regardless of maxWaitMs. Record the pre-flush item count so both
        // immediate OnIdleTimeout() turns and continuous arrivals drain every
        // pre-flush item without stranding.
        const std::size_t pendingBefore = CountTotalPendingItems();
        if (pendingBefore > 0) {
            m_flushPending = true;
            m_flushRemainingItems = pendingBefore;
            TryEmitMultiRouteBatch(/*forcePartial=*/true);
        }
        return;
    }

    if (inputMessage.HasType<GpuEosSignal>()) {
        const auto& eos = inputMessage.Borrow<GpuEosSignal>();
        if (eos.streamId < m_routeCount && !m_routeEos[eos.streamId]) {
            m_routeEos[eos.streamId] = true;
            if (m_activeRouteCount > 0) {
                --m_activeRouteCount;
            }
        }
        const bool allRoutesEnded = (m_activeRouteCount == 0);
        if (allRoutesEnded) {
            const std::size_t pendingBefore = CountTotalPendingItems();
            if (pendingBefore > 0) {
                m_flushPending = true;
                m_flushRemainingItems = pendingBefore;
            }
        }
        TryEmitMultiRouteBatch(/*forcePartial=*/allRoutesEnded || m_flushPending);
        return;
    }

    LOG_WARN("GpuBatcherModule '{}': ignoring unsupported message payload ({})",
             GetModuleName(), inputMessage.ToString());
}

std::size_t GpuBatcherModule::TargetMultiRouteBatchSize() const {
    return std::min(m_activeRouteCount, m_maxBatchSize);
}

std::size_t GpuBatcherModule::CountReadyRoutes(const std::vector<std::deque<GpuTensor>>& queues) const {
    std::size_t ready = 0;
    for (const auto& queue : queues) {
        if (!queue.empty()) {
            ++ready;
        }
    }
    return ready;
}

std::size_t GpuBatcherModule::CountReadyRoutes(const std::vector<std::deque<GpuFrame>>& queues) const {
    std::size_t ready = 0;
    for (const auto& queue : queues) {
        if (!queue.empty()) {
            ++ready;
        }
    }
    return ready;
}

bool GpuBatcherModule::HasAnyPendingMultiRoute() const {
    return CountReadyRoutes(m_routeTensors) > 0 || CountReadyRoutes(m_routeFrames) > 0;
}

void GpuBatcherModule::RefreshPartialWaitTimer(std::chrono::steady_clock::time_point now) {
    if (HasAnyPendingMultiRoute()) {
        m_hasPartialWaitStart = true;
        m_partialWaitStart = now;
    } else {
        m_hasPartialWaitStart = false;
    }
}

void GpuBatcherModule::TryEmitMultiRouteBatch(bool forcePartial) {
    // Tensors take priority; buffered frames wait for the next emission so that
    // one batch never mixes frames and tensors.
    const std::size_t readyTensors = CountReadyRoutes(m_routeTensors);
    const std::size_t readyFrames = CountReadyRoutes(m_routeFrames);

    if (readyTensors == 0 && readyFrames == 0) {
        m_hasPartialWaitStart = false;
        return;
    }

    const std::size_t targetBatch = TargetMultiRouteBatchSize();
    const auto now = std::chrono::steady_clock::now();

    if (targetBatch > 0 && readyTensors >= targetBatch) {
        EmitMultiRouteTensorBatch(targetBatch);
        RefreshPartialWaitTimer(now);
        return;
    }
    if (targetBatch > 0 && readyFrames >= targetBatch) {
        EmitMultiRouteFrameBatch(targetBatch);
        RefreshPartialWaitTimer(now);
        return;
    }

    if (forcePartial) {
        if (readyTensors > 0) {
            EmitMultiRouteTensorBatch(readyTensors);
        } else {
            EmitMultiRouteFrameBatch(readyFrames);
        }
        RefreshPartialWaitTimer(now);
        return;
    }

    if (m_maxWaitMs <= 0) {
        return;
    }

    if (!m_hasPartialWaitStart) {
        m_hasPartialWaitStart = true;
        m_partialWaitStart = now;
        return;
    }

    if (now - m_partialWaitStart >= std::chrono::milliseconds(m_maxWaitMs)) {
        if (readyTensors > 0) {
            EmitMultiRouteTensorBatch(readyTensors);
        } else {
            EmitMultiRouteFrameBatch(readyFrames);
        }
        RefreshPartialWaitTimer(now);
    }
}

void GpuBatcherModule::EmitMultiRouteTensorBatch(std::size_t maxItems) {
    const std::size_t targetBatch = TargetMultiRouteBatchSize();
    const std::size_t maxCap = std::min(m_routeCount, m_maxBatchSize);
    const std::size_t limit = std::min(maxItems, maxCap);
    if (limit == 0 || m_routeCount == 0) {
        return;
    }

    GpuBatch batch;
    batch.hasRouteIds = true;
    batch.items.reserve(limit);

    std::size_t lastTakenRoute = m_roundRobinCursor;
    bool tookAny = false;
    for (std::size_t offset = 0; offset < m_routeCount && batch.items.size() < limit; ++offset) {
        const std::size_t route = (m_roundRobinCursor + offset) % m_routeCount;
        if (m_routeTensors[route].empty()) {
            continue;
        }
        GpuTensor tensor = std::move(m_routeTensors[route].front());
        m_routeTensors[route].pop_front();
        batch.items.push_back(GpuBatchItem::FromTensor(std::move(tensor), static_cast<std::uint32_t>(route)));
        lastTakenRoute = route;
        tookAny = true;
    }
    const std::size_t itemCount = batch.Size();
    if (!tookAny || itemCount == 0) {
        return;
    }
    m_roundRobinCursor = (lastTakenRoute + 1u) % m_routeCount;
    batch.batchId = ++m_nextBatchId;
    batch.readyEvent = RecordOutputReady();

    Broadcast(MakeMessage(std::move(batch), GetModuleName()));
    if (m_flushPending) {
        m_flushRemainingItems = (itemCount >= m_flushRemainingItems) ? 0u : (m_flushRemainingItems - itemCount);
        if (m_flushRemainingItems == 0u || !HasAnyPendingMultiRoute()) {
            m_flushPending = false;
            m_flushRemainingItems = 0u;
        }
    }

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
        if (itemCount < targetBatch) {
            ctx->GetMetrics().IncrementCounter(m_metricPartialBatchesTotal, 1);
        }
    }
}

void GpuBatcherModule::EmitMultiRouteFrameBatch(std::size_t maxItems) {
    const std::size_t targetBatch = TargetMultiRouteBatchSize();
    const std::size_t maxCap = std::min(m_routeCount, m_maxBatchSize);
    const std::size_t limit = std::min(maxItems, maxCap);
    if (limit == 0 || m_routeCount == 0) {
        return;
    }

    GpuBatch batch;
    batch.hasRouteIds = true;
    batch.items.reserve(limit);

    std::size_t lastTakenRoute = m_roundRobinCursor;
    bool tookAny = false;
    for (std::size_t offset = 0; offset < m_routeCount && batch.items.size() < limit; ++offset) {
        const std::size_t route = (m_roundRobinCursor + offset) % m_routeCount;
        if (m_routeFrames[route].empty()) {
            continue;
        }
        GpuFrame frame = std::move(m_routeFrames[route].front());
        m_routeFrames[route].pop_front();
        batch.items.push_back(GpuBatchItem::FromFrame(std::move(frame), static_cast<std::uint32_t>(route)));
        lastTakenRoute = route;
        tookAny = true;
    }
    const std::size_t itemCount = batch.Size();
    if (!tookAny || itemCount == 0) {
        return;
    }
    m_roundRobinCursor = (lastTakenRoute + 1u) % m_routeCount;
    batch.batchId = ++m_nextBatchId;
    batch.readyEvent = RecordOutputReady();

    Broadcast(MakeMessage(std::move(batch), GetModuleName()));
    if (m_flushPending) {
        m_flushRemainingItems = (itemCount >= m_flushRemainingItems) ? 0u : (m_flushRemainingItems - itemCount);
        if (m_flushRemainingItems == 0u || !HasAnyPendingMultiRoute()) {
            m_flushPending = false;
            m_flushRemainingItems = 0u;
        }
    }

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
        if (itemCount < targetBatch) {
            ctx->GetMetrics().IncrementCounter(m_metricPartialBatchesTotal, 1);
        }
    }
}

std::size_t GpuBatcherModule::RouteQueueCapacity() const {
    return std::max<std::size_t>(m_maxBatchSize, 4);
}

void GpuBatcherModule::ReportDroppedItems(std::uint64_t count) {
    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDroppedItemsTotal, count);
    }
}

void GpuBatcherModule::ReportAbandonedItems(std::uint64_t count) {
    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricAbandonedOnStopTotal, count);
    }
}

void GpuBatcherModule::EmitPendingBatch(bool countPartial) {
    GpuBatch batch;
    batch.batchId = ++m_nextBatchId;
    batch.hasRouteIds = false;
    batch.items.reserve(m_pendingFrames.size() + m_pendingTensors.size());
    for (std::size_t i = 0; i < m_pendingFrames.size(); ++i) {
        const std::uint32_t route = m_pendingFrames[i].streamId;
        batch.items.push_back(GpuBatchItem::FromFrame(std::move(m_pendingFrames[i]), route));
    }
    m_pendingFrames.clear();
    for (std::size_t i = 0; i < m_pendingTensors.size(); ++i) {
        const std::uint32_t route = m_pendingTensors[i].streamId;
        batch.items.push_back(GpuBatchItem::FromTensor(std::move(m_pendingTensors[i]), route));
    }
    m_pendingTensors.clear();
    m_hasPartialWaitStart = false;
    batch.readyEvent = RecordOutputReady();

    const std::size_t itemCount = batch.Size();
    Broadcast(MakeMessage(std::move(batch), GetModuleName()));
    if (m_flushPending) {
        m_flushRemainingItems = (itemCount >= m_flushRemainingItems) ? 0u : (m_flushRemainingItems - itemCount);
        if (m_flushRemainingItems == 0u || (m_pendingFrames.empty() && m_pendingTensors.empty())) {
            m_flushPending = false;
            m_flushRemainingItems = 0u;
        }
    }

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
        if (countPartial && itemCount < m_maxBatchSize) {
            ctx->GetMetrics().IncrementCounter(m_metricPartialBatchesTotal, 1);
        }
    }
}

} // namespace gpu
} // namespace nexusflow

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
      m_metricItemsTotal(GetModuleName() + ".batchedItemsTotal"),
      m_metricDroppedItemsTotal(GetModuleName() + ".droppedItemsTotal") {}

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
    m_routeCount = static_cast<std::size_t>(routeCount);
    if (m_routeCount > 0) {
        m_routeFrames.assign(m_routeCount, std::deque<GpuFrame>());
        m_routeTensors.assign(m_routeCount, std::deque<GpuTensor>());
    } else {
        m_routeFrames.clear();
        m_routeTensors.clear();
    }
    return ErrorCode::SUCCESS;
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
        LOG_WARN("GpuBatcherModule '{}': discarding {} buffered item(s) that were never flushed on deinit",
                 GetModuleName(), pendingCount);
        ReportDroppedItems(static_cast<std::uint64_t>(pendingCount));
    }
    m_pendingFrames.clear();
    m_pendingTensors.clear();
    for (auto& queue : m_routeFrames) {
        queue.clear();
    }
    for (auto& queue : m_routeTensors) {
        queue.clear();
    }
    return ErrorCode::SUCCESS;
}

void GpuBatcherModule::ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) {
    if (m_routeCount > 0) {
        ProcessMultiRoute(inputMessage);
        return;
    }

    if (inputMessage.HasType<GpuFrame>()) {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        WaitInputReady(frame.readyEvent);
        m_pendingFrames.push_back(frame);
        if (m_pendingFrames.size() >= m_maxBatchSize) {
            EmitPendingBatch();
        }
        return;
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        WaitInputReady(tensor.readyEvent);
        m_pendingTensors.push_back(tensor);
        if (m_pendingTensors.size() >= m_maxBatchSize) {
            EmitPendingBatch();
        }
        return;
    }

    if (inputMessage.HasType<GpuFlushSignal>()) {
        if (!m_pendingFrames.empty() || !m_pendingTensors.empty()) {
            EmitPendingBatch();
        }
        return;
    }

    LOG_WARN("GpuBatcherModule '{}': ignoring unsupported message payload ({})",
             GetModuleName(), inputMessage.ToString());
}

void GpuBatcherModule::ProcessMultiRoute(Message& inputMessage) {
    if (inputMessage.HasType<GpuFrame>()) {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        WaitInputReady(frame.readyEvent);
        const RouteEnqueueResult result =
            EnqueueRouteItem(m_routeFrames, frame.streamId, frame, RouteQueueCapacity());
        if (result == RouteEnqueueResult::kOutOfRange) {
            LOG_WARN("GpuBatcherModule '{}': dropping GpuFrame with streamId {} (routeCount {})",
                     GetModuleName(), frame.streamId, m_routeCount);
            ReportDroppedItems(1);
            return;
        }
        if (result == RouteEnqueueResult::kOverflow) {
            LOG_WARN("GpuBatcherModule '{}': route {} queue overflow (capacity {}), dropping oldest GpuFrame",
                     GetModuleName(), frame.streamId, RouteQueueCapacity());
            ReportDroppedItems(1);
        }
        TryEmitMultiRouteBatch();
        return;
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        WaitInputReady(tensor.readyEvent);
        const RouteEnqueueResult result =
            EnqueueRouteItem(m_routeTensors, tensor.streamId, tensor, RouteQueueCapacity());
        if (result == RouteEnqueueResult::kOutOfRange) {
            LOG_WARN("GpuBatcherModule '{}': dropping GpuTensor with streamId {} (routeCount {})",
                     GetModuleName(), tensor.streamId, m_routeCount);
            ReportDroppedItems(1);
            return;
        }
        if (result == RouteEnqueueResult::kOverflow) {
            LOG_WARN("GpuBatcherModule '{}': route {} queue overflow (capacity {}), dropping oldest GpuTensor",
                     GetModuleName(), tensor.streamId, RouteQueueCapacity());
            ReportDroppedItems(1);
        }
        TryEmitMultiRouteBatch();
        return;
    }

    if (inputMessage.HasType<GpuFlushSignal>()) {
        // A multi-route batch must always carry exactly routeCount items, so a
        // flush only emits when every route has something pending.
        TryEmitMultiRouteBatch();
        return;
    }

    LOG_WARN("GpuBatcherModule '{}': ignoring unsupported message payload ({})",
             GetModuleName(), inputMessage.ToString());
}

bool GpuBatcherModule::AllRoutesReady(const std::vector<std::deque<GpuTensor>>& queues) const {
    if (queues.size() != m_routeCount) {
        return false;
    }
    for (const auto& queue : queues) {
        if (queue.empty()) {
            return false;
        }
    }
    return true;
}

bool GpuBatcherModule::AllRoutesReady(const std::vector<std::deque<GpuFrame>>& queues) const {
    if (queues.size() != m_routeCount) {
        return false;
    }
    for (const auto& queue : queues) {
        if (queue.empty()) {
            return false;
        }
    }
    return true;
}

void GpuBatcherModule::TryEmitMultiRouteBatch() {
    // Tensors take priority; buffered frames wait for the next emission so that
    // one batch never mixes frames and tensors.
    if (AllRoutesReady(m_routeTensors)) {
        EmitMultiRouteTensorBatch();
        return;
    }
    if (AllRoutesReady(m_routeFrames)) {
        EmitMultiRouteFrameBatch();
    }
}

void GpuBatcherModule::EmitMultiRouteTensorBatch() {
    GpuBatch batch;
    batch.batchId = ++m_nextBatchId;
    batch.tensors.reserve(m_routeCount);
    batch.routeIds.reserve(m_routeCount);
    batch.frameIds.reserve(m_routeCount);
    for (std::size_t route = 0; route < m_routeCount; ++route) {
        batch.tensors.push_back(m_routeTensors[route].front());
        batch.routeIds.push_back(static_cast<std::uint32_t>(route));
        batch.frameIds.push_back(m_routeTensors[route].front().frameId);
        m_routeTensors[route].pop_front();
    }
    batch.readyEvent = RecordOutputReady();

    const std::size_t itemCount = batch.Size();
    Broadcast(MakeMessage(std::move(batch), GetModuleName()));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
    }
}

void GpuBatcherModule::EmitMultiRouteFrameBatch() {
    GpuBatch batch;
    batch.batchId = ++m_nextBatchId;
    batch.frames.reserve(m_routeCount);
    batch.routeIds.reserve(m_routeCount);
    batch.frameIds.reserve(m_routeCount);
    for (std::size_t route = 0; route < m_routeCount; ++route) {
        batch.frames.push_back(m_routeFrames[route].front());
        batch.routeIds.push_back(static_cast<std::uint32_t>(route));
        batch.frameIds.push_back(m_routeFrames[route].front().frameId);
        m_routeFrames[route].pop_front();
    }
    batch.readyEvent = RecordOutputReady();

    const std::size_t itemCount = batch.Size();
    Broadcast(MakeMessage(std::move(batch), GetModuleName()));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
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

void GpuBatcherModule::EmitPendingBatch() {
    GpuBatch batch;
    batch.batchId = ++m_nextBatchId;
    batch.frames.swap(m_pendingFrames);
    batch.tensors.swap(m_pendingTensors);
    batch.readyEvent = RecordOutputReady();

    const std::size_t itemCount = batch.Size();
    Broadcast(MakeMessage(std::move(batch), GetModuleName()));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
    }
}

} // namespace gpu
} // namespace nexusflow

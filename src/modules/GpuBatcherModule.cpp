#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

namespace nexusflow {
namespace gpu {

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
    return ErrorCode::SUCCESS;
}

ErrorCode GpuBatcherModule::OnGpuDeInit() {
    const std::size_t pendingCount = m_pendingFrames.size() + m_pendingTensors.size();
    if (pendingCount > 0) {
        LOG_WARN("GpuBatcherModule '{}': discarding {} buffered item(s) that were never flushed on deinit",
                 GetModuleName(), pendingCount);
        auto ctx = GetContext();
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricDroppedItemsTotal,
                                               static_cast<std::uint64_t>(pendingCount));
        }
    }
    m_pendingFrames.clear();
    m_pendingTensors.clear();
    return ErrorCode::SUCCESS;
}

void GpuBatcherModule::ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) {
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

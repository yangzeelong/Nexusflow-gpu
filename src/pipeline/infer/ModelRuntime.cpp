#include "pipeline/infer/ModelRuntime.hpp"

#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <sstream>
#include <utility>

namespace nexusflow {
namespace gpu {

namespace {

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

}  // namespace

ModelRuntime::~ModelRuntime() {
    Release();
}

std::unique_ptr<ModelRuntime> ModelRuntime::Build(std::uint64_t runtimeId,
                                                  const ModelEngineConfig& modelConfig,
                                                  const InferModuleConfig& moduleConfig,
                                                  std::string* error) {
    if (modelConfig.maxBatchSize < 1) {
        SetError(error, "modelConfig.maxBatchSize must be >= 1");
        return std::unique_ptr<ModelRuntime>();
    }
    if (modelConfig.deviceId < 0) {
        SetError(error, "modelConfig.deviceId must be >= 0");
        return std::unique_ptr<ModelRuntime>();
    }
    if (moduleConfig.numContexts < 1) {
        SetError(error, "moduleConfig.numContexts must be >= 1");
        return std::unique_ptr<ModelRuntime>();
    }

    std::unique_ptr<ModelRuntime> runtime(new ModelRuntime());
    runtime->m_runtimeId = runtimeId;
    runtime->m_modelConfig = modelConfig;
    runtime->m_deviceId = modelConfig.deviceId;
    runtime->m_maxBatchSize = modelConfig.maxBatchSize;

    if (!moduleConfig.cropFromObjects) {
        std::unique_ptr<FrameBatcher> batcher(new FrameBatcher());
        if (batcher->Configure(moduleConfig.BuildFrameBatcherConfig(modelConfig.maxBatchSize)) != ErrorCode::SUCCESS) {
            SetError(error, "FrameBatcher configuration failed");
            return std::unique_ptr<ModelRuntime>();
        }
        runtime->m_batcher = std::move(batcher);
    }

    std::unique_ptr<ModelEngine> engine(new ModelEngine());
    if (engine->LoadModel(modelConfig) != ErrorCode::SUCCESS) {
        SetError(error, "ModelEngine::LoadModel failed: " + engine->GetLastError());
        return std::unique_ptr<ModelRuntime>();
    }
    if (!engine->IsLoaded()) {
        SetError(error, "ModelEngine reported loaded=false after LoadModel");
        return std::unique_ptr<ModelRuntime>();
    }
    if (engine->MaxBatchSize() < modelConfig.maxBatchSize) {
        std::ostringstream oss;
        oss << "engine MaxBatchSize " << engine->MaxBatchSize() << " is smaller than configured "
            << modelConfig.maxBatchSize;
        SetError(error, oss.str());
        return std::unique_ptr<ModelRuntime>();
    }

    const std::vector<TensorBindingSpec> inputs = engine->GetInputSpecs();
    const std::vector<TensorBindingSpec> outputs = engine->GetOutputSpecs();
    if (inputs.empty() || outputs.empty()) {
        SetError(error, "ModelEngine must expose at least one input and one output binding");
        return std::unique_ptr<ModelRuntime>();
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].shape.empty() && inputs[i].shape[0] > 0 && inputs[i].shape[0] != modelConfig.maxBatchSize) {
            std::ostringstream oss;
            oss << "model input '" << inputs[i].name << "' static batch dimension " << inputs[i].shape[0]
                << " does not match configured maxBatchSize " << modelConfig.maxBatchSize;
            SetError(error, oss.str());
            return std::unique_ptr<ModelRuntime>();
        }
    }

    runtime->m_modelVersion = modelConfig.modelVersion.empty() ? engine->ModelVersion() : modelConfig.modelVersion;
    runtime->m_engine = std::move(engine);
    runtime->m_runners.reserve(static_cast<std::size_t>(moduleConfig.numContexts));

    for (int i = 0; i < moduleConfig.numContexts; ++i) {
        std::unique_ptr<InferContext> ctx = runtime->m_engine->CreateContext();
        if (!ctx) {
            std::ostringstream oss;
            oss << "CreateContext failed for runner " << i << ": " << runtime->m_engine->GetLastError();
            SetError(error, oss.str());
            runtime->Release();
            return std::unique_ptr<ModelRuntime>();
        }
        if (!ctx->GetCompletionEvent()) {
            SetError(error, "InferContext returned a null completion event");
            runtime->Release();
            return std::unique_ptr<ModelRuntime>();
        }
        std::shared_ptr<GpuEvent> preprocessEvent = GpuEvent::Create(modelConfig.deviceId, false);
        if (!preprocessEvent) {
            SetError(error, "failed to create preprocess completion event");
            runtime->Release();
            return std::unique_ptr<ModelRuntime>();
        }
        runtime->m_runners.push_back(InferRunner(std::move(ctx), std::move(preprocessEvent)));
    }

    return runtime;
}

void ModelRuntime::Release() {
    ScopedDeviceGuard guard(m_deviceId);

    // 1. Synchronize all runner streams before tearing down any in-flight work.
    for (std::size_t i = 0; i < m_runners.size(); ++i) {
        InferContext* ctx = m_runners[i].Context();
        if (ctx != nullptr && ctx->GetStream().IsValid()) {
            if (!ctx->GetStream().Synchronize()) {
                LOG_ERROR("ModelRuntime[id={}]: failed to synchronize runner {} stream during Release", m_runtimeId, i);
            }
        }
    }

    // 2. Reset all RunningBatches first (releases tensors, handles, FrameRefs).
    for (std::size_t i = 0; i < m_runners.size(); ++i) {
        m_runners[i].ResetBatch();
    }

    // 3. Clear buffered frames and chained upstream metadata.
    ClearBatcher();
    m_batcher.reset();

    // 4. Release InferRunners (preprocessEvent + InferContext) before ModelEngine.
    for (std::size_t i = 0; i < m_runners.size(); ++i) {
        m_runners[i].Release();
    }
    m_runners.clear();

    // 5. Destroy ModelEngine last.
    m_engine.reset();
}

InferRunner* ModelRuntime::FindIdleRunner() {
    for (std::size_t i = 0; i < m_runners.size(); ++i) {
        if (m_runners[i].IsIdle()) {
            return &m_runners[i];
        }
    }
    return nullptr;
}

bool ModelRuntime::HasIdleRunner() const {
    for (std::size_t i = 0; i < m_runners.size(); ++i) {
        if (m_runners[i].IsIdle()) {
            return true;
        }
    }
    return false;
}

bool ModelRuntime::HasBusyRunners() const {
    for (std::size_t i = 0; i < m_runners.size(); ++i) {
        if (m_runners[i].IsBusy()) {
            return true;
        }
    }
    return false;
}

std::size_t ModelRuntime::BusyRunnerCount() const {
    std::size_t count = 0;
    for (std::size_t i = 0; i < m_runners.size(); ++i) {
        if (m_runners[i].IsBusy()) {
            ++count;
        }
    }
    return count;
}

FrameBatchPushResult
ModelRuntime::PushFrame(std::uint32_t routeId, GpuFrame frame, std::shared_ptr<FrameResult> baseResult) {
    if (!m_batcher) {
        return FrameBatchPushResult::kFull;
    }
    const std::uint64_t routeEpoch = frame.EffectiveStamp().key.routeEpoch;
    const FrameBatchPushResult result = m_batcher->Push(routeId, std::move(frame));
    if (result == FrameBatchPushResult::kFull) {
        return result;
    }

    std::deque<ChainedMetaEntry>& queue = m_chainedQueues[routeId];
    if (result == FrameBatchPushResult::kDroppedOldestAccepted && !queue.empty()) {
        queue.pop_front();
    }
    ChainedMetaEntry entry;
    entry.routeEpoch = routeEpoch;
    entry.baseResult = std::move(baseResult);
    queue.push_back(std::move(entry));
    return result;
}

std::vector<BatchedFrame>
ModelRuntime::TakeBatch(bool force, std::vector<std::shared_ptr<FrameResult>>& outBaseResults) {
    outBaseResults.clear();
    if (!m_batcher) {
        return std::vector<BatchedFrame>();
    }
    std::vector<BatchedFrame> batch = m_batcher->TakeBatch(force);
    outBaseResults.reserve(batch.size());
    for (std::size_t i = 0; i < batch.size(); ++i) {
        std::shared_ptr<FrameResult> base;
        auto it = m_chainedQueues.find(batch[i].cameraId);
        if (it != m_chainedQueues.end() && !it->second.empty()) {
            base = std::move(it->second.front().baseResult);
            it->second.pop_front();
            if (it->second.empty()) {
                m_chainedQueues.erase(it);
            }
        }
        outBaseResults.push_back(std::move(base));
    }
    if (m_batcher->PendingFrames() == 0) {
        m_hasOldestBufferedAt = false;
    }
    return batch;
}

std::size_t ModelRuntime::PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch) {
    if (!m_batcher) {
        return 0u;
    }
    const std::size_t purged = m_batcher->PurgeRoute(routeId, maxRouteEpoch);
    auto it = m_chainedQueues.find(routeId);
    if (it != m_chainedQueues.end()) {
        std::deque<ChainedMetaEntry>& queue = it->second;
        auto newEnd = std::remove_if(queue.begin(), queue.end(), [maxRouteEpoch](const ChainedMetaEntry& entry) {
            return entry.routeEpoch <= maxRouteEpoch;
        });
        queue.erase(newEnd, queue.end());
        if (queue.empty()) {
            m_chainedQueues.erase(it);
        }
    }
    if (m_batcher->PendingFrames() == 0) {
        m_hasOldestBufferedAt = false;
    }
    return purged;
}

std::size_t ModelRuntime::ClearBatcher() {
    m_chainedQueues.clear();
    m_hasOldestBufferedAt = false;
    if (!m_batcher) {
        return 0u;
    }
    return m_batcher->Clear();
}

void ModelRuntime::MarkBufferedAt(std::chrono::steady_clock::time_point tp) {
    if (!m_hasOldestBufferedAt) {
        m_hasOldestBufferedAt = true;
        m_oldestBufferedAt = tp;
    }
}

void ModelRuntime::ResetBufferedTimer() {
    m_hasOldestBufferedAt = false;
}

void ModelRuntime::RefreshBufferedTimer(std::chrono::steady_clock::time_point now) {
    if (!HasBufferedFrames()) {
        m_hasOldestBufferedAt = false;
    } else {
        m_hasOldestBufferedAt = true;
        m_oldestBufferedAt = now;
    }
}

}  // namespace gpu
}  // namespace nexusflow

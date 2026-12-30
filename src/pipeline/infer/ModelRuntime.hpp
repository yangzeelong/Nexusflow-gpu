#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_MODEL_RUNTIME_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_MODEL_RUNTIME_HPP

#include "inference/ModelEngine.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/infer/InferModuleConfig.hpp"
#include "pipeline/infer/InferRunner.hpp"
#include "processing/FrameBatcher.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// One loaded model instance (1 ModelEngine + N InferRunners + optional FrameBatcher).
///
/// Built completely outside locks via Build(), then exclusively owned by the
/// worker thread. Release() always tears down GPU resources in strict reverse
/// order outside any lock: sync runner streams -> reset RunningBatches ->
/// clear FrameBatcher -> release InferRunners -> destroy ModelEngine.
class ModelRuntime {
public:
    ModelRuntime() = default;
    ~ModelRuntime();

    ModelRuntime(const ModelRuntime&) = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    /// Loads ModelEngine, creates numContexts InferRunners, and (when
    /// !moduleConfig.cropFromObjects) creates and configures FrameBatcher.
    /// Runs completely outside any lock. Returns nullptr on failure.
    static std::unique_ptr<ModelRuntime> Build(std::uint64_t runtimeId,
                                               const ModelEngineConfig& modelConfig,
                                               const InferModuleConfig& moduleConfig,
                                               std::string* error = nullptr);

    /// Synchronizes all runner streams and tears down resources in strict
    /// reverse order. Safe to call multiple times; must be called outside locks.
    void Release();

    std::uint64_t RuntimeId() const { return m_runtimeId; }
    const ModelEngineConfig& ModelConfig() const { return m_modelConfig; }
    const std::string& ModelVersion() const { return m_modelVersion; }
    int DeviceId() const { return m_deviceId; }
    int MaxBatchSize() const { return m_maxBatchSize; }

    ModelEngine* Engine() { return m_engine.get(); }
    const ModelEngine* Engine() const { return m_engine.get(); }

    std::vector<InferRunner>& Runners() { return m_runners; }
    const std::vector<InferRunner>& Runners() const { return m_runners; }

    InferRunner* FindIdleRunner();
    bool HasIdleRunner() const;
    bool HasBusyRunners() const;
    std::size_t BusyRunnerCount() const;

    FrameBatcher* Batcher() { return m_batcher.get(); }
    const FrameBatcher* Batcher() const { return m_batcher.get(); }

    /// Pushes one frame (and optional shallow-copied upstream FrameResult for
    /// full-frame chaining) into FrameBatcher in lockstep.
    FrameBatchPushResult PushFrame(std::uint32_t routeId, GpuFrame frame, std::shared_ptr<FrameResult> baseResult);

    /// Takes a batch from FrameBatcher together with parallel optional upstream
    /// FrameResult pointers.
    std::vector<BatchedFrame> TakeBatch(bool force, std::vector<std::shared_ptr<FrameResult>>& outBaseResults);

    /// Purges buffered frames for (routeId, <= maxRouteEpoch) in lockstep with
    /// chained upstream metadata and immediately releases FrameRefs.
    std::size_t PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch);

    /// Clears all buffered frames and chained upstream metadata.
    std::size_t ClearBatcher();

    bool HasBufferedFrames() const { return m_batcher && m_batcher->PendingFrames() > 0; }
    std::size_t BufferedFrameCount() const { return m_batcher ? m_batcher->PendingFrames() : 0u; }
    bool HasFullBatch() const { return m_batcher && m_batcher->HasFullBatch(); }

    bool HasOldestBufferedTime() const { return m_hasOldestBufferedAt; }
    std::chrono::steady_clock::time_point OldestBufferedAt() const { return m_oldestBufferedAt; }
    void MarkBufferedAt(std::chrono::steady_clock::time_point tp);
    void ResetBufferedTimer();
    void RefreshBufferedTimer(std::chrono::steady_clock::time_point now);

private:
    struct ChainedMetaEntry {
        std::uint64_t routeEpoch = 0;
        std::shared_ptr<FrameResult> baseResult;
    };

    std::uint64_t m_runtimeId = 0;
    ModelEngineConfig m_modelConfig;
    std::string m_modelVersion;
    int m_deviceId = 0;
    int m_maxBatchSize = 1;

    std::unique_ptr<ModelEngine> m_engine;
    std::vector<InferRunner> m_runners;
    std::unique_ptr<FrameBatcher> m_batcher;
    std::map<std::uint32_t, std::deque<ChainedMetaEntry>> m_chainedQueues;

    bool m_hasOldestBufferedAt = false;
    std::chrono::steady_clock::time_point m_oldestBufferedAt;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_MODEL_RUNTIME_HPP

#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_BATCH_EXECUTOR_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_BATCH_EXECUTOR_HPP

#include "core/StreamSignal.hpp"
#include "ops/IPostprocessor.hpp"
#include "ops/IPreprocessor.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/infer/CropBatchAggregator.hpp"
#include "pipeline/infer/InferModuleConfig.hpp"
#include "pipeline/infer/ModelRuntime.hpp"
#include "pipeline/infer/ReloadCoordinator.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>

namespace nexusflow {
namespace gpu {

/// Callbacks for lightweight metric reporting from BatchExecutor to its owning module.
struct BatchExecutorCallbacks {
    std::function<void(std::size_t sampleCount)> onBatchSubmitted;
    std::function<void(double latencyMs)> onBatchCompletedMs;
};

/// Worker-thread-exclusive, lock-free asynchronous inference execution engine.
///
/// Advances two-stage InferRunner state machines (kIdle -> kInferring ->
/// kPostprocessing -> kIdle), drives IPreprocessor / InferContext / IPostprocessor,
/// protects mid-submit failures via RAII StreamSyncGuard, tracks active and
/// retiring runtimes by uint64_t runtimeId, and collects completed
/// FrameResultBatches in completion-order FIFO for ADR-0004 single-output emission.
class BatchExecutor {
public:
    BatchExecutor() = default;
    ~BatchExecutor();

    BatchExecutor(const BatchExecutor&) = delete;
    BatchExecutor& operator=(const BatchExecutor&) = delete;

    void Configure(const std::string& moduleName,
                   const InferModuleConfig& config,
                   std::shared_ptr<IPreprocessor> preprocessor,
                   std::shared_ptr<IPostprocessor> postprocessor,
                   BatchExecutorCallbacks callbacks);

    void SetActiveRuntime(std::unique_ptr<ModelRuntime> runtime);

    ModelRuntime* ActiveRuntime() { return m_activeRuntime.get(); }
    const ModelRuntime* ActiveRuntime() const { return m_activeRuntime.get(); }
    ModelRuntime* RetiringRuntime() { return m_retiringRuntime.get(); }
    const ModelRuntime* RetiringRuntime() const { return m_retiringRuntime.get(); }

    StreamSignal& Signal() { return m_streamSignal; }
    const StreamSignal& Signal() const { return m_streamSignal; }

    CropBatchAggregator& CropAggregator() { return m_cropAggregator; }
    const CropBatchAggregator& CropAggregator() const { return m_cropAggregator; }

    /// Advances all busy InferRunners across retiringRuntime and activeRuntime.
    /// When @p terminalMode is true, non-blockingly discards completed/errored
    /// batches without invoking postprocessing or emitting results.
    void PollRunners(bool terminalMode);

    /// Submits ready full-frame batches or crop chunks to idle InferRunners.
    void SubmitReadyWork(bool forceFlushActive);

    /// Immediately force-flushes buffered work belonging to retiringRuntime
    /// (called right after a runtime reload swap).
    void FlushBuffered();

    /// Moves any FIFO-completed batches from CropBatchAggregator into readyEmissions.
    void CollectReadyCropBatches();

    /// Installs @p newRuntime as activeRuntime, demoting the previous active
    /// runtime to retiringRuntime if it still has work or releasing it outside
    /// locks immediately otherwise.
    void SwapActiveRuntime(std::unique_ptr<ModelRuntime> newRuntime, ReloadCoordinator* coordinator);

    /// Releases retiringRuntime outside locks once it has zero buffered frames,
    /// zero busy runners, and zero pending/running crop chunks.
    bool TryReleaseRetiring(ReloadCoordinator* coordinator);

    bool HasReadyEmission() const { return !m_readyEmissions.empty(); }
    std::size_t ReadyEmissionCount() const { return m_readyEmissions.size(); }
    FrameResultBatch PopReadyEmission();

    std::size_t BusyRunnerCount() const;
    std::size_t BufferedFrameCount() const;
    std::size_t WaitingCropBatchCount() const { return m_cropAggregator.PendingBatchCount(); }

    bool HasSubmittableCropChunkWithIdleRunner() const;
    bool IsActivePartialBatchDue(std::chrono::steady_clock::time_point now) const;
    std::chrono::steady_clock::time_point LastPollAt() const { return m_lastPollAt; }
    void MarkPolled(std::chrono::steady_clock::time_point now) { m_lastPollAt = now; }

    /// Purges buffered frames and unsubmitted crop batches matching
    /// (routeId, <= maxRouteEpoch). Returns total purged frames.
    std::size_t PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch);

    /// Discards host-side buffered/unsent/crop state after entering terminal state.
    /// Synchronizes runner streams first if crop batches are non-empty so running
    /// kernels never lose referenced source buffers. Returns dropped frame count.
    std::size_t DiscardHostStateAfterError();

    /// Synchronously waits for all running batches and tears down all host and
    /// GPU resources in strict §8.1 #3 order for DeInit(). Returns the number
    /// of dropped frames (buffered + unsent + running).
    std::size_t WaitRunningBatches(bool& outHadError);

private:
    void PollRuntimeNormal(ModelRuntime& runtime);
    void PollRuntimeTerminal(ModelRuntime& runtime);
    void SubmitFullFrameRuntime(ModelRuntime& runtime, bool forceFlush);
    void SubmitCropRuntime(ModelRuntime& runtime);
    void FinalizeCompletedBatch(RunningBatch& batch, PostprocessBatchResult&& decoded);
    bool RuntimeHasRetainedWork(const ModelRuntime& runtime) const;
    void SynchronizeRuntimeStreams(ModelRuntime* runtime);
    std::size_t WaitRuntimeForDeInit(ModelRuntime& runtime, bool& outHadError);

    std::string m_moduleName;
    InferModuleConfig m_config;
    std::shared_ptr<IPreprocessor> m_preprocessor;
    std::shared_ptr<IPostprocessor> m_postprocessor;
    BatchExecutorCallbacks m_callbacks;

    std::unique_ptr<ModelRuntime> m_activeRuntime;
    std::unique_ptr<ModelRuntime> m_retiringRuntime;
    StreamSignal m_streamSignal;
    CropBatchAggregator m_cropAggregator;
    std::deque<FrameResultBatch> m_readyEmissions;
    std::chrono::steady_clock::time_point m_lastPollAt;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_BATCH_EXECUTOR_HPP

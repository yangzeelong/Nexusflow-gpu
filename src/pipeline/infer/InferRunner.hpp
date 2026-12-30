#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_INFER_RUNNER_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_INFER_RUNNER_HPP

#include "core/GpuEvent.hpp"
#include "geometry/CoordTransform.hpp"
#include "inference/InferContext.hpp"
#include "ops/IPostprocessor.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Execution stage of one InferRunner slot.
enum class RunnerStage {
    kIdle = 0,
    kInferring,
    kPostprocessing,
};

/// Identifies which (frameIndex, objectIndex) inside a PendingCropBatch a
/// decoded crop sample maps back to.
struct CropTargetRef {
    std::size_t frameIndex = 0;
    std::size_t objectIndex = 0;
};

/// Active batch state held by one InferRunner while GPU inference or
/// asynchronous postprocessing is running.
struct RunningBatch {
    std::uint64_t runtimeId = 0;
    std::string modelVersion;
    bool isCropChunk = false;
    std::uint64_t cropBatchId = 0;
    std::size_t cropChunkIndex = 0;

    /// For full-frame batches: pre-built or shallow-copied upstream FrameResults.
    std::vector<FrameResult> baseFrames;
    /// For crop chunks: parallel target references back into CropBatchAggregator.
    std::vector<CropTargetRef> cropTargets;

    /// Input frames and preprocessed tensors retained until inference completes.
    std::vector<GpuFrame> retainedFrames;
    std::vector<GpuTensor> preprocessedInputs;

    std::vector<CoordTransform> transforms;
    std::vector<GpuTensor> inferOutputs;
    PostprocessAsyncHandle postHandle;
    std::chrono::steady_clock::time_point submittedAt;
};

/// Worker-thread-exclusive execution runner wrapping one InferContext, its
/// preprocess completion event, its two-stage runner state, and a unique_ptr
/// to its active RunningBatch (C++14 compliant, avoiding Optional).
class InferRunner {
public:
    InferRunner() = default;
    InferRunner(std::unique_ptr<InferContext> context, std::shared_ptr<GpuEvent> preprocessEvent);
    ~InferRunner();

    InferRunner(const InferRunner&) = delete;
    InferRunner& operator=(const InferRunner&) = delete;
    InferRunner(InferRunner&& other) noexcept;
    InferRunner& operator=(InferRunner&& other) noexcept;

    bool IsIdle() const { return m_stage == RunnerStage::kIdle; }
    bool IsBusy() const { return m_stage != RunnerStage::kIdle; }
    RunnerStage Stage() const { return m_stage; }
    void SetStage(RunnerStage stage) { m_stage = stage; }

    InferContext* Context() { return m_context.get(); }
    const InferContext* Context() const { return m_context.get(); }
    std::shared_ptr<GpuEvent> PreprocessEvent() const { return m_preprocessEvent; }
    std::shared_ptr<GpuEvent> CompletionEvent() const;

    RunningBatch* Batch() { return m_batch.get(); }
    const RunningBatch* Batch() const { return m_batch.get(); }

    void InstallBatch(std::unique_ptr<RunningBatch> batch, RunnerStage stage);
    void ResetBatch();

    /// Releases RunningBatch first, then preprocessEvent, then InferContext.
    /// Caller must ensure stream synchronization has completed beforehand.
    void Release();

private:
    std::unique_ptr<InferContext> m_context;
    std::shared_ptr<GpuEvent> m_preprocessEvent;
    RunnerStage m_stage = RunnerStage::kIdle;
    std::unique_ptr<RunningBatch> m_batch;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_INFER_RUNNER_HPP

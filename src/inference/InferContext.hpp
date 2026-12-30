#ifndef NEXUSFLOW_GPU_INFERENCE_INFER_CONTEXT_HPP
#define NEXUSFLOW_GPU_INFERENCE_INFER_CONTEXT_HPP

#include "core/GpuEvent.hpp"
#include "core/GpuMemoryPool.hpp"
#include "core/GpuStream.hpp"
#include "inference/ModelEngine.hpp"
#include "payload/GpuPayload.hpp"

#include <nexusflow/ErrorCode.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// One execution slot of a ModelEngine.
///
/// Each InferContext owns an independent stream, completion event, memory pool,
/// backend execution context, and output buffers. It is not a thread and does
/// not own a work queue: InferAsync() enqueues on its stream and returns
/// immediately.
///
/// Completion contract:
/// - InferAsync() rejects a busy context without disturbing the in-flight job.
/// - Outputs remain valid until the next successful InferAsync(). Parameter
///   validation failures (InferStatus::kInvalidInput) leave previously
///   completed Outputs() untouched and do NOT poison the context.
/// - The completion event is re-recorded for each job. Output GpuTensor objects
///   carry it in readyEvent, and the event is attached to input, staging and
///   output buffers used by the job so pool recycling is safe.
/// - A GPU/execution-context failure (InferStatus::kExecutionError) marks only
///   this context permanently failed; its later InferAsync() calls are rejected.
///   Other contexts of the same engine continue unaffected.
class InferContext {
public:
    ~InferContext();

    InferContext(const InferContext&) = delete;
    InferContext& operator=(const InferContext&) = delete;
    InferContext(InferContext&&) = delete;
    InferContext& operator=(InferContext&&) = delete;

    /// Validates and enqueues one batched inference job on the context stream.
    ///
    /// inputs has one GpuTensor per engine input, in engine input-spec order,
    /// and every tensor's shape[0] is the batch size B (1..maxBatchSize).
    /// Parameter validation errors and a busy context return FAILURE without
    /// marking the context failed. Real execution errors mark the context
    /// permanently failed and return FAILURE. On SUCCESS, outputs is populated
    /// with GPU tensors whose readyEvent is this context's completion event.
    ErrorCode InferAsync(const std::vector<GpuTensor>& inputs, std::vector<GpuTensor>& outputs);

    /// True while a submitted job has not yet been observed complete via
    /// QueryStatus(), Wait(), or a later InferAsync(). Non-blocking.
    bool IsInFlight() const;

    /// Non-blocking status of the current/last job. Discovers event errors and
    /// transitions this context into the failed state. Idle/no-job is kReady.
    GpuEventStatus QueryStatus() const;

    /// Blocks until the current job completes. Returns FAILURE (and marks the
    /// context failed) if event synchronization fails.
    ErrorCode Wait();

    /// Most recently completed outputs. The reference is valid until the next
    /// successful InferAsync(); callers may copy GpuTensor handles to keep
    /// buffers alive across later submissions, which always acquire fresh output
    /// buffers instead of overwriting old ones.
    const std::vector<GpuTensor>& Outputs() const;

    bool IsFailed() const;
    const std::string& GetLastError() const;

    GpuStream& GetStream();
    const GpuStream& GetStream() const;
    GpuMemoryPool& GetMemoryPool();
    const GpuMemoryPool& GetMemoryPool() const;
    std::shared_ptr<GpuEvent> GetCompletionEvent() const;

    std::uint64_t ContextId() const;
    int DeviceId() const;

private:
    friend class ModelEngine;

    struct Impl;

    explicit InferContext(std::shared_ptr<ModelEngine::Impl> engine);
    bool IsInitialized() const;
    void ReleaseResources();

    std::shared_ptr<ModelEngine::Impl> m_engine;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_INFER_CONTEXT_HPP

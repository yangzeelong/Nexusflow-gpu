#ifndef NEXUSFLOW_GPU_OPS_I_POSTPROCESSOR_HPP
#define NEXUSFLOW_GPU_OPS_I_POSTPROCESSOR_HPP

#include "core/GpuBuffer.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuMemoryPool.hpp"
#include "core/GpuStream.hpp"
#include "geometry/CoordTransform.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/ErrorCode.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Data-type-agnostic read-only host view of one sample's slice from a single
/// model output tensor.
struct HostTensorSlice {
    std::string name;
    DataType dtype = DataType::kFloat32;
    std::vector<std::int64_t> shape;
    const void* data = nullptr;
    std::size_t sizeBytes = 0;
};

/// Decoded per-sample output produced by an IPostprocessor in complete
/// source-image pixel space.
struct PostprocessSample {
    std::vector<ObjectInfo> objects;
    std::vector<AttrInfo> attrs;
};

using PostprocessBatchResult = std::vector<PostprocessSample>;

/// Input request to IPostprocessor::ProcessBatchAsync().
struct PostprocessRequest {
    std::vector<GpuTensor> outputs;
    /// Empty means identity transform for every sample; otherwise size must
    /// equal @ref sampleCount.
    std::vector<CoordTransform> transforms;
    std::size_t sampleCount = 0;
    std::string modelName;
    std::string modelVersion;
};

/// Shared asynchronous state owned by PostprocessAsyncHandle.
/// Subclasses that override ProcessBatchAsync() / TryGetResult() (e.g. GPU NMS
/// operators) derive from this struct so WaitResult() and event cleanup work
/// uniformly.
struct PostprocessStateBase {
    virtual ~PostprocessStateBase();

    std::shared_ptr<GpuEvent> completionEvent;
    std::vector<std::shared_ptr<GpuBuffer>> retainedBuffers;
    std::atomic<bool> completed{false};
    mutable std::mutex mutex;
    PostprocessBatchResult cachedResult;
    bool failed = false;
    std::string failureMessage;

    /// Removes @ref completionEvent from every retained buffer once that event
    /// is ready (pending or errored events stay attached inside GpuBuffer).
    void DetachCompletionEvents();
};

/// Opaque handle to one in-flight postprocessing job.
class PostprocessAsyncHandle {
public:
    PostprocessAsyncHandle() = default;
    explicit PostprocessAsyncHandle(std::shared_ptr<PostprocessStateBase> state) : m_state(std::move(state)) {}

    bool IsValid() const { return m_state != nullptr; }
    std::shared_ptr<PostprocessStateBase> State() const { return m_state; }
    void Reset() { m_state.reset(); }

private:
    std::shared_ptr<PostprocessStateBase> m_state;
};

/// Single-layer pluggable postprocessing interface.
///
/// The default ProcessBatchAsync() / TryGetResult() / WaitResult() flow copies
/// output tensors asynchronously to pinned host memory using 3 defensive
/// default-slicing rules, waits non-spinning via completionEvent->Synchronize(),
/// invokes DecodeSampleOnHost() per sample, stamps modelName/modelVersion, and
/// detaches completion events upon harvest.
///
/// Operators with GPU-accelerated decode/NMS or irregular variable-length
/// batched outputs may override ProcessBatchAsync() and TryGetResult().
class IPostprocessor {
public:
    virtual ~IPostprocessor() = default;

    /// Returns the registered name of this postprocessor (e.g. "yolov8_det").
    virtual std::string Name() const = 0;

    /// Validates and applies configuration. On failure, returns ErrorCode::FAILURE,
    /// writes an explanation to @p error (if non-null), and leaves previous valid
    /// configuration unchanged.
    virtual ErrorCode Configure(const Config& config, std::string* error = nullptr) = 0;

    /// Enqueues asynchronous postprocessing work on @p stream using @p scratchPool
    /// for pinned host and temporary device buffers. Rolls back cleanly (drains
    /// stream and detaches completion events) if submission throws.
    virtual PostprocessAsyncHandle
    ProcessBatchAsync(const PostprocessRequest& request, GpuStream& stream, GpuMemoryPool& scratchPool) const;

    /// Non-blocking harvest. Returns false while GPU work is pending, throws
    /// std::runtime_error on GPU or decode errors, and returns true with
    /// @p outResult populated (and cached for idempotent subsequent calls) once
    /// complete.
    virtual bool TryGetResult(const PostprocessAsyncHandle& handle, PostprocessBatchResult& outResult) const;

    /// Non-spinning blocking wait: synchronizes completionEvent directly and
    /// harvests the result via TryGetResult().
    virtual PostprocessBatchResult WaitResult(const PostprocessAsyncHandle& handle) const;

protected:
    /// Decodes a single sample on the host from its per-output slices and applies
    /// @p transform to map coordinates into complete source-image pixel space.
    virtual ErrorCode DecodeSampleOnHost(std::size_t sampleIndex,
                                         const std::vector<HostTensorSlice>& sampleSlices,
                                         const CoordTransform& transform,
                                         PostprocessSample& outSample,
                                         std::string* error) const = 0;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_I_POSTPROCESSOR_HPP

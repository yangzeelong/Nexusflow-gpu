#ifndef NEXUSFLOW_GPU_OPS_POSTPROCESS_OP_HPP
#define NEXUSFLOW_GPU_OPS_POSTPROCESS_OP_HPP

#include <nexusflow/ErrorCode.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Decoded model task handled by PostprocessOp. Embedding/feature outputs are
/// intentionally not a supported task.
enum class PostprocessKind {
    kDetection = 0,
    kPose,
    kClassification,
};

/// Configuration for PostprocessOp. Validation is kind-specific:
/// - kDetection validates format, nmsBackend, both thresholds and maxDetections.
/// - kPose validates both thresholds and maxDetections; format and nmsBackend
///   are ignored.
/// - kClassification ignores all tuning fields (format, nmsBackend, thresholds
///   and maxDetections).
/// Thresholds for detection/pose must be finite. Finite values outside [0,1]
/// are accepted for legacy configuration compatibility.
struct PostprocessConfig {
    PostprocessKind kind = PostprocessKind::kDetection;
    /// Detection decode format: "xyxy6" (default) or "yolov8".
    std::string format = "xyxy6";
    float scoreThreshold = 0.25f;
    float nmsIouThreshold = 0.45f;
    std::size_t maxDetections = 100;
    /// "cpu" (default) or "gpu" (CUDA device inputs only).
    std::string nmsBackend = "cpu";
};

/// Per-input identity attached to a PostprocessOp request.
struct PostprocessItem {
    FrameStamp stamp;
    FrameRef frameRef;
    std::uint32_t routeId = 0;
};

/// Input to PostprocessOp::Submit(): one tensor plus one identity entry per
/// batch dimension (or exactly one entry for a 2D/1D single-input tensor).
struct PostprocessInput {
    GpuTensor tensor;
    std::vector<PostprocessItem> items;
    /// When true, item.routeId is used as the result streamId (matching the
    /// legacy GpuPostprocessModule batch behaviour). When false the stamp's
    /// source id is used.
    bool hasRouteIds = false;

    /// Builds the single-item request used by the split single-frame path.
    static PostprocessInput FromTensor(const GpuTensor& tensor);
};

/// Output of a completed PostprocessOp job. Exactly one of detections / poses /
/// classifications is populated according to @ref kind.
struct PostprocessOutput {
    PostprocessKind kind = PostprocessKind::kDetection;
    DetectBatchResult detections;
    PoseBatchResult poses;
    ClassifyBatchResult classifications;
};

class PostprocessJob;

/// Asynchronous two-phase postprocessing operator.
///
/// Submit() enqueues decode / NMS / device-to-host work and records a completion
/// event; it never waits for the GPU. Completion is harvested separately:
/// - TryComplete() polls the completion event non-blockingly. It returns false
///   while pending, throws on a GPU error, and decodes the host-visible results
///   once ready. Calling it again returns the cached result.
/// - WaitAndComplete() is the blocking wrapper used by the legacy split
///   modules, which must emit their output within the same Process() call.
///
/// A job owns the input tensor reference, all scratch buffers, pinned host
/// buffers and the completion event for its whole lifetime, so it is safe to
/// keep many jobs in flight from one working thread.
class PostprocessOp {
public:
    explicit PostprocessOp(PostprocessConfig config = PostprocessConfig());

    /// Validates and stores @p config using the kind-specific rules documented
    /// on PostprocessConfig. Returns ErrorCode::FAILURE for an unsupported kind
    /// or an invalid kind-specific setting; a failed call leaves GetConfig()
    /// unchanged.
    ErrorCode Configure(const PostprocessConfig& config);
    const PostprocessConfig& GetConfig() const { return m_config; }

    /// Enqueues postprocessing for @p input on @p stream. @p scratchPool is
    /// used for device scratch and pinned host buffers; the job keeps every
    /// acquired buffer alive until it is destroyed. Input readiness must be
    /// visible on @p stream before this call (or carried by input.tensor's
    /// readyEvent, which this operator enqueues as a stream wait).
    std::shared_ptr<PostprocessJob> Submit(const PostprocessInput& input,
                                          GpuStream& stream,
                                          GpuMemoryPool& scratchPool);

    /// Non-blocking completion poll. Returns false while the job is pending.
    /// Throws std::runtime_error if the completion event reports an error.
    bool TryComplete(const PostprocessJob& job, PostprocessOutput& output);

    /// Blocking completion wait used by the legacy split modules. Throws
    /// std::runtime_error if the completion event fails.
    PostprocessOutput WaitAndComplete(const PostprocessJob& job);

    /// Utility exposed for the legacy GpuPostprocessModule and tests.
    static float ComputeIoU(const BoundingBox& a, const BoundingBox& b);

    /// Score filter + class-aware greedy NMS + top-K truncation. Shared by the
    /// CPU decode paths and exposed through GpuPostprocessModule for
    /// compatibility.
    static std::vector<Detection> ApplyNms(const std::vector<Detection>& raw,
                                           float scoreThreshold,
                                           float iouThreshold,
                                           std::size_t maxDetections);

private:
    PostprocessConfig m_config;
};

/// Opaque handle to one in-flight PostprocessOp job. Jobs are created only by
/// PostprocessOp::Submit(); the working thread owns them and may keep several
/// in flight concurrently.
class PostprocessJob {
public:
    struct State;

    PostprocessJob(const PostprocessJob&) = delete;
    PostprocessJob& operator=(const PostprocessJob&) = delete;
    ~PostprocessJob();

    PostprocessKind Kind() const;
    std::size_t ItemCount() const;
    bool IsCompleted() const;
    /// Non-blocking completion status. Returns kReady immediately once the job
    /// has been completed, otherwise queries the job's completion event.
    GpuEventStatus Status() const;
    std::shared_ptr<GpuEvent> ReadyEvent() const;

private:
    friend class PostprocessOp;
    explicit PostprocessJob(std::shared_ptr<State> state);
    std::shared_ptr<State> m_state;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_OPS_POSTPROCESS_OP_HPP

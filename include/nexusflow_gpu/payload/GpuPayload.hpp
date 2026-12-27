#ifndef NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP
#define NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP

#include <nexusflow/Message.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/payload/FrameIdentity.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

enum class PixelFormat {
    kUnknown = 0,
    kNV12,
    kRGB8,
    kBGR8,
    kRGBA8,
    kBGRA8,
    kRGBPlanarFP32,
};

enum class DataType {
    kUnknown = 0,
    kUInt8,
    kInt8,
    kInt32,
    kFloat16,
    kFloat32,
};

/// Returns byte size of one scalar element for @p dtype (0 for kUnknown).
std::size_t DataTypeSizeBytes(DataType dtype);

/// Immutable read-only original frame record referenced by FrameRef (ADR-001).
/// Replaces side-channel FrameCache for original image retention; non-visual
/// downstream sinks can drop their FrameRef via ReleaseImageRef() while keeping
/// the lightweight value-type FrameStamp.
struct FrameRecord {
    FrameStamp stamp;
    std::shared_ptr<GpuBuffer> buffer;
    std::shared_ptr<GpuEvent> readyEvent;
    int width = 0;
    int height = 0;
    int pitch = 0;
    PixelFormat format = PixelFormat::kUnknown;

    bool IsValid() const { return buffer != nullptr && buffer->IsValid(); }
};

using FrameRef = std::shared_ptr<const FrameRecord>;

/// Video/image frame residing in GPU memory.
///
/// Copying a GpuFrame (or broadcasting a Message holding it) only copies
/// shared_ptr handles (zero device memory copy). Independent device copies
/// are created explicitly via Message::Clone() -> CloneAble<GpuFrame>.
struct GpuFrame {
    std::shared_ptr<GpuBuffer> buffer;
    /// Optional event recorded by the producer stream; consumers should call
    /// stream.WaitEvent(*readyEvent) before reading @ref buffer.
    std::shared_ptr<GpuEvent> readyEvent;

    std::uint64_t frameId = 0;
    std::int64_t ptsUs = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    int width = 0;
    int height = 0;
    int pitch = 0;
    PixelFormat format = PixelFormat::kUnknown;

    FrameStamp EffectiveStamp() const { return ResolveFrameStamp(stamp, frameId, streamId, ptsUs); }
    void ReleaseImageRef() { frameRef.reset(); }
    bool IsValid() const { return buffer != nullptr && buffer->IsValid(); }
};

/// Multi-dimensional tensor residing in GPU memory.
struct GpuTensor {
    std::shared_ptr<GpuBuffer> buffer;
    std::shared_ptr<GpuEvent> readyEvent;

    std::vector<std::int64_t> shape;
    DataType dtype = DataType::kFloat32;
    std::string name;
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;

    FrameStamp EffectiveStamp() const { return ResolveFrameStamp(stamp, frameId, streamId, 0); }
    void ReleaseImageRef() { frameRef.reset(); }
    std::size_t ElementCount() const;
    std::size_t ExpectedBytes() const;
    bool IsValid() const { return buffer != nullptr && buffer->IsValid(); }
};

/// Kind of payload held inside a GpuBatchItem.
enum class GpuBatchItemKind {
    kFrame = 0,
    kTensor,
};

/// Single item inside a multi-frame GpuBatch (ADR-001).
/// Carries its own FrameStamp and routeId directly so per-item identity is never
/// guessed via `frameIdBase + b` or stored in error-prone parallel arrays.
struct GpuBatchItem {
    GpuBatchItemKind kind = GpuBatchItemKind::kTensor;
    GpuFrame frame;
    GpuTensor tensor;
    FrameStamp stamp;
    FrameRef frameRef;
    std::uint32_t routeId = 0;

    static GpuBatchItem FromFrame(GpuFrame f, std::uint32_t route = 0) {
        GpuBatchItem item;
        item.kind = GpuBatchItemKind::kFrame;
        item.stamp = f.EffectiveStamp();
        item.frameRef = f.frameRef;
        item.routeId = route;
        item.frame = std::move(f);
        item.frame.stamp = item.stamp;
        item.frame.frameId = item.stamp.key.frameIndex;
        item.frame.streamId = item.stamp.key.sourceId;
        item.frame.ptsUs = item.stamp.ptsUs;
        return item;
    }

    static GpuBatchItem FromTensor(GpuTensor t, std::uint32_t route = 0) {
        GpuBatchItem item;
        item.kind = GpuBatchItemKind::kTensor;
        item.stamp = t.EffectiveStamp();
        item.frameRef = t.frameRef;
        item.routeId = route;
        item.tensor = std::move(t);
        item.tensor.stamp = item.stamp;
        item.tensor.frameId = item.stamp.key.frameIndex;
        item.tensor.streamId = item.stamp.key.sourceId;
        return item;
    }

    void ReleaseImageRef() {
        frameRef.reset();
        frame.ReleaseImageRef();
        tensor.ReleaseImageRef();
    }
    bool IsFrame() const { return kind == GpuBatchItemKind::kFrame; }
    bool IsTensor() const { return kind == GpuBatchItemKind::kTensor; }
    bool IsValid() const { return IsFrame() ? frame.IsValid() : tensor.IsValid(); }
};

/// Aggregated multi-frame batch payload to satisfy NexusFlow's single-output-per-Process
/// contract (ADR-0004) while preserving explicit per-item identity (ADR-001).
///
/// Strictly represents multi-frame aggregation (single-frame multi-head outputs
/// use GpuMultiOutput instead).
struct GpuBatch {
    std::vector<GpuBatchItem> items;

    /// Optional packed output tensor(s) produced by a batched inference engine
    /// (e.g., TensorRT outputting a single [B, C, A] tensor for B items).
    /// When non-empty, `items` still carries all B per-item FrameStamp/routeId entries.
    std::vector<GpuTensor> packedOutputs;

    std::shared_ptr<GpuEvent> readyEvent;

    std::uint64_t batchId = 0;

    /// True when produced by a multi-route batcher (item.routeId is meaningful
    /// and should be propagated to DetectionBatch::routeIds).
    bool hasRouteIds = false;

    std::size_t Size() const { return items.size(); }
    bool Empty() const { return items.empty(); }
    bool HasPackedOutputs() const { return !packedOutputs.empty(); }
};

/// Single-frame multi-head inference output (ADR-001).
/// Keeps single-frame multi-output tensors strictly separate from multi-frame GpuBatch.
struct GpuMultiOutput {
    FrameStamp stamp;
    FrameRef frameRef;
    std::vector<GpuTensor> outputs;
    std::shared_ptr<GpuEvent> readyEvent;

    void ReleaseImageRef() {
        frameRef.reset();
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            outputs[i].ReleaseImageRef();
        }
    }
    std::size_t Size() const { return outputs.size(); }
    bool Empty() const { return outputs.empty(); }
};

/// Control signal asking a stateful GPU stage (such as GpuBatcherModule)
/// to flush any buffered partial batch immediately (regardless of maxWaitMs).
struct GpuFlushSignal {
    std::uint64_t flushId = 0;
};

/// In-band end-of-stream signal for a specific route (ADR-001).
/// Allows multi-route GpuBatcherModule to shrink effectiveTargetBatch =
/// min(activeRoutes, maxBatchSize) so finished routes do not stall live streams.
struct GpuEosSignal {
    std::uint32_t streamId = 0;
};

/// Kind of in-band dynamic route lifecycle control signal (v0.2.0).
enum class GpuRouteControlKind {
    kRouteAdded = 0,
    kRouteRemoved = 1,
};

/// Explicit in-band route hotplug control message carried along the static DAG
/// (ADR-002 / v0.2.0). Guarantees single-route causal order:
///   kRouteAdded(E) < all frames of E < kRouteRemoved(E) < kRouteAdded(E').
struct GpuRouteControlSignal {
    GpuRouteControlKind kind = GpuRouteControlKind::kRouteAdded;
    std::uint32_t routeId = 0;
    std::uint64_t routeEpoch = 0;
    std::uint64_t controlSeq = 0;

    bool operator==(const GpuRouteControlSignal& other) const {
        return kind == other.kind && routeId == other.routeId &&
               routeEpoch == other.routeEpoch && controlSeq == other.controlSeq;
    }
    bool operator!=(const GpuRouteControlSignal& other) const {
        return !(*this == other);
    }
};

/// Axis-aligned 2D bounding box in pixel or normalized coordinates.
struct BoundingBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

/// One object detection output produced by GpuPostprocessModule.
struct Detection {
    BoundingBox box;
    int classId = -1;
    float score = 0.0f;
};

/// Detections associated with a single frame.
struct FrameDetections {
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    std::vector<Detection> detections;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Batched detection results corresponding to a GpuBatch.
struct DetectionBatch {
    std::uint64_t batchId = 0;
    std::vector<FrameDetections> items;

    /// Route (input stream) each item came from, parallel to `items`. Empty for
    /// single-route batches.
    std::vector<std::uint32_t> routeIds;

    void ReleaseImageRefs() {
        for (std::size_t i = 0; i < items.size(); ++i) {
            items[i].ReleaseImageRef();
        }
    }
};

/// One 2D body keypoint, in the same coordinate space as the owning
/// PoseDetection box (the preprocessed model input, e.g. 640x640).
struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float score = 0.0f;
};

/// One person pose produced by GpuPosePostprocessModule: a bounding box plus the
/// COCO body keypoints (17 points for the standard YOLOv8-pose layout).
struct PoseDetection {
    BoundingBox box;
    float score = 0.0f;
    std::vector<Keypoint> keypoints;
};

/// Poses associated with a single frame.
struct FramePoses {
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    std::vector<PoseDetection> poses;

    void ReleaseImageRef() { frameRef.reset(); }
};

} // namespace gpu

// --- Explicit deep-clone specializations for nexusflow::Message::Clone() ---

template <>
struct CloneAble<gpu::GpuFrame> {
    static gpu::GpuFrame Clone(const gpu::GpuFrame& src);
};

template <>
struct CloneAble<gpu::GpuTensor> {
    static gpu::GpuTensor Clone(const gpu::GpuTensor& src);
};

template <>
struct CloneAble<gpu::GpuBatch> {
    static gpu::GpuBatch Clone(const gpu::GpuBatch& src);
};

template <>
struct CloneAble<gpu::GpuMultiOutput> {
    static gpu::GpuMultiOutput Clone(const gpu::GpuMultiOutput& src);
};

template <>
struct CloneAble<gpu::GpuRouteControlSignal> {
    static gpu::GpuRouteControlSignal Clone(const gpu::GpuRouteControlSignal& src);
};

} // namespace nexusflow

#endif // NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP

#ifndef NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP
#define NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP

#include <nexusflow/Message.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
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
    int width = 0;
    int height = 0;
    int pitch = 0;
    PixelFormat format = PixelFormat::kUnknown;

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

    std::size_t ElementCount() const;
    std::size_t ExpectedBytes() const;
    bool IsValid() const { return buffer != nullptr && buffer->IsValid(); }
};

/// Aggregated batch payload to satisfy NexusFlow's single-output-per-Process
/// contract (ADR-0004) while enabling batched GPU inference.
struct GpuBatch {
    std::vector<GpuFrame> frames;
    std::vector<GpuTensor> tensors;
    std::shared_ptr<GpuEvent> readyEvent;

    std::uint64_t batchId = 0;

    /// Route (input stream) each item came from, parallel to `frames` followed
    /// by `tensors`. Empty for single-route batches. A multi-route batcher fills
    /// it so downstream stages can split results back per stream.
    std::vector<std::uint32_t> routeIds;

    /// Source frameId of each item, parallel to `routeIds`. A batched inference
    /// engine only reports the first input's frameId on its output tensor, so
    /// downstream stages need this to restore per-item identity.
    std::vector<std::uint64_t> frameIds;

    std::size_t Size() const { return frames.size() + tensors.size(); }
    bool Empty() const { return frames.empty() && tensors.empty(); }
};

/// Control signal asking a stateful GPU stage (such as GpuBatcherModule)
/// to flush any buffered partial batch immediately.
struct GpuFlushSignal {
    std::uint64_t flushId = 0;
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
    std::vector<Detection> detections;
};

/// Batched detection results corresponding to a GpuBatch.
struct DetectionBatch {
    std::uint64_t batchId = 0;
    std::vector<FrameDetections> items;

    /// Route (input stream) each item came from, parallel to `items`. Empty for
    /// single-route batches.
    std::vector<std::uint32_t> routeIds;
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
    std::vector<PoseDetection> poses;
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

} // namespace nexusflow

#endif // NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP

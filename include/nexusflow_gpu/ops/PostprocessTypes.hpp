#ifndef NEXUSFLOW_GPU_OPS_POSTPROCESS_TYPES_HPP
#define NEXUSFLOW_GPU_OPS_POSTPROCESS_TYPES_HPP

#include <nexusflow_gpu/payload/GpuPayload.hpp>
#include <nexusflow_gpu/types/CoordTransform.hpp>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Raw result of postprocessing one model input (one frame or one ROI) for a
/// detection model. A DetectResult owns the detections produced for that input;
/// frame identity is carried by frameId/streamId/stamp/frameRef.
struct DetectResult {
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    std::vector<Detection> detections;
    /// Camera identity is independent of the legacy streamId/epoch fields.
    /// streamId is kept for split-pipeline consumers; the fusion module fills
    /// cameraId and modelVersion (identity/log metadata only).
    std::uint32_t cameraId = 0;
    std::string modelVersion;
    /// Full-frame geometry used to map boxes to source coordinates.
    CoordTransform transform;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Batch of raw detection results. This is only a vector alias, never a class.
using DetectBatchResult = std::vector<DetectResult>;

/// Raw result of postprocessing one model input (one frame or one ROI) for a
/// pose model. One PoseResult can contain several PoseDetection values.
struct PoseResult {
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    std::vector<PoseDetection> poses;
    std::uint32_t cameraId = 0;
    std::string modelVersion;
    CoordTransform transform;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Batch of raw pose results. This is only a vector alias, never a class.
using PoseBatchResult = std::vector<PoseResult>;

/// Raw result of postprocessing one model input for a classification model.
/// One input produces exactly one class decision.
struct ClassifyResult {
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    int classId = -1;
    float score = 0.0f;
    /// Per-class scores as read from the model output (no implicit softmax).
    std::vector<float> scores;
    /// Classification has no geometry: only identity/version metadata is added.
    std::uint32_t cameraId = 0;
    std::string modelVersion;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Batch of raw classification results. This is only a vector alias, never a
/// class.
using ClassifyBatchResult = std::vector<ClassifyResult>;

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_POSTPROCESS_TYPES_HPP

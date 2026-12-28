#ifndef NEXUSFLOW_GPU_OPS_CASCADE_TYPES_HPP
#define NEXUSFLOW_GPU_OPS_CASCADE_TYPES_HPP

#include <nexusflow_gpu/ops/PostprocessTypes.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// The secondary result attached to one primary detection. kNone means no
/// secondary result was produced; hasSecondary distinguishes that case from a
/// secondary task that ran successfully but returned no pose/sub-detections.
enum class DetectionAttrKind {
    kNone = 0,
    kClassification = 1,
    kPose = 2,
    kSubDetection = 3,
};

/// One primary detection and, optionally, the single secondary result computed
/// from that detection's ROI. All geometry is in complete-source-frame pixels.
///
/// If a primary batch contains a frame with no detections, it is represented
/// by one marker element with hasPrimary=false and only the frame identity and
/// version metadata populated. A secondary task that ran is represented by
/// hasSecondary=true, with its result fields empty when the model returned no
/// objects.
struct DetectionAttr {
    std::uint64_t frameId = 0;
    std::uint32_t cameraId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    std::string primaryModelVersion;

    bool hasPrimary = false;
    std::uint32_t detectionIndex = 0;
    Detection primary;

    bool hasSecondary = false;
    DetectionAttrKind kind = DetectionAttrKind::kNone;
    int classId = -1;
    float score = 0.0f;
    std::vector<float> classScores;
    std::vector<PoseDetection> poses;
    std::vector<Detection> subDetections;
    std::string secondaryModelVersion;
    /// ROI-space to complete-source-frame mapping, applied exactly once.
    CoordTransform transform;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Final cascade output. This is a vector alias, never a wrapper class, with
/// one logical value per primary batch. Elements preserve primary frame order
/// and then primary detection order; zero-detection frames use one
/// hasPrimary=false marker element.
using DetectionAttrBatch = std::vector<DetectionAttr>;

/// Returns a valid FrameRef from one frame group only.  Callers that have a
/// multi-frame DetectionAttrBatch must pass the group slice [first,last), never
/// search the complete batch (which could borrow another frame's image).
inline FrameRef FirstValidCascadeFrameRef(const std::vector<DetectionAttr>& attrs,
                                          std::size_t first,
                                          std::size_t last) {
    for (std::size_t i = first; i < last && i < attrs.size(); ++i) {
        if (attrs[i].frameRef && attrs[i].frameRef->IsValid()) {
            return attrs[i].frameRef;
        }
    }
    return first < last && first < attrs.size() ? attrs[first].frameRef : FrameRef();
}

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_OPS_CASCADE_TYPES_HPP

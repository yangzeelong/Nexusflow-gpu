#ifndef NEXUSFLOW_GPU_PAYLOAD_OBJECT_INFO_TYPES_HPP
#define NEXUSFLOW_GPU_PAYLOAD_OBJECT_INFO_TYPES_HPP

#include "geometry/GeometryTypes.hpp"
#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Single attribute result (classification / attribute / OCR / quality score / feature vector).
struct AttrInfo {
    std::string modelName;
    std::string modelVersion;
    int classId = -1;
    std::string label;
    float score = 0.0f;
    std::vector<float> scores;
    std::vector<float> feature;
};

/// Single detected or tracked object (flat storage, no nested subObjects).
/// All geometric coordinates are in complete source-image pixel space.
struct ObjectInfo {
    BoundingBox box;
    int classId = -1;
    std::string label;
    float score = 0.0f;
    int trackId = -1;
    int parentIndex = -1;
    std::string modelName;
    std::string modelVersion;
    std::vector<Keypoint> keypoints;
    std::vector<AttrInfo> attrs;
};

/// Single-frame inference and tracking result flowing through the pipeline.
struct FrameResult {
    std::uint32_t routeId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    int frameWidth = 0;
    int frameHeight = 0;
    std::vector<ObjectInfo> objects;
    std::vector<AttrInfo> attrs;

    void ReleaseImageRef() { frameRef.reset(); }
};

using FrameResultBatch = std::vector<FrameResult>;

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PAYLOAD_OBJECT_INFO_TYPES_HPP

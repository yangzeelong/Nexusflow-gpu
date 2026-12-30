#ifndef NEXUSFLOW_GPU_GEOMETRY_GEOMETRY_TYPES_HPP
#define NEXUSFLOW_GPU_GEOMETRY_GEOMETRY_TYPES_HPP

#include <cstddef>

namespace nexusflow {
namespace gpu {

/// Axis-aligned 2D bounding box in source-image pixel or normalized coordinates.
struct BoundingBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
};

/// One 2D keypoint with confidence score.
struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float score = 0.0f;
};

/// Source-image region of interest belonging to a specific frame in a batch.
struct RoiRect {
    std::size_t frameIndex = 0;
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_GEOMETRY_GEOMETRY_TYPES_HPP

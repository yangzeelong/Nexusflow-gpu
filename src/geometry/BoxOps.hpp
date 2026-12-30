#ifndef NEXUSFLOW_GPU_GEOMETRY_BOX_OPS_HPP
#define NEXUSFLOW_GPU_GEOMETRY_BOX_OPS_HPP

#include "geometry/GeometryTypes.hpp"

#include <cstddef>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace BoxOps {

/// Computes intersection-over-union for two axis-aligned boxes.
/// Returns 0.0f for non-overlapping, zero-area, inverted, or non-finite boxes.
float ComputeIoU(const BoundingBox& a, const BoundingBox& b);

/// Performs deterministic greedy non-maximum suppression and returns the kept
/// input indices in descending score order (ties broken by ascending original
/// index).
///
/// - Class-aware when @p classIds is non-null (only boxes with identical
///   classId suppress each other); class-agnostic when @p classIds is nullptr.
/// - Non-finite scores (NaN / Inf) are ignored.
/// - Returns empty when @p maxDetections == 0, inputs are empty, @p iouThreshold
///   is NaN, or parallel input vector sizes do not match.
std::vector<std::size_t> ApplyNmsIndices(const std::vector<BoundingBox>& boxes,
                                         const std::vector<float>& scores,
                                         float iouThreshold,
                                         std::size_t maxDetections,
                                         const std::vector<int>* classIds = nullptr);

/// Applies score thresholding (`score >= scoreThreshold`) followed by greedy
/// NMS, returning the kept input indices in descending score order (ties broken
/// by ascending original index).
std::vector<std::size_t> ApplyNms(const std::vector<BoundingBox>& boxes,
                                  const std::vector<float>& scores,
                                  float scoreThreshold,
                                  float iouThreshold,
                                  std::size_t maxDetections,
                                  const std::vector<int>* classIds = nullptr);

}  // namespace BoxOps
}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_GEOMETRY_BOX_OPS_HPP

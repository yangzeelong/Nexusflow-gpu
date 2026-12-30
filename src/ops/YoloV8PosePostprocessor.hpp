#ifndef NEXUSFLOW_GPU_OPS_YOLOV8_POSE_POSTPROCESSOR_HPP
#define NEXUSFLOW_GPU_OPS_YOLOV8_POSE_POSTPROCESSOR_HPP

#include "ops/IPostprocessor.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Configuration for the built-in "yolov8_pose" postprocessor.
struct YoloV8PoseConfig {
    float scoreThreshold = 0.25f;
    float nmsIouThreshold = 0.45f;
    std::size_t maxDetections = 100;
    std::vector<std::string> classNames;
};

/// Built-in "yolov8_pose" postprocessor supporting [B, C, A] and [C, A]
/// (C >= 8 && (C - 5) % 3 == 0, FP32). Performs class-agnostic NMS and maps
/// both bounding boxes and every keypoint (x, y) back to source-image space.
class YoloV8PosePostprocessor : public IPostprocessor {
public:
    YoloV8PosePostprocessor() = default;

    std::string Name() const override { return "yolov8_pose"; }

    ErrorCode Configure(const Config& config, std::string* error = nullptr) override;

    const YoloV8PoseConfig& GetConfig() const { return m_config; }

protected:
    ErrorCode DecodeSampleOnHost(std::size_t sampleIndex,
                                 const std::vector<HostTensorSlice>& sampleSlices,
                                 const CoordTransform& transform,
                                 PostprocessSample& outSample,
                                 std::string* error) const override;

private:
    YoloV8PoseConfig m_config;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_YOLOV8_POSE_POSTPROCESSOR_HPP

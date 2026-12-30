#ifndef NEXUSFLOW_GPU_OPS_YOLOV8_DET_POSTPROCESSOR_HPP
#define NEXUSFLOW_GPU_OPS_YOLOV8_DET_POSTPROCESSOR_HPP

#include "ops/IPostprocessor.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Configuration for the built-in "yolov8_det" postprocessor.
struct YoloV8DetConfig {
    float scoreThreshold = 0.25f;
    float nmsIouThreshold = 0.45f;
    std::size_t maxDetections = 100;
    std::string nmsBackend = "cpu";
    std::vector<std::string> classNames;
};

/// Built-in "yolov8_det" postprocessor supporting [B, C, A] and [C, A] (C >= 5, FP32)
/// with class-aware NMS on either CPU (base ProcessBatchAsync + DecodeSampleOnHost)
/// or GPU (CUDA LaunchDecodeYoloV8 + LaunchNms).
class YoloV8DetPostprocessor : public IPostprocessor {
public:
    YoloV8DetPostprocessor() = default;

    std::string Name() const override { return "yolov8_det"; }

    ErrorCode Configure(const Config& config, std::string* error = nullptr) override;

    const YoloV8DetConfig& GetConfig() const { return m_config; }

    PostprocessAsyncHandle
    ProcessBatchAsync(const PostprocessRequest& request, GpuStream& stream, GpuMemoryPool& scratchPool) const override;

    bool TryGetResult(const PostprocessAsyncHandle& handle, PostprocessBatchResult& outResult) const override;

protected:
    ErrorCode DecodeSampleOnHost(std::size_t sampleIndex,
                                 const std::vector<HostTensorSlice>& sampleSlices,
                                 const CoordTransform& transform,
                                 PostprocessSample& outSample,
                                 std::string* error) const override;

private:
    YoloV8DetConfig m_config;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_YOLOV8_DET_POSTPROCESSOR_HPP

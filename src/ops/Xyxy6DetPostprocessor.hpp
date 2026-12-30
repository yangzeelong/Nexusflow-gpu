#ifndef NEXUSFLOW_GPU_OPS_XYXY6_DET_POSTPROCESSOR_HPP
#define NEXUSFLOW_GPU_OPS_XYXY6_DET_POSTPROCESSOR_HPP

#include "ops/IPostprocessor.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Configuration for the built-in "xyxy6_det" postprocessor.
struct Xyxy6DetConfig {
    float scoreThreshold = 0.25f;
    float nmsIouThreshold = 0.45f;
    std::size_t maxDetections = 100;
    std::string nmsBackend = "cpu";
    std::vector<std::string> classNames;
};

/// Built-in "xyxy6_det" postprocessor supporting [B, N, 6] and [N, 6] (FP32)
/// rows of (x1, y1, x2, y2, score, classId) with class-aware NMS on CPU or GPU.
class Xyxy6DetPostprocessor : public IPostprocessor {
public:
    Xyxy6DetPostprocessor() = default;

    std::string Name() const override { return "xyxy6_det"; }

    ErrorCode Configure(const Config& config, std::string* error = nullptr) override;

    const Xyxy6DetConfig& GetConfig() const { return m_config; }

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
    Xyxy6DetConfig m_config;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_XYXY6_DET_POSTPROCESSOR_HPP

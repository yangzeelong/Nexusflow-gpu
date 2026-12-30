#ifndef NEXUSFLOW_GPU_OPS_RESIZE_NORM_PREPROCESSOR_HPP
#define NEXUSFLOW_GPU_OPS_RESIZE_NORM_PREPROCESSOR_HPP

#include "ops/IPreprocessor.hpp"

#include <array>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Configuration for the built-in "resize_norm" preprocessor.
struct ResizeNormConfig {
    int targetWidth = 640;
    int targetHeight = 640;
    bool swapRB = false;
    float scale = 1.0f / 255.0f;
    std::array<float, 3> mean{{0.0f, 0.0f, 0.0f}};
    std::array<float, 3> std{{1.0f, 1.0f, 1.0f}};
    std::string outputName = "input";
};

/// Built-in "resize_norm" preprocessor performing nearest-neighbor resize,
/// optional R/B channel swap, and per-channel normalization to NCHW FP32.
///
/// On CUDA builds with device-resident frames, executes asynchronously via the
/// CUDA preprocess kernels. When any referenced frame is host-resident or on
/// CPU-only builds, preserves the single-batch Host fallback optimization.
class ResizeNormPreprocessor : public IPreprocessor {
public:
    ResizeNormPreprocessor() = default;

    std::string Name() const override { return "resize_norm"; }

    ErrorCode Configure(const Config& config, std::string* error = nullptr) override;

    const ResizeNormConfig& GetConfig() const { return m_config; }

    PreprocessBatchOutput
    ProcessBatchAsync(const PreprocessInput& input, GpuMemoryPool& outputPool, GpuStream& stream) const override;

protected:
    std::vector<SampleTensorDesc> DescribeSampleOutput() const override;

    ErrorCode ProcessSampleAsync(const GpuFrame& frame,
                                 const CropRect* crop,
                                 std::size_t sampleIndex,
                                 std::vector<GpuTensor>& batchOutputs,
                                 CoordTransform& outTransform,
                                 GpuStream& stream,
                                 std::string* error) const override;

private:
    ResizeNormConfig m_config;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_RESIZE_NORM_PREPROCESSOR_HPP

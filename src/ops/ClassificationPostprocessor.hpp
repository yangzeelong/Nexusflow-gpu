#ifndef NEXUSFLOW_GPU_OPS_CLASSIFICATION_POSTPROCESSOR_HPP
#define NEXUSFLOW_GPU_OPS_CLASSIFICATION_POSTPROCESSOR_HPP

#include "ops/IPostprocessor.hpp"

#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Configuration for the built-in "classification" postprocessor.
struct ClassificationConfig {
    std::vector<std::string> classNames;
};

/// Built-in "classification" postprocessor supporting [B, numClasses], [numClasses],
/// [B, numClasses, 1], and [B, 1, numClasses] (FP32, numClasses >= 1).
/// Emits raw float scores (no implicit softmax) and argmax classId/score in AttrInfo.
class ClassificationPostprocessor : public IPostprocessor {
public:
    ClassificationPostprocessor() = default;

    std::string Name() const override { return "classification"; }

    ErrorCode Configure(const Config& config, std::string* error = nullptr) override;

    const ClassificationConfig& GetConfig() const { return m_config; }

protected:
    ErrorCode DecodeSampleOnHost(std::size_t sampleIndex,
                                 const std::vector<HostTensorSlice>& sampleSlices,
                                 const CoordTransform& transform,
                                 PostprocessSample& outSample,
                                 std::string* error) const override;

private:
    ClassificationConfig m_config;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_CLASSIFICATION_POSTPROCESSOR_HPP

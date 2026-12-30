#ifndef NEXUSFLOW_GPU_INFERENCE_TENSOR_SPEC_HPP
#define NEXUSFLOW_GPU_INFERENCE_TENSOR_SPEC_HPP

#include "payload/GpuPayload.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Inclusive [minShape, maxShape] bounds for one optimization profile.
struct TensorProfileRange {
    std::vector<std::int64_t> minShape;
    std::vector<std::int64_t> maxShape;
};

/// Describes one input or output tensor binding of an inference model.
/// Dynamic dimensions (e.g. dynamic batch or spatial dimensions) are represented by -1.
struct TensorBindingSpec {
    std::string name;
    DataType dtype = DataType::kFloat32;
    std::vector<std::int64_t> shape;
    bool isInput = true;
    // Optional shape bounds for optimization profile 0
    // or a mock profile. Empty when unconstrained / static-only.
    std::vector<std::int64_t> minShape;
    std::vector<std::int64_t> maxShape;
    // Optional per-profile bounds indexed by optimization profile [0..nbProfiles-1].
    std::vector<TensorProfileRange> profileRanges;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_TENSOR_SPEC_HPP

#ifndef NEXUSFLOW_GPU_INFERENCE_TENSORRT_INFERENCE_ENGINE_HPP
#define NEXUSFLOW_GPU_INFERENCE_TENSORRT_INFERENCE_ENGINE_HPP

#include <nexusflow_gpu/inference/IInferenceEngine.hpp>

#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// NVIDIA TensorRT 10/11 inference backend registered under `"tensorrt"`.
///
/// Uses the modern TensorRT enqueueV3 / named-tensor API (no legacy bindings).
/// Compiled only when NF_GPU_ENABLE_TENSORRT=ON (NF_GPU_HAS_TENSORRT=1).
class TensorRtInferenceEngine : public IInferenceEngine {
public:
    TensorRtInferenceEngine();
    ~TensorRtInferenceEngine() override;

    std::string BackendName() const override { return "tensorrt"; }

    ErrorCode Load(const InferenceEngineConfig& config) override;
    void Unload() override;
    bool IsLoaded() const override;

    std::vector<TensorBindingSpec> GetInputSpecs() const override;
    std::vector<TensorBindingSpec> GetOutputSpecs() const override;

    ErrorCode InferAsync(const std::vector<GpuTensor>& inputs,
                         std::vector<GpuTensor>& outputs,
                         GpuStream& stream) override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_INFERENCE_TENSORRT_INFERENCE_ENGINE_HPP

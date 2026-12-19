#ifndef NEXUSFLOW_GPU_INFERENCE_MOCK_INFERENCE_ENGINE_HPP
#define NEXUSFLOW_GPU_INFERENCE_MOCK_INFERENCE_ENGINE_HPP

#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>

#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Built-in reference/testing backend registered under `"mock"`.
///
/// Copies each input GpuTensor into a pooled output GpuTensor asynchronously
/// on the provided GpuStream, allowing full pipeline verification without
/// requiring TensorRT or an NPU SDK.
class MockInferenceEngine : public IInferenceEngine {
public:
    MockInferenceEngine() = default;
    ~MockInferenceEngine() override { Unload(); }

    std::string BackendName() const override { return "mock"; }

    ErrorCode Load(const InferenceEngineConfig& config) override;
    void Unload() override;
    bool IsLoaded() const override { return m_loaded; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override { return m_inputSpecs; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return m_outputSpecs; }

    ErrorCode InferAsync(const std::vector<GpuTensor>& inputs,
                         std::vector<GpuTensor>& outputs,
                         GpuStream& stream) override;

private:
    bool m_loaded = false;
    InferenceEngineConfig m_config;
    std::unique_ptr<GpuMemoryPool> m_outputPool;
    std::vector<TensorBindingSpec> m_inputSpecs;
    std::vector<TensorBindingSpec> m_outputSpecs;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_INFERENCE_MOCK_INFERENCE_ENGINE_HPP

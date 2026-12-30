#ifndef NEXUSFLOW_GPU_INFERENCE_BACKENDS_MOCK_MODEL_BACKEND_HPP
#define NEXUSFLOW_GPU_INFERENCE_BACKENDS_MOCK_MODEL_BACKEND_HPP

#include "inference/IModelBackend.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Deterministic copy/fill model backend for unit tests and CPU-only builds.
///
/// Supported backendOptions:
/// - "mock.input.shape" (default "-1,3,8,8"; "-1" allowed in any dimension)
/// - "mock.output.shape" (default = input shape; leading "-1" is dynamic batch)
/// - "mock.output.fill" (finite float constant; disables copy mode)
/// - "mock.input.profile.minShape" / "mock.input.profile.maxShape" (optional pair)
class MockModelBackend : public IModelBackend {
public:
    MockModelBackend() = default;
    ~MockModelBackend() override = default;

    std::string BackendName() const override;
    ErrorCode LoadModel(const ModelEngineConfig& config, std::string* error) override;
    bool IsLoaded() const override;
    int DeviceId() const override;
    int MaxBatchSize() const override;
    std::vector<TensorBindingSpec> GetInputSpecs() const override;
    std::vector<TensorBindingSpec> GetOutputSpecs() const override;
    int OptimizationProfileCount() const override;
    std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& stream, std::string* error) override;

private:
    struct SharedState;
    class ContextBackend;

    mutable std::mutex m_mutex;
    std::shared_ptr<SharedState> m_state;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_BACKENDS_MOCK_MODEL_BACKEND_HPP

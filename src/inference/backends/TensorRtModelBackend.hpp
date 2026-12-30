#ifndef NEXUSFLOW_GPU_INFERENCE_BACKENDS_TENSORRT_MODEL_BACKEND_HPP
#define NEXUSFLOW_GPU_INFERENCE_BACKENDS_TENSORRT_MODEL_BACKEND_HPP

#include "inference/IModelBackend.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// TensorRT 10 (enqueueV3) model backend supporting 1-Engine : N-Context.
///
/// For dynamic-shape engines, each live InferContext leases one unique
/// optimization profile [0..nbProfiles-1], bound explicitly via
/// setOptimizationProfileAsync(). Requesting more concurrent contexts than
/// optimization profiles fails fast in CreateContext().
///
/// For static-shape engines, multiple concurrent contexts may share the engine
/// without requiring multiple optimization profiles.
///
/// Compiles cleanly when NF_GPU_HAS_TENSORRT=0 or NF_GPU_HAS_CUDA=0; in that
/// configuration LoadModel() returns ErrorCode::FAILURE with a clear diagnostic.
class TensorRtModelBackend : public IModelBackend {
public:
    TensorRtModelBackend() = default;
    ~TensorRtModelBackend() override = default;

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

#endif  // NEXUSFLOW_GPU_INFERENCE_BACKENDS_TENSORRT_MODEL_BACKEND_HPP

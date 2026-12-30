#ifndef NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_IMPL_HPP
#define NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_IMPL_HPP

#include "inference/IModelBackend.hpp"
#include "inference/ModelEngine.hpp"
#include "inference/TensorSpec.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

struct ModelEngine::Impl {
    mutable std::mutex mutex;
    bool loaded = false;
    std::string lastError;
    std::string backendName;
    int deviceId = 0;
    int maxBatchSize = 0;
    int optimizationProfileCount = 0;
    std::string modelVersion;
    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
    std::shared_ptr<IModelBackend> backend;
    std::atomic<std::size_t> activeContexts{0};
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_IMPL_HPP

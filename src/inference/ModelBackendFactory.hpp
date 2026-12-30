#ifndef NEXUSFLOW_GPU_INFERENCE_MODEL_BACKEND_FACTORY_HPP
#define NEXUSFLOW_GPU_INFERENCE_MODEL_BACKEND_FACTORY_HPP

#include "inference/IModelBackend.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Thread-safe Meyer singleton factory for IModelBackend implementations.
///
/// Built-in backends ("mock" and "tensorrt") are self-registered inside the
/// private constructor so direct unit tests work without calling
/// RegisterBuiltinGpuModules() and static library linkers cannot drop them.
class ModelBackendFactory {
public:
    using CreatorFunc = std::function<std::unique_ptr<IModelBackend>()>;

    static ModelBackendFactory& GetInstance();

    ModelBackendFactory(const ModelBackendFactory&) = delete;
    ModelBackendFactory& operator=(const ModelBackendFactory&) = delete;

    void Register(const std::string& backendName, CreatorFunc creator);
    bool Unregister(const std::string& backendName);
    bool HasBackend(const std::string& backendName) const;
    std::unique_ptr<IModelBackend> Create(const std::string& backendName) const;
    std::vector<std::string> ListBackends() const;

private:
    ModelBackendFactory();

    mutable std::mutex m_mutex;
    std::unordered_map<std::string, CreatorFunc> m_creators;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_MODEL_BACKEND_FACTORY_HPP

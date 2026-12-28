#include <nexusflow_gpu/inference/IInferenceEngine.hpp>

#include <nexusflow/Logging.hpp>

#include <mutex>

namespace nexusflow {
namespace gpu {

namespace {

std::mutex& FactoryMutex() {
    static std::mutex s_mutex;
    return s_mutex;
}

}  // namespace

InferenceEngineFactory& InferenceEngineFactory::GetInstance() {
    static InferenceEngineFactory s_instance;
    return s_instance;
}

void InferenceEngineFactory::Register(const std::string& backendName, CreatorFunc creator) {
    if (backendName.empty() || !creator) {
        LOG_WARN("InferenceEngineFactory::Register ignored invalid backend '{}'", backendName);
        return;
    }
    std::lock_guard<std::mutex> lock(FactoryMutex());
    m_creators[backendName] = std::move(creator);
}

bool InferenceEngineFactory::HasBackend(const std::string& backendName) const {
    std::lock_guard<std::mutex> lock(FactoryMutex());
    return m_creators.find(backendName) != m_creators.end();
}

std::unique_ptr<IInferenceEngine> InferenceEngineFactory::Create(const std::string& backendName) const {
    CreatorFunc creator;
    {
        std::lock_guard<std::mutex> lock(FactoryMutex());
        auto it = m_creators.find(backendName);
        if (it == m_creators.end()) {
            LOG_ERROR("InferenceEngineFactory: unknown backend '{}'", backendName);
            return nullptr;
        }
        creator = it->second;
    }
    return creator();
}

std::vector<std::string> InferenceEngineFactory::ListBackends() const {
    std::lock_guard<std::mutex> lock(FactoryMutex());
    std::vector<std::string> names;
    names.reserve(m_creators.size());
    for (auto it = m_creators.begin(); it != m_creators.end(); ++it) {
        names.push_back(it->first);
    }
    return names;
}

}  // namespace gpu
}  // namespace nexusflow

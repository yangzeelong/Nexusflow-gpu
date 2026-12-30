#include "inference/ModelBackendFactory.hpp"

#include "inference/backends/MockModelBackend.hpp"
#include "inference/backends/TensorRtModelBackend.hpp"

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <utility>

namespace nexusflow {
namespace gpu {

ModelBackendFactory::ModelBackendFactory() {
    m_creators["mock"] = []() { return std::unique_ptr<IModelBackend>(new MockModelBackend()); };
    m_creators["tensorrt"] = []() { return std::unique_ptr<IModelBackend>(new TensorRtModelBackend()); };
}

ModelBackendFactory& ModelBackendFactory::GetInstance() {
    static ModelBackendFactory s_instance;
    return s_instance;
}

void ModelBackendFactory::Register(const std::string& backendName, CreatorFunc creator) {
    if (backendName.empty() || !creator) {
        LOG_WARN("ModelBackendFactory::Register ignored invalid backend '{}'", backendName);
        return;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_creators[backendName] = std::move(creator);
}

bool ModelBackendFactory::Unregister(const std::string& backendName) {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_creators.erase(backendName) > 0;
}

bool ModelBackendFactory::HasBackend(const std::string& backendName) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_creators.find(backendName) != m_creators.end();
}

std::unique_ptr<IModelBackend> ModelBackendFactory::Create(const std::string& backendName) const {
    CreatorFunc creator;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_creators.find(backendName);
        if (it == m_creators.end()) {
            return std::unique_ptr<IModelBackend>();
        }
        creator = it->second;
    }
    return creator();
}

std::vector<std::string> ModelBackendFactory::ListBackends() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    std::vector<std::string> names;
    names.reserve(m_creators.size());
    for (auto it = m_creators.begin(); it != m_creators.end(); ++it) {
        names.push_back(it->first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

}  // namespace gpu
}  // namespace nexusflow

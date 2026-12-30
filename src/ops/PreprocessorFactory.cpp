#include "ops/PreprocessorFactory.hpp"

#include "ops/ResizeNormPreprocessor.hpp"

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <utility>

namespace nexusflow {
namespace gpu {

PreprocessorFactory::PreprocessorFactory() {
    m_creators["resize_norm"] = []() { return std::unique_ptr<IPreprocessor>(new ResizeNormPreprocessor()); };
}

PreprocessorFactory& PreprocessorFactory::GetInstance() {
    static PreprocessorFactory s_instance;
    return s_instance;
}

void PreprocessorFactory::Register(const std::string& name, CreatorFunc creator) {
    if (name.empty() || !creator) {
        LOG_WARN("PreprocessorFactory::Register ignored invalid preprocessor '{}'", name);
        return;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_creators[name] = std::move(creator);
}

bool PreprocessorFactory::Unregister(const std::string& name) {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_creators.erase(name) > 0;
}

bool PreprocessorFactory::HasPreprocessor(const std::string& name) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_creators.find(name) != m_creators.end();
}

std::unique_ptr<IPreprocessor> PreprocessorFactory::Create(const std::string& name) const {
    CreatorFunc creator;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_creators.find(name);
        if (it == m_creators.end()) {
            return std::unique_ptr<IPreprocessor>();
        }
        creator = it->second;
    }
    return creator();
}

std::vector<std::string> PreprocessorFactory::ListPreprocessors() const {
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

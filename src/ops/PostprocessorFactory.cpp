#include "ops/PostprocessorFactory.hpp"

#include "ops/ClassificationPostprocessor.hpp"
#include "ops/Xyxy6DetPostprocessor.hpp"
#include "ops/YoloV8DetPostprocessor.hpp"
#include "ops/YoloV8PosePostprocessor.hpp"

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <utility>

namespace nexusflow {
namespace gpu {

PostprocessorFactory::PostprocessorFactory() {
    m_creators["yolov8_det"] = []() { return std::unique_ptr<IPostprocessor>(new YoloV8DetPostprocessor()); };
    m_creators["xyxy6_det"] = []() { return std::unique_ptr<IPostprocessor>(new Xyxy6DetPostprocessor()); };
    m_creators["yolov8_pose"] = []() { return std::unique_ptr<IPostprocessor>(new YoloV8PosePostprocessor()); };
    m_creators["classification"] = []() { return std::unique_ptr<IPostprocessor>(new ClassificationPostprocessor()); };
}

PostprocessorFactory& PostprocessorFactory::GetInstance() {
    static PostprocessorFactory s_instance;
    return s_instance;
}

void PostprocessorFactory::Register(const std::string& name, CreatorFunc creator) {
    if (name.empty() || !creator) {
        LOG_WARN("PostprocessorFactory::Register ignored invalid postprocessor '{}'", name);
        return;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_creators[name] = std::move(creator);
}

bool PostprocessorFactory::Unregister(const std::string& name) {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_creators.erase(name) > 0;
}

bool PostprocessorFactory::HasPostprocessor(const std::string& name) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_creators.find(name) != m_creators.end();
}

std::unique_ptr<IPostprocessor> PostprocessorFactory::Create(const std::string& name) const {
    CreatorFunc creator;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_creators.find(name);
        if (it == m_creators.end()) {
            return std::unique_ptr<IPostprocessor>();
        }
        creator = it->second;
    }
    return creator();
}

std::vector<std::string> PostprocessorFactory::ListPostprocessors() const {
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

#ifndef NEXUSFLOW_GPU_OPS_POSTPROCESSOR_FACTORY_HPP
#define NEXUSFLOW_GPU_OPS_POSTPROCESSOR_FACTORY_HPP

#include "ops/IPostprocessor.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Thread-safe Meyer singleton factory for IPostprocessor implementations.
///
/// Built-in postprocessors ("yolov8_det", "xyxy6_det", "yolov8_pose",
/// "classification") are self-registered inside the private constructor so
/// direct unit tests work without calling RegisterBuiltinGpuModules() and
/// static library linkers cannot drop them.
class PostprocessorFactory {
public:
    using CreatorFunc = std::function<std::unique_ptr<IPostprocessor>()>;

    static PostprocessorFactory& GetInstance();

    PostprocessorFactory(const PostprocessorFactory&) = delete;
    PostprocessorFactory& operator=(const PostprocessorFactory&) = delete;

    void Register(const std::string& name, CreatorFunc creator);
    bool Unregister(const std::string& name);
    bool HasPostprocessor(const std::string& name) const;
    std::unique_ptr<IPostprocessor> Create(const std::string& name) const;
    std::vector<std::string> ListPostprocessors() const;

private:
    PostprocessorFactory();

    mutable std::mutex m_mutex;
    std::unordered_map<std::string, CreatorFunc> m_creators;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_POSTPROCESSOR_FACTORY_HPP

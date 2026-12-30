#ifndef NEXUSFLOW_GPU_OPS_PREPROCESSOR_FACTORY_HPP
#define NEXUSFLOW_GPU_OPS_PREPROCESSOR_FACTORY_HPP

#include "ops/IPreprocessor.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Thread-safe Meyer singleton factory for IPreprocessor implementations.
///
/// Built-in preprocessors ("resize_norm") are self-registered inside the
/// private constructor so direct unit tests work without calling
/// RegisterBuiltinGpuModules() and static library linkers cannot drop them.
class PreprocessorFactory {
public:
    using CreatorFunc = std::function<std::unique_ptr<IPreprocessor>()>;

    static PreprocessorFactory& GetInstance();

    PreprocessorFactory(const PreprocessorFactory&) = delete;
    PreprocessorFactory& operator=(const PreprocessorFactory&) = delete;

    void Register(const std::string& name, CreatorFunc creator);
    bool Unregister(const std::string& name);
    bool HasPreprocessor(const std::string& name) const;
    std::unique_ptr<IPreprocessor> Create(const std::string& name) const;
    std::vector<std::string> ListPreprocessors() const;

private:
    PreprocessorFactory();

    mutable std::mutex m_mutex;
    std::unordered_map<std::string, CreatorFunc> m_creators;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_PREPROCESSOR_FACTORY_HPP

#ifndef NEXUSFLOW_GPU_MODULES_GPU_MODULE_SCHEMA_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_MODULE_SCHEMA_HPP

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Scalar parameter type for C++ module configuration schemas (ADR-001 M1).
enum class ParamType {
    kInt = 0,
    kFloat,
    kBool,
    kString,
};

/// Describes one configuration key accepted by a formal GPU module.
struct ParamSchema {
    std::string name;
    ParamType type = ParamType::kString;
    std::string defaultValue;
    std::string description;
    bool required = false;
};

/// Describes a formal module registered with ModuleFactory.
struct ModuleSchema {
    std::string typeName;
    std::string description;
    std::vector<ParamSchema> params;
};

/// Thread-safe registry of C++ parameter schemas for formal GPU modules.
class GpuModuleSchemaRegistry {
public:
    static GpuModuleSchemaRegistry& GetInstance();

    void Register(ModuleSchema schema);
    bool Find(const std::string& typeName, ModuleSchema& outSchema) const;
    std::vector<ModuleSchema> GetAll() const;

private:
    GpuModuleSchemaRegistry() = default;
    mutable std::mutex m_mutex;
    std::unordered_map<std::string, ModuleSchema> m_schemas;
};

/// Built-in schemas for modules whose headers are intentionally independent of
/// the schema registry. The schema strings describe the configuration keys
/// read by their Configure() implementations (including v0.3 cascade options
/// on GpuModelInferModule).
ModuleSchema BuildGpuModelInferModuleSchema();
ModuleSchema BuildGpuPosePostprocessModuleSchema();
ModuleSchema BuildGpuPostprocessModuleSchema();
ModuleSchema BuildGpuPreprocessModuleSchema();

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_GPU_MODULE_SCHEMA_HPP

#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>

#include <utility>

namespace nexusflow {
namespace gpu {

GpuModuleSchemaRegistry& GpuModuleSchemaRegistry::GetInstance() {
    static GpuModuleSchemaRegistry instance;
    return instance;
}

void GpuModuleSchemaRegistry::Register(ModuleSchema schema) {
    if (schema.typeName.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_schemas[schema.typeName] = std::move(schema);
}

bool GpuModuleSchemaRegistry::Find(const std::string& typeName, ModuleSchema& outSchema) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto it = m_schemas.find(typeName);
    if (it == m_schemas.end()) {
        return false;
    }
    outSchema = it->second;
    return true;
}

std::vector<ModuleSchema> GpuModuleSchemaRegistry::GetAll() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    std::vector<ModuleSchema> out;
    out.reserve(m_schemas.size());
    for (const auto& entry : m_schemas) {
        out.push_back(entry.second);
    }
    return out;
}

} // namespace gpu
} // namespace nexusflow

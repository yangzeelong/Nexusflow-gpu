#include <nexusflow_gpu/GpuExtension.hpp>

#include "pipeline/framework/GpuModuleSchema.hpp"
#include "pipeline/infer/GpuInferModule.hpp"
#include "pipeline/sink/GpuStructuredOutputModule.hpp"
#include "pipeline/sink/GpuTilingOsdModule.hpp"
#include "pipeline/source/MultiStreamSourceModule.hpp"
#include "pipeline/tracker/ByteTrackModule.hpp"

#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Version.hpp>

namespace nexusflow {
namespace gpu {

const char* ExtensionVersion() {
    return NF_GPU_VERSION;
}

bool HasCudaSupport() {
#if NF_GPU_HAS_CUDA
    return true;
#else
    return false;
#endif
}

std::string CoreReleaseVersion() {
    return NEXUSFLOW_RELEASE_VERSION;
}

void RegisterBuiltinGpuModules() {
    auto& moduleFactory = nexusflow::ModuleFactory::GetInstance();
    moduleFactory.Register<ByteTrackModule>("ByteTrackModule");
    moduleFactory.Register<GpuInferModule>("GpuInferModule");
    moduleFactory.Register<GpuStructuredOutputModule>("GpuStructuredOutputModule");
    moduleFactory.Register<GpuTilingOsdModule>("GpuTilingOsdModule");
    moduleFactory.Register<MultiStreamSourceModule>("MultiStreamSourceModule");

    auto& schemaRegistry = GpuModuleSchemaRegistry::GetInstance();
    schemaRegistry.Register(ByteTrackModule::GetSchema());
    schemaRegistry.Register(GpuInferModule::GetSchema());
    schemaRegistry.Register(GpuStructuredOutputModule::GetSchema());
    schemaRegistry.Register(GpuTilingOsdModule::GetSchema());
    schemaRegistry.Register(MultiStreamSourceModule::GetSchema());
}

}  // namespace gpu
}  // namespace nexusflow

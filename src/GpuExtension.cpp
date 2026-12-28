#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/inference/MockInferenceEngine.hpp>
#include <nexusflow_gpu/inference/TensorRtInferenceEngine.hpp>
#include <nexusflow_gpu/modules/ByteTrackModule.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuModelInferModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>
#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>
#include <nexusflow_gpu/modules/MultiStreamSourceModule.hpp>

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
    moduleFactory.Register<GpuBatcherModule>("GpuBatcherModule");
    moduleFactory.Register<GpuInferModule>("GpuInferModule");
    moduleFactory.Register<GpuModelInferModule>("GpuModelInferModule");
    moduleFactory.Register<GpuPosePostprocessModule>("GpuPosePostprocessModule");
    moduleFactory.Register<GpuPostprocessModule>("GpuPostprocessModule");
    moduleFactory.Register<GpuPreprocessModule>("GpuPreprocessModule");
    moduleFactory.Register<GpuStructuredOutputModule>("GpuStructuredOutputModule");
    moduleFactory.Register<GpuTilingOsdModule>("GpuTilingOsdModule");
    moduleFactory.Register<MultiStreamSourceModule>("MultiStreamSourceModule");

    auto& schemaRegistry = GpuModuleSchemaRegistry::GetInstance();
    schemaRegistry.Register(ByteTrackModule::GetSchema());
    schemaRegistry.Register(BuildGpuModelInferModuleSchema());
    schemaRegistry.Register(BuildGpuPosePostprocessModuleSchema());
    schemaRegistry.Register(BuildGpuPostprocessModuleSchema());
    schemaRegistry.Register(BuildGpuPreprocessModuleSchema());
    schemaRegistry.Register(GpuStructuredOutputModule::GetSchema());
    schemaRegistry.Register(GpuTilingOsdModule::GetSchema());
    schemaRegistry.Register(MultiStreamSourceModule::GetSchema());

    auto& engineFactory = InferenceEngineFactory::GetInstance();
    engineFactory.Register("mock", []() { return std::unique_ptr<IInferenceEngine>(new MockInferenceEngine()); });
#if NF_GPU_HAS_TENSORRT
    engineFactory.Register("tensorrt",
                           []() { return std::unique_ptr<IInferenceEngine>(new TensorRtInferenceEngine()); });
#endif
}

}  // namespace gpu
}  // namespace nexusflow

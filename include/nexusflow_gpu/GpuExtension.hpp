#ifndef NEXUSFLOW_GPU_EXTENSION_HPP
#define NEXUSFLOW_GPU_EXTENSION_HPP

#include <string>

namespace nexusflow {
namespace gpu {

/// Returns the GPU extension version string.
const char* ExtensionVersion();

/// Returns whether CUDA support was enabled at compile time.
bool HasCudaSupport();

/// Returns the underlying NexusFlow release version string.
std::string CoreReleaseVersion();

/// Registers built-in GPU modules (e.g. GpuBatcherModule) with nexusflow::ModuleFactory.
/// Safe to call multiple times.
void RegisterBuiltinGpuModules();

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_EXTENSION_HPP

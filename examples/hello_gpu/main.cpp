#include <nexusflow_gpu/GpuExtension.hpp>

#include <nexusflow/Logging.hpp>

int main() {
    LOG_INFO("Nexusflow-gpu v{} (NexusFlow core {}, CUDA={})",
             nexusflow::gpu::ExtensionVersion(),
             nexusflow::gpu::CoreReleaseVersion(),
             nexusflow::gpu::HasCudaSupport() ? "ON" : "OFF");
    return 0;
}

#include <nexusflow_gpu/core/GpuDevice.hpp>

#include <nexusflow/Logging.hpp>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

#if !NF_GPU_HAS_CUDA
thread_local int g_mockCurrentDevice = 0;
#endif

}  // namespace

int GpuDevice::GetDeviceCount() {
#if NF_GPU_HAS_CUDA
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        if (err != cudaErrorNoDevice) {
            LOG_WARN("cudaGetDeviceCount failed: {}", cudaGetErrorString(err));
        }
        return 0;
    }
    return count;
#else
    return 1;
#endif
}

bool GpuDevice::HasHardwareDevice() {
#if NF_GPU_HAS_CUDA
    return GetDeviceCount() > 0;
#else
    return false;
#endif
}

bool GpuDevice::SetCurrentDevice(int deviceId) {
    if (deviceId < 0) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    cudaError_t err = cudaSetDevice(deviceId);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaSetDevice({}) failed: {}", deviceId, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    g_mockCurrentDevice = deviceId;
    return true;
#endif
}

int GpuDevice::GetCurrentDevice() {
#if NF_GPU_HAS_CUDA
    int deviceId = 0;
    cudaError_t err = cudaGetDevice(&deviceId);
    if (err != cudaSuccess) {
        return -1;
    }
    return deviceId;
#else
    return g_mockCurrentDevice;
#endif
}

GpuDeviceInfo GpuDevice::GetDeviceInfo(int deviceId) {
    GpuDeviceInfo info;
    info.deviceId = deviceId;
#if NF_GPU_HAS_CUDA
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, deviceId);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaGetDeviceProperties({}) failed: {}", deviceId, cudaGetErrorString(err));
        info.deviceId = -1;
        info.isMock = false;
        return info;
    }
    info.name = prop.name;
    info.totalMemoryBytes = prop.totalGlobalMem;
    info.computeMajor = prop.major;
    info.computeMinor = prop.minor;
    info.isMock = false;
#else
    info.name = "MockGpuDevice";
    info.totalMemoryBytes = static_cast<std::size_t>(4ULL * 1024ULL * 1024ULL * 1024ULL);
    info.computeMajor = 0;
    info.computeMinor = 0;
    info.isMock = true;
#endif
    return info;
}

ScopedDeviceGuard::ScopedDeviceGuard(int deviceId) {
    m_previousDeviceId = GpuDevice::GetCurrentDevice();
    if (m_previousDeviceId == deviceId) {
        m_valid = (deviceId >= 0);
        m_switched = false;
        return;
    }
    m_valid = GpuDevice::SetCurrentDevice(deviceId);
    m_switched = m_valid && (m_previousDeviceId >= 0);
}

ScopedDeviceGuard::~ScopedDeviceGuard() {
    if (m_switched) {
        GpuDevice::SetCurrentDevice(m_previousDeviceId);
    }
}

}  // namespace gpu
}  // namespace nexusflow

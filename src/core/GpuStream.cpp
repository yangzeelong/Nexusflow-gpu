#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>

#include <nexusflow/Logging.hpp>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

std::shared_ptr<GpuStream> GpuStream::Create(int deviceId) {
    std::shared_ptr<GpuStream> stream(new GpuStream(deviceId));
    if (!stream->IsValid()) {
        return nullptr;
    }
    return stream;
}

GpuStream::GpuStream(int deviceId) : m_deviceId(deviceId) {
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(deviceId);
    if (!guard.IsValid()) {
        return;
    }
    cudaStream_t rawStream = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&rawStream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaStreamCreateWithFlags failed on device {}: {}", deviceId, cudaGetErrorString(err));
        return;
    }
    m_handle = static_cast<void*>(rawStream);
    m_valid = true;
#else
    m_valid = (deviceId >= 0);
#endif
}

GpuStream::~GpuStream() {
#if NF_GPU_HAS_CUDA
    if (m_handle != nullptr) {
        ScopedDeviceGuard guard(m_deviceId);
        cudaStream_t rawStream = static_cast<cudaStream_t>(m_handle);
        cudaError_t err = cudaStreamDestroy(rawStream);
        if (err != cudaSuccess) {
            LOG_WARN("cudaStreamDestroy failed: {}", cudaGetErrorString(err));
        }
        m_handle = nullptr;
    }
#endif
    m_valid = false;
}

bool GpuStream::WaitEvent(const GpuEvent& event) const {
    if (!m_valid || !event.IsValid() || event.HasTestErrorOverride()) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    cudaStream_t rawStream = static_cast<cudaStream_t>(m_handle);
    cudaEvent_t rawEvent = static_cast<cudaEvent_t>(event.NativeHandle());
    cudaError_t err = cudaStreamWaitEvent(rawStream, rawEvent, 0);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaStreamWaitEvent failed: {}", cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    return true;
#endif
}

bool GpuStream::Synchronize() const {
    if (!m_valid) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    cudaStream_t rawStream = static_cast<cudaStream_t>(m_handle);
    cudaError_t err = cudaStreamSynchronize(rawStream);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaStreamSynchronize failed: {}", cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    return true;
#endif
}

bool GpuStream::Query() const {
    if (!m_valid) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    cudaStream_t rawStream = static_cast<cudaStream_t>(m_handle);
    cudaError_t err = cudaStreamQuery(rawStream);
    return err == cudaSuccess;
#else
    return true;
#endif
}

}  // namespace gpu
}  // namespace nexusflow

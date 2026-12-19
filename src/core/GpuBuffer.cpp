#include <nexusflow_gpu/core/GpuBuffer.hpp>

#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow/Logging.hpp>

#include <atomic>
#include <cstdlib>
#include <cstring>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

std::uint64_t GpuBuffer::NextBufferId() {
    static std::atomic<std::uint64_t> s_nextId{0};
    return s_nextId.fetch_add(1, std::memory_order_relaxed) + 1;
}

std::shared_ptr<GpuBuffer> GpuBuffer::Allocate(std::size_t bytes, int deviceId, MemoryType type) {
    if (bytes == 0 || deviceId < 0) {
        return nullptr;
    }

    void* ptr = nullptr;
    Deleter deleter;

#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(deviceId);
    if (!guard.IsValid()) {
        return nullptr;
    }
    cudaError_t err = cudaSuccess;
    if (type == MemoryType::kDevice) {
        err = cudaMalloc(&ptr, bytes);
        deleter = [deviceId](void* p) {
            ScopedDeviceGuard releaseGuard(deviceId);
            cudaFree(p);
        };
    } else if (type == MemoryType::kPinnedHost) {
        err = cudaMallocHost(&ptr, bytes);
        deleter = [](void* p) { cudaFreeHost(p); };
    } else {
        err = cudaMallocManaged(&ptr, bytes);
        deleter = [deviceId](void* p) {
            ScopedDeviceGuard releaseGuard(deviceId);
            cudaFree(p);
        };
    }
    if (err != cudaSuccess || ptr == nullptr) {
        LOG_ERROR("GpuBuffer::Allocate({} bytes, device {}) failed: {}", bytes, deviceId, cudaGetErrorString(err));
        return nullptr;
    }
#else
    ptr = std::malloc(bytes);
    if (ptr == nullptr) {
        LOG_ERROR("GpuBuffer::Allocate({} bytes) mock malloc failed", bytes);
        return nullptr;
    }
    std::memset(ptr, 0, bytes);
    deleter = [](void* p) { std::free(p); };
#endif

    return std::shared_ptr<GpuBuffer>(new GpuBuffer(ptr, bytes, deviceId, type, std::move(deleter)));
}

std::shared_ptr<GpuBuffer> GpuBuffer::WrapExternal(void* ptr,
                                                   std::size_t bytes,
                                                   int deviceId,
                                                   MemoryType type,
                                                   Deleter deleter) {
    if (ptr == nullptr || bytes == 0 || deviceId < 0) {
        return nullptr;
    }
    return std::shared_ptr<GpuBuffer>(new GpuBuffer(ptr, bytes, deviceId, type, std::move(deleter)));
}

GpuBuffer::GpuBuffer(void* ptr, std::size_t bytes, int deviceId, MemoryType type, Deleter deleter)
    : m_ptr(ptr),
      m_sizeBytes(bytes),
      m_deviceId(deviceId),
      m_type(type),
      m_id(NextBufferId()),
      m_deleter(std::move(deleter)) {}

GpuBuffer::~GpuBuffer() {
    if (m_ptr != nullptr && m_deleter) {
        m_deleter(m_ptr);
    }
    m_ptr = nullptr;
    m_sizeBytes = 0;
}

bool GpuBuffer::CopyFromHost(const void* src, std::size_t bytes, const GpuStream* stream) {
    if (!IsValid() || src == nullptr || bytes > m_sizeBytes) {
        return false;
    }
    if (bytes == 0) {
        return true;
    }
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(m_deviceId);
    cudaMemcpyKind kind = (m_type == MemoryType::kPinnedHost) ? cudaMemcpyHostToHost : cudaMemcpyHostToDevice;
    cudaError_t err = cudaSuccess;
    if (stream != nullptr && stream->IsValid()) {
        err = cudaMemcpyAsync(m_ptr, src, bytes, kind, static_cast<cudaStream_t>(stream->NativeHandle()));
    } else {
        err = cudaMemcpy(m_ptr, src, bytes, kind);
        if (err == cudaSuccess) {
            // Ensure device writes are visible to cudaStreamNonBlocking streams
            // (cudaMemcpy H2D may return before DMA completes for small transfers).
            err = cudaStreamSynchronize(nullptr);
        }
    }
    if (err != cudaSuccess) {
        LOG_ERROR("GpuBuffer::CopyFromHost failed: {}", cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    (void)stream;
    std::memcpy(m_ptr, src, bytes);
    return true;
#endif
}

bool GpuBuffer::CopyToHost(void* dst, std::size_t bytes, const GpuStream* stream) const {
    if (!IsValid() || dst == nullptr || bytes > m_sizeBytes) {
        return false;
    }
    if (bytes == 0) {
        return true;
    }
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(m_deviceId);
    cudaMemcpyKind kind = (m_type == MemoryType::kPinnedHost) ? cudaMemcpyHostToHost : cudaMemcpyDeviceToHost;
    cudaError_t err = cudaSuccess;
    if (stream != nullptr && stream->IsValid()) {
        err = cudaMemcpyAsync(dst, m_ptr, bytes, kind, static_cast<cudaStream_t>(stream->NativeHandle()));
    } else {
        err = cudaMemcpy(dst, m_ptr, bytes, kind);
    }
    if (err != cudaSuccess) {
        LOG_ERROR("GpuBuffer::CopyToHost failed: {}", cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    (void)stream;
    std::memcpy(dst, m_ptr, bytes);
    return true;
#endif
}

bool GpuBuffer::CopyFrom(const GpuBuffer& src, const GpuStream* stream) {
    if (!IsValid() || !src.IsValid() || src.SizeBytes() > m_sizeBytes) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(m_deviceId);
    cudaMemcpyKind kind = cudaMemcpyDefault;
    cudaError_t err = cudaSuccess;
    if (stream != nullptr && stream->IsValid()) {
        err = cudaMemcpyAsync(m_ptr, src.Data(), src.SizeBytes(), kind,
                              static_cast<cudaStream_t>(stream->NativeHandle()));
    } else {
        err = cudaMemcpy(m_ptr, src.Data(), src.SizeBytes(), kind);
        if (err == cudaSuccess) {
            // Ensure D2D copy is visible to cudaStreamNonBlocking streams.
            err = cudaStreamSynchronize(nullptr);
        }
    }
    if (err != cudaSuccess) {
        LOG_ERROR("GpuBuffer::CopyFrom failed: {}", cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    (void)stream;
    std::memcpy(m_ptr, src.Data(), src.SizeBytes());
    return true;
#endif
}

std::shared_ptr<GpuBuffer> GpuBuffer::Clone(const GpuStream* stream) const {
    if (!IsValid()) {
        return nullptr;
    }
    auto copy = Allocate(m_sizeBytes, m_deviceId, m_type);
    if (!copy) {
        return nullptr;
    }
    if (!copy->CopyFrom(*this, stream)) {
        return nullptr;
    }
    return copy;
}

} // namespace gpu
} // namespace nexusflow

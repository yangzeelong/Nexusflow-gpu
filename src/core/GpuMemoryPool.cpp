#include <nexusflow_gpu/core/GpuMemoryPool.hpp>

#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow/Logging.hpp>

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

constexpr std::size_t kMinBucketBytes = 256;

std::size_t RoundUpBucket(std::size_t bytes) {
    if (bytes <= kMinBucketBytes) {
        return kMinBucketBytes;
    }
    // Round up to next power of two for small/medium allocations (<= 4 MiB),
    // and to 1 MiB multiples above 4 MiB to limit internal fragmentation.
    constexpr std::size_t kPow2Limit = 4u * 1024u * 1024u;
    if (bytes <= kPow2Limit) {
        std::size_t bucket = kMinBucketBytes;
        while (bucket < bytes) {
            bucket <<= 1;
        }
        return bucket;
    }
    constexpr std::size_t kAlign = 1024u * 1024u;
    return ((bytes + kAlign - 1u) / kAlign) * kAlign;
}

void* AllocateRaw(std::size_t bytes, int deviceId, MemoryType type) {
    void* ptr = nullptr;
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(deviceId);
    if (!guard.IsValid()) {
        return nullptr;
    }
    cudaError_t err = cudaSuccess;
    if (type == MemoryType::kDevice) {
        err = cudaMalloc(&ptr, bytes);
    } else if (type == MemoryType::kPinnedHost) {
        err = cudaMallocHost(&ptr, bytes);
    } else {
        err = cudaMallocManaged(&ptr, bytes);
    }
    if (err != cudaSuccess) {
        LOG_ERROR("GpuMemoryPool raw allocate({} bytes, device {}) failed: {}",
                  bytes, deviceId, cudaGetErrorString(err));
        return nullptr;
    }
#else
    (void)deviceId;
    (void)type;
    ptr = std::malloc(bytes);
    if (ptr != nullptr) {
        std::memset(ptr, 0, bytes);
    }
#endif
    return ptr;
}

void FreeRaw(void* ptr, int deviceId, MemoryType type) {
    if (ptr == nullptr) {
        return;
    }
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(deviceId);
    if (type == MemoryType::kPinnedHost) {
        cudaFreeHost(ptr);
    } else {
        cudaFree(ptr);
    }
#else
    (void)deviceId;
    (void)type;
    std::free(ptr);
#endif
}

} // namespace

struct GpuMemoryPool::State {
    using BucketKey = std::pair<int, std::size_t>; // (static_cast<int>(MemoryType), bucketBytes)

    int deviceId = 0;
    std::size_t maxCachedBytes = 0;

    mutable std::mutex mutex;
    std::map<BucketKey, std::vector<void*>> freeLists;
    GpuMemoryPoolStats stats;

    State(int devId, std::size_t maxCached) : deviceId(devId), maxCachedBytes(maxCached) {}

    ~State() {
        TrimAllLocked();
    }

    void TrimAllLocked() {
        for (auto it = freeLists.begin(); it != freeLists.end(); ++it) {
            MemoryType type = static_cast<MemoryType>(it->first.first);
            std::size_t bucketBytes = it->first.second;
            auto& vec = it->second;
            for (std::size_t i = 0; i < vec.size(); ++i) {
                FreeRaw(vec[i], deviceId, type);
                stats.freedTotal += 1;
                if (stats.cachedBuffers > 0) {
                    stats.cachedBuffers -= 1;
                }
                if (stats.cachedBytes >= bucketBytes) {
                    stats.cachedBytes -= bucketBytes;
                } else {
                    stats.cachedBytes = 0;
                }
            }
            vec.clear();
        }
        freeLists.clear();
    }

    void Recycle(void* ptr, std::size_t bucketBytes, MemoryType type) {
        if (ptr == nullptr) {
            return;
        }
        bool shouldFree = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stats.inUseBuffers > 0) {
                stats.inUseBuffers -= 1;
            }
            if (stats.inUseBytes >= bucketBytes) {
                stats.inUseBytes -= bucketBytes;
            } else {
                stats.inUseBytes = 0;
            }

            if (maxCachedBytes > 0 && (stats.cachedBytes + bucketBytes) > maxCachedBytes) {
                shouldFree = true;
                stats.freedTotal += 1;
            } else {
                BucketKey key(static_cast<int>(type), bucketBytes);
                freeLists[key].push_back(ptr);
                stats.recycledTotal += 1;
                stats.cachedBuffers += 1;
                stats.cachedBytes += bucketBytes;
            }
        }

        if (shouldFree) {
            FreeRaw(ptr, deviceId, type);
        }
    }
};

GpuMemoryPool::GpuMemoryPool(int deviceId, std::size_t maxCachedBytes)
    : m_state(std::make_shared<State>(deviceId, maxCachedBytes)) {}

GpuMemoryPool::~GpuMemoryPool() {
    Trim();
}

std::shared_ptr<GpuBuffer> GpuMemoryPool::Acquire(std::size_t bytes, MemoryType type) {
    if (bytes == 0 || m_state->deviceId < 0) {
        return nullptr;
    }

    const std::size_t bucketBytes = RoundUpBucket(bytes);
    const State::BucketKey key(static_cast<int>(type), bucketBytes);

    void* ptr = nullptr;
    {
        std::lock_guard<std::mutex> lock(m_state->mutex);
        auto it = m_state->freeLists.find(key);
        if (it != m_state->freeLists.end() && !it->second.empty()) {
            ptr = it->second.back();
            it->second.pop_back();
            m_state->stats.hitsTotal += 1;
            if (m_state->stats.cachedBuffers > 0) {
                m_state->stats.cachedBuffers -= 1;
            }
            if (m_state->stats.cachedBytes >= bucketBytes) {
                m_state->stats.cachedBytes -= bucketBytes;
            } else {
                m_state->stats.cachedBytes = 0;
            }
            m_state->stats.inUseBuffers += 1;
            m_state->stats.inUseBytes += bucketBytes;
            if (m_state->stats.inUseBytes > m_state->stats.peakInUseBytes) {
                m_state->stats.peakInUseBytes = m_state->stats.inUseBytes;
            }
        }
    }

    if (ptr == nullptr) {
        ptr = AllocateRaw(bucketBytes, m_state->deviceId, type);
        if (ptr == nullptr) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(m_state->mutex);
        m_state->stats.missesTotal += 1;
        m_state->stats.allocationsTotal += 1;
        m_state->stats.inUseBuffers += 1;
        m_state->stats.inUseBytes += bucketBytes;
        if (m_state->stats.inUseBytes > m_state->stats.peakInUseBytes) {
            m_state->stats.peakInUseBytes = m_state->stats.inUseBytes;
        }
    }

    std::weak_ptr<State> weakState = m_state;
    const int deviceId = m_state->deviceId;
    GpuBuffer::Deleter deleter = [weakState, bucketBytes, deviceId, type](void* p) {
        auto state = weakState.lock();
        if (state) {
            state->Recycle(p, bucketBytes, type);
        } else {
            FreeRaw(p, deviceId, type);
        }
    };

    return GpuBuffer::WrapExternal(ptr, bytes, deviceId, type, std::move(deleter));
}

void GpuMemoryPool::Trim() {
    std::lock_guard<std::mutex> lock(m_state->mutex);
    m_state->TrimAllLocked();
}

GpuMemoryPoolStats GpuMemoryPool::GetStats() const {
    std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->stats;
}

int GpuMemoryPool::DeviceId() const {
    return m_state->deviceId;
}

} // namespace gpu
} // namespace nexusflow

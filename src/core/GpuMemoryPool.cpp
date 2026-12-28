#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>

#include <nexusflow/Logging.hpp>

#include <cstdlib>
#include <cstring>
#include <deque>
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
        LOG_ERROR(
            "GpuMemoryPool raw allocate({} bytes, device {}) failed: {}", bytes, deviceId, cudaGetErrorString(err));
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

GpuEventStatus EvaluateCompletionEvents(const std::vector<std::shared_ptr<GpuEvent>>& events) {
    bool hasPending = false;
    bool hasError = false;
    for (std::size_t i = 0; i < events.size(); ++i) {
        if (!events[i]) {
            continue;
        }
        const GpuEventStatus status = events[i]->QueryStatus();
        if (status == GpuEventStatus::kPending) {
            hasPending = true;
        } else if (status == GpuEventStatus::kError) {
            hasError = true;
        }
    }
    // Never poison/free a retiring buffer while another event attached to the
    // same buffer is still pending on the GPU. Wait until all pending events
    // settle, then poison on error or recycle when all are ready.
    if (hasPending) {
        return GpuEventStatus::kPending;
    }
    return hasError ? GpuEventStatus::kError : GpuEventStatus::kReady;
}

void SynchronizePendingEvents(const std::vector<std::shared_ptr<GpuEvent>>& events) {
    for (std::size_t i = 0; i < events.size(); ++i) {
        if (!events[i]) {
            continue;
        }
        if (events[i]->QueryStatus() == GpuEventStatus::kPending) {
            events[i]->Synchronize();
        }
    }
}

}  // namespace

struct GpuMemoryPool::State {
    using BucketKey = std::pair<int, std::size_t>;  // (static_cast<int>(MemoryType), bucketBytes)

    struct RetiringEntry {
        void* ptr = nullptr;
        std::size_t bucketBytes = 0;
        MemoryType type = MemoryType::kDevice;
        std::vector<std::shared_ptr<GpuEvent>> events;
    };

    int deviceId = 0;
    std::size_t maxCachedBytes = 0;

    mutable std::mutex mutex;
    std::map<BucketKey, std::vector<void*>> freeLists;
    std::deque<RetiringEntry> retiringQueue;
    GpuMemoryPoolStats stats;

    State(int devId, std::size_t maxCached) : deviceId(devId), maxCachedBytes(maxCached) {}

    ~State() {
        std::vector<std::pair<void*, MemoryType>> toFree;
        std::deque<RetiringEntry> remainingRetiring;
        {
            std::lock_guard<std::mutex> lock(mutex);
            remainingRetiring.swap(retiringQueue);
            stats.retiringBuffers = 0;
            stats.retiringBytes = 0;
            CollectAllFreeLocked(toFree);
        }
        for (std::size_t i = 0; i < remainingRetiring.size(); ++i) {
            SynchronizePendingEvents(remainingRetiring[i].events);
            FreeRaw(remainingRetiring[i].ptr, deviceId, remainingRetiring[i].type);
        }
        for (std::size_t i = 0; i < toFree.size(); ++i) {
            FreeRaw(toFree[i].first, deviceId, toFree[i].second);
        }
    }

    void ReapRetiringLocked(std::vector<std::pair<void*, MemoryType>>& toFree) {
        if (retiringQueue.empty()) {
            return;
        }
        std::deque<RetiringEntry> stillPending;
        while (!retiringQueue.empty()) {
            RetiringEntry entry = std::move(retiringQueue.front());
            retiringQueue.pop_front();

            const GpuEventStatus status = EvaluateCompletionEvents(entry.events);
            if (status == GpuEventStatus::kPending) {
                stillPending.push_back(std::move(entry));
                continue;
            }

            if (stats.retiringBuffers > 0) {
                stats.retiringBuffers -= 1;
            }
            if (stats.retiringBytes >= entry.bucketBytes) {
                stats.retiringBytes -= entry.bucketBytes;
            } else {
                stats.retiringBytes = 0;
            }

            if (status == GpuEventStatus::kError) {
                LOG_ERROR("GpuMemoryPool(device={}): poisoning retiring buffer ({} bytes) due to GPU event error",
                          deviceId,
                          entry.bucketBytes);
                stats.poisonedBuffersTotal += 1;
                stats.freedTotal += 1;
                toFree.emplace_back(entry.ptr, entry.type);
            } else if (maxCachedBytes > 0 && (stats.cachedBytes + entry.bucketBytes) > maxCachedBytes) {
                stats.freedTotal += 1;
                toFree.emplace_back(entry.ptr, entry.type);
            } else {
                BucketKey key(static_cast<int>(entry.type), entry.bucketBytes);
                freeLists[key].push_back(entry.ptr);
                stats.recycledTotal += 1;
                stats.cachedBuffers += 1;
                stats.cachedBytes += entry.bucketBytes;
            }
        }
        retiringQueue.swap(stillPending);
    }

    void CollectAllFreeLocked(std::vector<std::pair<void*, MemoryType>>& toFree) {
        for (auto it = freeLists.begin(); it != freeLists.end(); ++it) {
            MemoryType type = static_cast<MemoryType>(it->first.first);
            std::size_t bucketBytes = it->first.second;
            auto& vec = it->second;
            for (std::size_t i = 0; i < vec.size(); ++i) {
                toFree.emplace_back(vec[i], type);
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

    void Retire(void* ptr, std::size_t bucketBytes, MemoryType type, std::vector<std::shared_ptr<GpuEvent>>&& events) {
        if (ptr == nullptr) {
            return;
        }
        const GpuEventStatus status = EvaluateCompletionEvents(events);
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

            if (status == GpuEventStatus::kError) {
                LOG_ERROR("GpuMemoryPool(device={}): poisoning buffer ({} bytes) on retire due to GPU event error",
                          deviceId,
                          bucketBytes);
                stats.poisonedBuffersTotal += 1;
                stats.freedTotal += 1;
                shouldFree = true;
            } else if (status == GpuEventStatus::kPending) {
                RetiringEntry entry;
                entry.ptr = ptr;
                entry.bucketBytes = bucketBytes;
                entry.type = type;
                entry.events = std::move(events);
                retiringQueue.push_back(std::move(entry));
                stats.retiringBuffers += 1;
                stats.retiringBytes += bucketBytes;
            } else if (maxCachedBytes > 0 && (stats.cachedBytes + bucketBytes) > maxCachedBytes) {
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
    std::vector<std::pair<void*, MemoryType>> toFree;
    {
        std::lock_guard<std::mutex> lock(m_state->mutex);
        m_state->ReapRetiringLocked(toFree);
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

    for (std::size_t i = 0; i < toFree.size(); ++i) {
        FreeRaw(toFree[i].first, m_state->deviceId, toFree[i].second);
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
    GpuBuffer::CompletionDeleter deleter = [weakState, bucketBytes, deviceId, type](
                                               void* p, std::vector<std::shared_ptr<GpuEvent>>&& events) {
        auto state = weakState.lock();
        if (state) {
            state->Retire(p, bucketBytes, type, std::move(events));
        } else {
            SynchronizePendingEvents(events);
            FreeRaw(p, deviceId, type);
        }
    };

    return GpuBuffer::WrapExternal(ptr, bytes, deviceId, type, std::move(deleter));
}

void GpuMemoryPool::Trim() {
    std::vector<std::pair<void*, MemoryType>> toFree;
    {
        std::lock_guard<std::mutex> lock(m_state->mutex);
        m_state->ReapRetiringLocked(toFree);
        m_state->CollectAllFreeLocked(toFree);
    }
    for (std::size_t i = 0; i < toFree.size(); ++i) {
        FreeRaw(toFree[i].first, m_state->deviceId, toFree[i].second);
    }
}

GpuMemoryPoolStats GpuMemoryPool::GetStats() const {
    std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->stats;
}

int GpuMemoryPool::DeviceId() const {
    return m_state->deviceId;
}

}  // namespace gpu
}  // namespace nexusflow

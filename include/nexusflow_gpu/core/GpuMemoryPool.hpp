#ifndef NEXUSFLOW_GPU_CORE_GPU_MEMORY_POOL_HPP
#define NEXUSFLOW_GPU_CORE_GPU_MEMORY_POOL_HPP

#include <nexusflow_gpu/core/GpuBuffer.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace nexusflow {
namespace gpu {

/// Snapshot of GpuMemoryPool counters and current usage.
struct GpuMemoryPoolStats {
    std::uint64_t hitsTotal = 0;
    std::uint64_t missesTotal = 0;
    std::uint64_t allocationsTotal = 0;
    std::uint64_t recycledTotal = 0;
    std::uint64_t freedTotal = 0;
    std::uint64_t poisonedBuffersTotal = 0;

    std::size_t inUseBuffers = 0;
    std::size_t cachedBuffers = 0;
    std::size_t retiringBuffers = 0;
    std::size_t inUseBytes = 0;
    std::size_t cachedBytes = 0;
    std::size_t retiringBytes = 0;
    std::size_t peakInUseBytes = 0;
};

/// Thread-safe, bucketed GPU memory pool that recycles freed buffers via
/// GpuBuffer's custom deleter.
///
/// Key properties:
/// - Eliminates per-frame cudaMalloc/cudaFree device synchronization.
/// - Safe under backpressure drops (QueueFullPolicy) and Pipeline::Stop()
///   backlog discards: when the last Message referencing a GpuBuffer is
///   destroyed, the buffer automatically returns to the pool.
/// - Lifetime-safe: if a GpuBuffer outlives the GpuMemoryPool that created it,
///   its deleter releases the underlying memory directly without dangling access.
class GpuMemoryPool {
public:
    /// @param deviceId Target GPU device id.
    /// @param maxCachedBytes Upper bound on cached idle bytes (0 = unlimited).
    explicit GpuMemoryPool(int deviceId = 0, std::size_t maxCachedBytes = 0);
    ~GpuMemoryPool();

    GpuMemoryPool(const GpuMemoryPool&) = delete;
    GpuMemoryPool& operator=(const GpuMemoryPool&) = delete;

    /// Acquires a buffer of at least @p bytes. Returned GpuBuffer::SizeBytes()
    /// equals @p bytes; underlying storage is rounded up to an alignment bucket.
    std::shared_ptr<GpuBuffer> Acquire(std::size_t bytes, MemoryType type = MemoryType::kDevice);

    /// Releases all currently cached idle buffers back to the device/OS.
    void Trim();

    /// Returns a point-in-time snapshot of pool statistics.
    GpuMemoryPoolStats GetStats() const;

    int DeviceId() const;

private:
    struct State;
    std::shared_ptr<State> m_state;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_CORE_GPU_MEMORY_POOL_HPP

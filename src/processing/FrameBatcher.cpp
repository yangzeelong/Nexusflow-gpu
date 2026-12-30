#include "processing/FrameBatcher.hpp"

#include <algorithm>
#include <utility>

namespace nexusflow {
namespace gpu {

namespace {

bool IsValidOverflowPolicy(FrameBatcherOverflowPolicy policy) {
    return policy == FrameBatcherOverflowPolicy::kDropOldest || policy == FrameBatcherOverflowPolicy::kBlock;
}

}  // namespace

FrameBatcher::FrameBatcher(const FrameBatcherConfig& config) {
    // A failed Configure() leaves the members at their documented defaults
    // (default FrameBatcherConfig with maxBatchSize == PerCameraCapacity()).
    (void)Configure(config);
}

ErrorCode FrameBatcher::Configure(const FrameBatcherConfig& config) {
    if (config.maxBatchSize == 0) {
        return ErrorCode::FAILURE;
    }
    if (!IsValidOverflowPolicy(config.overflowPolicy)) {
        return ErrorCode::FAILURE;
    }

    const std::size_t capacity =
        config.maxBufferedFramesPerCamera == 0 ? config.maxBatchSize : config.maxBufferedFramesPerCamera;

    // Reconfiguration never evicts frames: keep Block's no-drop guarantee and
    // avoid unaccounted drops in DropOldest. Leaving state untouched on failure
    // also makes a rejected Configure() safe to retry.
    for (const auto& entry : m_cameraQueues) {
        if (entry.second.size() > capacity) {
            return ErrorCode::FAILURE;
        }
    }

    m_config = config;
    m_perCameraCapacity = capacity;
    return ErrorCode::SUCCESS;
}

FrameBatchPushResult FrameBatcher::Push(std::uint32_t cameraId, GpuFrame frame) {
    auto it = m_cameraQueues.find(cameraId);
    const bool atCapacity = it != m_cameraQueues.end() && it->second.size() >= m_perCameraCapacity;

    if (atCapacity && m_config.overflowPolicy == FrameBatcherOverflowPolicy::kBlock) {
        // Only the rejection counter changes; buffered frames, per-camera
        // counts, and round-robin order stay exactly as they were.
        ++m_rejectedFullTotal;
        return FrameBatchPushResult::kFull;
    }

    FrameBatchPushResult result = FrameBatchPushResult::kAccepted;
    if (it == m_cameraQueues.end()) {
        it = m_cameraQueues.emplace(cameraId, std::deque<GpuFrame>()).first;
        m_cameraOrder.push_back(cameraId);
    }

    if (atCapacity) {
        // kDropOldest: evict only this camera's oldest unbatched frame.
        it->second.pop_front();
        --m_pendingFrames;
        ++m_droppedOldestTotal;
        result = FrameBatchPushResult::kDroppedOldestAccepted;
    }

    it->second.push_back(std::move(frame));
    ++m_pendingFrames;
    ++m_pushedTotal;
    if (m_pendingFrames > m_maxBufferedFrames) {
        m_maxBufferedFrames = m_pendingFrames;
    }
    return result;
}

std::vector<BatchedFrame> FrameBatcher::TakeBatch(bool force) {
    std::vector<BatchedFrame> batch;
    if (!force && m_pendingFrames < m_config.maxBatchSize) {
        return batch;
    }

    const std::size_t target = std::min(m_config.maxBatchSize, m_pendingFrames);
    batch.reserve(target);

    // One frame per camera per pass: the front camera is popped and, if it
    // still has frames, re-appended at the back. A busy camera therefore cannot
    // starve other cameras, and frames of one camera stay FIFO.
    while (batch.size() < target) {
        if (m_cameraOrder.empty()) {
            // Defensive only: the invariants above keep order non-empty while
            // frames are pending.
            break;
        }
        const std::uint32_t cameraId = m_cameraOrder.front();
        m_cameraOrder.pop_front();

        auto it = m_cameraQueues.find(cameraId);
        if (it == m_cameraQueues.end() || it->second.empty()) {
            if (it != m_cameraQueues.end()) {
                m_cameraQueues.erase(it);
            }
            continue;
        }

        BatchedFrame item;
        item.cameraId = cameraId;
        item.frame = std::move(it->second.front());
        it->second.pop_front();
        batch.push_back(std::move(item));
        --m_pendingFrames;
        ++m_takenTotal;

        if (it->second.empty()) {
            m_cameraQueues.erase(it);
        } else {
            m_cameraOrder.push_back(cameraId);
        }
    }
    return batch;
}

std::size_t FrameBatcher::Clear() {
    const std::size_t discarded = m_pendingFrames;
    m_cameraQueues.clear();
    m_cameraOrder.clear();
    m_pendingFrames = 0;
    return discarded;
}

std::size_t FrameBatcher::PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch) {
    auto it = m_cameraQueues.find(routeId);
    if (it == m_cameraQueues.end()) {
        return 0;
    }

    std::deque<GpuFrame>& queue = it->second;
    const std::size_t before = queue.size();
    auto newEnd = std::remove_if(queue.begin(), queue.end(), [maxRouteEpoch](const GpuFrame& frame) {
        return frame.EffectiveStamp().key.routeEpoch <= maxRouteEpoch;
    });
    queue.erase(newEnd, queue.end());

    const std::size_t purged = before - queue.size();
    if (purged == 0) {
        return 0;
    }

    m_pendingFrames -= purged;
    if (queue.empty()) {
        m_cameraQueues.erase(it);
        m_cameraOrder.erase(std::remove(m_cameraOrder.begin(), m_cameraOrder.end(), routeId), m_cameraOrder.end());
    }
    return purged;
}

std::size_t FrameBatcher::PendingFramesForCamera(std::uint32_t cameraId) const {
    auto it = m_cameraQueues.find(cameraId);
    return it == m_cameraQueues.end() ? 0 : it->second.size();
}

FrameBatcherStats FrameBatcher::GetStats() const {
    FrameBatcherStats stats;
    stats.pushedTotal = m_pushedTotal;
    stats.takenTotal = m_takenTotal;
    stats.droppedOldestTotal = m_droppedOldestTotal;
    stats.rejectedFullTotal = m_rejectedFullTotal;
    stats.bufferedFrames = m_pendingFrames;
    stats.bufferedCameras = m_cameraQueues.size();
    stats.maxBufferedFrames = m_maxBufferedFrames;
    return stats;
}

}  // namespace gpu
}  // namespace nexusflow

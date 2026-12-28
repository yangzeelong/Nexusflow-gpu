#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_CACHE_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_CACHE_HPP

#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace nexusflow {
namespace gpu {
namespace demo {

/// Bounded frameId -> GpuFrame cache shared by the source and the display sink.
///
/// NexusFlow's join pairs inputs by MessageMeta.messageId, which cannot match a
/// frame with the detections derived from it (they are different messages). The
/// demo therefore correlates by frameId instead: the source parks a reference to
/// every frame it broadcasts, and the display sink takes it back when the
/// detections for that frame arrive.
///
/// Holding a GpuFrame pins the decoder surface, so the cache is bounded: the
/// oldest entries are dropped once `capacity` is exceeded.
class FrameCache {
public:
    explicit FrameCache(std::size_t capacity = 8) : m_capacity(capacity) {}

    void Put(const GpuFrame& frame) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_frames[frame.frameId] = frame;
        while (m_frames.size() > m_capacity) {
            m_frames.erase(m_frames.begin());
        }
    }

    bool Take(std::uint64_t frameId, GpuFrame& out) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_frames.find(frameId);
        if (it == m_frames.end()) {
            return false;
        }
        out = std::move(it->second);
        m_frames.erase(it);
        return true;
    }

    /// Non-destructive lookup that shares the underlying GpuBuffer/GpuEvent
    /// handles without removing the entry from the cache. Used when multiple
    /// downstream sinks (e.g. MultiDisplaySink and StructuredOutputSink in
    /// `--output-mode both`) read the same frame concurrently.
    bool Peek(std::uint64_t frameId, GpuFrame& out) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_frames.find(frameId);
        if (it == m_frames.end()) {
            return false;
        }
        out = it->second;
        return true;
    }

    void Clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_frames.clear();
    }

    std::size_t Size() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_frames.size();
    }

private:
    mutable std::mutex m_mutex;
    std::map<std::uint64_t, GpuFrame> m_frames;
    std::size_t m_capacity;
};

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_CACHE_HPP

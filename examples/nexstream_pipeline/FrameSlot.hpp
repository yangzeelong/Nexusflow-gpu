#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_SLOT_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_SLOT_HPP

#include "core/GpuBuffer.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

/// One composited BGR24 frame ready for on-screen SDL3 display (with GPU OSD
/// already rendered onto the canvas by GpuTilingOsdModule).
///
/// Prefers a recycled pinned-host `GpuBuffer` (`pinnedBuffer`) when the source
/// canvas pitch already matches the 4-byte-aligned DIB pitch (zero CPU memcpy,
/// zero per-frame heap allocation); falls back to recycled `rgb` storage when
/// row repacking is required.
struct DisplayFrame {
    std::uint64_t frameId = 0;
    int width = 0;
    int height = 0;
    std::size_t validBytes = 0;
    std::shared_ptr<GpuBuffer> pinnedBuffer;
    std::vector<std::uint8_t> rgb;

    const std::uint8_t* Data() const {
        if (pinnedBuffer && pinnedBuffer->IsValid()) {
            return static_cast<const std::uint8_t*>(pinnedBuffer->Data());
        }
        return rgb.empty() ? nullptr : rgb.data();
    }

    std::size_t SizeBytes() const {
        if (pinnedBuffer && pinnedBuffer->IsValid()) {
            return validBytes > 0 ? validBytes : pinnedBuffer->SizeBytes();
        }
        return rgb.size();
    }

    bool Empty() const { return Data() == nullptr || SizeBytes() == 0; }
};

/// Single-slot hand-off between the pipeline worker and the UI thread with
/// zero-allocation buffer recycling and event-driven condition variable wakeup.
///
/// The producer overwrites the slot with the newest frame (recycling any
/// unconsumed buffer immediately); the consumer swaps its previous frame back
/// into the recycle pool so steady-state rendering performs zero heap/CUDA
/// allocations per frame.
class FrameSlot {
public:
    /// Acquires a recycled `DisplayFrame` (if available) to reuse its pinned
    /// host buffer or `rgb` vector capacity.
    void AcquireRecycled(DisplayFrame& out) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_recycled.empty()) {
            out = std::move(m_recycled.back());
            m_recycled.pop_back();
        } else {
            out = DisplayFrame();
        }
    }

    void Publish(DisplayFrame frame) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_closed) {
                return;
            }
            if (m_hasNew) {
                RecycleLocked(std::move(m_frame));
            }
            m_frame = std::move(frame);
            m_hasNew = true;
        }
        m_cv.notify_one();
    }

    bool TryTake(DisplayFrame& out) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_hasNew) {
            return false;
        }
        RecycleLocked(std::move(out));
        out = std::move(m_frame);
        m_hasNew = false;
        return true;
    }

    /// Waits up to `timeoutMs` for a new frame, swapping `out`'s previous
    /// buffer back into the recycle pool on success.
    bool WaitTake(DisplayFrame& out, int timeoutMs) {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (!m_hasNew && timeoutMs > 0) {
            m_cv.wait_for(lock, std::chrono::milliseconds(timeoutMs), [this]() { return m_hasNew || m_closed; });
        }
        if (!m_hasNew) {
            return false;
        }
        RecycleLocked(std::move(out));
        out = std::move(m_frame);
        m_hasNew = false;
        return true;
    }

    /// Releases all queued and recycled buffers and wakes any waiting consumer.
    void Clear() {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_closed = true;
            m_hasNew = false;
            m_frame = DisplayFrame();
            m_recycled.clear();
        }
        m_cv.notify_all();
    }

private:
    static constexpr std::size_t kMaxRecycledBuffers = 3u;

    void RecycleLocked(DisplayFrame&& frame) {
        if ((!frame.pinnedBuffer && frame.rgb.capacity() == 0) || m_recycled.size() >= kMaxRecycledBuffers) {
            return;
        }
        frame.frameId = 0;
        frame.width = 0;
        frame.height = 0;
        frame.validBytes = 0;
        m_recycled.push_back(std::move(frame));
    }

    std::mutex m_mutex;
    std::condition_variable m_cv;
    DisplayFrame m_frame;
    std::vector<DisplayFrame> m_recycled;
    bool m_hasNew = false;
    bool m_closed = false;
};

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_SLOT_HPP

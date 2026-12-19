#ifndef NEXUSFLOW_GPU_CORE_GPU_EVENT_HPP
#define NEXUSFLOW_GPU_CORE_GPU_EVENT_HPP

#include <cstdint>
#include <memory>

namespace nexusflow {
namespace gpu {

class GpuStream;

/// RAII wrapper around a GPU synchronization event (cudaEvent_t in CUDA mode,
/// deterministic host-side state in mock mode).
class GpuEvent {
public:
    /// Creates an event bound to @p deviceId.
    /// @param enableTiming When false (default), disables timing overhead (cudaEventDisableTiming).
    static std::shared_ptr<GpuEvent> Create(int deviceId = 0, bool enableTiming = false);

    ~GpuEvent();

    GpuEvent(const GpuEvent&) = delete;
    GpuEvent& operator=(const GpuEvent&) = delete;

    /// Records this event on @p stream.
    bool Record(const GpuStream& stream);

    /// Blocks the host thread until all work captured by this event completes.
    bool Synchronize() const;

    /// Non-blocking check: returns true if the event has completed (or was never recorded).
    bool Query() const;

    /// Elapsed time in milliseconds between @p start and @p end.
    /// Both events must have been created with enableTiming=true and recorded/synchronized.
    /// Returns -1.0f on error.
    static float ElapsedMs(const GpuEvent& start, const GpuEvent& end);

    int DeviceId() const { return m_deviceId; }
    bool TimingEnabled() const { return m_timingEnabled; }
    bool IsValid() const { return m_valid; }

    /// Native cudaEvent_t handle cast to void* (nullptr in mock mode).
    void* NativeHandle() const { return m_handle; }

private:
    GpuEvent(int deviceId, bool enableTiming);

    int m_deviceId = 0;
    bool m_timingEnabled = false;
    bool m_valid = false;
    void* m_handle = nullptr;

    // Mock-mode state (unused when NF_GPU_HAS_CUDA=1).
    bool m_mockRecorded = false;
    std::int64_t m_mockTimestampNs = 0;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_CORE_GPU_EVENT_HPP

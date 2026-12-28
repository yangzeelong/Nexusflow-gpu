#ifndef NEXUSFLOW_GPU_CORE_GPU_STREAM_HPP
#define NEXUSFLOW_GPU_CORE_GPU_STREAM_HPP

#include <memory>

namespace nexusflow {
namespace gpu {

class GpuEvent;

/// RAII wrapper around an asynchronous GPU execution stream (cudaStream_t in CUDA mode).
class GpuStream {
public:
    /// Creates a non-blocking stream on @p deviceId.
    static std::shared_ptr<GpuStream> Create(int deviceId = 0);

    ~GpuStream();

    GpuStream(const GpuStream&) = delete;
    GpuStream& operator=(const GpuStream&) = delete;

    /// Enqueues a GPU-side dependency on @p event without stalling the host CPU.
    bool WaitEvent(const GpuEvent& event) const;

    /// Blocks the host thread until all prior work on this stream completes.
    bool Synchronize() const;

    /// Non-blocking check: returns true if all prior work on this stream has completed.
    bool Query() const;

    int DeviceId() const { return m_deviceId; }
    bool IsValid() const { return m_valid; }

    /// Native cudaStream_t handle cast to void* (nullptr in mock mode).
    void* NativeHandle() const { return m_handle; }

private:
    explicit GpuStream(int deviceId);

    int m_deviceId = 0;
    bool m_valid = false;
    void* m_handle = nullptr;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_CORE_GPU_STREAM_HPP

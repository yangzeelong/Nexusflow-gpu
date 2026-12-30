#ifndef NEXUSFLOW_GPU_CORE_STREAM_SIGNAL_HPP
#define NEXUSFLOW_GPU_CORE_STREAM_SIGNAL_HPP

#include <chrono>
#include <cstdint>
#include <memory>

namespace nexusflow {
namespace gpu {

class GpuStream;

/// Host-side completion signal woken by CUDA stream host callbacks
/// (`cudaLaunchHostFunc`) or explicit host `Signal()` calls.
///
/// The queued CUDA callback owns a `std::shared_ptr<State>` reference so a
/// callback still in flight can never dereference a destroyed `StreamSignal`.
class StreamSignal {
public:
    StreamSignal();
    ~StreamSignal();

    StreamSignal(const StreamSignal&) = delete;
    StreamSignal& operator=(const StreamSignal&) = delete;

    /// Returns the current monotonically increasing completion token.
    std::uint64_t CurrentToken() const;

    /// Posts a completion notification at the tail of @p stream.
    /// - In CUDA builds, enqueues a `cudaLaunchHostFunc` callback on the
    ///   stream's device; launch failures are logged and non-fatal.
    /// - In CPU-only builds, signals immediately for valid mock streams since
    ///   enqueued work completes synchronously.
    void NotifyOnComplete(GpuStream& stream);

    /// Null-safe pointer overload of NotifyOnComplete().
    void NotifyOnComplete(GpuStream* stream);

    /// Advances the completion token immediately on the host and wakes waiters.
    void Signal();

    /// Blocks until the token advances past @p observedToken or @p deadline
    /// expires. Returns true if the token advanced, false on timeout.
    bool WaitUntil(std::uint64_t observedToken, std::chrono::steady_clock::time_point deadline) const;

private:
    struct State;
    std::shared_ptr<State> m_state;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_CORE_STREAM_SIGNAL_HPP

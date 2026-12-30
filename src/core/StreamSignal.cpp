#include "core/StreamSignal.hpp"

#include "core/GpuDevice.hpp"
#include "core/GpuStream.hpp"

#include <nexusflow/Logging.hpp>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <utility>

namespace nexusflow {
namespace gpu {

struct StreamSignal::State {
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<std::uint64_t> token{0};

    void Notify() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            token.fetch_add(1, std::memory_order_acq_rel);
        }
        cv.notify_all();
    }
};

StreamSignal::StreamSignal() : m_state(std::make_shared<State>()) {}

StreamSignal::~StreamSignal() = default;

std::uint64_t StreamSignal::CurrentToken() const {
    return m_state ? m_state->token.load(std::memory_order_acquire) : 0u;
}

void StreamSignal::NotifyOnComplete(GpuStream& stream) {
    if (!m_state || !stream.IsValid()) {
        return;
    }
#if NF_GPU_HAS_CUDA
    if (stream.NativeHandle() == nullptr) {
        return;
    }
    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        LOG_WARN("StreamSignal: failed to bind device {} for cudaLaunchHostFunc; falling back to polling wait",
                 stream.DeviceId());
        return;
    }

    struct CallbackEnvelope {
        explicit CallbackEnvelope(std::shared_ptr<State> stateIn) : state(std::move(stateIn)) {}
        std::shared_ptr<State> state;

        static void CUDART_CB OnDone(void* userData) {
            CallbackEnvelope* envelope = static_cast<CallbackEnvelope*>(userData);
            if (envelope == nullptr) {
                return;
            }
            try {
                if (envelope->state) {
                    envelope->state->Notify();
                }
            } catch (...) {
            }
            delete envelope;
        }
    };

    CallbackEnvelope* envelope = new CallbackEnvelope(m_state);
    const cudaError_t err =
        cudaLaunchHostFunc(static_cast<cudaStream_t>(stream.NativeHandle()), &CallbackEnvelope::OnDone, envelope);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        LOG_WARN("StreamSignal: cudaLaunchHostFunc failed on device {}: {}; falling back to polling wait",
                 stream.DeviceId(),
                 cudaGetErrorString(err));
        delete envelope;
    }
#else
    Signal();
#endif
}

void StreamSignal::NotifyOnComplete(GpuStream* stream) {
    if (stream != nullptr) {
        NotifyOnComplete(*stream);
    }
}

void StreamSignal::Signal() {
    if (m_state) {
        m_state->Notify();
    }
}

bool StreamSignal::WaitUntil(std::uint64_t observedToken, std::chrono::steady_clock::time_point deadline) const {
    if (!m_state) {
        return false;
    }
    State& state = *m_state;
    if (state.token.load(std::memory_order_acquire) != observedToken) {
        return true;
    }
    std::unique_lock<std::mutex> lock(state.mutex);
    return state.cv.wait_until(lock, deadline, [&state, observedToken]() {
        return state.token.load(std::memory_order_acquire) != observedToken;
    });
}

}  // namespace gpu
}  // namespace nexusflow

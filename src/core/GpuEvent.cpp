#include <nexusflow_gpu/core/GpuEvent.hpp>

#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow/Logging.hpp>

#include <chrono>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

std::shared_ptr<GpuEvent> GpuEvent::Create(int deviceId, bool enableTiming) {
    std::shared_ptr<GpuEvent> event(new GpuEvent(deviceId, enableTiming));
    if (!event->IsValid()) {
        return nullptr;
    }
    return event;
}

GpuEvent::GpuEvent(int deviceId, bool enableTiming)
    : m_deviceId(deviceId), m_timingEnabled(enableTiming) {
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(deviceId);
    if (!guard.IsValid()) {
        return;
    }
    cudaEvent_t rawEvent = nullptr;
    unsigned int flags = enableTiming ? cudaEventDefault : cudaEventDisableTiming;
    cudaError_t err = cudaEventCreateWithFlags(&rawEvent, flags);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaEventCreateWithFlags failed on device {}: {}", deviceId, cudaGetErrorString(err));
        return;
    }
    m_handle = static_cast<void*>(rawEvent);
    m_valid = true;
#else
    m_valid = (deviceId >= 0);
#endif
}

GpuEvent::~GpuEvent() {
#if NF_GPU_HAS_CUDA
    if (m_handle != nullptr) {
        ScopedDeviceGuard guard(m_deviceId);
        cudaEvent_t rawEvent = static_cast<cudaEvent_t>(m_handle);
        cudaError_t err = cudaEventDestroy(rawEvent);
        if (err != cudaSuccess) {
            LOG_WARN("cudaEventDestroy failed: {}", cudaGetErrorString(err));
        }
        m_handle = nullptr;
    }
#endif
    m_valid = false;
}

bool GpuEvent::Record(const GpuStream& stream) {
    if (!m_valid || !stream.IsValid()) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    ScopedDeviceGuard guard(m_deviceId);
    cudaEvent_t rawEvent = static_cast<cudaEvent_t>(m_handle);
    cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
    cudaError_t err = cudaEventRecord(rawEvent, rawStream);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaEventRecord failed: {}", cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    m_mockRecorded = true;
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    m_mockTimestampNs = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    return true;
#endif
}

bool GpuEvent::Synchronize() const {
    if (!m_valid) {
        return false;
    }
    if (m_hasTestStatusOverride.load(std::memory_order_acquire) &&
        static_cast<GpuEventStatus>(m_testStatusOverride.load(std::memory_order_acquire)) ==
            GpuEventStatus::kError) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    cudaEvent_t rawEvent = static_cast<cudaEvent_t>(m_handle);
    cudaError_t err = cudaEventSynchronize(rawEvent);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaEventSynchronize failed: {}", cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    return true;
#endif
}

GpuEventStatus GpuEvent::QueryStatus() const {
    if (!m_valid) {
        return GpuEventStatus::kError;
    }
    if (m_hasTestStatusOverride.load(std::memory_order_acquire)) {
        return static_cast<GpuEventStatus>(m_testStatusOverride.load(std::memory_order_acquire));
    }
#if NF_GPU_HAS_CUDA
    cudaEvent_t rawEvent = static_cast<cudaEvent_t>(m_handle);
    cudaError_t err = cudaEventQuery(rawEvent);
    if (err == cudaSuccess) {
        return GpuEventStatus::kReady;
    }
    if (err == cudaErrorNotReady) {
        return GpuEventStatus::kPending;
    }
    LOG_ERROR("cudaEventQuery failed on device {}: {}", m_deviceId, cudaGetErrorString(err));
    return GpuEventStatus::kError;
#else
    return GpuEventStatus::kReady;
#endif
}

bool GpuEvent::Query() const {
    return QueryStatus() == GpuEventStatus::kReady;
}

void GpuEvent::SetTestStatusOverride(bool enabled, GpuEventStatus status) {
    m_testStatusOverride.store(static_cast<int>(status), std::memory_order_release);
    m_hasTestStatusOverride.store(enabled, std::memory_order_release);
}

float GpuEvent::ElapsedMs(const GpuEvent& start, const GpuEvent& end) {
    if (!start.IsValid() || !end.IsValid() || !start.TimingEnabled() || !end.TimingEnabled()) {
        return -1.0f;
    }
#if NF_GPU_HAS_CUDA
    float ms = 0.0f;
    cudaEvent_t rawStart = static_cast<cudaEvent_t>(start.NativeHandle());
    cudaEvent_t rawEnd = static_cast<cudaEvent_t>(end.NativeHandle());
    cudaError_t err = cudaEventElapsedTime(&ms, rawStart, rawEnd);
    if (err != cudaSuccess) {
        LOG_ERROR("cudaEventElapsedTime failed: {}", cudaGetErrorString(err));
        return -1.0f;
    }
    return ms;
#else
    if (!start.m_mockRecorded || !end.m_mockRecorded) {
        return -1.0f;
    }
    std::int64_t diffNs = end.m_mockTimestampNs - start.m_mockTimestampNs;
    if (diffNs < 0) {
        diffNs = 0;
    }
    return static_cast<float>(static_cast<double>(diffNs) / 1e6);
#endif
}

} // namespace gpu
} // namespace nexusflow

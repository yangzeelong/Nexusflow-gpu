#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>

#include <chrono>
#include <stdexcept>

namespace nexusflow {
namespace gpu {

GpuModuleBase::GpuModuleBase(std::string name, int defaultDeviceId)
    : Module(std::move(name)),
      m_deviceId(defaultDeviceId),
      m_metricCountName(GetModuleName() + ".gpuProcessTotal"),
      m_metricHostMsName(GetModuleName() + ".gpuProcessMs"),
      m_metricKernelMsName(GetModuleName() + ".gpuKernelMs") {}

GpuModuleBase::~GpuModuleBase() {
    if (m_initialized) {
        ReleaseBaseResources();
    }
}

ErrorCode GpuModuleBase::Configure(const Config& config) {
    m_deviceId = config.GetValueOrDefault<int>("deviceId", m_deviceId);
    m_enableGpuTiming = config.GetValueOrDefault<bool>("enableGpuTiming", m_enableGpuTiming);
    if (m_deviceId < 0) {
        LOG_ERROR("GpuModuleBase '{}': invalid deviceId {}", GetModuleName(), m_deviceId);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode GpuModuleBase::Init() {
    if (m_initialized) {
        return ErrorCode::SUCCESS;
    }

    int deviceCount = GpuDevice::GetDeviceCount();
    if (m_deviceId < 0 || m_deviceId >= deviceCount) {
        LOG_ERROR("GpuModuleBase '{}': deviceId {} out of range (available devices: {})",
                  GetModuleName(), m_deviceId, deviceCount);
        return ErrorCode::FAILURE;
    }

    ScopedDeviceGuard guard(m_deviceId);
    if (!guard.IsValid()) {
        LOG_ERROR("GpuModuleBase '{}': failed to bind device {}", GetModuleName(), m_deviceId);
        return ErrorCode::FAILURE;
    }

    m_stream = GpuStream::Create(m_deviceId);
    if (!m_stream) {
        LOG_ERROR("GpuModuleBase '{}': failed to create GpuStream on device {}", GetModuleName(), m_deviceId);
        return ErrorCode::FAILURE;
    }

    if (m_enableGpuTiming) {
        m_timingStartEvent = GpuEvent::Create(m_deviceId, true);
        m_timingEndEvent = GpuEvent::Create(m_deviceId, true);
        if (!m_timingStartEvent || !m_timingEndEvent) {
            LOG_ERROR("GpuModuleBase '{}': failed to create timing events on device {}", GetModuleName(), m_deviceId);
            m_timingStartEvent.reset();
            m_timingEndEvent.reset();
            m_stream.reset();
            return ErrorCode::FAILURE;
        }
    }

    ErrorCode code = OnGpuInit();
    if (code != ErrorCode::SUCCESS) {
        m_timingStartEvent.reset();
        m_timingEndEvent.reset();
        m_stream.reset();
        return code;
    }

    m_initialized = true;
    return ErrorCode::SUCCESS;
}

ErrorCode GpuModuleBase::DeInit() {
    if (!m_initialized) {
        return ErrorCode::SUCCESS;
    }

    ScopedDeviceGuard guard(m_deviceId);
    if (m_stream) {
        m_stream->Synchronize();
    }
    ErrorCode code = OnGpuDeInit();
    ReleaseBaseResources();
    return code;
}

void GpuModuleBase::ReleaseBaseResources() {
    ScopedDeviceGuard guard(m_deviceId);
    if (m_stream) {
        m_stream->Synchronize();
    }
    m_timingEndEvent.reset();
    m_timingStartEvent.reset();
    m_stream.reset();
    m_initialized = false;
}

void GpuModuleBase::Process(Message& inputMessage) {
    if (!m_initialized || !m_stream) {
        throw std::logic_error("GpuModuleBase::Process called before Init() on module " + GetModuleName());
    }

    ScopedDeviceGuard guard(m_deviceId);
    if (!guard.IsValid()) {
        throw std::runtime_error("GpuModuleBase::Process failed to bind device on module " + GetModuleName());
    }

    auto ctx = GetContext();
    auto hostStart = std::chrono::steady_clock::now();

    if (m_enableGpuTiming && m_timingStartEvent) {
        m_timingStartEvent->Record(*m_stream);
    }

    ProcessGpu(inputMessage, *m_stream);

    if (m_enableGpuTiming && m_timingStartEvent && m_timingEndEvent) {
        m_timingEndEvent->Record(*m_stream);
        m_timingEndEvent->Synchronize();
        if (ctx) {
            float kernelMs = GpuEvent::ElapsedMs(*m_timingStartEvent, *m_timingEndEvent);
            if (kernelMs >= 0.0f) {
                ctx->GetMetrics().AddSample(m_metricKernelMsName, static_cast<double>(kernelMs));
            }
        }
    }

    if (ctx) {
        auto hostEnd = std::chrono::steady_clock::now();
        double hostMs = std::chrono::duration<double, std::milli>(hostEnd - hostStart).count();
        ctx->GetMetrics().IncrementCounter(m_metricCountName, 1);
        ctx->GetMetrics().AddSample(m_metricHostMsName, hostMs);
    }
}

bool GpuModuleBase::WaitInputReady(const std::shared_ptr<GpuEvent>& readyEvent) const {
    if (!readyEvent) {
        return true;
    }
    if (!m_stream) {
        return false;
    }
    return m_stream->WaitEvent(*readyEvent);
}

std::shared_ptr<GpuEvent> GpuModuleBase::RecordOutputReady() const {
    if (!m_stream) {
        return nullptr;
    }
    auto event = GpuEvent::Create(m_deviceId, false);
    if (!event) {
        return nullptr;
    }
    if (!event->Record(*m_stream)) {
        return nullptr;
    }
    return event;
}

} // namespace gpu
} // namespace nexusflow

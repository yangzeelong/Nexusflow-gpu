#ifndef NEXUSFLOW_GPU_MODULES_GPU_MODULE_BASE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_MODULE_BASE_HPP

#include <nexusflow/Module.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>

#include <memory>
#include <string>

namespace nexusflow {
namespace gpu {

/// Base class for GPU-accelerated NexusFlow modules.
///
/// Responsibilities:
/// - Reads `deviceId` (default 0) and `enableGpuTiming` (default false) in Configure().
/// - Binds the module's dedicated worker thread to `deviceId` on every Process() call.
/// - Owns one non-blocking GpuStream per module instance (created in Init(), synced &
///   released in DeInit()).
/// - Provides WaitInputReady() / RecordOutputReady() helpers for asynchronous cross-module
///   CUDA Event handoff without stalling the host CPU.
/// - Reports `<moduleName>.gpuProcessTotal` and `<moduleName>.gpuProcessMs` to
///   PipelineContext::GetMetrics() following NexusFlow's telemetry naming conventions.
class GpuModuleBase : public nexusflow::Module {
public:
    explicit GpuModuleBase(std::string name, int defaultDeviceId = 0);
    ~GpuModuleBase() override;

    ErrorCode Configure(const Config& config) override;
    ErrorCode Init() override;
    ErrorCode DeInit() override;

    void Process(Message& inputMessage) final;

    int GetDeviceId() const { return m_deviceId; }
    bool IsGpuTimingEnabled() const { return m_enableGpuTiming; }

protected:
    /// Subclass hook invoked during Init() after the device and stream are ready.
    virtual ErrorCode OnGpuInit() { return ErrorCode::SUCCESS; }

    /// Subclass hook invoked during DeInit() after the stream has been synchronized
    /// and before the stream is destroyed.
    virtual ErrorCode OnGpuDeInit() { return ErrorCode::SUCCESS; }

    /// Subclass processing entry with the module's bound GpuStream.
    virtual void ProcessGpu(Message& inputMessage, GpuStream& stream) = 0;

    /// Enqueues a GPU-side wait on @p readyEvent in this module's stream.
    /// No-op returning true when @p readyEvent is null.
    bool WaitInputReady(const std::shared_ptr<GpuEvent>& readyEvent) const;

    /// Creates and records a new GpuEvent on this module's stream for downstream handoff.
    std::shared_ptr<GpuEvent> RecordOutputReady() const;

    GpuStream& GetStream() { return *m_stream; }
    const GpuStream& GetStream() const { return *m_stream; }

private:
    void ReleaseBaseResources();

    int m_deviceId = 0;
    bool m_enableGpuTiming = false;
    bool m_initialized = false;

    std::shared_ptr<GpuStream> m_stream;
    std::shared_ptr<GpuEvent> m_timingStartEvent;
    std::shared_ptr<GpuEvent> m_timingEndEvent;

    std::string m_metricCountName;
    std::string m_metricHostMsName;
    std::string m_metricKernelMsName;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_MODULE_BASE_HPP

#ifndef NEXUSFLOW_GPU_MODULES_GPU_MODULE_BASE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_MODULE_BASE_HPP

#include <nexusflow/Module.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>

#include <cstddef>
#include <deque>
#include <memory>
#include <string>
#include <utility>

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

    /// Enforces GPU-side wait on @p readyEvent in this module's stream.
    /// No-op when @p readyEvent is null; on failure increments
    /// `<moduleName>.gpuSyncErrorsTotal` and throws std::runtime_error.
    void RequireInputReady(const std::shared_ptr<GpuEvent>& readyEvent);

    /// Creates and records a new GpuEvent on this module's stream for downstream handoff.
    /// On failure increments `<moduleName>.gpuSyncErrorsTotal` and throws std::runtime_error
    /// (never returns nullptr).
    std::shared_ptr<GpuEvent> RecordOutputReady() const;

    /// Retains @p buffer until @p readyEvent completes and attaches @p readyEvent
    /// as a completion event on @p buffer. Reaped at the entry of every Process().
    void RetainInputUntil(const std::shared_ptr<GpuBuffer>& buffer,
                          const std::shared_ptr<GpuEvent>& readyEvent);

    /// Reaps completed retained inputs. Throws std::runtime_error (and increments
    /// `<moduleName>.gpuSyncErrorsTotal`) if any retained event reports kError.
    void ReapRetainedInputs();

    /// Number of currently retained in-flight input buffers.
    std::size_t RetainedInputCount() const { return m_inFlightInputs.size(); }

    GpuStream& GetStream() { return *m_stream; }
    const GpuStream& GetStream() const { return *m_stream; }

private:
    void ReleaseBaseResources();
    void ReportGpuSyncError() const;

    int m_deviceId = 0;
    bool m_enableGpuTiming = false;
    bool m_initialized = false;

    std::shared_ptr<GpuStream> m_stream;
    std::shared_ptr<GpuEvent> m_timingStartEvent;
    std::shared_ptr<GpuEvent> m_timingEndEvent;
    std::deque<std::pair<std::shared_ptr<GpuEvent>, std::shared_ptr<GpuBuffer>>> m_inFlightInputs;

    std::string m_metricCountName;
    std::string m_metricHostMsName;
    std::string m_metricKernelMsName;
    std::string m_metricGpuSyncErrorsTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_MODULE_BASE_HPP

#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_RELOAD_COORDINATOR_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_RELOAD_COORDINATOR_HPP

#include "core/GpuEvent.hpp"
#include "pipeline/infer/ModelRuntime.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Outcome of GpuInferModule::ReloadModel().
enum class InferReloadStatus {
    kOk = 0,
    kBusy,
    kLoadFailed,
    kTimeout,
    kInvalidState,
    kError,
};

/// Lifecycle state managed by ReloadCoordinator.
enum class InferModuleState {
    kUninitialized = 0,
    kConfigured,
    kRunning,
    kTerminal,
    kDeInitializing,
};

/// Thread-safe snapshot of runtime/runner counts for internal diagnostics and
/// GpuInferTestProbe.
struct InferRuntimeCounts {
    std::size_t activeRuntimes = 0;
    std::size_t retiringRuntimes = 0;
    std::size_t activeRunners = 0;
    std::size_t retiringRunners = 0;
};

class ReloadCoordinator;

/// RAII worker-side reload transaction returned by
/// ReloadCoordinator::TryClaimPendingSwitch().
///
/// Guarantees the waiting ReloadModel() caller is ALWAYS acknowledged even if
/// the worker throws an exception mid-switch, and releases any unclaimed
/// candidate runtime completely outside ReloadCoordinator's lock.
class SwitchTransaction {
public:
    SwitchTransaction() = default;
    SwitchTransaction(ReloadCoordinator* coordinator, std::unique_ptr<ModelRuntime> candidate);
    ~SwitchTransaction();

    SwitchTransaction(const SwitchTransaction&) = delete;
    SwitchTransaction& operator=(const SwitchTransaction&) = delete;
    SwitchTransaction(SwitchTransaction&& other) noexcept;
    SwitchTransaction& operator=(SwitchTransaction&& other) noexcept;

    explicit operator bool() const { return m_coordinator != nullptr && m_candidate != nullptr; }

    std::unique_ptr<ModelRuntime> TakeCandidate();
    void Commit();
    void Abort(InferReloadStatus status, const std::string& error);

private:
    ReloadCoordinator* m_coordinator = nullptr;
    std::unique_ptr<ModelRuntime> m_candidate;
    bool m_acked = false;
};

/// Sole lock-holding synchronization component for GpuInferModule.
///
/// Owns m_controlMutex and m_switchCv, managing:
/// - InferModuleState transitions
/// - ReloadModel() cross-thread handshake (load & release always outside lock)
/// - RAII SwitchTransaction for worker-side switch claims
/// - ADR-0004 deferred terminal error storage
/// - BeginDeInit() barrier waiting for reloadCallerCount == 0
/// - Thread-safe read-only status & probe snapshots
class ReloadCoordinator {
public:
    using RuntimeBuilder = std::function<std::unique_ptr<ModelRuntime>(std::uint64_t runtimeId, std::string* error)>;

    ReloadCoordinator() = default;
    ~ReloadCoordinator();

    ReloadCoordinator(const ReloadCoordinator&) = delete;
    ReloadCoordinator& operator=(const ReloadCoordinator&) = delete;

    std::uint64_t AllocateRuntimeId();

    /// Lifecycle transitions.
    bool MarkConfigured();
    bool BeginInit();
    void CompleteInit(const ModelRuntime* activeRuntime);
    void AbortInit(bool hasValidConfig);

    /// Marks kDeInitializing, wakes any waiting ReloadModel callers, and blocks
    /// until reloadCallerCount == 0. Returns true if DeInit should proceed
    /// (i.e. module was kRunning or kTerminal), false if already uninitialized/
    /// configured.
    bool BeginDeInit(bool* outWasTerminal = nullptr);

    /// Finalizes DeInit after worker resources have been torn down outside lock.
    void CompleteDeInit(bool hasValidConfig);

    /// External-thread ReloadModel handshake.
    /// Builds the new ModelRuntime via @p builder completely OUTSIDE locks,
    /// publishes it for the worker, waits up to @p switchTimeoutMs, and
    /// withdraws & releases outside locks on timeout or abort.
    InferReloadStatus ReloadModel(const RuntimeBuilder& builder, int switchTimeoutMs, std::string* errorMessage);

    /// Worker-thread switch claim. Returns an empty SwitchTransaction if no
    /// pending reload exists (or if rejected due to non-running state).
    SwitchTransaction TryClaimPendingSwitch();

    /// Enters kTerminal state, optionally stores a deferred throw for ADR-0004,
    /// and wakes any waiting ReloadModel caller.
    void EnterTerminal(const std::string& reason, bool deferThrow);

    bool TakeDeferredError(std::string& outMessage);
    bool HasDeferredError() const;
    bool HasPendingSwitch() const;

    /// Updates published snapshot (called by worker after init/switch/release).
    void PublishRuntimeSnapshot(const ModelRuntime* activeRuntime, const ModelRuntime* retiringRuntime);

    /// Thread-safe observers.
    InferModuleState State() const;
    bool IsFailed(std::string* errorMessage = nullptr) const;
    std::string ActiveModelVersion() const;
    InferRuntimeCounts GetRuntimeCounts() const;
    std::shared_ptr<GpuEvent> GetActiveCompletionEvent(std::size_t runnerIndex) const;

private:
    friend class SwitchTransaction;

    void AckSwitch(InferReloadStatus status, const std::string& error);

    mutable std::mutex m_controlMutex;
    std::condition_variable m_switchCv;

    InferModuleState m_state = InferModuleState::kUninitialized;
    std::uint64_t m_nextRuntimeId = 1;

    std::string m_terminalError;
    bool m_deferredThrowPending = false;
    std::string m_deferredThrowMessage;

    bool m_reloadInProgress = false;
    std::size_t m_reloadCallerCount = 0;
    std::unique_ptr<ModelRuntime> m_pendingRuntime;
    bool m_switchClaimed = false;
    bool m_switchAcked = false;
    InferReloadStatus m_switchStatus = InferReloadStatus::kOk;
    std::string m_switchError;

    InferRuntimeCounts m_publishedCounts;
    std::string m_publishedActiveVersion;
    std::vector<std::shared_ptr<GpuEvent>> m_publishedActiveEvents;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_RELOAD_COORDINATOR_HPP

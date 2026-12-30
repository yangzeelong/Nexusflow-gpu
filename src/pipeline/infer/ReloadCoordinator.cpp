#include "pipeline/infer/ReloadCoordinator.hpp"

#include <chrono>
#include <utility>

namespace nexusflow {
namespace gpu {

namespace {

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

}  // namespace

SwitchTransaction::SwitchTransaction(ReloadCoordinator* coordinator, std::unique_ptr<ModelRuntime> candidate)
    : m_coordinator(coordinator), m_candidate(std::move(candidate)), m_acked(false) {}

SwitchTransaction::~SwitchTransaction() {
    if (m_coordinator != nullptr && !m_acked) {
        Abort(InferReloadStatus::kError, "reload switch aborted unexpectedly on worker");
    }
    if (m_candidate) {
        m_candidate->Release();
        m_candidate.reset();
    }
}

SwitchTransaction::SwitchTransaction(SwitchTransaction&& other) noexcept
    : m_coordinator(other.m_coordinator), m_candidate(std::move(other.m_candidate)), m_acked(other.m_acked) {
    other.m_coordinator = nullptr;
    other.m_acked = true;
}

SwitchTransaction& SwitchTransaction::operator=(SwitchTransaction&& other) noexcept {
    if (this != &other) {
        if (m_coordinator != nullptr && !m_acked) {
            Abort(InferReloadStatus::kError, "reload switch overwritten before acknowledgement");
        }
        if (m_candidate) {
            m_candidate->Release();
            m_candidate.reset();
        }
        m_coordinator = other.m_coordinator;
        m_candidate = std::move(other.m_candidate);
        m_acked = other.m_acked;
        other.m_coordinator = nullptr;
        other.m_acked = true;
    }
    return *this;
}

std::unique_ptr<ModelRuntime> SwitchTransaction::TakeCandidate() {
    return std::move(m_candidate);
}

void SwitchTransaction::Commit() {
    if (m_coordinator == nullptr || m_acked) {
        return;
    }
    m_acked = true;
    m_coordinator->AckSwitch(InferReloadStatus::kOk, std::string());
}

void SwitchTransaction::Abort(InferReloadStatus status, const std::string& error) {
    if (m_candidate) {
        m_candidate->Release();
        m_candidate.reset();
    }
    if (m_coordinator == nullptr || m_acked) {
        return;
    }
    m_acked = true;
    m_coordinator->AckSwitch(status, error);
}

ReloadCoordinator::~ReloadCoordinator() {
    std::unique_ptr<ModelRuntime> leftover;
    {
        std::lock_guard<std::mutex> lock(m_controlMutex);
        leftover = std::move(m_pendingRuntime);
    }
    if (leftover) {
        leftover->Release();
    }
}

std::uint64_t ReloadCoordinator::AllocateRuntimeId() {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    return m_nextRuntimeId++;
}

bool ReloadCoordinator::MarkConfigured() {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    if (m_state != InferModuleState::kUninitialized && m_state != InferModuleState::kConfigured) {
        return false;
    }
    m_state = InferModuleState::kConfigured;
    return true;
}

bool ReloadCoordinator::BeginInit() {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    if (m_state != InferModuleState::kConfigured) {
        return false;
    }
    return true;
}

void ReloadCoordinator::CompleteInit(const ModelRuntime* activeRuntime) {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    m_terminalError.clear();
    m_deferredThrowPending = false;
    m_deferredThrowMessage.clear();
    m_reloadInProgress = false;
    m_switchClaimed = false;
    m_switchAcked = false;
    m_switchStatus = InferReloadStatus::kOk;
    m_switchError.clear();
    m_state = InferModuleState::kRunning;

    m_publishedCounts = InferRuntimeCounts();
    m_publishedActiveEvents.clear();
    if (activeRuntime != nullptr) {
        m_publishedCounts.activeRuntimes = 1;
        m_publishedCounts.activeRunners = activeRuntime->Runners().size();
        m_publishedActiveVersion = activeRuntime->ModelVersion();
        m_publishedActiveEvents.reserve(activeRuntime->Runners().size());
        for (std::size_t i = 0; i < activeRuntime->Runners().size(); ++i) {
            m_publishedActiveEvents.push_back(activeRuntime->Runners()[i].CompletionEvent());
        }
    } else {
        m_publishedActiveVersion.clear();
    }
    m_switchCv.notify_all();
}

void ReloadCoordinator::AbortInit(bool hasValidConfig) {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    m_state = hasValidConfig ? InferModuleState::kConfigured : InferModuleState::kUninitialized;
}

bool ReloadCoordinator::BeginDeInit(bool* outWasTerminal) {
    std::unique_ptr<ModelRuntime> withdrawn;
    {
        std::unique_lock<std::mutex> lock(m_controlMutex);
        if (m_state == InferModuleState::kUninitialized || m_state == InferModuleState::kConfigured ||
            m_state == InferModuleState::kDeInitializing) {
            if (outWasTerminal != nullptr) {
                *outWasTerminal = false;
            }
            return false;
        }
        if (outWasTerminal != nullptr) {
            *outWasTerminal = (m_state == InferModuleState::kTerminal);
        }
        m_state = InferModuleState::kDeInitializing;
        if (m_pendingRuntime && !m_switchClaimed) {
            withdrawn = std::move(m_pendingRuntime);
            m_switchClaimed = true;
            m_switchStatus = InferReloadStatus::kInvalidState;
            m_switchError = "reload aborted by DeInit";
            m_switchAcked = true;
        }
        m_switchCv.notify_all();
        m_switchCv.wait(lock, [this]() { return !m_reloadInProgress && m_reloadCallerCount == 0; });
    }
    if (withdrawn) {
        withdrawn->Release();
    }
    return true;
}

void ReloadCoordinator::CompleteDeInit(bool hasValidConfig) {
    std::unique_ptr<ModelRuntime> leftover;
    {
        std::lock_guard<std::mutex> lock(m_controlMutex);
        leftover = std::move(m_pendingRuntime);
        m_publishedCounts = InferRuntimeCounts();
        m_publishedActiveVersion.clear();
        m_publishedActiveEvents.clear();
        m_terminalError.clear();
        m_deferredThrowPending = false;
        m_deferredThrowMessage.clear();
        m_reloadInProgress = false;
        m_reloadCallerCount = 0;
        m_switchClaimed = false;
        m_switchAcked = false;
        m_switchStatus = InferReloadStatus::kOk;
        m_switchError.clear();
        m_state = hasValidConfig ? InferModuleState::kConfigured : InferModuleState::kUninitialized;
        m_switchCv.notify_all();
    }
    if (leftover) {
        leftover->Release();
    }
}

InferReloadStatus
ReloadCoordinator::ReloadModel(const RuntimeBuilder& builder, int switchTimeoutMs, std::string* errorMessage) {
    std::uint64_t runtimeId = 0;
    {
        std::lock_guard<std::mutex> lock(m_controlMutex);
        if (m_state != InferModuleState::kRunning) {
            SetError(errorMessage, "ReloadModel called while module is not running");
            return InferReloadStatus::kInvalidState;
        }
        if (m_reloadInProgress || m_reloadCallerCount > 0 || m_publishedCounts.retiringRuntimes > 0) {
            SetError(errorMessage, "ReloadModel busy: another reload or retiring runtime exists");
            return InferReloadStatus::kBusy;
        }
        m_reloadInProgress = true;
        ++m_reloadCallerCount;
        m_pendingRuntime.reset();
        m_switchClaimed = false;
        m_switchAcked = false;
        m_switchStatus = InferReloadStatus::kOk;
        m_switchError.clear();
        runtimeId = m_nextRuntimeId++;
    }

    struct CallerGuard {
        explicit CallerGuard(ReloadCoordinator* selfIn) : self(selfIn) {}
        ~CallerGuard() {
            std::unique_ptr<ModelRuntime> orphaned;
            {
                std::lock_guard<std::mutex> lock(self->m_controlMutex);
                if (!inProgressReleased) {
                    if (self->m_pendingRuntime && !self->m_switchClaimed) {
                        orphaned = std::move(self->m_pendingRuntime);
                    }
                    self->m_reloadInProgress = false;
                }
                if (self->m_reloadCallerCount > 0) {
                    --self->m_reloadCallerCount;
                }
                self->m_switchCv.notify_all();
            }
            if (orphaned) {
                orphaned->Release();
            }
        }
        ReloadCoordinator* self;
        bool inProgressReleased = false;
    } guard(this);

    // Build new ModelRuntime completely outside m_controlMutex.
    std::string buildError;
    std::unique_ptr<ModelRuntime> candidate;
    try {
        candidate = builder(runtimeId, &buildError);
    } catch (const std::exception& e) {
        buildError = std::string("exception while building ModelRuntime: ") + e.what();
        candidate.reset();
    } catch (...) {
        buildError = "unknown exception while building ModelRuntime";
        candidate.reset();
    }

    if (!candidate) {
        {
            std::lock_guard<std::mutex> lock(m_controlMutex);
            m_reloadInProgress = false;
            guard.inProgressReleased = true;
            m_switchCv.notify_all();
        }
        SetError(errorMessage, buildError.empty() ? "failed to build new ModelRuntime" : buildError);
        return InferReloadStatus::kLoadFailed;
    }

    // Publish candidate for the worker thread to claim.
    {
        std::unique_lock<std::mutex> lock(m_controlMutex);
        if (m_state != InferModuleState::kRunning) {
            m_reloadInProgress = false;
            guard.inProgressReleased = true;
            m_switchCv.notify_all();
            lock.unlock();
            candidate->Release();
            SetError(errorMessage, "ReloadModel aborted because module left running state");
            return InferReloadStatus::kInvalidState;
        }
        if (m_publishedCounts.retiringRuntimes > 0) {
            m_reloadInProgress = false;
            guard.inProgressReleased = true;
            m_switchCv.notify_all();
            lock.unlock();
            candidate->Release();
            SetError(errorMessage, "ReloadModel busy: retiring runtime still exists");
            return InferReloadStatus::kBusy;
        }
        m_pendingRuntime = std::move(candidate);
        m_switchClaimed = false;
        m_switchAcked = false;
        m_switchStatus = InferReloadStatus::kOk;
        m_switchError.clear();
        m_switchCv.notify_all();
    }

    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(switchTimeoutMs);

    while (true) {
        std::unique_lock<std::mutex> lock(m_controlMutex);
        if (m_switchAcked) {
            const InferReloadStatus result = m_switchStatus;
            const std::string ackErr = m_switchError;
            m_switchClaimed = false;
            m_switchAcked = false;
            m_reloadInProgress = false;
            guard.inProgressReleased = true;
            m_switchCv.notify_all();
            SetError(errorMessage, ackErr);
            return result;
        }

        if (m_state != InferModuleState::kRunning) {
            if (!m_switchClaimed) {
                std::unique_ptr<ModelRuntime> withdrawn = std::move(m_pendingRuntime);
                m_reloadInProgress = false;
                guard.inProgressReleased = true;
                m_switchCv.notify_all();
                lock.unlock();
                if (withdrawn) {
                    withdrawn->Release();
                }
                SetError(errorMessage, "ReloadModel aborted due to module state change");
                return InferReloadStatus::kInvalidState;
            }
            m_switchCv.wait(lock, [this]() { return m_switchAcked; });
            continue;
        }

        while (!m_switchAcked && m_state == InferModuleState::kRunning) {
            if (m_switchCv.wait_until(lock, deadline) == std::cv_status::timeout) {
                break;
            }
        }

        if (m_switchAcked || m_state != InferModuleState::kRunning) {
            continue;
        }

        if (std::chrono::steady_clock::now() >= deadline) {
            if (m_switchClaimed) {
                // Worker already took ownership via SwitchTransaction; wait for RAII ack.
                m_switchCv.wait(lock, [this]() { return m_switchAcked; });
                continue;
            }
            std::unique_ptr<ModelRuntime> withdrawn = std::move(m_pendingRuntime);
            m_reloadInProgress = false;
            guard.inProgressReleased = true;
            m_switchCv.notify_all();
            lock.unlock();
            if (withdrawn) {
                withdrawn->Release();
            }
            SetError(errorMessage, "ReloadModel timed out waiting for worker to claim switch");
            return InferReloadStatus::kTimeout;
        }
    }
}

SwitchTransaction ReloadCoordinator::TryClaimPendingSwitch() {
    std::unique_ptr<ModelRuntime> rejected;
    std::unique_ptr<ModelRuntime> candidate;
    {
        std::lock_guard<std::mutex> lock(m_controlMutex);
        if (!m_pendingRuntime) {
            return SwitchTransaction();
        }
        if (m_state != InferModuleState::kRunning) {
            rejected = std::move(m_pendingRuntime);
            m_switchClaimed = true;
            m_switchStatus = InferReloadStatus::kInvalidState;
            m_switchError = "reload switch rejected because module is not running";
            m_switchAcked = true;
            m_switchCv.notify_all();
        } else if (m_publishedCounts.retiringRuntimes > 0) {
            rejected = std::move(m_pendingRuntime);
            m_switchClaimed = true;
            m_switchStatus = InferReloadStatus::kBusy;
            m_switchError = "reload switch rejected because a retiring runtime exists";
            m_switchAcked = true;
            m_switchCv.notify_all();
        } else {
            candidate = std::move(m_pendingRuntime);
            m_switchClaimed = true;
        }
    }
    if (rejected) {
        rejected->Release();
        return SwitchTransaction();
    }
    return SwitchTransaction(this, std::move(candidate));
}

void ReloadCoordinator::AckSwitch(InferReloadStatus status, const std::string& error) {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    m_switchStatus = status;
    m_switchError = error;
    m_switchAcked = true;
    m_switchCv.notify_all();
}

void ReloadCoordinator::EnterTerminal(const std::string& reason, bool deferThrow) {
    std::unique_ptr<ModelRuntime> rejected;
    {
        std::lock_guard<std::mutex> lock(m_controlMutex);
        m_state = InferModuleState::kTerminal;
        m_terminalError = reason;
        if (deferThrow) {
            m_deferredThrowPending = true;
            m_deferredThrowMessage = reason;
        } else {
            m_deferredThrowPending = false;
        }
        if (m_pendingRuntime && !m_switchClaimed) {
            rejected = std::move(m_pendingRuntime);
            m_switchClaimed = true;
            m_switchStatus = InferReloadStatus::kInvalidState;
            m_switchError = "reload aborted because module entered terminal state: " + reason;
            m_switchAcked = true;
        }
        m_switchCv.notify_all();
    }
    if (rejected) {
        rejected->Release();
    }
}

bool ReloadCoordinator::TakeDeferredError(std::string& outMessage) {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    if (!m_deferredThrowPending) {
        return false;
    }
    m_deferredThrowPending = false;
    outMessage = m_deferredThrowMessage;
    return true;
}

bool ReloadCoordinator::HasDeferredError() const {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    return m_deferredThrowPending;
}

bool ReloadCoordinator::HasPendingSwitch() const {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    return static_cast<bool>(m_pendingRuntime);
}

void ReloadCoordinator::PublishRuntimeSnapshot(const ModelRuntime* activeRuntime, const ModelRuntime* retiringRuntime) {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    m_publishedCounts = InferRuntimeCounts();
    m_publishedActiveEvents.clear();
    if (activeRuntime != nullptr) {
        m_publishedCounts.activeRuntimes = 1;
        m_publishedCounts.activeRunners = activeRuntime->Runners().size();
        m_publishedActiveVersion = activeRuntime->ModelVersion();
        m_publishedActiveEvents.reserve(activeRuntime->Runners().size());
        for (std::size_t i = 0; i < activeRuntime->Runners().size(); ++i) {
            m_publishedActiveEvents.push_back(activeRuntime->Runners()[i].CompletionEvent());
        }
    } else {
        m_publishedActiveVersion.clear();
    }
    if (retiringRuntime != nullptr) {
        m_publishedCounts.retiringRuntimes = 1;
        m_publishedCounts.retiringRunners = retiringRuntime->Runners().size();
    }
}

InferModuleState ReloadCoordinator::State() const {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    return m_state;
}

bool ReloadCoordinator::IsFailed(std::string* errorMessage) const {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    if (m_state != InferModuleState::kTerminal) {
        return false;
    }
    SetError(errorMessage, m_terminalError);
    return true;
}

std::string ReloadCoordinator::ActiveModelVersion() const {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    return m_publishedActiveVersion;
}

InferRuntimeCounts ReloadCoordinator::GetRuntimeCounts() const {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    return m_publishedCounts;
}

std::shared_ptr<GpuEvent> ReloadCoordinator::GetActiveCompletionEvent(std::size_t runnerIndex) const {
    std::lock_guard<std::mutex> lock(m_controlMutex);
    if (runnerIndex >= m_publishedActiveEvents.size()) {
        return std::shared_ptr<GpuEvent>();
    }
    return m_publishedActiveEvents[runnerIndex];
}

}  // namespace gpu
}  // namespace nexusflow

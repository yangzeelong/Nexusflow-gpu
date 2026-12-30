#include "pipeline/infer/GpuInferModule.hpp"

#include "core/GpuDevice.hpp"
#include "ops/PostprocessorFactory.hpp"
#include "ops/PreprocessorFactory.hpp"
#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/infer/BatchExecutor.hpp"
#include "pipeline/infer/CropBatchAggregator.hpp"
#include "pipeline/infer/GpuInferTestProbe.hpp"
#include "pipeline/infer/InferModuleConfig.hpp"
#include "pipeline/infer/ModelRuntime.hpp"
#include "pipeline/infer/ReloadCoordinator.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

using Clock = std::chrono::steady_clock;

GpuInferModule::ReloadStatus ToPublicReloadStatus(InferReloadStatus status) {
    switch (status) {
        case InferReloadStatus::kOk:
            return GpuInferModule::ReloadStatus::kOk;
        case InferReloadStatus::kBusy:
            return GpuInferModule::ReloadStatus::kBusy;
        case InferReloadStatus::kLoadFailed:
            return GpuInferModule::ReloadStatus::kLoadFailed;
        case InferReloadStatus::kTimeout:
            return GpuInferModule::ReloadStatus::kTimeout;
        case InferReloadStatus::kInvalidState:
            return GpuInferModule::ReloadStatus::kInvalidState;
        case InferReloadStatus::kError:
            return GpuInferModule::ReloadStatus::kError;
    }
    return GpuInferModule::ReloadStatus::kError;
}

bool IsSupportedInputFormat(PixelFormat format) {
    switch (format) {
        case PixelFormat::kRGB8:
        case PixelFormat::kBGR8:
        case PixelFormat::kRGBA8:
        case PixelFormat::kBGRA8:
        case PixelFormat::kNV12:
            return true;
        default:
            return false;
    }
}

FrameStamp ResolveResultStamp(const FrameResult& result) {
    FrameStamp stamp = result.stamp;
    if (stamp.key.sourceId == 0 && result.routeId != 0) {
        stamp.key.sourceId = result.routeId;
    }
    return stamp;
}

/// Ensures a valid GpuFrame has a non-null FrameRef (zero VRAM copy).
GpuFrame EnsureFrameRef(const GpuFrame& src) {
    GpuFrame frame = src;
    const FrameStamp resolved = frame.EffectiveStamp();
    frame.stamp = resolved;
    frame.frameId = resolved.key.frameIndex;
    frame.streamId = resolved.key.sourceId;
    frame.ptsUs = resolved.ptsUs;

    if (!frame.frameRef && frame.buffer) {
        std::shared_ptr<FrameRecord> record(new FrameRecord());
        record->stamp = resolved;
        record->buffer = frame.buffer;
        record->readyEvent = frame.readyEvent;
        record->width = frame.width;
        record->height = frame.height;
        record->pitch = frame.pitch;
        record->format = frame.format;
        frame.frameRef = std::move(record);
    }
    return frame;
}

class AlreadyTerminalError : public std::runtime_error {
public:
    explicit AlreadyTerminalError(const std::string& message) : std::runtime_error(message) {}
};

}  // namespace

struct GpuInferModule::Impl {
    struct PendingFrameInput {
        std::uint32_t routeId = 0;
        std::uint64_t routeEpoch = 0;
        GpuFrame frame;
        std::shared_ptr<FrameResult> baseResult;
    };

    explicit Impl(GpuInferModule* ownerIn) : owner(ownerIn) {}

    GpuInferModule* owner = nullptr;
    InferModuleConfig config;
    bool hasValidConfig = false;
    std::shared_ptr<IPreprocessor> preprocessor;
    std::shared_ptr<IPostprocessor> postprocessor;

    ReloadCoordinator coordinator;
    BatchExecutor executor;
    RouteEpochTracker routeTracker;

    std::deque<PendingFrameInput> pendingInputs;
    bool emittedThisCall = false;

    bool gaugesInitialized = false;
    std::size_t lastRunningBatches = 0;
    std::size_t lastUnsentBatches = 0;
    std::size_t lastBufferedFrames = 0;
    std::size_t lastWaitingCropBatches = 0;

    std::string MetricKey(const char* suffix) const { return owner->GetModuleName() + "." + suffix; }

    void Inc(const char* name, std::uint64_t delta = 1) {
        if (delta == 0) {
            return;
        }
        const std::shared_ptr<PipelineContext> ctx = owner->GetContext();
        if (ctx != nullptr) {
            ctx->GetMetrics().IncrementCounter(MetricKey(name), delta);
        }
    }

    void Sample(const char* name, double value) {
        const std::shared_ptr<PipelineContext> ctx = owner->GetContext();
        if (ctx != nullptr) {
            ctx->GetMetrics().AddSample(MetricKey(name), value);
        }
    }

    void PublishGauges() {
        const std::size_t runningBatches = executor.BusyRunnerCount();
        const std::size_t unsentBatches = executor.ReadyEmissionCount();
        const std::size_t bufferedFrames = pendingInputs.size() + executor.BufferedFrameCount();
        const std::size_t waitingCropBatches = executor.WaitingCropBatchCount();

        if (!gaugesInitialized || runningBatches != lastRunningBatches) {
            Sample("runningBatches", static_cast<double>(runningBatches));
            lastRunningBatches = runningBatches;
        }
        if (!gaugesInitialized || unsentBatches != lastUnsentBatches) {
            Sample("unsentBatches", static_cast<double>(unsentBatches));
            lastUnsentBatches = unsentBatches;
        }
        if (!gaugesInitialized || bufferedFrames != lastBufferedFrames) {
            Sample("bufferedFrames", static_cast<double>(bufferedFrames));
            lastBufferedFrames = bufferedFrames;
        }
        if (!gaugesInitialized || waitingCropBatches != lastWaitingCropBatches) {
            Sample("waitingCropBatches", static_cast<double>(waitingCropBatches));
            lastWaitingCropBatches = waitingCropBatches;
        }
        gaugesInitialized = true;
    }

    std::string FormatError(const std::string& reason) const {
        return "GpuInferModule[" + owner->GetModuleName() + "]: " + reason;
    }

    void ApplyPendingSwitch() {
        SwitchTransaction tx = coordinator.TryClaimPendingSwitch();
        if (!tx) {
            return;
        }
        std::unique_ptr<ModelRuntime> candidate = tx.TakeCandidate();
        if (!candidate) {
            tx.Abort(InferReloadStatus::kError, FormatError("claimed switch had null candidate runtime"));
            return;
        }
        executor.SwapActiveRuntime(std::move(candidate), &coordinator);
        try {
            executor.FlushBuffered();
        } catch (const std::exception& e) {
            const std::string msg = FormatError(std::string("reload switch flush failed: ") + e.what());
            tx.Abort(InferReloadStatus::kError, msg);
            throw std::runtime_error(msg);
        }
        tx.Commit();
    }

    bool TryEmitOne() {
        if (emittedThisCall || !executor.HasReadyEmission()) {
            return false;
        }
        FrameResultBatch batch = executor.PopReadyEmission();
        const std::size_t frameCount = batch.size();
        owner->BroadcastOutput(nexusflow::Message(std::move(batch), owner->GetModuleName()));
        emittedThisCall = true;
        Inc("batchesOutTotal");
        Inc("framesOutTotal", frameCount);
        PublishGauges();
        return true;
    }

    bool TryPushFrontPendingToActive() {
        if (pendingInputs.empty()) {
            return true;
        }
        ModelRuntime* active = executor.ActiveRuntime();
        if (active == nullptr || active->Batcher() == nullptr) {
            throw std::runtime_error(FormatError("active runtime has no FrameBatcher"));
        }

        PendingFrameInput& front = pendingInputs.front();
        const FrameBatchPushResult res = active->PushFrame(front.routeId, front.frame, front.baseResult);
        if (res == FrameBatchPushResult::kAccepted) {
            active->MarkBufferedAt(Clock::now());
            pendingInputs.pop_front();
            PublishGauges();
            return true;
        }
        if (res == FrameBatchPushResult::kDroppedOldestAccepted) {
            active->MarkBufferedAt(Clock::now());
            Inc("framesDroppedOldestTotal");
            pendingInputs.pop_front();
            PublishGauges();
            return true;
        }
        if (res == FrameBatchPushResult::kFull) {
            return false;
        }
        throw std::runtime_error(FormatError("FrameBatcher::Push returned unexpected status"));
    }

    /// Flushes all entries in pendingInputs into activeRuntime, waiting via
    /// StreamSignal::WaitUntil when overflowPolicy == kBlock.
    /// Returns false only when a block timeout entered terminal state after an
    /// emission already occurred during this call (deferred throw armed).
    bool FlushPendingInputsToActive() {
        while (!pendingInputs.empty()) {
            if (config.overflowPolicy == FrameBatcherOverflowPolicy::kDropOldest) {
                if (!TryPushFrontPendingToActive()) {
                    throw std::runtime_error(FormatError("FrameBatcher returned kFull under dropOldest policy"));
                }
                continue;
            }

            // kBlock policy: wait up to blockWaitTimeoutMs using StreamSignal.
            const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(config.blockWaitTimeoutMs);
            while (!pendingInputs.empty()) {
                if (TryPushFrontPendingToActive()) {
                    break;
                }

                const std::uint64_t token = executor.Signal().CurrentToken();
                ApplyPendingSwitch();
                executor.PollRunners(false);
                executor.SubmitReadyWork(false);
                if (!emittedThisCall) {
                    TryEmitOne();
                }
                executor.TryReleaseRetiring(&coordinator);
                PublishGauges();

                if (TryPushFrontPendingToActive()) {
                    break;
                }

                const Clock::time_point now = Clock::now();
                if (now >= deadline) {
                    const std::string msg =
                        FormatError("Block wait timeout (" + std::to_string(config.blockWaitTimeoutMs) +
                                    " ms): pending input discarded and module is terminal");
                    LOG_ERROR("{}", msg);
                    pendingInputs.clear();
                    EnterTerminalAndDiscard(msg, emittedThisCall);
                    if (!emittedThisCall) {
                        throw AlreadyTerminalError(msg);
                    }
                    return false;
                }

                Clock::time_point wake = now + std::chrono::milliseconds(config.pollIntervalMs);
                if (wake > deadline) {
                    wake = deadline;
                }
                (void)executor.Signal().WaitUntil(token, wake);
            }
        }
        return true;
    }

    /// Waits for CropBatchAggregator pending count to drop below maxPendingCropBatches.
    /// Returns false only when timeout entered terminal state after an emission
    /// already occurred during this call (deferred throw armed).
    bool WaitForCropCapacity() {
        const std::size_t limit = static_cast<std::size_t>(config.maxPendingCropBatches);
        if (executor.WaitingCropBatchCount() < limit) {
            return true;
        }

        const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(config.blockWaitTimeoutMs);
        while (executor.WaitingCropBatchCount() >= limit) {
            const std::uint64_t token = executor.Signal().CurrentToken();
            ApplyPendingSwitch();
            executor.PollRunners(false);
            executor.SubmitReadyWork(false);
            if (!emittedThisCall) {
                TryEmitOne();
            }
            executor.TryReleaseRetiring(&coordinator);
            PublishGauges();

            if (executor.WaitingCropBatchCount() < limit) {
                return true;
            }

            const Clock::time_point now = Clock::now();
            if (now >= deadline) {
                const std::string msg =
                    FormatError("Crop pending-batch wait timeout (" + std::to_string(config.blockWaitTimeoutMs) +
                                " ms): incoming batch discarded and module is terminal");
                LOG_ERROR("{}", msg);
                EnterTerminalAndDiscard(msg, emittedThisCall);
                if (!emittedThisCall) {
                    throw AlreadyTerminalError(msg);
                }
                return false;
            }

            Clock::time_point wake = now + std::chrono::milliseconds(config.pollIntervalMs);
            if (wake > deadline) {
                wake = deadline;
            }
            (void)executor.Signal().WaitUntil(token, wake);
        }
        return true;
    }

    void EnterTerminalAndDiscard(const std::string& reason, bool deferThrow) {
        coordinator.EnterTerminal(reason, deferThrow);
        pendingInputs.clear();
        (void)executor.DiscardHostStateAfterError();
        PublishGauges();
    }

    void HandleRouteControl(const GpuRouteControlSignal& sig) {
        // 1. Apply Scheme B route state update and purge unsubmitted old-epoch
        //    frames BEFORE any submission so removed routes never enter GPU.
        if (sig.kind == GpuRouteControlKind::kRouteAdded) {
            (void)routeTracker.OnRouteAdded(sig.routeId, sig.routeEpoch);
        } else if (sig.kind == GpuRouteControlKind::kRouteRemoved) {
            (void)routeTracker.OnRouteRemoved(sig.routeId, sig.routeEpoch);

            std::size_t purged = executor.PurgeRoute(sig.routeId, sig.routeEpoch);

            // Also drop any kBlock staged pending inputs belonging to (routeId, <= routeEpoch).
            for (auto it = pendingInputs.begin(); it != pendingInputs.end();) {
                if (it->routeId == sig.routeId && it->routeEpoch <= sig.routeEpoch) {
                    it = pendingInputs.erase(it);
                    ++purged;
                } else {
                    ++it;
                }
            }
            if (purged > 0) {
                Inc("framesDroppedStaleTotal", purged);
            }
        }

        // 2. Advance reload switch, poll, submit surviving routes, and retiring
        //    cleanup so control traffic cannot starve inference.
        ApplyPendingSwitch();
        executor.PollRunners(false);
        executor.SubmitReadyWork(false);
        executor.TryReleaseRetiring(&coordinator);

        // 3. Immediately forward the control signal (single output for this
        //    Process() call under ADR-0004).
        owner->BroadcastOutput(nexusflow::Message(sig, owner->GetModuleName()));
        emittedThisCall = true;
        Inc("routeControlsForwardedTotal");
        PublishGauges();
    }

    void HandleFullFrameGpuFrame(const GpuFrame& srcFrame) {
        if (!srcFrame.IsValid() || srcFrame.width <= 0 || srcFrame.height <= 0 ||
            !IsSupportedInputFormat(srcFrame.format)) {
            LOG_WARN("GpuInferModule[{}]: dropping invalid GpuFrame (valid={}, width={}, height={})",
                     owner->GetModuleName(),
                     srcFrame.IsValid(),
                     srcFrame.width,
                     srcFrame.height);
            Inc("framesDroppedInvalidTotal");
            executor.TryReleaseRetiring(&coordinator);
            PublishGauges();
            return;
        }

        Inc("framesInTotal");
        const GpuFrame frame = EnsureFrameRef(srcFrame);
        const FrameStamp stamp = frame.EffectiveStamp();
        const std::uint32_t routeId = stamp.key.sourceId;

        const RouteEpochVerdict verdict = routeTracker.EvaluateFrame(routeId, stamp.key.routeEpoch);
        if (verdict == RouteEpochVerdict::kDropStale) {
            Inc("framesDroppedStaleTotal");
            executor.TryReleaseRetiring(&coordinator);
            PublishGauges();
            return;
        }

        PendingFrameInput item;
        item.routeId = routeId;
        item.routeEpoch = stamp.key.routeEpoch;
        item.frame = frame;
        pendingInputs.push_back(std::move(item));

        if (!FlushPendingInputsToActive()) {
            return;
        }

        executor.SubmitReadyWork(false);
        if (!emittedThisCall) {
            TryEmitOne();
        }
        executor.TryReleaseRetiring(&coordinator);
        PublishGauges();
    }

    void HandleFullFrameResultBatch(const FrameResultBatch& upstreamBatch) {
        Inc("framesInTotal", upstreamBatch.size());

        for (std::size_t i = 0; i < upstreamBatch.size(); ++i) {
            const FrameResult& upstream = upstreamBatch[i];
            const FrameStamp stamp = ResolveResultStamp(upstream);
            const std::uint32_t routeId = stamp.key.sourceId;

            const RouteEpochVerdict verdict = routeTracker.EvaluateFrame(routeId, stamp.key.routeEpoch);
            if (verdict == RouteEpochVerdict::kDropStale) {
                Inc("framesDroppedStaleTotal");
                continue;
            }

            GpuFrame reconstructed;
            std::string refErr;
            if (!CropBatchAggregator::ReconstructFrameFromRef(upstream, reconstructed, &refErr)) {
                LOG_WARN(
                    "GpuInferModule[{}]: dropping invalid chained FrameResult at index {} (routeId={}, "
                    "frameIndex={}): {}",
                    owner->GetModuleName(),
                    i,
                    routeId,
                    stamp.key.frameIndex,
                    refErr);
                Inc("framesDroppedInvalidTotal");
                continue;
            }

            std::shared_ptr<FrameResult> baseCopy(new FrameResult(upstream));
            baseCopy->routeId = routeId;
            baseCopy->stamp = reconstructed.stamp;
            if (baseCopy->frameWidth <= 0) {
                baseCopy->frameWidth = reconstructed.width;
            }
            if (baseCopy->frameHeight <= 0) {
                baseCopy->frameHeight = reconstructed.height;
            }

            PendingFrameInput item;
            item.routeId = routeId;
            item.routeEpoch = reconstructed.stamp.key.routeEpoch;
            item.frame = std::move(reconstructed);
            item.baseResult = std::move(baseCopy);
            pendingInputs.push_back(std::move(item));
        }

        if (!FlushPendingInputsToActive()) {
            return;
        }

        executor.SubmitReadyWork(false);
        if (!emittedThisCall) {
            TryEmitOne();
        }
        executor.TryReleaseRetiring(&coordinator);
        PublishGauges();
    }

    void HandleCropResultBatch(const FrameResultBatch& upstreamBatch) {
        Inc("framesInTotal", upstreamBatch.size());

        if (!WaitForCropCapacity()) {
            return;
        }

        ModelRuntime* active = executor.ActiveRuntime();
        if (active == nullptr) {
            throw std::runtime_error(FormatError("Crop batch received without an active runtime"));
        }

        const CropStageStats stageStats = executor.CropAggregator().StageBatch(
            upstreamBatch, active->RuntimeId(), routeTracker, owner->GetModuleName());

        if (stageStats.framesDroppedStale > 0) {
            Inc("framesDroppedStaleTotal", stageStats.framesDroppedStale);
        }
        if (stageStats.framesDroppedInvalid > 0) {
            Inc("framesDroppedInvalidTotal", stageStats.framesDroppedInvalid);
        }
        if (stageStats.cropsExtracted > 0) {
            Inc("cropsExtractedTotal", stageStats.cropsExtracted);
        }
        if (stageStats.cropsSkippedInvalid > 0) {
            Inc("cropsSkippedInvalidTotal", stageStats.cropsSkippedInvalid);
        }
        if (stageStats.zeroCropFastPass) {
            Inc("zeroCropFastPassTotal");
        }

        executor.CollectReadyCropBatches();
        executor.SubmitReadyWork(false);
        if (!emittedThisCall) {
            TryEmitOne();
        }
        executor.TryReleaseRetiring(&coordinator);
        PublishGauges();
    }

    void ProcessImpl(nexusflow::Message& inputMessage) {
        emittedThisCall = false;

        std::string deferred;
        if (coordinator.TakeDeferredError(deferred)) {
            throw std::runtime_error(deferred);
        }

        const InferModuleState state = coordinator.State();
        if (state != InferModuleState::kRunning) {
            if (state == InferModuleState::kTerminal) {
                executor.PollRunners(true);
                PublishGauges();
            }
            return;
        }

        try {
            ScopedDeviceGuard deviceGuard(config.deviceId);
            if (!deviceGuard.IsValid()) {
                throw std::runtime_error(FormatError("failed to bind GPU device " + std::to_string(config.deviceId)));
            }

            // Scheme B: handle GpuRouteControlSignal BEFORE TryEmitOne() so the
            // control message broadcast is this invocation's single output (ADR-0004).
            if (inputMessage.HasType<GpuRouteControlSignal>()) {
                const GpuRouteControlSignal* sig = inputMessage.BorrowPtr<GpuRouteControlSignal>();
                if (sig != nullptr) {
                    HandleRouteControl(*sig);
                }
                return;
            }

            ApplyPendingSwitch();
            executor.PollRunners(false);
            executor.SubmitReadyWork(false);
            TryEmitOne();

            if (!config.cropFromObjects) {
                if (inputMessage.HasType<GpuFrame>()) {
                    const GpuFrame* frame = inputMessage.BorrowPtr<GpuFrame>();
                    if (frame != nullptr) {
                        HandleFullFrameGpuFrame(*frame);
                    } else {
                        Inc("framesDroppedInvalidTotal");
                    }
                    return;
                }
                if (inputMessage.HasType<FrameResultBatch>()) {
                    const FrameResultBatch* batch = inputMessage.BorrowPtr<FrameResultBatch>();
                    if (batch != nullptr) {
                        HandleFullFrameResultBatch(*batch);
                    } else {
                        Inc("framesDroppedInvalidTotal");
                    }
                    return;
                }
            } else {
                if (inputMessage.HasType<FrameResultBatch>()) {
                    const FrameResultBatch* batch = inputMessage.BorrowPtr<FrameResultBatch>();
                    if (batch != nullptr) {
                        HandleCropResultBatch(*batch);
                    } else {
                        Inc("framesDroppedInvalidTotal");
                    }
                    return;
                }
            }

            LOG_WARN("GpuInferModule[{}]: received unsupported message payload (cropFromObjects={}); ignoring",
                     owner->GetModuleName(),
                     config.cropFromObjects);
            Inc("unknownMessagesTotal");
            executor.TryReleaseRetiring(&coordinator);
            PublishGauges();
        } catch (const AlreadyTerminalError&) {
            throw;
        } catch (const std::exception& e) {
            const std::string msg = FormatError(e.what());
            LOG_ERROR("{}", msg);
            EnterTerminalAndDiscard(msg, emittedThisCall);
            if (!emittedThisCall) {
                throw std::runtime_error(msg);
            }
        }
    }

    void OnIdleTimeoutImpl() {
        emittedThisCall = false;

        std::string deferred;
        if (coordinator.TakeDeferredError(deferred)) {
            throw std::runtime_error(deferred);
        }

        const InferModuleState state = coordinator.State();
        if (state == InferModuleState::kUninitialized || state == InferModuleState::kConfigured ||
            state == InferModuleState::kDeInitializing) {
            return;
        }
        if (state == InferModuleState::kTerminal) {
            executor.PollRunners(true);
            PublishGauges();
            return;
        }

        try {
            ScopedDeviceGuard deviceGuard(config.deviceId);
            if (!deviceGuard.IsValid()) {
                throw std::runtime_error(FormatError("failed to bind GPU device " + std::to_string(config.deviceId)));
            }
            ApplyPendingSwitch();
            executor.PollRunners(false);
            executor.SubmitReadyWork(false);
            if (!emittedThisCall) {
                TryEmitOne();
            }
            executor.TryReleaseRetiring(&coordinator);
            PublishGauges();
        } catch (const AlreadyTerminalError&) {
            throw;
        } catch (const std::exception& e) {
            const std::string msg = FormatError(e.what());
            LOG_ERROR("{}", msg);
            EnterTerminalAndDiscard(msg, emittedThisCall);
            if (!emittedThisCall) {
                throw std::runtime_error(msg);
            }
        }
    }

    bool GetNextIdleDeadlineImpl(Clock::time_point& outDeadline) const {
        const Clock::time_point now = Clock::now();
        const InferModuleState state = coordinator.State();

        if (state == InferModuleState::kUninitialized || state == InferModuleState::kConfigured ||
            state == InferModuleState::kDeInitializing) {
            return false;
        }

        // Condition 1: deferred terminal error -> now.
        if (coordinator.HasDeferredError()) {
            outDeadline = now;
            return true;
        }

        const bool hasBusyRunners = executor.BusyRunnerCount() > 0;
        if (state == InferModuleState::kTerminal) {
            if (hasBusyRunners) {
                outDeadline = executor.LastPollAt() + std::chrono::milliseconds(config.pollIntervalMs);
                return true;
            }
            return false;
        }

        bool hasDeadline = false;
        Clock::time_point deadline;
        auto consider = [&](Clock::time_point tp) {
            if (!hasDeadline || tp < deadline) {
                deadline = tp;
                hasDeadline = true;
            }
        };

        // Condition 1 (cont.): pending reload switch -> now.
        if (coordinator.HasPendingSwitch()) {
            consider(now);
        }

        // Condition 2: readyEmissions non-empty -> now.
        if (executor.HasReadyEmission()) {
            consider(now);
        }

        // Condition 3: CropBatchAggregator ready OR submittable chunk with idle runner -> now.
        if (config.cropFromObjects &&
            (executor.CropAggregator().HasReadyBatch() || executor.HasSubmittableCropChunkWithIdleRunner())) {
            consider(now);
        }

        // Condition 4: busy InferRunner -> lastPollAt + pollIntervalMs.
        if (hasBusyRunners) {
            consider(executor.LastPollAt() + std::chrono::milliseconds(config.pollIntervalMs));
        }

        // Condition 5: FrameBatcher maxBatchWaitMs expired with idle runner -> now
        // (with anti-spin guard when all runners are busy).
        if (!config.cropFromObjects) {
            const ModelRuntime* retiring = executor.RetiringRuntime();
            if (retiring != nullptr && retiring->HasBufferedFrames() && retiring->HasIdleRunner()) {
                consider(now);
            }
            const ModelRuntime* active = executor.ActiveRuntime();
            if (active != nullptr && active->HasBufferedFrames()) {
                if (active->HasFullBatch() && active->HasIdleRunner()) {
                    consider(now);
                } else if (config.maxBatchWaitMs > 0 && active->HasOldestBufferedTime()) {
                    const Clock::time_point partialDue =
                        active->OldestBufferedAt() + std::chrono::milliseconds(config.maxBatchWaitMs);
                    if (now < partialDue) {
                        consider(partialDue);
                    } else if (active->HasIdleRunner()) {
                        consider(now);
                    }
                    // When partialDue has expired but all runners are busy,
                    // intentionally fall through to Condition 4 / 6 to avoid
                    // spinning the worker thread.
                }
            }
        }

        // Condition 6: fallback -> now + idleWakeMs.
        consider(now + std::chrono::milliseconds(config.idleWakeMs));
        outDeadline = deadline;
        return hasDeadline;
    }
};

GpuInferModule::GpuInferModule(std::string name) : nexusflow::Module(std::move(name)), m_impl(new Impl(this)) {}

GpuInferModule::~GpuInferModule() {
    if (m_impl) {
        (void)DeInit();
    }
}

void GpuInferModule::BroadcastOutput(nexusflow::Message&& message) {
    Broadcast(std::move(message));
}

ErrorCode GpuInferModule::Configure(const nexusflow::Config& config) {
    const InferModuleState state = m_impl->coordinator.State();
    if (state != InferModuleState::kUninitialized && state != InferModuleState::kConfigured) {
        LOG_ERROR("{}", m_impl->FormatError("Configure must be called before Init"));
        return ErrorCode::FAILURE;
    }

    InferModuleConfig parsed;
    std::string parseError;
    if (!InferModuleConfig::Parse(config, parsed, &parseError)) {
        LOG_ERROR("{}", m_impl->FormatError("Configure failed: " + parseError));
        return ErrorCode::FAILURE;
    }

    std::shared_ptr<IPreprocessor> pre(PreprocessorFactory::GetInstance().Create(parsed.preprocessor).release());
    if (!pre) {
        LOG_ERROR("{}", m_impl->FormatError("Configure failed: could not instantiate preprocessor"));
        return ErrorCode::FAILURE;
    }
    std::string opError;
    if (pre->Configure(parsed.preprocessConfig, &opError) != ErrorCode::SUCCESS) {
        LOG_ERROR("{}", m_impl->FormatError("Configure failed: preprocessor error: " + opError));
        return ErrorCode::FAILURE;
    }

    std::shared_ptr<IPostprocessor> post(PostprocessorFactory::GetInstance().Create(parsed.postprocessor).release());
    if (!post) {
        LOG_ERROR("{}", m_impl->FormatError("Configure failed: could not instantiate postprocessor"));
        return ErrorCode::FAILURE;
    }
    opError.clear();
    if (post->Configure(parsed.postprocessConfig, &opError) != ErrorCode::SUCCESS) {
        LOG_ERROR("{}", m_impl->FormatError("Configure failed: postprocessor error: " + opError));
        return ErrorCode::FAILURE;
    }

    if (!m_impl->coordinator.MarkConfigured()) {
        LOG_ERROR("{}", m_impl->FormatError("Configure rejected because module state changed concurrently"));
        return ErrorCode::FAILURE;
    }

    m_impl->config = std::move(parsed);
    m_impl->preprocessor = std::move(pre);
    m_impl->postprocessor = std::move(post);
    m_impl->hasValidConfig = true;
    return ErrorCode::SUCCESS;
}

ErrorCode GpuInferModule::Init() {
    if (!m_impl->hasValidConfig || !m_impl->preprocessor || !m_impl->postprocessor) {
        LOG_ERROR("{}", m_impl->FormatError("Init called before successful Configure"));
        return ErrorCode::FAILURE;
    }
    if (!m_impl->coordinator.BeginInit()) {
        LOG_ERROR("{}", m_impl->FormatError("Init called while already initialized or terminal"));
        return ErrorCode::FAILURE;
    }

    const std::uint64_t runtimeId = m_impl->coordinator.AllocateRuntimeId();
    std::string buildError;
    std::unique_ptr<ModelRuntime> runtime =
        ModelRuntime::Build(runtimeId, m_impl->config.BuildModelEngineConfig(), m_impl->config, &buildError);
    if (!runtime) {
        LOG_ERROR("{}", m_impl->FormatError("Init failed: " + buildError));
        m_impl->coordinator.AbortInit(m_impl->hasValidConfig);
        return ErrorCode::FAILURE;
    }

    BatchExecutorCallbacks callbacks;
    callbacks.onBatchSubmitted = [this](std::size_t /*sampleCount*/) { m_impl->Inc("batchesSubmittedTotal"); };
    callbacks.onBatchCompletedMs = [this](double latencyMs) { m_impl->Sample("batchLatencyMs", latencyMs); };

    m_impl->executor.Configure(
        GetModuleName(), m_impl->config, m_impl->preprocessor, m_impl->postprocessor, std::move(callbacks));
    const ModelRuntime* activePtr = runtime.get();
    m_impl->executor.SetActiveRuntime(std::move(runtime));
    m_impl->routeTracker.Reset();
    m_impl->pendingInputs.clear();
    m_impl->emittedThisCall = false;
    m_impl->gaugesInitialized = false;

    m_impl->coordinator.CompleteInit(activePtr);
    m_impl->PublishGauges();
    return ErrorCode::SUCCESS;
}

ErrorCode GpuInferModule::DeInit() {
    bool wasTerminal = false;
    if (!m_impl->coordinator.BeginDeInit(&wasTerminal)) {
        return ErrorCode::SUCCESS;
    }

    bool hadError = false;
    std::size_t droppedFrames = m_impl->pendingInputs.size();
    m_impl->pendingInputs.clear();
    droppedFrames += m_impl->executor.WaitRunningBatches(hadError);

    if (droppedFrames > 0) {
        m_impl->Inc("framesDroppedStopTotal", droppedFrames);
    }

    m_impl->routeTracker.Reset();
    m_impl->emittedThisCall = false;
    m_impl->gaugesInitialized = false;
    m_impl->coordinator.CompleteDeInit(m_impl->hasValidConfig);
    m_impl->PublishGauges();
    return hadError ? ErrorCode::FAILURE : ErrorCode::SUCCESS;
}

void GpuInferModule::Process(nexusflow::Message& inputMessage) {
    m_impl->ProcessImpl(inputMessage);
}

bool GpuInferModule::GetNextIdleDeadline(std::chrono::steady_clock::time_point& outDeadline) const {
    return m_impl->GetNextIdleDeadlineImpl(outDeadline);
}

void GpuInferModule::OnIdleTimeout() {
    m_impl->OnIdleTimeoutImpl();
}

GpuInferModule::ReloadStatus
GpuInferModule::ReloadModel(const ModelEngineConfig& modelConfig, std::string* errorMessage) {
    if (m_impl->coordinator.State() != InferModuleState::kRunning) {
        if (errorMessage != nullptr) {
            *errorMessage = m_impl->FormatError("ReloadModel called while module is not running");
        }
        m_impl->Inc("reloadsFailedTotal");
        return ReloadStatus::kInvalidState;
    }

    if (modelConfig.deviceId != m_impl->config.deviceId) {
        const std::string msg = m_impl->FormatError("ReloadModel load failed: deviceId cannot change on reload");
        if (errorMessage != nullptr) {
            *errorMessage = msg;
        }
        LOG_ERROR("{}", msg);
        m_impl->Inc("reloadsFailedTotal");
        return ReloadStatus::kLoadFailed;
    }

    const InferModuleConfig moduleCfgSnapshot = m_impl->config;
    std::string internalError;
    const InferReloadStatus internalStatus = m_impl->coordinator.ReloadModel(
        [&modelConfig, &moduleCfgSnapshot](std::uint64_t runtimeId, std::string* buildErr) {
            return ModelRuntime::Build(runtimeId, modelConfig, moduleCfgSnapshot, buildErr);
        },
        moduleCfgSnapshot.reloadSwitchTimeoutMs,
        &internalError);

    const ReloadStatus status = ToPublicReloadStatus(internalStatus);
    if (status == ReloadStatus::kOk) {
        m_impl->Inc("reloadsSucceededTotal");
    } else {
        m_impl->Inc("reloadsFailedTotal");
        if (!internalError.empty()) {
            LOG_ERROR("{}", m_impl->FormatError(internalError));
        }
    }
    if (errorMessage != nullptr) {
        *errorMessage = internalError;
    }
    return status;
}

bool GpuInferModule::IsFailed(std::string* errorMessage) const {
    return m_impl->coordinator.IsFailed(errorMessage);
}

std::string GpuInferModule::GetActiveModelVersion() const {
    return m_impl->coordinator.ActiveModelVersion();
}

ModuleSchema GpuInferModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuInferModule";
    schema.description =
        "Unified single-worker GPU inference module supporting full-frame and object-crop execution, "
        "pluggable IModelBackend/IPreprocessor/IPostprocessor, N InferContext slots, live model reload, "
        "and Scheme B dynamic route hotplug.";
    schema.params = {
        {"backend", ParamType::kString, "tensorrt", "Inference backend name ('tensorrt', 'mock', or custom).", false},
        {"modelPath",
         ParamType::kString,
         "",
         "Model/engine path; required by the tensorrt backend when loading.",
         false},
        {"modelVersion", ParamType::kString, "", "Optional model identity/version label.", false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"maxBatchSize", ParamType::kInt, "1", "Maximum batch size (>= 1).", false},
        {"numContexts", ParamType::kInt, "1", "Number of independent InferContext execution slots (>= 1).", false},
        {"overflowPolicy",
         ParamType::kString,
         "dropOldest",
         "FrameBatcher overflow policy: 'dropOldest' or 'block'.",
         false},
        {"maxBufferedFramesPerRoute",
         ParamType::kInt,
         "0",
         "Per-route FrameBatcher buffer cap (>= 0; 0 selects maxBatchSize).",
         false},
        {"maxBatchWaitMs", ParamType::kInt, "5", "Maximum frame-batching coalescing wait (>= 0 ms).", false},
        {"pollIntervalMs", ParamType::kInt, "1", "Completion polling interval (>= 1 ms).", false},
        {"blockWaitTimeoutMs",
         ParamType::kInt,
         "5000",
         "Bounded wait timeout for block/crop backpressure (>= 1 ms).",
         false},
        {"reloadSwitchTimeoutMs", ParamType::kInt, "5000", "Hot-switch handoff timeout (>= 1 ms).", false},
        {"idleWakeMs", ParamType::kInt, "10", "Idle recheck interval (>= 1 ms).", false},
        {"cropFromObjects",
         ParamType::kBool,
         "false",
         "When true, extract CropRects from upstream FrameResultBatch objects instead of full-frame inference.",
         false},
        {"filterClassIds",
         ParamType::kString,
         "",
         "Optional integer class ID list filter when cropFromObjects is true (empty selects all classes).",
         false},
        {"filterModelName",
         ParamType::kString,
         "",
         "Optional upstream modelName filter when cropFromObjects is true (empty selects all models).",
         false},
        {"maxPendingCropBatches",
         ParamType::kInt,
         "4",
         "Maximum pending crop batches in CropBatchAggregator (>= 1).",
         false},
        {"preprocessor",
         ParamType::kString,
         "resize_norm",
         "Registered IPreprocessor factory name (default 'resize_norm').",
         false},
        {"preprocess.<key>",
         ParamType::kString,
         "",
         "Optional preprocessor sub-configuration key forwarded to IPreprocessor::Configure().",
         false},
        {"postprocessor",
         ParamType::kString,
         "yolov8_det",
         "Registered IPostprocessor factory name ('yolov8_det', 'xyxy6_det', 'yolov8_pose', 'classification', etc.).",
         false},
        {"postprocess.<key>",
         ParamType::kString,
         "",
         "Optional postprocessor sub-configuration key forwarded to IPostprocessor::Configure().",
         false},
        {"backendOption.<name>",
         ParamType::kString,
         "",
         "Optional backend-specific scalar option; <name> is forwarded to ModelEngineConfig::backendOptions.",
         false},
    };
    return schema;
}

GpuInferTestProbe::RuntimeCounts GpuInferTestProbe::GetRuntimeCounts(const GpuInferModule& module) {
    RuntimeCounts out;
    if (!module.m_impl) {
        return out;
    }
    const InferRuntimeCounts counts = module.m_impl->coordinator.GetRuntimeCounts();
    out.activeRuntimes = counts.activeRuntimes;
    out.retiringRuntimes = counts.retiringRuntimes;
    out.activeRunners = counts.activeRunners;
    out.retiringRunners = counts.retiringRunners;
    return out;
}

std::shared_ptr<GpuEvent>
GpuInferTestProbe::GetActiveCompletionEvent(const GpuInferModule& module, std::size_t runnerIndex) {
    if (!module.m_impl) {
        return std::shared_ptr<GpuEvent>();
    }
    return module.m_impl->coordinator.GetActiveCompletionEvent(runnerIndex);
}

}  // namespace gpu
}  // namespace nexusflow

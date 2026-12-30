#include "pipeline/infer/BatchExecutor.hpp"

#include "core/GpuDevice.hpp"

#include <nexusflow/Logging.hpp>

#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

using Clock = std::chrono::steady_clock;

/// RAII exception safety guard that synchronizes a CUDA stream before local
/// input buffers or pooled output tensors unwind on any mid-submit failure.
class StreamSyncGuard {
public:
    explicit StreamSyncGuard(GpuStream* stream) : m_stream(stream) {}
    ~StreamSyncGuard() {
        if (m_active && m_stream != nullptr && m_stream->IsValid()) {
            (void)m_stream->Synchronize();
        }
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;

    void Dismiss() { m_active = false; }

private:
    GpuStream* m_stream = nullptr;
    bool m_active = true;
};

double DurationToMs(Clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}

}  // namespace

BatchExecutor::~BatchExecutor() {
    bool ignoredError = false;
    (void)WaitRunningBatches(ignoredError);
}

void BatchExecutor::Configure(const std::string& moduleName,
                              const InferModuleConfig& config,
                              std::shared_ptr<IPreprocessor> preprocessor,
                              std::shared_ptr<IPostprocessor> postprocessor,
                              BatchExecutorCallbacks callbacks) {
    m_moduleName = moduleName;
    m_config = config;
    m_preprocessor = std::move(preprocessor);
    m_postprocessor = std::move(postprocessor);
    m_callbacks = std::move(callbacks);
    m_cropAggregator.Configure(m_config.filterClassIds, m_config.filterModelName, m_moduleName);
}

void BatchExecutor::SetActiveRuntime(std::unique_ptr<ModelRuntime> runtime) {
    m_activeRuntime = std::move(runtime);
    m_retiringRuntime.reset();
    m_readyEmissions.clear();
    m_cropAggregator.Clear();
    m_lastPollAt = Clock::now();
}

void BatchExecutor::PollRuntimeNormal(ModelRuntime& runtime) {
    std::vector<InferRunner>& runners = runtime.Runners();
    for (std::size_t i = 0; i < runners.size(); ++i) {
        InferRunner& runner = runners[i];
        if (runner.IsIdle()) {
            continue;
        }
        RunningBatch* batch = runner.Batch();
        InferContext* ctx = runner.Context();
        if (batch == nullptr || ctx == nullptr) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName + "]: busy runner missing batch or InferContext");
        }

        if (runner.Stage() == RunnerStage::kInferring) {
            const GpuEventStatus status = ctx->QueryStatus();
            if (status == GpuEventStatus::kError || ctx->IsFailed()) {
                std::ostringstream oss;
                oss << "BatchExecutor[" << m_moduleName << "]: inference error on runtime=" << runtime.RuntimeId()
                    << " runner=" << i << " detail=" << ctx->GetLastError();
                throw std::runtime_error(oss.str());
            }
            if (status != GpuEventStatus::kReady) {
                continue;
            }

            // Inference completed: release input-side frame and tensor handles
            // before launching asynchronous postprocessing.
            batch->retainedFrames.clear();
            batch->preprocessedInputs.clear();

            if (batch->inferOutputs.empty()) {
                batch->inferOutputs = ctx->Outputs();
            }
            if (batch->inferOutputs.empty()) {
                throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                         "]: InferContext produced empty output tensor list");
            }

            PostprocessRequest req;
            req.outputs = batch->inferOutputs;
            req.transforms = batch->transforms;
            req.sampleCount = batch->isCropChunk ? batch->cropTargets.size() : batch->baseFrames.size();
            req.modelName = m_moduleName;
            req.modelVersion = batch->modelVersion;

            PostprocessAsyncHandle handle =
                m_postprocessor->ProcessBatchAsync(req, ctx->GetStream(), ctx->GetMemoryPool());
            if (!handle.IsValid()) {
                throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                         "]: IPostprocessor::ProcessBatchAsync returned an invalid handle");
            }
            m_streamSignal.NotifyOnComplete(ctx->GetStream());
            batch->postHandle = std::move(handle);
            runner.SetStage(RunnerStage::kPostprocessing);
        }

        if (runner.Stage() == RunnerStage::kPostprocessing) {
            PostprocessBatchResult decoded;
            const bool done = m_postprocessor->TryGetResult(batch->postHandle, decoded);
            if (!done) {
                continue;
            }

            const double latencyMs = DurationToMs(Clock::now() - batch->submittedAt);
            if (m_callbacks.onBatchCompletedMs) {
                m_callbacks.onBatchCompletedMs(latencyMs);
            }
            FinalizeCompletedBatch(*batch, std::move(decoded));
            runner.ResetBatch();
        }
    }
}

void BatchExecutor::PollRuntimeTerminal(ModelRuntime& runtime) {
    std::vector<InferRunner>& runners = runtime.Runners();
    for (std::size_t i = 0; i < runners.size(); ++i) {
        InferRunner& runner = runners[i];
        if (runner.IsIdle()) {
            continue;
        }
        RunningBatch* batch = runner.Batch();
        InferContext* ctx = runner.Context();
        if (batch == nullptr) {
            runner.ResetBatch();
            continue;
        }
        if (runner.Stage() == RunnerStage::kInferring && ctx != nullptr) {
            const GpuEventStatus status = ctx->QueryStatus();
            if (status == GpuEventStatus::kReady || status == GpuEventStatus::kError || ctx->IsFailed()) {
                runner.ResetBatch();
            }
        } else if (runner.Stage() == RunnerStage::kPostprocessing && batch->postHandle.IsValid()) {
            const std::shared_ptr<PostprocessStateBase> state = batch->postHandle.State();
            if (!state || !state->completionEvent) {
                runner.ResetBatch();
                continue;
            }
            const GpuEventStatus status = state->completionEvent->QueryStatus();
            if (status == GpuEventStatus::kReady || status == GpuEventStatus::kError) {
                runner.ResetBatch();
            }
        } else {
            runner.ResetBatch();
        }
    }
}

void BatchExecutor::PollRunners(bool terminalMode) {
    if (terminalMode) {
        if (m_retiringRuntime) {
            PollRuntimeTerminal(*m_retiringRuntime);
        }
        if (m_activeRuntime) {
            PollRuntimeTerminal(*m_activeRuntime);
        }
    } else {
        if (m_retiringRuntime) {
            PollRuntimeNormal(*m_retiringRuntime);
        }
        if (m_activeRuntime) {
            PollRuntimeNormal(*m_activeRuntime);
        }
        CollectReadyCropBatches();
    }
    m_lastPollAt = Clock::now();
}

void BatchExecutor::FinalizeCompletedBatch(RunningBatch& batch, PostprocessBatchResult&& decoded) {
    if (batch.isCropChunk) {
        m_cropAggregator.OnChunkCompleted(batch.cropBatchId, batch.cropChunkIndex, batch.cropTargets, decoded);
        CollectReadyCropBatches();
        return;
    }

    if (decoded.size() != batch.baseFrames.size()) {
        std::ostringstream oss;
        oss << "BatchExecutor[" << m_moduleName << "]: postprocess returned " << decoded.size()
            << " samples for full-frame batch of " << batch.baseFrames.size();
        throw std::runtime_error(oss.str());
    }

    for (std::size_t i = 0; i < batch.baseFrames.size(); ++i) {
        FrameResult& frameResult = batch.baseFrames[i];
        PostprocessSample& sample = decoded[i];

        if (!sample.objects.empty()) {
            frameResult.objects.reserve(frameResult.objects.size() + sample.objects.size());
            for (std::size_t o = 0; o < sample.objects.size(); ++o) {
                ObjectInfo obj = std::move(sample.objects[o]);
                obj.parentIndex = -1;
                frameResult.objects.push_back(std::move(obj));
            }
        }
        if (!sample.attrs.empty()) {
            frameResult.attrs.reserve(frameResult.attrs.size() + sample.attrs.size());
            for (std::size_t a = 0; a < sample.attrs.size(); ++a) {
                frameResult.attrs.push_back(std::move(sample.attrs[a]));
            }
        }
    }

    m_readyEmissions.push_back(std::move(batch.baseFrames));
}

void BatchExecutor::SubmitFullFrameRuntime(ModelRuntime& runtime, bool forceFlush) {
    while (runtime.HasBufferedFrames()) {
        const bool full = runtime.HasFullBatch();
        const bool partialDue =
            !forceFlush && (&runtime == m_activeRuntime.get()) && IsActivePartialBatchDue(Clock::now());
        if (!full && !forceFlush && !partialDue) {
            return;
        }

        InferRunner* runner = runtime.FindIdleRunner();
        if (runner == nullptr) {
            return;
        }
        InferContext* ctx = runner->Context();
        if (ctx == nullptr) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName + "]: idle runner has null InferContext");
        }
        if (ctx->IsFailed()) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName + "]: refusing to reuse a failed InferContext");
        }

        std::vector<std::shared_ptr<FrameResult>> baseResults;
        const bool takeForce = forceFlush || !full;
        std::vector<BatchedFrame> batched = runtime.TakeBatch(takeForce, baseResults);
        if (batched.empty()) {
            return;
        }
        runtime.RefreshBufferedTimer(Clock::now());

        const std::size_t batchSize = batched.size();
        if (batchSize > static_cast<std::size_t>(runtime.MaxBatchSize())) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: FrameBatcher returned batch larger than maxBatchSize");
        }

        PreprocessInput preInput;
        preInput.useCrops = false;
        preInput.frames.reserve(batchSize);

        std::vector<FrameResult> baseFrames;
        baseFrames.reserve(batchSize);

        for (std::size_t i = 0; i < batchSize; ++i) {
            const FrameStamp stamp = batched[i].frame.EffectiveStamp();
            if (i < baseResults.size() && baseResults[i] != nullptr) {
                FrameResult fr = std::move(*baseResults[i]);
                fr.routeId = stamp.key.sourceId;
                fr.stamp = stamp;
                if (fr.frameWidth <= 0) {
                    fr.frameWidth = batched[i].frame.width;
                }
                if (fr.frameHeight <= 0) {
                    fr.frameHeight = batched[i].frame.height;
                }
                baseFrames.push_back(std::move(fr));
            } else {
                FrameResult fr;
                fr.routeId = stamp.key.sourceId;
                fr.stamp = stamp;
                fr.frameRef = batched[i].frame.frameRef;
                fr.frameWidth = batched[i].frame.width;
                fr.frameHeight = batched[i].frame.height;
                baseFrames.push_back(std::move(fr));
            }
            preInput.frames.push_back(std::move(batched[i].frame));
        }

        // Declare all GPU-referencing locals BEFORE StreamSyncGuard so C++ LIFO
        // unwinding executes stream.Synchronize() FIRST before any input/output
        // buffers are destroyed or returned to GpuMemoryPool.
        PreprocessBatchOutput preOut;
        std::vector<GpuTensor> inferOutputs;
        std::unique_ptr<RunningBatch> running;
        StreamSyncGuard syncGuard(&ctx->GetStream());

        preOut = m_preprocessor->ProcessBatchAsync(preInput, ctx->GetMemoryPool(), ctx->GetStream());
        if (preOut.tensors.empty()) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: IPreprocessor::ProcessBatchAsync returned no tensors");
        }
        if (preOut.transforms.size() != batchSize) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: IPreprocessor::ProcessBatchAsync transform count mismatch");
        }

        const std::shared_ptr<GpuEvent> preEvent = runner->PreprocessEvent();
        if (!preEvent || !preEvent->Record(ctx->GetStream())) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: failed to record preprocess completion event");
        }
        for (std::size_t t = 0; t < preOut.tensors.size(); ++t) {
            preOut.tensors[t].readyEvent = preEvent;
        }

        if (ctx->InferAsync(preOut.tensors, inferOutputs) != ErrorCode::SUCCESS) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: InferContext::InferAsync failed: " + ctx->GetLastError());
        }
        if (inferOutputs.empty()) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: InferContext::InferAsync returned empty outputs");
        }
        m_streamSignal.NotifyOnComplete(ctx->GetStream());

        running.reset(new RunningBatch());
        running->runtimeId = runtime.RuntimeId();
        running->modelVersion = runtime.ModelVersion();
        running->isCropChunk = false;
        running->baseFrames = std::move(baseFrames);
        running->retainedFrames = std::move(preInput.frames);
        running->preprocessedInputs = std::move(preOut.tensors);
        running->transforms = std::move(preOut.transforms);
        running->inferOutputs = std::move(inferOutputs);
        running->submittedAt = Clock::now();

        runner->InstallBatch(std::move(running), RunnerStage::kInferring);
        syncGuard.Dismiss();

        if (m_callbacks.onBatchSubmitted) {
            m_callbacks.onBatchSubmitted(batchSize);
        }
    }
}

void BatchExecutor::SubmitCropRuntime(ModelRuntime& runtime) {
    while (true) {
        InferRunner* runner = runtime.FindIdleRunner();
        if (runner == nullptr) {
            return;
        }
        InferContext* ctx = runner->Context();
        if (ctx == nullptr) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName + "]: idle runner has null InferContext");
        }
        if (ctx->IsFailed()) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName + "]: refusing to reuse a failed InferContext");
        }

        CropChunkWork chunk;
        if (!m_cropAggregator.TakeNextChunk(
                runtime.RuntimeId(), static_cast<std::size_t>(runtime.MaxBatchSize()), chunk)) {
            return;
        }

        const std::size_t chunkSize = chunk.crops.size();

        // Declare all GPU-referencing locals BEFORE StreamSyncGuard so C++ LIFO
        // unwinding executes stream.Synchronize() FIRST before any input/output
        // buffers are destroyed or returned to GpuMemoryPool.
        PreprocessInput preInput;
        preInput.useCrops = true;
        preInput.frames = std::move(chunk.sourceFrames);
        preInput.crops = std::move(chunk.crops);
        PreprocessBatchOutput preOut;
        std::vector<GpuTensor> inferOutputs;
        std::unique_ptr<RunningBatch> running;
        StreamSyncGuard syncGuard(&ctx->GetStream());

        preOut = m_preprocessor->ProcessBatchAsync(preInput, ctx->GetMemoryPool(), ctx->GetStream());
        if (preOut.tensors.empty()) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: crop IPreprocessor::ProcessBatchAsync returned no tensors");
        }
        if (preOut.transforms.size() != chunkSize) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: crop IPreprocessor::ProcessBatchAsync transform count mismatch");
        }

        const std::shared_ptr<GpuEvent> preEvent = runner->PreprocessEvent();
        if (!preEvent || !preEvent->Record(ctx->GetStream())) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: failed to record crop preprocess completion event");
        }
        for (std::size_t t = 0; t < preOut.tensors.size(); ++t) {
            preOut.tensors[t].readyEvent = preEvent;
        }

        if (ctx->InferAsync(preOut.tensors, inferOutputs) != ErrorCode::SUCCESS) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: crop InferContext::InferAsync failed: " + ctx->GetLastError());
        }
        if (inferOutputs.empty()) {
            throw std::runtime_error("BatchExecutor[" + m_moduleName +
                                     "]: crop InferContext::InferAsync returned empty outputs");
        }
        m_streamSignal.NotifyOnComplete(ctx->GetStream());

        running.reset(new RunningBatch());
        running->runtimeId = runtime.RuntimeId();
        running->modelVersion = runtime.ModelVersion();
        running->isCropChunk = true;
        running->cropBatchId = chunk.cropBatchId;
        running->cropChunkIndex = chunk.chunkIndex;
        running->cropTargets = std::move(chunk.targets);
        running->retainedFrames = std::move(preInput.frames);
        running->preprocessedInputs = std::move(preOut.tensors);
        running->transforms = std::move(preOut.transforms);
        running->inferOutputs = std::move(inferOutputs);
        running->submittedAt = Clock::now();

        runner->InstallBatch(std::move(running), RunnerStage::kInferring);
        syncGuard.Dismiss();

        if (m_callbacks.onBatchSubmitted) {
            m_callbacks.onBatchSubmitted(chunkSize);
        }
    }
}

void BatchExecutor::SubmitReadyWork(bool forceFlushActive) {
    if (m_config.cropFromObjects) {
        if (m_retiringRuntime) {
            SubmitCropRuntime(*m_retiringRuntime);
        }
        if (m_activeRuntime) {
            SubmitCropRuntime(*m_activeRuntime);
        }
        CollectReadyCropBatches();
        return;
    }

    if (m_retiringRuntime) {
        SubmitFullFrameRuntime(*m_retiringRuntime, true);
    }
    if (m_activeRuntime) {
        SubmitFullFrameRuntime(*m_activeRuntime, forceFlushActive);
    }
}

void BatchExecutor::FlushBuffered() {
    if (!m_retiringRuntime) {
        return;
    }
    if (m_config.cropFromObjects) {
        SubmitCropRuntime(*m_retiringRuntime);
    } else {
        SubmitFullFrameRuntime(*m_retiringRuntime, true);
    }
}

void BatchExecutor::CollectReadyCropBatches() {
    while (m_cropAggregator.HasReadyBatch()) {
        m_readyEmissions.push_back(m_cropAggregator.PopReadyBatch());
    }
}

bool BatchExecutor::RuntimeHasRetainedWork(const ModelRuntime& runtime) const {
    if (runtime.HasBufferedFrames() || runtime.HasBusyRunners()) {
        return true;
    }
    if (m_config.cropFromObjects && m_cropAggregator.HasWorkForRuntime(runtime.RuntimeId())) {
        return true;
    }
    return false;
}

void BatchExecutor::SwapActiveRuntime(std::unique_ptr<ModelRuntime> newRuntime, ReloadCoordinator* coordinator) {
    std::unique_ptr<ModelRuntime> oldActive = std::move(m_activeRuntime);
    std::unique_ptr<ModelRuntime> immediateRelease;

    m_activeRuntime = std::move(newRuntime);
    if (oldActive) {
        if (RuntimeHasRetainedWork(*oldActive)) {
            m_retiringRuntime = std::move(oldActive);
        } else {
            immediateRelease = std::move(oldActive);
        }
    }

    if (coordinator != nullptr) {
        coordinator->PublishRuntimeSnapshot(m_activeRuntime.get(), m_retiringRuntime.get());
    }

    // Release outside ReloadCoordinator's lock.
    if (immediateRelease) {
        immediateRelease->Release();
    }
}

bool BatchExecutor::TryReleaseRetiring(ReloadCoordinator* coordinator) {
    if (!m_retiringRuntime) {
        return false;
    }
    if (RuntimeHasRetainedWork(*m_retiringRuntime)) {
        return false;
    }
    std::unique_ptr<ModelRuntime> toRelease = std::move(m_retiringRuntime);
    if (coordinator != nullptr) {
        coordinator->PublishRuntimeSnapshot(m_activeRuntime.get(), nullptr);
    }
    // Release completely outside locks.
    toRelease->Release();
    return true;
}

FrameResultBatch BatchExecutor::PopReadyEmission() {
    if (m_readyEmissions.empty()) {
        return FrameResultBatch();
    }
    FrameResultBatch batch = std::move(m_readyEmissions.front());
    m_readyEmissions.pop_front();
    return batch;
}

std::size_t BatchExecutor::BusyRunnerCount() const {
    std::size_t count = 0;
    if (m_activeRuntime) {
        count += m_activeRuntime->BusyRunnerCount();
    }
    if (m_retiringRuntime) {
        count += m_retiringRuntime->BusyRunnerCount();
    }
    return count;
}

std::size_t BatchExecutor::BufferedFrameCount() const {
    std::size_t count = 0;
    if (m_activeRuntime) {
        count += m_activeRuntime->BufferedFrameCount();
    }
    if (m_retiringRuntime) {
        count += m_retiringRuntime->BufferedFrameCount();
    }
    return count;
}

bool BatchExecutor::HasSubmittableCropChunkWithIdleRunner() const {
    if (!m_config.cropFromObjects) {
        return false;
    }
    if (m_retiringRuntime && m_retiringRuntime->HasIdleRunner() &&
        m_cropAggregator.HasUnsubmittedChunksForRuntime(m_retiringRuntime->RuntimeId())) {
        return true;
    }
    if (m_activeRuntime && m_activeRuntime->HasIdleRunner() &&
        m_cropAggregator.HasUnsubmittedChunksForRuntime(m_activeRuntime->RuntimeId())) {
        return true;
    }
    return false;
}

bool BatchExecutor::IsActivePartialBatchDue(Clock::time_point now) const {
    if (m_config.cropFromObjects || !m_activeRuntime || m_config.maxBatchWaitMs <= 0) {
        return false;
    }
    if (!m_activeRuntime->HasBufferedFrames() || !m_activeRuntime->HasOldestBufferedTime()) {
        return false;
    }
    return now >= (m_activeRuntime->OldestBufferedAt() + std::chrono::milliseconds(m_config.maxBatchWaitMs));
}

std::size_t BatchExecutor::PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch) {
    std::size_t purged = 0;
    if (m_activeRuntime) {
        purged += m_activeRuntime->PurgeRoute(routeId, maxRouteEpoch);
    }
    if (m_retiringRuntime) {
        purged += m_retiringRuntime->PurgeRoute(routeId, maxRouteEpoch);
    }
    if (m_config.cropFromObjects) {
        purged += m_cropAggregator.PurgeRoute(routeId, maxRouteEpoch);
        CollectReadyCropBatches();
    }
    return purged;
}

void BatchExecutor::SynchronizeRuntimeStreams(ModelRuntime* runtime) {
    if (runtime == nullptr) {
        return;
    }
    ScopedDeviceGuard guard(runtime->DeviceId());
    std::vector<InferRunner>& runners = runtime->Runners();
    for (std::size_t i = 0; i < runners.size(); ++i) {
        InferContext* ctx = runners[i].Context();
        if (ctx != nullptr && ctx->GetStream().IsValid()) {
            (void)ctx->GetStream().Synchronize();
        }
    }
}

std::size_t BatchExecutor::DiscardHostStateAfterError() {
    std::size_t dropped = 0;
    if (m_activeRuntime) {
        dropped += m_activeRuntime->ClearBatcher();
    }
    if (m_retiringRuntime) {
        dropped += m_retiringRuntime->ClearBatcher();
    }
    for (std::size_t i = 0; i < m_readyEmissions.size(); ++i) {
        dropped += m_readyEmissions[i].size();
    }
    m_readyEmissions.clear();

    if (m_cropAggregator.PendingBatchCount() > 0) {
        // Wait for runner streams before releasing crop source FrameRefs.
        SynchronizeRuntimeStreams(m_retiringRuntime.get());
        SynchronizeRuntimeStreams(m_activeRuntime.get());
        dropped += m_cropAggregator.Clear();
    }
    return dropped;
}

std::size_t BatchExecutor::WaitRuntimeForDeInit(ModelRuntime& runtime, bool& outHadError) {
    std::size_t droppedRunning = 0;
    ScopedDeviceGuard guard(runtime.DeviceId());
    std::vector<InferRunner>& runners = runtime.Runners();
    for (std::size_t i = 0; i < runners.size(); ++i) {
        InferRunner& runner = runners[i];
        if (runner.IsIdle()) {
            continue;
        }
        RunningBatch* batch = runner.Batch();
        InferContext* ctx = runner.Context();
        if (batch != nullptr) {
            if (runner.Stage() == RunnerStage::kInferring && ctx != nullptr) {
                if (!ctx->IsFailed()) {
                    if (ctx->Wait() != ErrorCode::SUCCESS) {
                        outHadError = true;
                        LOG_ERROR("BatchExecutor[{}]: DeInit InferContext::Wait failed on runtime={} runner={}: {}",
                                  m_moduleName,
                                  runtime.RuntimeId(),
                                  i,
                                  ctx->GetLastError());
                    }
                }
            } else if (runner.Stage() == RunnerStage::kPostprocessing && batch->postHandle.IsValid() &&
                       m_postprocessor) {
                try {
                    (void)m_postprocessor->WaitResult(batch->postHandle);
                } catch (const std::exception& e) {
                    outHadError = true;
                    LOG_ERROR("BatchExecutor[{}]: DeInit WaitResult failed on runtime={} runner={}: {}",
                              m_moduleName,
                              runtime.RuntimeId(),
                              i,
                              e.what());
                }
            }
            if (!batch->isCropChunk) {
                droppedRunning += batch->baseFrames.size();
            }
        }
        if (ctx != nullptr && ctx->GetStream().IsValid()) {
            if (!ctx->GetStream().Synchronize()) {
                outHadError = true;
            }
        }
        runner.ResetBatch();
    }
    return droppedRunning;
}

std::size_t BatchExecutor::WaitRunningBatches(bool& outHadError) {
    std::size_t dropped = 0;

    // Strict §8.1 #3 order:
    // 1. Wait / synchronize all runner streams and destroy RunningBatches.
    if (m_retiringRuntime) {
        dropped += WaitRuntimeForDeInit(*m_retiringRuntime, outHadError);
    }
    if (m_activeRuntime) {
        dropped += WaitRuntimeForDeInit(*m_activeRuntime, outHadError);
    }

    // 2. Clear CropBatchAggregator, FrameBatchers, and readyEmissions.
    dropped += m_cropAggregator.Clear();
    if (m_retiringRuntime) {
        dropped += m_retiringRuntime->ClearBatcher();
    }
    if (m_activeRuntime) {
        dropped += m_activeRuntime->ClearBatcher();
    }
    for (std::size_t i = 0; i < m_readyEmissions.size(); ++i) {
        dropped += m_readyEmissions[i].size();
    }
    m_readyEmissions.clear();

    // 3. Release InferRunners/InferContexts before ModelEngine outside locks.
    if (m_retiringRuntime) {
        m_retiringRuntime->Release();
        m_retiringRuntime.reset();
    }
    if (m_activeRuntime) {
        m_activeRuntime->Release();
        m_activeRuntime.reset();
    }
    return dropped;
}

}  // namespace gpu
}  // namespace nexusflow

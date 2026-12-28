#include <nexusflow_gpu/modules/GpuModelInferModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/InferContext.hpp>
#include <nexusflow_gpu/ops/CascadeTypes.hpp>
#include <nexusflow_gpu/ops/PostprocessOp.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>
#include <nexusflow_gpu/ops/PreprocessOp.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>
#include <nexusflow_gpu/processing/FrameBatcher.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace nexusflow {
namespace gpu {
namespace {

using Clock = std::chrono::steady_clock;

enum class ModuleState {
    kUninitialized = 0,
    kRunning,
    kTerminalError
};

enum class SlotState {
    kIdle = 0,
    kInferPending,
    kPostPending
};

enum class JobPhase {
    kInferPending = 0,
    kPostPending
};

enum class DropCategory {
    kAfterError = 0,
    kOnStop
};

enum class CascadeRole {
    kStandalone = 0,
    kPrimary,
    kSecondary
};

class HardFailure : public std::runtime_error {
public:
    explicit HardFailure(const std::string& message) : std::runtime_error(message) {}
};

class AlreadyTerminal : public std::runtime_error {
public:
    explicit AlreadyTerminal(const std::string& message) : std::runtime_error(message) {}
};

// Wakes blocking wait loops when enqueued GPU stream work completes. A CUDA
// host callback is posted at the tail of the stream instead of polling with
// short OS sleeps (Windows rounds 1 ms sleeps up to the ~15.6 ms tick). The
// callback owns a reference to the shared state, so a queued callback cannot
// outlive the notifier.
class StreamCompletionNotifier {
public:
    StreamCompletionNotifier() : m_state(std::make_shared<State>()) {}

    StreamCompletionNotifier(const StreamCompletionNotifier&) = delete;
    StreamCompletionNotifier& operator=(const StreamCompletionNotifier&) = delete;

    std::uint64_t Snapshot() const {
        return m_state->generation.load(std::memory_order_acquire);
    }

    // Must be called immediately after the stream work is submitted. A launch
    // failure is non-fatal: Wait() still honours its deadline.
    void Arm(GpuStream& stream) {
#if NF_GPU_HAS_CUDA
        if (!stream.IsValid() || stream.NativeHandle() == nullptr) {
            return;
        }
        // cudaLaunchHostFunc requires the calling thread's current device to
        // match the device that owns the stream.
        ScopedDeviceGuard deviceGuard(stream.DeviceId());
        Envelope* envelope = new Envelope(m_state);
        const cudaError_t err = cudaLaunchHostFunc(
            static_cast<cudaStream_t>(stream.NativeHandle()), &StreamCompletionNotifier::OnDone,
            envelope);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            LOG_WARN("GpuModelInferModule: cudaLaunchHostFunc failed on device " +
                     std::to_string(stream.DeviceId()) + ": " +
                     std::string(cudaGetErrorString(err)) +
                     "; falling back to polling wait");
            delete envelope;
        }
#else
        (void)stream;
#endif
    }

    void Wait(std::uint64_t observedGeneration, Clock::time_point wake) const {
#if NF_GPU_HAS_CUDA
        State& state = *m_state;
        if (state.generation.load(std::memory_order_acquire) != observedGeneration) {
            return;
        }
        std::unique_lock<std::mutex> lock(state.mutex);
        state.cv.wait_until(lock, wake, [&state, observedGeneration]() {
            return state.generation.load(std::memory_order_acquire) != observedGeneration;
        });
#else
        (void)observedGeneration;
        std::this_thread::sleep_until(wake);
#endif
    }

private:
    struct State {
        std::mutex mutex;
        std::condition_variable cv;
        std::atomic<std::uint64_t> generation{0};

        void Notify() {
            generation.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lock(mutex);
            }
            cv.notify_all();
        }
    };

    struct Envelope {
        explicit Envelope(std::shared_ptr<State> state) : state(std::move(state)) {}
        std::shared_ptr<State> state;
    };

#if NF_GPU_HAS_CUDA
    static void CUDART_CB OnDone(void* userData) {
        Envelope* envelope = static_cast<Envelope*>(userData);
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
#endif

    std::shared_ptr<State> m_state;
};

struct ConfigError {
    std::string message;
};

int64_t DurationToMs(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
}

bool ParsePostprocessKind(const std::string& value, PostprocessKind& out) {
    if (value == "detection") {
        out = PostprocessKind::kDetection;
        return true;
    }
    if (value == "pose") {
        out = PostprocessKind::kPose;
        return true;
    }
    if (value == "classification") {
        out = PostprocessKind::kClassification;
        return true;
    }
    return false;
}

bool ParseCascadeRole(const std::string& value, CascadeRole& out) {
    if (value == "standalone") {
        out = CascadeRole::kStandalone;
        return true;
    }
    if (value == "primary") {
        out = CascadeRole::kPrimary;
        return true;
    }
    if (value == "secondary") {
        out = CascadeRole::kSecondary;
        return true;
    }
    return false;
}

const char* PostprocessKindName(PostprocessKind kind) {
    switch (kind) {
        case PostprocessKind::kDetection:
            return "detection";
        case PostprocessKind::kPose:
            return "pose";
        case PostprocessKind::kClassification:
            return "classification";
    }
    return "unknown";
}

const char* ReloadStatusName(GpuModelInferModule::ReloadStatus status) {
    switch (status) {
        case GpuModelInferModule::ReloadStatus::kOk:
            return "OK";
        case GpuModelInferModule::ReloadStatus::kBusy:
            return "BUSY";
        case GpuModelInferModule::ReloadStatus::kLoadFailed:
            return "LOAD_FAILED";
        case GpuModelInferModule::ReloadStatus::kTimeout:
            return "TIMEOUT";
        case GpuModelInferModule::ReloadStatus::kInvalidState:
            return "INVALID_STATE";
        case GpuModelInferModule::ReloadStatus::kError:
            return "ERROR";
    }
    return "UNKNOWN";
}

bool GetIntValue(const Config& config, const std::string& key, int& out, bool& wrongType) {
    wrongType = false;
    const auto& values = config.GetConfigMap();
    auto it = values.find(key);
    if (it == values.end()) {
        return false;
    }
    const Any& value = it->second;
    if (const int* p = value.get<int>()) {
        out = *p;
        return true;
    }
    if (const std::int64_t* p = value.get<std::int64_t>()) {
        if (*p < static_cast<std::int64_t>(std::numeric_limits<int>::min()) ||
            *p > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            wrongType = true;
            return false;
        }
        out = static_cast<int>(*p);
        return true;
    }
    if (const double* p = value.get<double>()) {
        if (!std::isfinite(*p) || std::floor(*p) != *p ||
            *p < static_cast<double>(std::numeric_limits<int>::min()) ||
            *p > static_cast<double>(std::numeric_limits<int>::max())) {
            wrongType = true;
            return false;
        }
        out = static_cast<int>(*p);
        return true;
    }
    if (const float* p = value.get<float>()) {
        double d = static_cast<double>(*p);
        if (!std::isfinite(d) || std::floor(d) != d ||
            d < static_cast<double>(std::numeric_limits<int>::min()) ||
            d > static_cast<double>(std::numeric_limits<int>::max())) {
            wrongType = true;
            return false;
        }
        out = static_cast<int>(d);
        return true;
    }
    wrongType = true;
    return false;
}

bool GetFloatValue(const Config& config, const std::string& key, float& out, bool& wrongType) {
    wrongType = false;
    const auto& values = config.GetConfigMap();
    auto it = values.find(key);
    if (it == values.end()) {
        return false;
    }
    const Any& value = it->second;
    if (const float* p = value.get<float>()) {
        out = *p;
        return true;
    }
    if (const double* p = value.get<double>()) {
        out = static_cast<float>(*p);
        return true;
    }
    if (const int* p = value.get<int>()) {
        out = static_cast<float>(*p);
        return true;
    }
    if (const std::int64_t* p = value.get<std::int64_t>()) {
        out = static_cast<float>(*p);
        return true;
    }
    wrongType = true;
    return false;
}

bool GetBoolValue(const Config& config, const std::string& key, bool& out, bool& wrongType) {
    wrongType = false;
    const auto& values = config.GetConfigMap();
    auto it = values.find(key);
    if (it == values.end()) {
        return false;
    }
    if (const bool* p = it->second.get<bool>()) {
        out = *p;
        return true;
    }
    wrongType = true;
    return false;
}

bool GetStringValue(const Config& config, const std::string& key, std::string& out, bool& wrongType) {
    wrongType = false;
    const auto& values = config.GetConfigMap();
    auto it = values.find(key);
    if (it == values.end()) {
        return false;
    }
    if (const std::string* p = it->second.get<std::string>()) {
        out = *p;
        return true;
    }
    wrongType = true;
    return false;
}

bool AssignInt(const Config& config, const std::string& key, int& dst, std::string& error) {
    bool wrong = false;
    int value = 0;
    if (GetIntValue(config, key, value, wrong)) {
        dst = value;
        return true;
    }
    if (wrong) {
        error = "config key '" + key + "' must be an integer";
        return false;
    }
    return true;
}

bool AssignFloat(const Config& config, const std::string& key, float& dst, std::string& error) {
    bool wrong = false;
    float value = 0.0f;
    if (GetFloatValue(config, key, value, wrong)) {
        dst = value;
        return true;
    }
    if (wrong) {
        error = "config key '" + key + "' must be numeric";
        return false;
    }
    return true;
}

bool AssignBool(const Config& config, const std::string& key, bool& dst, std::string& error) {
    bool wrong = false;
    bool value = false;
    if (GetBoolValue(config, key, value, wrong)) {
        dst = value;
        return true;
    }
    if (wrong) {
        error = "config key '" + key + "' must be a boolean";
        return false;
    }
    return true;
}

bool AssignString(const Config& config, const std::string& key, std::string& dst, std::string& error) {
    bool wrong = false;
    std::string value;
    if (GetStringValue(config, key, value, wrong)) {
        dst = value;
        return true;
    }
    if (wrong) {
        error = "config key '" + key + "' must be a string";
        return false;
    }
    return true;
}

struct ModuleConfig {
    ModelEngineConfig modelConfig;
    PreprocessConfig preprocess;
    PostprocessConfig postprocess;
    FrameBatcherConfig batcher;
    int numContexts = 1;
    int blockWaitTimeoutMs = 1000;
    int maxBatchWaitMs = 5;
    int pollIntervalMs = 1;
    int idleWakeMs = 10;
    int reloadSwitchTimeoutMs = 5000;
    CascadeRole cascadeRole = CascadeRole::kStandalone;
    int maxPendingCascadeBatches = 4;
};

bool ParseModuleConfig(const Config& config, ModuleConfig& out, std::string& error) {
    ModuleConfig parsed;
    int bufferedPerCamera = 0;
    int maxDetections = 100;
    int maxPendingCascadeBatches = 4;
    std::string cascadeRole = "standalone";

    if (!AssignString(config, "backend", parsed.modelConfig.backend, error) ||
        !AssignString(config, "modelPath", parsed.modelConfig.modelPath, error) ||
        !AssignString(config, "modelVersion", parsed.modelConfig.modelVersion, error) ||
        !AssignInt(config, "deviceId", parsed.modelConfig.deviceId, error) ||
        !AssignInt(config, "maxBatchSize", parsed.modelConfig.maxBatchSize, error) ||
        !AssignInt(config, "numContexts", parsed.numContexts, error) ||
        !AssignInt(config, "maxBufferedFramesPerCamera", bufferedPerCamera, error) ||
        !AssignInt(config, "blockWaitTimeoutMs", parsed.blockWaitTimeoutMs, error) ||
        !AssignInt(config, "maxBatchWaitMs", parsed.maxBatchWaitMs, error) ||
        !AssignInt(config, "pollIntervalMs", parsed.pollIntervalMs, error) ||
        !AssignInt(config, "idleWakeMs", parsed.idleWakeMs, error) ||
        !AssignInt(config, "reloadSwitchTimeoutMs", parsed.reloadSwitchTimeoutMs, error) ||
        !AssignString(config, "cascadeRole", cascadeRole, error) ||
        !AssignInt(config, "maxPendingCascadeBatches", maxPendingCascadeBatches, error)) {
        return false;
    }

    std::string policy = "dropOldest";
    if (!AssignString(config, "bufferPolicy", policy, error)) {
        return false;
    }
    if (policy == "dropOldest") {
        parsed.batcher.overflowPolicy = FrameBatcherOverflowPolicy::kDropOldest;
    } else if (policy == "block") {
        parsed.batcher.overflowPolicy = FrameBatcherOverflowPolicy::kBlock;
    } else {
        error = "config key 'bufferPolicy' must be 'dropOldest' or 'block'";
        return false;
    }

    if (!AssignInt(config, "targetWidth", parsed.preprocess.targetWidth, error) ||
        !AssignInt(config, "targetHeight", parsed.preprocess.targetHeight, error) ||
        !AssignBool(config, "swapRB", parsed.preprocess.swapRB, error) ||
        !AssignFloat(config, "scale", parsed.preprocess.scale, error) ||
        !AssignFloat(config, "meanR", parsed.preprocess.mean[0], error) ||
        !AssignFloat(config, "meanG", parsed.preprocess.mean[1], error) ||
        !AssignFloat(config, "meanB", parsed.preprocess.mean[2], error) ||
        !AssignFloat(config, "stdR", parsed.preprocess.std[0], error) ||
        !AssignFloat(config, "stdG", parsed.preprocess.std[1], error) ||
        !AssignFloat(config, "stdB", parsed.preprocess.std[2], error) ||
        !AssignString(config, "outputName", parsed.preprocess.outputName, error)) {
        return false;
    }

    std::string kind = "detection";
    if (!AssignString(config, "postprocessKind", kind, error) ||
        !AssignString(config, "format", parsed.postprocess.format, error) ||
        !AssignFloat(config, "scoreThreshold", parsed.postprocess.scoreThreshold, error) ||
        !AssignFloat(config, "nmsIouThreshold", parsed.postprocess.nmsIouThreshold, error) ||
        !AssignInt(config, "maxDetections", maxDetections, error) ||
        !AssignString(config, "nmsBackend", parsed.postprocess.nmsBackend, error)) {
        return false;
    }
    if (bufferedPerCamera < 0 || maxDetections < 1) {
        error = "config key 'maxBufferedFramesPerCamera' must be >= 0 and 'maxDetections' must be >= 1";
        return false;
    }
    parsed.batcher.maxBufferedFramesPerCamera = static_cast<std::size_t>(bufferedPerCamera);
    parsed.postprocess.maxDetections = static_cast<std::size_t>(maxDetections);
    if (!ParsePostprocessKind(kind, parsed.postprocess.kind)) {
        error = "config key 'postprocessKind' must be 'detection', 'pose' or 'classification'";
        return false;
    }
    if (!ParseCascadeRole(cascadeRole, parsed.cascadeRole)) {
        error = "config key 'cascadeRole' must be 'standalone', 'primary' or 'secondary'";
        return false;
    }
    if (parsed.cascadeRole == CascadeRole::kPrimary &&
        parsed.postprocess.kind != PostprocessKind::kDetection) {
        error = "cascadeRole 'primary' requires postprocessKind 'detection'";
        return false;
    }
    if (maxPendingCascadeBatches < 1) {
        error = "config key 'maxPendingCascadeBatches' must be >= 1";
        return false;
    }
    parsed.maxPendingCascadeBatches = maxPendingCascadeBatches;

    parsed.batcher.maxBatchSize = static_cast<std::size_t>(std::max(0, parsed.modelConfig.maxBatchSize));

    static const std::string kBackendOptionPrefix = "backendOption.";
    const auto& values = config.GetConfigMap();
    for (auto it = values.begin(); it != values.end(); ++it) {
        const std::string& key = it->first;
        if (key.compare(0, kBackendOptionPrefix.size(), kBackendOptionPrefix) != 0) {
            continue;
        }
        const std::string name = key.substr(kBackendOptionPrefix.size());
        if (name.empty()) {
            error = "config key 'backendOption.' has an empty option name";
            return false;
        }
        const std::string* value = it->second.get<std::string>();
        if (!value) {
            error = "config key '" + key + "' must be a string";
            return false;
        }
        parsed.modelConfig.backendOptions[name] = *value;
    }

    if (parsed.modelConfig.backend.empty()) {
        error = "config key 'backend' must not be empty";
        return false;
    }
    if (parsed.modelConfig.maxBatchSize < 1) {
        error = "config key 'maxBatchSize' must be >= 1";
        return false;
    }
    if (parsed.numContexts < 1) {
        error = "config key 'numContexts' must be >= 1";
        return false;
    }
    if (parsed.blockWaitTimeoutMs < 0 || parsed.maxBatchWaitMs < 0 ||
        parsed.pollIntervalMs < 1 || parsed.idleWakeMs < 1 ||
        parsed.reloadSwitchTimeoutMs < 1) {
        error = "invalid timeout/poll configuration";
        return false;
    }
    if (parsed.preprocess.targetWidth <= 0 || parsed.preprocess.targetHeight <= 0) {
        error = "preprocess targetWidth/targetHeight must be > 0";
        return false;
    }
    if (!std::isfinite(parsed.preprocess.scale) ||
        !std::isfinite(parsed.postprocess.scoreThreshold) ||
        !std::isfinite(parsed.postprocess.nmsIouThreshold)) {
        error = "numeric preprocess/postprocess values must be finite";
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(parsed.preprocess.mean[static_cast<std::size_t>(i)]) ||
            !std::isfinite(parsed.preprocess.std[static_cast<std::size_t>(i)]) ||
            parsed.preprocess.std[static_cast<std::size_t>(i)] == 0.0f) {
            error = "preprocess mean/std values must be finite and std must be nonzero";
            return false;
        }
    }

    // Validate the operator configs through their own Configure paths.
    try {
        PreprocessOp preCheck(parsed.preprocess);
        if (preCheck.Configure(parsed.preprocess) != ErrorCode::SUCCESS) {
            error = "invalid preprocess configuration";
            return false;
        }
        PostprocessOp postCheck(parsed.postprocess);
        if (postCheck.Configure(parsed.postprocess) != ErrorCode::SUCCESS) {
            error = "invalid postprocess configuration";
            return false;
        }
        FrameBatcher batcherCheck;
        if (batcherCheck.Configure(parsed.batcher) != ErrorCode::SUCCESS) {
            error = "invalid FrameBatcher configuration";
            return false;
        }
    } catch (const std::exception& e) {
        error = std::string("invalid operator configuration: ") + e.what();
        return false;
    }

    out = parsed;
    return true;
}

struct JobItem {
    std::uint32_t cameraId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    CoordTransform transform;
};

struct ModelGroup;

struct Job {
    std::uint64_t jobId = 0;
    ModelGroup* group = nullptr;
    std::size_t slotIndex = 0;
    std::vector<JobItem> items;
    std::vector<GpuFrame> frames;
    GpuTensor preprocessed;
    std::shared_ptr<PostprocessJob> postJob;
    JobPhase phase = JobPhase::kInferPending;
    bool countedAsDropped = false;
    std::uint64_t cascadeSeq = 0;
    std::vector<std::size_t> cascadeAttrIndices;
};

struct ContextSlot {
    std::unique_ptr<InferContext> context;
    std::shared_ptr<GpuEvent> completionEvent;
    std::shared_ptr<GpuEvent> preprocessEvent;
    SlotState state = SlotState::kIdle;
    std::unique_ptr<Job> job;
};

struct ModelGroup {
    std::uint64_t groupId = 0;
    std::string modelVersion;
    int maxBatchSize = 0;
    std::unique_ptr<ModelEngine> engine;
    std::unique_ptr<FrameBatcher> batcher;
    std::vector<ContextSlot> slots;
    bool hasUnbatchedSince = false;
    Clock::time_point oldestUnbatchedAt;

    ~ModelGroup() { Release(); }

    void Release() {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            // Drop job/host buffers before the context that owns their stream.
            slots[i].job.reset();
            slots[i].state = SlotState::kIdle;
            slots[i].preprocessEvent.reset();
            slots[i].completionEvent.reset();
        }
        slots.clear();
        // Contexts have been destroyed; only then release the shared engine.
        engine.reset();
        batcher.reset();
    }
};

struct CompletedBatch {
    std::uint64_t completionSeq = 0;
    ModelGroup* owner = nullptr;
    std::string modelVersion;
    std::vector<JobItem> items;
    PostprocessOutput result;
};

struct CascadeCropRef {
    std::size_t frameIndex = 0;
    std::size_t attrIndex = 0;
    RoiCrop crop;
};

struct CascadeBatch {
    std::uint64_t seq = 0;
    ModelGroup* owner = nullptr;
    std::vector<DetectionAttr> attrs;
    std::vector<GpuFrame> frames;
    std::vector<CascadeCropRef> crops;
    std::size_t nextCrop = 0;
    std::size_t pendingChunks = 0;
    bool ready = false;
};

bool HasRetainedWork(const ModelGroup* group, const std::deque<CompletedBatch>& completed,
                     const std::deque<CascadeBatch>& cascadeBatches) {
    if (!group) {
        return false;
    }
    if (group->batcher && group->batcher->PendingFrames() > 0) {
        return true;
    }
    for (std::size_t i = 0; i < group->slots.size(); ++i) {
        if (group->slots[i].state != SlotState::kIdle || group->slots[i].job) {
            return true;
        }
    }
    for (std::size_t i = 0; i < completed.size(); ++i) {
        if (completed[i].owner == group) {
            return true;
        }
    }
    for (std::size_t i = 0; i < cascadeBatches.size(); ++i) {
        if (cascadeBatches[i].owner == group) {
            return true;
        }
    }
    return false;
}

} // namespace

struct GpuModelInferModule::Impl {
    explicit Impl(GpuModelInferModule* module)
        : owner(module), metricPrefix(module->GetModuleName() + ".") {}

    ~Impl() {
        // Normal lifecycle is Pipeline::Stop followed by DeInit while the
        // worker is stopped; this is only defensive cleanup for a module that
        // was destroyed without an explicit DeInit.
        if (active) {
            active->Release();
        }
        if (draining) {
            draining->Release();
        }
        if (pendingSwitch) {
            pendingSwitch->Release();
        }
    }

    GpuModelInferModule* owner = nullptr;
    std::string metricPrefix;

    mutable std::mutex controlMutex;
    std::condition_variable switchCv;

    ModuleConfig config;
    bool configValid = false;
    std::unique_ptr<PreprocessOp> preprocessOp;
    std::unique_ptr<PostprocessOp> postprocessOp;

    // Published/cross-thread state: always accessed under controlMutex.
    ModuleState state = ModuleState::kUninitialized;
    std::string terminalMessage;
    bool terminalIsTimeout = false;
    bool deferredThrowPending = false;
    std::string deferredThrowMessage;
    std::string publishedActiveVersion;
    TestGroupCounts publishedCounts;
    std::vector<std::shared_ptr<GpuEvent>> publishedActiveEvents;
    bool reloadInProgress = false;
    // Count of ReloadModel calls still executing after their pre-checks.
    // DeInit waits for this too so the module cannot be destroyed while a
    // withdrawn candidate is still being released by a loader thread.
    std::size_t reloadCallerCount = 0;
    std::unique_ptr<ModelGroup> pendingSwitch;
    bool switchClaimed = false;
    bool switchAcked = false;
    ReloadStatus switchStatus = ReloadStatus::kOk;
    std::string switchError;
    bool abortReload = false;
    bool deinitRequested = false;

    // Worker-thread-owned state (lifecycle thread may access it only during
    // Init before Start or DeInit after the worker has stopped).
    std::unique_ptr<ModelGroup> active;
    std::unique_ptr<ModelGroup> draining;
    std::deque<CompletedBatch> completed;
    std::deque<CascadeBatch> cascadeBatches;
    bool hasPendingInput = false;
    GpuFrame pendingFrame;
    std::uint32_t pendingCameraId = 0;
    bool pendingDeadlineActive = false;
    Clock::time_point pendingDeadline;
    std::uint64_t nextJobId = 0;
    std::uint64_t nextCompletionSeq = 0;
    std::uint64_t nextCascadeSeq = 0;
    bool emittedThisCall = false;
    Clock::time_point lastPollAt;

    StreamCompletionNotifier completionNotifier;

    std::atomic<std::uint64_t> nextGroupId;

    // Gauge publication (Metrics has no gauge setter; current values are
    // published as point samples under the approved no-suffix names).
    bool gaugeInitialized = false;
    std::size_t lastGaugeInFlight = 0;
    std::size_t lastGaugeCompleted = 0;
    std::size_t lastGaugeBuffered = 0;
    std::size_t lastGaugeCascadePending = 0;

    // Helpers.
    void Inc(const std::string& name, std::uint64_t delta = 1) {
        if (delta == 0) {
            return;
        }
        std::shared_ptr<PipelineContext> ctx = owner->GetContext();
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(metricPrefix + name, delta);
        }
    }

    void Sample(const std::string& name, double value) {
        std::shared_ptr<PipelineContext> ctx = owner->GetContext();
        if (ctx) {
            ctx->GetMetrics().AddSample(metricPrefix + name, value, 1);
        }
    }

    static Clock::time_point Now() { return Clock::now(); }

    static Clock::time_point AddMs(Clock::time_point tp, int ms) {
        return tp + std::chrono::milliseconds(ms);
    }

    ModuleState GetState() const {
        std::lock_guard<std::mutex> lock(controlMutex);
        return state;
    }

    bool TakeDeferredError(std::string& message) {
        std::lock_guard<std::mutex> lock(controlMutex);
        if (!deferredThrowPending) {
            return false;
        }
        deferredThrowPending = false;
        message = deferredThrowMessage;
        return true;
    }

    std::size_t CountBusySlots() const {
        std::size_t count = 0;
        if (active) {
            for (std::size_t i = 0; i < active->slots.size(); ++i) {
                if (active->slots[i].state != SlotState::kIdle) {
                    ++count;
                }
            }
        }
        if (draining) {
            for (std::size_t i = 0; i < draining->slots.size(); ++i) {
                if (draining->slots[i].state != SlotState::kIdle) {
                    ++count;
                }
            }
        }
        return count;
    }

    std::size_t CountCompletedPending() const {
        if (config.cascadeRole == CascadeRole::kSecondary) {
            std::size_t ready = 0;
            for (std::size_t i = 0; i < cascadeBatches.size(); ++i) {
                if (cascadeBatches[i].ready) {
                    ++ready;
                }
            }
            return ready;
        }
        return completed.size();
    }

    std::size_t CountCascadePending() const { return cascadeBatches.size(); }

    std::size_t CountBufferedFrames() const {
        std::size_t count = hasPendingInput ? 1 : 0;
        if (active && active->batcher) {
            count += active->batcher->PendingFrames();
        }
        if (draining && draining->batcher) {
            count += draining->batcher->PendingFrames();
        }
        return count;
    }

    void PublishGauges() {
        const std::size_t inFlight = CountBusySlots();
        const std::size_t completedPending = CountCompletedPending();
        const std::size_t buffered = CountBufferedFrames();
        const std::size_t cascadePending = CountCascadePending();
        if (!gaugeInitialized || inFlight != lastGaugeInFlight) {
            Sample("batchesInFlight", static_cast<double>(inFlight));
            lastGaugeInFlight = inFlight;
        }
        if (!gaugeInitialized || completedPending != lastGaugeCompleted) {
            Sample("batchesCompletedPending", static_cast<double>(completedPending));
            lastGaugeCompleted = completedPending;
        }
        if (!gaugeInitialized || buffered != lastGaugeBuffered) {
            Sample("framesBuffered", static_cast<double>(buffered));
            lastGaugeBuffered = buffered;
        }
        if (!gaugeInitialized || cascadePending != lastGaugeCascadePending) {
            Sample("cascadeBatchesPending", static_cast<double>(cascadePending));
            lastGaugeCascadePending = cascadePending;
        }
        gaugeInitialized = true;
    }

    // Must be called with controlMutex held.
    void PublishActiveLocked() {
        publishedCounts = TestGroupCounts();
        publishedActiveEvents.clear();
        if (active) {
            publishedCounts.activeGroups = 1;
            publishedCounts.activeContexts = active->slots.size();
            publishedActiveVersion = active->modelVersion;
            publishedActiveEvents.reserve(active->slots.size());
            for (std::size_t i = 0; i < active->slots.size(); ++i) {
                publishedActiveEvents.push_back(active->slots[i].completionEvent);
            }
        } else {
            publishedActiveVersion.clear();
        }
        if (draining) {
            publishedCounts.drainingGroups = 1;
            publishedCounts.drainingContexts = draining->slots.size();
        }
    }

    std::string MakeError(const std::string& reason) const {
        std::ostringstream os;
        os << "GpuModelInferModule[" << owner->GetModuleName() << "]: " << reason;
        return os.str();
    }

    std::string DescribeJobError(const ModelGroup& group, std::size_t slotIndex,
                                 const Job& job, const std::string& detail) const {
        std::ostringstream os;
        os << "group=" << group.groupId << " modelVersion=" << group.modelVersion
           << " context=" << slotIndex << " job=" << job.jobId
           << " phase=" << (job.phase == JobPhase::kInferPending ? "infer" : "postprocess");
        if (!detail.empty()) {
            os << " detail=" << detail;
        }
        return os.str();
    }

    std::unique_ptr<ModelGroup> CreateGroup(const ModelEngineConfig& modelConfig,
                                            std::string& error) {
        if (modelConfig.maxBatchSize < 1) {
            error = "modelConfig.maxBatchSize must be >= 1";
            return nullptr;
        }
        std::unique_ptr<ModelGroup> group(new ModelGroup());
        group->groupId = nextGroupId.fetch_add(1);
        group->maxBatchSize = modelConfig.maxBatchSize;
        FrameBatcherConfig batcherConfig = config.batcher;
        batcherConfig.maxBatchSize = static_cast<std::size_t>(modelConfig.maxBatchSize);
        group->batcher.reset(new FrameBatcher());
        if (group->batcher->Configure(batcherConfig) != ErrorCode::SUCCESS) {
            error = "FrameBatcher configuration failed";
            return nullptr;
        }
        group->engine.reset(new ModelEngine());
        if (group->engine->Load(modelConfig) != ErrorCode::SUCCESS) {
            error = std::string("ModelEngine::Load failed: ") + group->engine->GetLastError();
            return nullptr;
        }
        if (!group->engine->IsLoaded()) {
            error = "ModelEngine reported loaded=false after successful Load";
            return nullptr;
        }
        if (group->engine->MaxBatchSize() < modelConfig.maxBatchSize) {
            std::ostringstream os;
            os << "engine MaxBatchSize " << group->engine->MaxBatchSize()
               << " is smaller than configured " << modelConfig.maxBatchSize;
            error = os.str();
            return nullptr;
        }

        const std::vector<TensorBindingSpec> inputs = group->engine->GetInputSpecs();
        const std::vector<TensorBindingSpec> outputs = group->engine->GetOutputSpecs();
        if (inputs.size() != 1) {
            std::ostringstream os;
            os << "expected exactly 1 input binding, got " << inputs.size();
            error = os.str();
            return nullptr;
        }
        if (outputs.size() != 1) {
            std::ostringstream os;
            os << "expected exactly 1 output binding, got " << outputs.size()
               << " (single logical input requires exactly one output tensor)";
            error = os.str();
            return nullptr;
        }
        const TensorBindingSpec& in = inputs[0];
        if (in.dtype != DataType::kFloat32 && in.dtype != DataType::kUnknown) {
            error = "model input dtype must be float32";
            return nullptr;
        }
        if (in.shape.size() != 4) {
            error = "model input shape must be rank-4 [B, C, H, W]";
            return nullptr;
        }
        if (in.shape[1] > 0 && in.shape[1] != 3) {
            error = "model input channel dimension must be 3";
            return nullptr;
        }
        if (in.shape[2] > 0 && in.shape[2] != config.preprocess.targetHeight) {
            error = "model input height does not match preprocess targetHeight";
            return nullptr;
        }
        if (in.shape[3] > 0 && in.shape[3] != config.preprocess.targetWidth) {
            error = "model input width does not match preprocess targetWidth";
            return nullptr;
        }
        if (in.shape[0] > 0 && in.shape[0] != modelConfig.maxBatchSize) {
            error = "model static batch dimension does not match maxBatchSize";
            return nullptr;
        }
        const TensorBindingSpec& out = outputs[0];
        if (out.dtype != DataType::kFloat32 && out.dtype != DataType::kUnknown) {
            error = "model output dtype must be float32";
            return nullptr;
        }

        group->modelVersion = modelConfig.modelVersion.empty()
                                  ? group->engine->ModelVersion()
                                  : modelConfig.modelVersion;
        group->slots.reserve(static_cast<std::size_t>(config.numContexts));
        for (int i = 0; i < config.numContexts; ++i) {
            std::unique_ptr<InferContext> ctx = group->engine->CreateContext();
            if (!ctx) {
                std::ostringstream os;
                os << "CreateContext failed for context " << i << ": "
                   << group->engine->GetLastError();
                error = os.str();
                return nullptr;
            }
            std::shared_ptr<GpuEvent> completion = ctx->GetCompletionEvent();
            if (!completion) {
                error = "InferContext returned a null completion event";
                return nullptr;
            }
            std::shared_ptr<GpuEvent> preprocessEvent =
                GpuEvent::Create(modelConfig.deviceId, false);
            if (!preprocessEvent) {
                error = "failed to create preprocess completion event";
                return nullptr;
            }
            ContextSlot slot;
            slot.context = std::move(ctx);
            slot.completionEvent = completion;
            slot.preprocessEvent = preprocessEvent;
            slot.state = SlotState::kIdle;
            group->slots.push_back(std::move(slot));
        }
        return group;
    }

    void ClearPendingFrame() {
        hasPendingInput = false;
        pendingDeadlineActive = false;
        pendingCameraId = 0;
        pendingFrame = GpuFrame();
    }

    void ResetPendingState() { ClearPendingFrame(); }

    std::size_t DiscardBatcherFrames(ModelGroup* group, DropCategory category) {
        if (!group || !group->batcher) {
            return 0;
        }
        const std::size_t dropped = group->batcher->Clear();
        group->hasUnbatchedSince = false;
        if (dropped > 0) {
            if (category == DropCategory::kAfterError) {
                Inc("framesDroppedAfterErrorTotal", dropped);
            } else {
                Inc("framesDroppedOnStopTotal", dropped);
            }
        }
        return dropped;
    }

    void CountCompletedForDrop(DropCategory category) {
        std::size_t frames = 0;
        for (std::size_t i = 0; i < completed.size(); ++i) {
            frames += completed[i].items.size();
        }
        if (frames > 0) {
            if (category == DropCategory::kAfterError) {
                Inc("framesDroppedAfterErrorTotal", frames);
            } else {
                Inc("framesDroppedOnStopTotal", frames);
            }
        }
        completed.clear();
    }

    void CountJobForDrop(Job& job, DropCategory category) {
        if (job.countedAsDropped) {
            return;
        }
        job.countedAsDropped = true;
        const std::size_t frames = job.items.size();
        if (category == DropCategory::kAfterError) {
            Inc("framesDroppedAfterErrorTotal", frames);
        } else {
            Inc("framesDroppedOnStopTotal", frames);
        }
    }

    void CountCascadeForDrop(DropCategory category) {
        const std::size_t batches = cascadeBatches.size();
        if (batches > 0) {
            if (category == DropCategory::kAfterError) {
                Inc("cascadeBatchesDroppedAfterErrorTotal", batches);
            } else {
                Inc("cascadeBatchesDroppedOnStopTotal", batches);
            }
        }
        cascadeBatches.clear();
    }

    void SynchronizeGroupStreams(ModelGroup* group) {
        if (!group) {
            return;
        }
        ScopedDeviceGuard guard(config.modelConfig.deviceId);
        for (std::size_t i = 0; i < group->slots.size(); ++i) {
            ContextSlot& slot = group->slots[i];
            if (!slot.context) {
                continue;
            }
            if (!slot.context->GetStream().Synchronize()) {
                LOG_ERROR(MakeError(
                    "failed to synchronize context stream before releasing GPU frames"));
            }
        }
    }

    void DiscardHostStateAfterError() {
        if (hasPendingInput) {
            Inc("framesDroppedAfterErrorTotal");
            ClearPendingFrame();
        }
        DiscardBatcherFrames(active.get(), DropCategory::kAfterError);
        DiscardBatcherFrames(draining.get(), DropCategory::kAfterError);
        CountCompletedForDrop(DropCategory::kAfterError);
        // Cascade source frames remain referenced by cascadeBatches until the
        // clear below. Wait for every group stream first so no in-flight
        // preprocess/inference kernel can still be reading those buffers when
        // they are released.
        if (!cascadeBatches.empty()) {
            SynchronizeGroupStreams(active.get());
            SynchronizeGroupStreams(draining.get());
        }
        CountCascadeForDrop(DropCategory::kAfterError);
        PublishGauges();
    }

    void EnterTerminal(const std::string& message, bool isTimeout, bool emitted) {
        std::unique_ptr<ModelGroup> rejectedSwitch;
        {
            std::lock_guard<std::mutex> lock(controlMutex);
            state = ModuleState::kTerminalError;
            terminalMessage = message;
            terminalIsTimeout = isTimeout;
            if (emitted) {
                deferredThrowPending = true;
                deferredThrowMessage = message;
            } else {
                deferredThrowPending = false;
            }
            if (pendingSwitch) {
                rejectedSwitch = std::move(pendingSwitch);
                pendingSwitch.reset();
                switchClaimed = true;
                switchStatus = ReloadStatus::kInvalidState;
                switchError = MakeError(
                    "reload switch aborted because the module entered terminal state: " + message);
                switchAcked = true;
                switchCv.notify_all();
            }
        }
        if (rejectedSwitch) {
            rejectedSwitch->Release();
        }
        DiscardHostStateAfterError();
    }

    void HandleHardFailure(const std::string& reason, bool emitted) {
        const std::string message = MakeError(reason);
        LOG_ERROR(message);
        Inc("instanceErrorsTotal");
        Inc("errorsTotal");
        EnterTerminal(message, false, emitted);
        if (!emitted) {
            throw std::runtime_error(message);
        }
    }

    void AccountIncomingMessage(const nexusflow::Message& message, bool terminal) {
        if (config.cascadeRole == CascadeRole::kSecondary) {
            if (message.HasType<DetectBatchResult>()) {
                if (terminal) {
                    Inc("cascadeBatchesDroppedAfterErrorTotal");
                } else {
                    Inc("cascadeBatchesDroppedInvalidTotal");
                }
            } else {
                Inc("cascadeBatchesDroppedInvalidTotal");
            }
            return;
        }
        const GpuFrame* frame = nullptr;
        if (message.HasType<GpuFrame>()) {
            frame = message.BorrowPtr<GpuFrame>();
        }
        if (frame && frame->IsValid()) {
            if (terminal) {
                Inc("framesDroppedAfterErrorTotal");
            } else {
                Inc("framesDroppedInvalidTotal");
            }
        } else {
            Inc("framesDroppedInvalidTotal");
        }
    }

    // ---- cascade validation, batching and submission --------------------

    bool ClipCascadeBox(const BoundingBox& box, int frameWidth, int frameHeight,
                        RoiCrop& out) const {
        if (!std::isfinite(box.x1) || !std::isfinite(box.y1) ||
            !std::isfinite(box.x2) || !std::isfinite(box.y2) ||
            !(box.x2 > box.x1) || !(box.y2 > box.y1)) {
            return false;
        }
        const double lx = std::max(0.0, std::min(static_cast<double>(frameWidth),
                                                static_cast<double>(box.x1)));
        const double ty = std::max(0.0, std::min(static_cast<double>(frameHeight),
                                                static_cast<double>(box.y1)));
        const double rx = std::max(0.0, std::min(static_cast<double>(frameWidth),
                                                static_cast<double>(box.x2)));
        const double by = std::max(0.0, std::min(static_cast<double>(frameHeight),
                                                static_cast<double>(box.y2)));
        if (!(rx > lx) || !(by > ty)) {
            return false;
        }
        const int left = static_cast<int>(std::floor(lx));
        const int top = static_cast<int>(std::floor(ty));
        const int right = static_cast<int>(std::ceil(rx));
        const int bottom = static_cast<int>(std::ceil(by));
        if (right <= left || bottom <= top) {
            return false;
        }
        out.x = left;
        out.y = top;
        out.width = right - left;
        out.height = bottom - top;
        return true;
    }

    GpuFrame ReconstructCascadeFrame(const DetectResult& result, std::size_t index) const {
        std::ostringstream os;
        os << "cascade primary result " << index;
        if (!result.frameRef) {
            throw HardFailure(os.str() + " has no FrameRef");
        }
        const FrameRecord& record = *result.frameRef;
        if (!record.IsValid()) {
            throw HardFailure(os.str() + " has an invalid FrameRef");
        }
        if (record.width <= 0 || record.height <= 0) {
            throw HardFailure(os.str() + " has invalid frame dimensions");
        }
        int channels = 0;
        switch (record.format) {
            case PixelFormat::kRGB8:
            case PixelFormat::kBGR8:
                channels = 3;
                break;
            case PixelFormat::kRGBA8:
            case PixelFormat::kBGRA8:
                channels = 4;
                break;
            default:
                break;
        }
        if (channels == 0) {
            throw HardFailure(os.str() + " has an unsupported frame format");
        }
        const std::uint64_t minimumRow =
            static_cast<std::uint64_t>(record.width) * static_cast<std::uint64_t>(channels);
        const std::uint64_t rowStride =
            record.pitch > 0 ? static_cast<std::uint64_t>(record.pitch) : minimumRow;
        if (rowStride < minimumRow ||
            static_cast<std::uint64_t>(record.height) >
                std::numeric_limits<std::uint64_t>::max() / rowStride) {
            throw HardFailure(os.str() + " has invalid frame stride");
        }
        const std::uint64_t requiredBytes =
            rowStride * static_cast<std::uint64_t>(record.height);
        if (static_cast<std::uint64_t>(record.buffer->SizeBytes()) < requiredBytes) {
            throw HardFailure(os.str() + " FrameRef buffer is smaller than its geometry");
        }

        const FrameStamp actual =
            ResolveFrameStamp(result.stamp, result.frameId, result.streamId, 0);
        // streamId on a postprocess result is a routing id (it may be the
        // configured camera/route id rather than FrameKey::sourceId).  Frame
        // identity is carried by stamp/frameId and the FrameRef; validate those.
        if (actual != record.stamp ||
            (result.frameId != 0 && result.frameId != record.stamp.key.frameIndex)) {
            throw HardFailure(os.str() + " identity contradicts its FrameRef");
        }

        GpuFrame frame;
        frame.buffer = record.buffer;
        frame.readyEvent = record.readyEvent;
        frame.frameId = record.stamp.key.frameIndex;
        frame.ptsUs = record.stamp.ptsUs;
        frame.streamId = record.stamp.key.sourceId;
        frame.stamp = record.stamp;
        frame.frameRef = result.frameRef;
        frame.width = record.width;
        frame.height = record.height;
        frame.pitch = record.pitch;
        frame.format = record.format;
        return frame;
    }

    CascadeBatch PrepareCascadeBatch(const DetectBatchResult& input) {
        if (!active) {
            throw HardFailure("cascade secondary received input without an active model group");
        }
        CascadeBatch batch;
        batch.seq = ++nextCascadeSeq;
        batch.owner = active.get();
        batch.frames.reserve(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            batch.frames.push_back(ReconstructCascadeFrame(input[i], i));
        }

        for (std::size_t i = 0; i < input.size(); ++i) {
            const DetectResult& result = input[i];
            const GpuFrame& frame = batch.frames[i];
            DetectionAttr base;
            base.frameId = frame.stamp.key.frameIndex;
            base.cameraId = result.cameraId;
            base.streamId = result.streamId;
            base.stamp = frame.stamp;
            base.frameRef = result.frameRef;
            base.primaryModelVersion = result.modelVersion;

            if (result.detections.empty()) {
                DetectionAttr marker = base;
                marker.hasPrimary = false;
                marker.detectionIndex = 0;
                batch.attrs.push_back(marker);
                continue;
            }

            for (std::size_t d = 0; d < result.detections.size(); ++d) {
                DetectionAttr attr = base;
                attr.hasPrimary = true;
                attr.detectionIndex = static_cast<std::uint32_t>(d);
                attr.primary = result.detections[d];
                const std::size_t attrIndex = batch.attrs.size();
                RoiCrop crop;
                crop.frameIndex = i;
                const bool valid = ClipCascadeBox(attr.primary.box, frame.width, frame.height, crop);
                batch.attrs.push_back(attr);
                if (!valid) {
                    Inc("cascadeRoisSkippedInvalidTotal");
                    std::ostringstream os;
                    os << "cascade skipped invalid primary box: frameId=" << base.frameId
                       << " detectionIndex=" << d
                       << " box=(" << attr.primary.box.x1 << "," << attr.primary.box.y1 << ","
                       << attr.primary.box.x2 << "," << attr.primary.box.y2 << ")";
                    LOG_WARN(MakeError(os.str()));
                    continue;
                }
                CascadeCropRef ref;
                ref.frameIndex = i;
                ref.attrIndex = attrIndex;
                ref.crop = crop;
                batch.crops.push_back(ref);
            }
        }
        batch.ready = batch.crops.empty();
        return batch;
    }

    void SubmitCascadeToGroup(ModelGroup& group) {
        bool progressed = true;
        while (progressed) {
            progressed = false;
            for (std::size_t bi = 0; bi < cascadeBatches.size(); ++bi) {
                CascadeBatch& batch = cascadeBatches[bi];
                if (batch.owner != &group || batch.ready || batch.nextCrop >= batch.crops.size()) {
                    continue;
                }
                std::size_t slotIndex = group.slots.size();
                for (std::size_t i = 0; i < group.slots.size(); ++i) {
                    if (group.slots[i].state == SlotState::kIdle) {
                        if (!group.slots[i].context) {
                            throw HardFailure("idle context slot has no InferContext");
                        }
                        if (group.slots[i].context->IsFailed()) {
                            throw HardFailure("refusing to reuse a failed InferContext");
                        }
                        slotIndex = i;
                        break;
                    }
                }
                if (slotIndex == group.slots.size()) {
                    continue;
                }

                const std::size_t remaining = batch.crops.size() - batch.nextCrop;
                const std::size_t maxBatch =
                    static_cast<std::size_t>(group.maxBatchSize);
                const std::size_t chunkSize = std::min(remaining, maxBatch);
                if (chunkSize == 0) {
                    continue;
                }
                std::vector<RoiCrop> rois;
                rois.reserve(chunkSize);
                for (std::size_t k = 0; k < chunkSize; ++k) {
                    rois.push_back(batch.crops[batch.nextCrop + k].crop);
                }

                ContextSlot& slot = group.slots[slotIndex];
                InferContext& ctx = *slot.context;
                PreprocessOutput pre;
                try {
                    pre = preprocessOp->RunRoiBatch(batch.frames, rois, ctx.GetMemoryPool(),
                                                    ctx.GetStream());
                } catch (const std::exception& e) {
                    throw HardFailure(std::string("cascade ROI preprocess failed: ") + e.what());
                }
                if (!pre.tensor.IsValid()) {
                    throw HardFailure("PreprocessOp::RunRoiBatch returned an invalid tensor");
                }
                if (pre.transforms.size() != chunkSize) {
                    throw HardFailure("PreprocessOp::RunRoiBatch returned a transform count mismatch");
                }
                if (!slot.preprocessEvent) {
                    throw HardFailure("preprocess completion event is missing");
                }
                if (!slot.preprocessEvent->Record(ctx.GetStream())) {
                    throw HardFailure("failed to record preprocess completion event");
                }
                pre.tensor.readyEvent = slot.preprocessEvent;

                std::unique_ptr<Job> job(new Job());
                job->jobId = ++nextJobId;
                job->group = &group;
                job->slotIndex = slotIndex;
                job->cascadeSeq = batch.seq;
                job->items.resize(chunkSize);
                job->cascadeAttrIndices.resize(chunkSize);
                for (std::size_t k = 0; k < chunkSize; ++k) {
                    const CascadeCropRef& ref = batch.crops[batch.nextCrop + k];
                    DetectionAttr& attr = batch.attrs[ref.attrIndex];
                    attr.transform = pre.transforms[k];
                    job->items[k].cameraId = attr.cameraId;
                    job->items[k].stamp = attr.stamp;
                    job->items[k].frameRef = attr.frameRef;
                    job->items[k].transform = pre.transforms[k];
                    job->cascadeAttrIndices[k] = ref.attrIndex;
                }
                job->preprocessed = pre.tensor;
                job->phase = JobPhase::kInferPending;

                std::vector<GpuTensor> inputs;
                inputs.push_back(pre.tensor);
                std::vector<GpuTensor> outputs;
                const ErrorCode submitResult = ctx.Submit(inputs, outputs);
                if (submitResult != ErrorCode::SUCCESS) {
                    throw HardFailure(std::string("InferContext::Submit failed for cascade ROI chunk: ") +
                                      ctx.GetLastError());
                }
                completionNotifier.Arm(ctx.GetStream());
                slot.job = std::move(job);
                slot.state = SlotState::kInferPending;
                if (outputs.size() != 1 || !outputs[0].IsValid()) {
                    throw HardFailure("InferContext::Submit returned an invalid output set for cascade ROI chunk");
                }

                batch.nextCrop += chunkSize;
                ++batch.pendingChunks;
                progressed = true;
                Inc("batchesSubmittedTotal");
                Inc("framesSubmittedTotal", chunkSize);
                Inc("cascadeChunksSubmittedTotal");
                Inc("cascadeRoisSubmittedTotal", chunkSize);
                if (chunkSize < maxBatch) {
                    Inc("partialBatchesSubmittedTotal");
                }
                PublishGauges();
            }
        }
    }

    void SubmitCascadeBatches() {
        if (active) {
            SubmitCascadeToGroup(*active);
        }
        if (draining) {
            SubmitCascadeToGroup(*draining);
        }
    }

    std::size_t PostprocessResultCount(const PostprocessOutput& out) const {
        if (out.kind == PostprocessKind::kDetection) {
            return out.detections.size();
        }
        if (out.kind == PostprocessKind::kPose) {
            return out.poses.size();
        }
        return out.classifications.size();
    }

    void MapPostprocessOutput(const std::vector<JobItem>& items, const std::string& modelVersion,
                              PostprocessOutput& result) const {
        if (result.kind == PostprocessKind::kDetection) {
            for (std::size_t i = 0; i < result.detections.size(); ++i) {
                DetectResult& entry = result.detections[i];
                const JobItem& item = items[i];
                entry.cameraId = item.cameraId;
                entry.modelVersion = modelVersion;
                entry.transform = item.transform;
                for (std::size_t j = 0; j < entry.detections.size(); ++j) {
                    Detection& detection = entry.detections[j];
                    item.transform.MapBoxToSource(detection.box.x1, detection.box.y1,
                                                  detection.box.x2, detection.box.y2);
                }
            }
        } else if (result.kind == PostprocessKind::kPose) {
            for (std::size_t i = 0; i < result.poses.size(); ++i) {
                PoseResult& entry = result.poses[i];
                const JobItem& item = items[i];
                entry.cameraId = item.cameraId;
                entry.modelVersion = modelVersion;
                entry.transform = item.transform;
                for (std::size_t j = 0; j < entry.poses.size(); ++j) {
                    PoseDetection& pose = entry.poses[j];
                    item.transform.MapBoxToSource(pose.box.x1, pose.box.y1,
                                                  pose.box.x2, pose.box.y2);
                    for (std::size_t k = 0; k < pose.keypoints.size(); ++k) {
                        Keypoint& point = pose.keypoints[k];
                        item.transform.MapPointToSource(point.x, point.y);
                    }
                }
            }
        } else {
            for (std::size_t i = 0; i < result.classifications.size(); ++i) {
                ClassifyResult& entry = result.classifications[i];
                const JobItem& item = items[i];
                entry.cameraId = item.cameraId;
                entry.modelVersion = modelVersion;
            }
        }
    }

    CascadeBatch* FindCascadeBatch(std::uint64_t seq) {
        for (std::size_t i = 0; i < cascadeBatches.size(); ++i) {
            if (cascadeBatches[i].seq == seq) {
                return &cascadeBatches[i];
            }
        }
        return nullptr;
    }

    void FinalizeCascadeChunk(ModelGroup& group, Job& job, PostprocessOutput&& out) {
        CascadeBatch* batch = FindCascadeBatch(job.cascadeSeq);
        if (!batch) {
            throw HardFailure("cascade completion references an unknown pending batch");
        }
        if (job.cascadeAttrIndices.size() != job.items.size() ||
            job.cascadeAttrIndices.size() != PostprocessResultCount(out)) {
            throw HardFailure("cascade completion item count mismatch");
        }
        for (std::size_t k = 0; k < job.cascadeAttrIndices.size(); ++k) {
            if (job.cascadeAttrIndices[k] >= batch->attrs.size()) {
                throw HardFailure("cascade completion references an invalid attribute index");
            }
        }
        if (batch->pendingChunks == 0) {
            throw HardFailure("cascade completion has no pending chunk accounting");
        }

        MapPostprocessOutput(job.items, group.modelVersion, out);
        for (std::size_t k = 0; k < job.cascadeAttrIndices.size(); ++k) {
            DetectionAttr& attr = batch->attrs[job.cascadeAttrIndices[k]];
            attr.hasSecondary = true;
            attr.secondaryModelVersion = group.modelVersion;
            attr.transform = job.items[k].transform;
            if (out.kind == PostprocessKind::kClassification) {
                const ClassifyResult& result = out.classifications[k];
                attr.kind = DetectionAttrKind::kClassification;
                attr.classId = result.classId;
                attr.score = result.score;
                attr.classScores = result.scores;
            } else if (out.kind == PostprocessKind::kPose) {
                attr.kind = DetectionAttrKind::kPose;
                attr.poses = std::move(out.poses[k].poses);
            } else {
                attr.kind = DetectionAttrKind::kSubDetection;
                attr.subDetections = std::move(out.detections[k].detections);
            }
        }
        --batch->pendingChunks;
        if (batch->pendingChunks == 0 && batch->nextCrop >= batch->crops.size()) {
            batch->ready = true;
        }
        Inc("cascadeChunksCompletedTotal");
        Inc("batchesCompletedTotal");
    }

    // ---- completion polling and result construction ---------------------

    void FinalizeCompleted(ModelGroup& group, ContextSlot& slot, std::size_t slotIndex,
                           PostprocessOutput&& out) {
        (void)slotIndex;
        Job& job = *slot.job;
        const std::size_t itemCount = job.items.size();
        const PostprocessKind kind = config.postprocess.kind;

        const std::size_t resultCount = PostprocessResultCount(out);
        if (out.kind != kind || resultCount != itemCount) {
            std::ostringstream os;
            os << "postprocess result mismatch: kind=" << PostprocessKindName(out.kind)
               << " expectedKind=" << PostprocessKindName(kind)
               << " resultCount=" << resultCount << " itemCount=" << itemCount;
            throw HardFailure(os.str());
        }

        if (job.cascadeSeq != 0) {
            FinalizeCascadeChunk(group, job, std::move(out));
            return;
        }

        CompletedBatch batch;
        batch.completionSeq = ++nextCompletionSeq;
        batch.owner = &group;
        batch.modelVersion = group.modelVersion;
        batch.items = std::move(job.items);
        batch.result = std::move(out);

        MapPostprocessOutput(batch.items, batch.modelVersion, batch.result);

        completed.push_back(std::move(batch));
        Inc("batchesCompletedTotal");
    }

    void PollNormalGroup(ModelGroup& group) {
        const PostprocessKind kind = config.postprocess.kind;
        for (std::size_t i = 0; i < group.slots.size(); ++i) {
            ContextSlot& slot = group.slots[i];
            if (slot.state == SlotState::kInferPending && slot.job) {
                Job& job = *slot.job;
                if (!slot.context) {
                    throw HardFailure("missing InferContext for inference-pending slot");
                }
                const GpuEventStatus status = slot.context->Status();
                if (status == GpuEventStatus::kError || slot.context->IsFailed()) {
                    throw HardFailure(DescribeJobError(
                        group, i, job,
                        std::string("inference completion error: ") + slot.context->GetLastError()));
                }
                if (status != GpuEventStatus::kReady) {
                    continue;
                }
                const std::vector<GpuTensor>& outputs = slot.context->Outputs();
                if (outputs.size() != 1 || !outputs[0].IsValid()) {
                    throw HardFailure(DescribeJobError(
                        group, i, job, "inference returned an invalid output tensor set"));
                }

                // Inference has completed: release input-side references before
                // submitting postprocessing.
                job.frames.clear();
                job.preprocessed = GpuTensor();

                PostprocessInput input;
                input.tensor = outputs[0];
                input.items.reserve(job.items.size());
                for (std::size_t j = 0; j < job.items.size(); ++j) {
                    PostprocessItem item;
                    item.stamp = job.items[j].stamp;
                    item.frameRef = job.items[j].frameRef;
                    item.routeId = job.items[j].cameraId;
                    input.items.push_back(item);
                }
                input.hasRouteIds = true;

                try {
                    std::shared_ptr<PostprocessJob> postJob =
                        postprocessOp->Submit(input, slot.context->GetStream(),
                                             slot.context->GetMemoryPool());
                    if (!postJob) {
                        throw HardFailure(DescribeJobError(group, i, job,
                                                           "PostprocessOp::Submit returned null"));
                    }
                    if (postJob->Kind() != kind) {
                        throw HardFailure(DescribeJobError(group, i, job,
                                                           "PostprocessJob kind mismatch"));
                    }
                    if (postJob->ItemCount() != job.items.size()) {
                        throw HardFailure(DescribeJobError(group, i, job,
                                                           "PostprocessJob item count mismatch"));
                    }
                    completionNotifier.Arm(slot.context->GetStream());
                    job.postJob = std::move(postJob);
                    job.phase = JobPhase::kPostPending;
                    slot.state = SlotState::kPostPending;
                } catch (const HardFailure&) {
                    throw;
                } catch (const std::exception& e) {
                    throw HardFailure(DescribeJobError(
                        group, i, job, std::string("postprocess Submit failed: ") + e.what()));
                }
            }

            if (slot.state == SlotState::kPostPending && slot.job && slot.job->postJob) {
                Job& job = *slot.job;
                const GpuEventStatus postStatus = job.postJob->Status();
                if (postStatus == GpuEventStatus::kError) {
                    throw HardFailure(DescribeJobError(group, i, job,
                                                       "postprocess completion error"));
                }
                if (postStatus != GpuEventStatus::kReady) {
                    continue;
                }
                PostprocessOutput output;
                bool done = false;
                try {
                    done = postprocessOp->TryComplete(*job.postJob, output);
                } catch (const std::exception& e) {
                    throw HardFailure(DescribeJobError(
                        group, i, job, std::string("postprocess decode failed: ") + e.what()));
                }
                if (!done) {
                    continue;
                }
                FinalizeCompleted(group, slot, i, std::move(output));
                slot.job.reset();
                slot.state = SlotState::kIdle;
            }
        }
    }

    void PollTerminalGroup(ModelGroup& group) {
        for (std::size_t i = 0; i < group.slots.size(); ++i) {
            ContextSlot& slot = group.slots[i];
            if (!slot.job) {
                slot.state = SlotState::kIdle;
                continue;
            }
            if (slot.state == SlotState::kInferPending && slot.context) {
                const GpuEventStatus status = slot.context->Status();
                if (status == GpuEventStatus::kReady || status == GpuEventStatus::kError ||
                    slot.context->IsFailed()) {
                    CountJobForDrop(*slot.job, DropCategory::kAfterError);
                    slot.job.reset();
                    slot.state = SlotState::kIdle;
                }
            } else if (slot.state == SlotState::kPostPending && slot.job->postJob) {
                const GpuEventStatus status = slot.job->postJob->Status();
                if (status == GpuEventStatus::kReady || status == GpuEventStatus::kError) {
                    CountJobForDrop(*slot.job, DropCategory::kAfterError);
                    slot.job.reset();
                    slot.state = SlotState::kIdle;
                }
            } else if (slot.state == SlotState::kInferPending || slot.state == SlotState::kPostPending) {
                // Defensive: a job without its pending resource cannot be
                // waited on; drop its host references explicitly.
                CountJobForDrop(*slot.job, DropCategory::kAfterError);
                slot.job.reset();
                slot.state = SlotState::kIdle;
            }
        }
    }

    void PollAll(bool terminal) {
        if (terminal) {
            if (active) {
                PollTerminalGroup(*active);
            }
            if (draining) {
                PollTerminalGroup(*draining);
            }
        } else {
            if (active) {
                PollNormalGroup(*active);
            }
            if (draining) {
                PollNormalGroup(*draining);
            }
        }
        lastPollAt = Now();
        PublishGauges();
    }

    bool ActivePartialDue(const ModelGroup& group) const {
        if (config.maxBatchWaitMs <= 0 || !group.hasUnbatchedSince) {
            return false;
        }
        return Now() >= AddMs(group.oldestUnbatchedAt, config.maxBatchWaitMs);
    }

    bool HasIdleSlot(const ModelGroup& group) const {
        for (std::size_t i = 0; i < group.slots.size(); ++i) {
            if (group.slots[i].state == SlotState::kIdle) {
                return true;
            }
        }
        return false;
    }

    bool HasReadyCascadeBatch() const {
        return !cascadeBatches.empty() && cascadeBatches.front().ready;
    }

    bool CascadeNeedsSubmit() const {
        for (std::size_t bi = 0; bi < cascadeBatches.size(); ++bi) {
            const CascadeBatch& batch = cascadeBatches[bi];
            if (batch.ready || batch.nextCrop >= batch.crops.size() || !batch.owner) {
                continue;
            }
            for (std::size_t i = 0; i < batch.owner->slots.size(); ++i) {
                if (batch.owner->slots[i].state == SlotState::kIdle) {
                    return true;
                }
            }
        }
        return false;
    }

    void SubmitToIdleGroup(ModelGroup& group, bool drainingMode) {
        while (group.batcher && group.batcher->PendingFrames() > 0) {
            const bool full = group.batcher->HasFullBatch();
            const bool partial = !drainingMode && ActivePartialDue(group);
            if (!full && !drainingMode && !partial) {
                return;
            }
            std::size_t slotIndex = group.slots.size();
            for (std::size_t i = 0; i < group.slots.size(); ++i) {
                if (group.slots[i].state == SlotState::kIdle) {
                    if (!group.slots[i].context) {
                        throw HardFailure("idle context slot has no InferContext");
                    }
                    if (group.slots[i].context->IsFailed()) {
                        throw HardFailure("refusing to reuse a failed InferContext");
                    }
                    slotIndex = i;
                    break;
                }
            }
            if (slotIndex == group.slots.size()) {
                return; // all contexts busy; backpressure remains at batcher
            }

            const bool force = drainingMode || !full;
            std::vector<BatchedFrame> batched = group.batcher->TakeBatch(force);
            if (batched.empty()) {
                return;
            }
            const std::size_t batchSize = batched.size();
            bool ownershipTransferred = false;
            try {
                if (batchSize > static_cast<std::size_t>(group.maxBatchSize)) {
                    throw HardFailure("FrameBatcher returned a batch larger than maxBatchSize");
                }

                if (group.batcher->PendingFrames() == 0) {
                    group.hasUnbatchedSince = false;
                } else {
                    // Remaining frames start a fresh partial-wait window so a
                    // backlog cannot keep the hold-off permanently expired.
                    group.oldestUnbatchedAt = Now();
                }

                std::vector<GpuFrame> frames;
                frames.reserve(batchSize);
                std::vector<JobItem> items;
                items.reserve(batchSize);
                for (std::size_t i = 0; i < batched.size(); ++i) {
                    JobItem item;
                    item.cameraId = batched[i].cameraId;
                    item.stamp = batched[i].frame.EffectiveStamp();
                    item.frameRef = batched[i].frame.frameRef;
                    items.push_back(item);
                    frames.push_back(std::move(batched[i].frame));
                }

                ContextSlot& slot = group.slots[slotIndex];
                InferContext& ctx = *slot.context;
                PreprocessOutput pre;
                try {
                    try {
                        pre = preprocessOp->RunBatchDirect(frames, ctx.GetMemoryPool(),
                                                           ctx.GetStream());
                    } catch (const std::exception& e) {
                        throw HardFailure(std::string("preprocess failed: ") + e.what());
                    }
                    if (!pre.tensor.IsValid()) {
                        throw HardFailure("PreprocessOp returned an invalid tensor");
                    }
                    if (pre.transforms.size() != batchSize) {
                        throw HardFailure("PreprocessOp returned a transform count mismatch");
                    }
                    if (!slot.preprocessEvent) {
                        throw HardFailure("preprocess completion event is missing");
                    }
                    if (!slot.preprocessEvent->Record(ctx.GetStream())) {
                        throw HardFailure("failed to record preprocess completion event");
                    }
                    pre.tensor.readyEvent = slot.preprocessEvent;

                    std::vector<GpuTensor> inputs;
                    inputs.push_back(pre.tensor);
                    std::vector<GpuTensor> outputs;
                    const ErrorCode submitResult = ctx.Submit(inputs, outputs);
                    if (submitResult != ErrorCode::SUCCESS) {
                        throw HardFailure(std::string("InferContext::Submit failed: ") +
                                          ctx.GetLastError());
                    }
                    completionNotifier.Arm(ctx.GetStream());
                    if (outputs.size() != 1 || !outputs[0].IsValid()) {
                        throw HardFailure("InferContext::Submit returned an invalid output set");
                    }

                    std::unique_ptr<Job> job(new Job());
                    job->jobId = ++nextJobId;
                    job->group = &group;
                    job->slotIndex = slotIndex;
                    job->items = std::move(items);
                    job->frames = std::move(frames);
                    job->preprocessed = pre.tensor;
                    job->phase = JobPhase::kInferPending;
                    for (std::size_t i = 0; i < job->items.size(); ++i) {
                        job->items[i].transform = pre.transforms[i];
                    }
                    slot.job = std::move(job);
                    slot.state = SlotState::kInferPending;
                    ownershipTransferred = true;
                } catch (...) {
                    if (!ownershipTransferred) {
                        // Preprocess kernels may still be reading source frames
                        // and writing the pooled output tensor. Wait for the
                        // context stream before these locals are destroyed.
                        if (!ctx.GetStream().Synchronize()) {
                            LOG_ERROR(MakeError(
                                "failed to synchronize context stream after preprocess "
                                "submission error; source frames may still be in use"));
                        }
                    }
                    throw;
                }
            } catch (...) {
                if (!ownershipTransferred) {
                    // The batch was already removed from FrameBatcher and no
                    // terminal Job owns these frames yet. Account for them now
                    // so a hard error cannot silently lose them.
                    Inc("framesDroppedAfterErrorTotal", batchSize);
                }
                throw;
            }

            Inc("batchesSubmittedTotal");
            Inc("framesSubmittedTotal", batchSize);
            if (batchSize < static_cast<std::size_t>(group.maxBatchSize)) {
                Inc("partialBatchesSubmittedTotal");
            }
            PublishGauges();
        }
    }

    void SubmitAll() {
        if (config.cascadeRole == CascadeRole::kSecondary) {
            SubmitCascadeBatches();
            return;
        }
        if (active) {
            SubmitToIdleGroup(*active, false);
        }
        if (draining) {
            SubmitToIdleGroup(*draining, true);
        }
    }

    // ---- emission ---------------------------------------------------------

    bool TryEmitOne() {
        if (emittedThisCall) {
            return false;
        }
        if (config.cascadeRole == CascadeRole::kSecondary) {
            if (cascadeBatches.empty() || !cascadeBatches.front().ready) {
                return false;
            }
            CascadeBatch& batch = cascadeBatches.front();
            const std::size_t count = batch.attrs.size();
            DetectionAttrBatch payload = std::move(batch.attrs);
            try {
                owner->BroadcastCompleted(
                    nexusflow::Message(std::move(payload), owner->GetModuleName()));
            } catch (const std::exception& e) {
                throw HardFailure(std::string("cascade result emission failed: ") + e.what());
            }
            emittedThisCall = true;
            cascadeBatches.pop_front();
            Inc("cascadeBatchesEmittedTotal");
            Inc("batchesEmittedTotal");
            Inc("framesEmittedTotal", count);
            PublishGauges();
            return true;
        }
        if (completed.empty()) {
            return false;
        }
        CompletedBatch& batch = completed.front();
        const PostprocessKind kind = config.postprocess.kind;
        std::size_t count = 0;
        if (kind == PostprocessKind::kDetection) {
            count = batch.result.detections.size();
        } else if (kind == PostprocessKind::kPose) {
            count = batch.result.poses.size();
        } else {
            count = batch.result.classifications.size();
        }
        if (count != batch.items.size()) {
            throw HardFailure("completed batch result/item count mismatch");
        }

        try {
            if (kind == PostprocessKind::kDetection) {
                DetectBatchResult payload = std::move(batch.result.detections);
                owner->BroadcastCompleted(
                    nexusflow::Message(std::move(payload), owner->GetModuleName()));
            } else if (kind == PostprocessKind::kPose) {
                PoseBatchResult payload = std::move(batch.result.poses);
                owner->BroadcastCompleted(
                    nexusflow::Message(std::move(payload), owner->GetModuleName()));
            } else {
                ClassifyBatchResult payload = std::move(batch.result.classifications);
                owner->BroadcastCompleted(
                    nexusflow::Message(std::move(payload), owner->GetModuleName()));
            }
        } catch (const std::exception& e) {
            throw HardFailure(std::string("result emission failed: ") + e.what());
        }
        emittedThisCall = true;
        completed.pop_front();
        Inc("batchesEmittedTotal");
        Inc("framesEmittedTotal", count);
        PublishGauges();
        return true;
    }

    // ---- draining and switch ---------------------------------------------

    void CheckDrainingRelease() {
        if (!draining) {
            return;
        }
        if (HasRetainedWork(draining.get(), completed, cascadeBatches)) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(controlMutex);
            if (!draining) {
                return;
            }
            if (HasRetainedWork(draining.get(), completed, cascadeBatches)) {
                return;
            }
            draining->Release();
            draining.reset();
            publishedCounts.drainingGroups = 0;
            publishedCounts.drainingContexts = 0;
        }
        PublishGauges();
    }

    void ApplyPendingSwitch() {
        std::unique_ptr<ModelGroup> rejected;
        std::unique_ptr<ModelGroup> candidate;
        {
            std::lock_guard<std::mutex> lock(controlMutex);
            if (!pendingSwitch) {
                return;
            }
            if (state != ModuleState::kRunning || !active) {
                rejected = std::move(pendingSwitch);
                switchClaimed = true;
                switchStatus = ReloadStatus::kInvalidState;
                switchError = MakeError("reload switch attempted while module is not running");
                switchAcked = true;
                switchCv.notify_all();
            } else if (draining) {
                rejected = std::move(pendingSwitch);
                switchClaimed = true;
                switchStatus = ReloadStatus::kBusy;
                switchError = MakeError("reload switch found an existing draining group");
                switchAcked = true;
                switchCv.notify_all();
            } else {
                candidate = std::move(pendingSwitch);
                switchClaimed = true;
                std::unique_ptr<ModelGroup> oldActive = std::move(active);
                if (HasRetainedWork(oldActive.get(), completed, cascadeBatches)) {
                    draining = std::move(oldActive);
                } else if (oldActive) {
                    // No accepted work belongs to the old group: release its
                    // contexts before its engine immediately.
                    oldActive->Release();
                    oldActive.reset();
                }
                active = std::move(candidate);
                PublishActiveLocked();
            }
        }

        if (rejected) {
            rejected->Release();
            PublishGauges();
            return;
        }

        std::string flushError;
        try {
            if (draining) {
                // Switch flush: force partial batches to old contexts without
                // waiting for maxBatchSize or maxBatchWaitMs.
                SubmitToIdleGroup(*draining, true);
                if (config.cascadeRole == CascadeRole::kSecondary) {
                    SubmitCascadeToGroup(*draining);
                }
            }
        } catch (const HardFailure& e) {
            flushError = e.what();
        } catch (const std::exception& e) {
            flushError = std::string("switch flush failed: ") + e.what();
        }

        {
            std::lock_guard<std::mutex> lock(controlMutex);
            if (!flushError.empty()) {
                switchStatus = ReloadStatus::kError;
                switchError = MakeError(flushError);
            } else {
                switchStatus = ReloadStatus::kOk;
                switchError.clear();
            }
            switchAcked = true;
            switchCv.notify_all();
        }
        if (!flushError.empty()) {
            throw HardFailure(MakeError(flushError));
        }
        PublishGauges();
    }

    // ---- Block wait -------------------------------------------------------

    bool PushPendingToActive() {
        if (!hasPendingInput) {
            return true;
        }
        if (!active || !active->batcher) {
            throw HardFailure("no active FrameBatcher");
        }
        const FrameBatchPushResult result = active->batcher->Push(pendingCameraId, pendingFrame);
        if (result == FrameBatchPushResult::kAccepted) {
            if (!active->hasUnbatchedSince) {
                active->hasUnbatchedSince = true;
                active->oldestUnbatchedAt = Now();
            }
            ClearPendingFrame();
            PublishGauges();
            return true;
        }
        if (result == FrameBatchPushResult::kDroppedOldestAccepted) {
            if (!active->hasUnbatchedSince) {
                active->hasUnbatchedSince = true;
                active->oldestUnbatchedAt = Now();
            }
            // The evicted frame was already released by FrameBatcher.
            Inc("framesDroppedOldestTotal");
            ClearPendingFrame();
            PublishGauges();
            return true;
        }
        if (result == FrameBatchPushResult::kFull) {
            return false;
        }
        throw HardFailure("FrameBatcher::Push returned an invalid result");
    }

    bool AcceptPendingBlocking() {
        // Returns true if accepted; false only when terminal timeout was already
        // recorded and an output was emitted (so the caller returns normally).
        const Clock::time_point start = Now();
        if (config.blockWaitTimeoutMs >= 0 && !pendingDeadlineActive) {
            pendingDeadline = AddMs(start, config.blockWaitTimeoutMs);
            pendingDeadlineActive = true;
        }
        while (hasPendingInput) {
            if (PushPendingToActive()) {
                pendingDeadlineActive = false;
                return true;
            }
            if (!pendingDeadlineActive) {
                pendingDeadline = AddMs(Now(), config.blockWaitTimeoutMs);
                pendingDeadlineActive = true;
            }

            const std::uint64_t observedGeneration = completionNotifier.Snapshot();
            PollAll(false);
            SubmitAll();
            if (!emittedThisCall) {
                TryEmitOne();
            }

            if (PushPendingToActive()) {
                pendingDeadlineActive = false;
                return true;
            }

            const Clock::time_point now = Now();
            if (now >= pendingDeadline) {
                Inc("blockWaitTimeoutsTotal");
                Inc("instanceErrorsTotal");
                Inc("errorsTotal");
                Sample("blockWaitMs", static_cast<double>(DurationToMs(now - start)));
                const std::string message = MakeError(
                    "Block wait timeout (" +
                    std::to_string(config.blockWaitTimeoutMs) +
                    " ms): pending frame discarded and instance is terminal");
                LOG_ERROR(message);
                ClearPendingFrame();
                Inc("framesDroppedOnBlockTimeoutTotal");
                EnterTerminal(message, true, emittedThisCall);
                if (!emittedThisCall) {
                    throw AlreadyTerminal(message);
                }
                return false;
            }
            Clock::time_point wake = now + std::chrono::milliseconds(config.pollIntervalMs);
            if (wake > pendingDeadline) {
                wake = pendingDeadline;
            }
            completionNotifier.Wait(observedGeneration, wake);
        }
        return true;
    }

    // ---- call bodies ------------------------------------------------------

    void ProcessImpl(nexusflow::Message& inputMessage) {
        emittedThisCall = false;
        std::string deferred;
        if (TakeDeferredError(deferred)) {
            AccountIncomingMessage(inputMessage, true);
            throw std::runtime_error(deferred);
        }

        const ModuleState currentState = GetState();
        if (currentState != ModuleState::kRunning) {
            AccountIncomingMessage(inputMessage, currentState == ModuleState::kTerminalError);
            if (currentState == ModuleState::kTerminalError) {
                PollAll(true);
            }
            return;
        }

        bool inputAccounted = false;
        try {
            ScopedDeviceGuard deviceGuard(config.modelConfig.deviceId);
            if (!deviceGuard.IsValid()) {
                throw HardFailure("failed to bind GPU device " +
                                  std::to_string(config.modelConfig.deviceId));
            }
            if ((config.cascadeRole == CascadeRole::kPrimary ||
                 config.cascadeRole == CascadeRole::kSecondary) &&
                inputMessage.HasType<GpuRouteControlSignal>()) {
                inputAccounted = true;
                // The control signal broadcast is this call's single logical
                // output (ADR-0004), but switch application, completion
                // polling and submission must still progress so a steady
                // stream of control messages cannot starve them.
                ApplyPendingSwitch();
                PollAll(false);
                SubmitAll();
                CheckDrainingRelease();
                PublishGauges();
                owner->BroadcastCompleted(nexusflow::Message(inputMessage));
                return;
            }

            ApplyPendingSwitch();
            PollAll(false);
            SubmitAll();
            TryEmitOne();

            if (config.cascadeRole == CascadeRole::kSecondary) {
                const DetectBatchResult* primaryBatch = nullptr;
                if (inputMessage.HasType<DetectBatchResult>()) {
                    primaryBatch = inputMessage.BorrowPtr<DetectBatchResult>();
                }
                if (!primaryBatch) {
                    Inc("cascadeBatchesDroppedInvalidTotal");
                    inputAccounted = true;
                    CheckDrainingRelease();
                    PublishGauges();
                    return;
                }

                CascadeBatch staged = PrepareCascadeBatch(*primaryBatch);
                if (cascadeBatches.size() >=
                    static_cast<std::size_t>(config.maxPendingCascadeBatches)) {
                    const Clock::time_point start = Now();
                    const Clock::time_point deadline = AddMs(start, config.blockWaitTimeoutMs);
                    while (cascadeBatches.size() >=
                           static_cast<std::size_t>(config.maxPendingCascadeBatches)) {
                        const std::uint64_t observedGeneration = completionNotifier.Snapshot();
                        PollAll(false);
                        SubmitAll();
                        if (!emittedThisCall) {
                            TryEmitOne();
                        }
                        CheckDrainingRelease();
                        if (cascadeBatches.size() <
                            static_cast<std::size_t>(config.maxPendingCascadeBatches)) {
                            break;
                        }
                        const Clock::time_point now = Now();
                        if (now >= deadline) {
                            Inc("blockWaitTimeoutsTotal");
                            Inc("instanceErrorsTotal");
                            Inc("errorsTotal");
                            Sample("blockWaitMs", static_cast<double>(DurationToMs(now - start)));
                            const std::string message = MakeError(
                                "Cascade pending-batch wait timeout (" +
                                std::to_string(config.blockWaitTimeoutMs) +
                                " ms): incoming batch discarded and instance is terminal");
                            LOG_ERROR(message);
                            AccountIncomingMessage(inputMessage, true);
                            inputAccounted = true;
                            EnterTerminal(message, true, emittedThisCall);
                            if (!emittedThisCall) {
                                throw AlreadyTerminal(message);
                            }
                            return;
                        }
                        Clock::time_point wake =
                            now + std::chrono::milliseconds(config.pollIntervalMs);
                        if (wake > deadline) {
                            wake = deadline;
                        }
                        completionNotifier.Wait(observedGeneration, wake);
                    }
                }

                cascadeBatches.push_back(std::move(staged));
                inputAccounted = true;
                Inc("cascadeBatchesAcceptedTotal");
                SubmitAll();
                if (!emittedThisCall) {
                    TryEmitOne();
                }
                CheckDrainingRelease();
                PublishGauges();
                return;
            }

            const GpuFrame* frame = nullptr;
            if (inputMessage.HasType<GpuFrame>()) {
                frame = inputMessage.BorrowPtr<GpuFrame>();
            }
            if (!frame || !frame->IsValid()) {
                Inc("framesDroppedInvalidTotal");
                inputAccounted = true;
                CheckDrainingRelease();
                PublishGauges();
                return;
            }

            pendingFrame = *frame;
            pendingCameraId = pendingFrame.EffectiveStamp().key.sourceId;
            hasPendingInput = true;
            // From here on the frame is owned by the module (pendingFrame,
            // batcher, or a terminal Job), so error accounting must come from
            // DiscardHostStateAfterError rather than double-counting the
            // incoming message.
            inputAccounted = true;
            lastPollAt = Now();
            PublishGauges();

            if (config.batcher.overflowPolicy == FrameBatcherOverflowPolicy::kDropOldest) {
                if (!PushPendingToActive()) {
                    throw HardFailure("FrameBatcher returned kFull in dropOldest mode");
                }
            } else {
                const bool accepted = AcceptPendingBlocking();
                if (!accepted) {
                    return;
                }
            }

            SubmitAll();
            if (!emittedThisCall) {
                TryEmitOne();
            }
            CheckDrainingRelease();
            PublishGauges();
        } catch (const HardFailure& e) {
            if (!inputAccounted) {
                AccountIncomingMessage(inputMessage, true);
            }
            HandleHardFailure(e.what(), emittedThisCall);
        } catch (const AlreadyTerminal&) {
            throw;
        } catch (const std::exception& e) {
            if (!inputAccounted) {
                AccountIncomingMessage(inputMessage, true);
            }
            HandleHardFailure(std::string("unexpected error: ") + e.what(), emittedThisCall);
        }
    }

    void OnIdleTimeoutImpl() {
        emittedThisCall = false;
        std::string deferred;
        if (TakeDeferredError(deferred)) {
            throw std::runtime_error(deferred);
        }
        const ModuleState currentState = GetState();
        if (currentState == ModuleState::kUninitialized) {
            return;
        }
        if (currentState == ModuleState::kTerminalError) {
            PollAll(true);
            PublishGauges();
            return;
        }
        try {
            ScopedDeviceGuard deviceGuard(config.modelConfig.deviceId);
            if (!deviceGuard.IsValid()) {
                throw HardFailure("failed to bind GPU device " +
                                  std::to_string(config.modelConfig.deviceId));
            }
            ApplyPendingSwitch();
            PollAll(false);
            SubmitAll();
            if (!emittedThisCall) {
                TryEmitOne();
            }
            CheckDrainingRelease();
            PublishGauges();
        } catch (const HardFailure& e) {
            HandleHardFailure(e.what(), emittedThisCall);
        } catch (const std::exception& e) {
            HandleHardFailure(std::string("unexpected error: ") + e.what(), emittedThisCall);
        }
    }

    bool NextIdleDeadline(Clock::time_point& outDeadline) const {
        bool hasDeadline = false;
        Clock::time_point deadline;
        auto consider = [&](const Clock::time_point& tp) {
            if (!hasDeadline || tp < deadline) {
                deadline = tp;
                hasDeadline = true;
            }
        };
        const Clock::time_point now = Clock::now();

        ModuleState currentState;
        bool hasPendingSwitch = false;
        bool hasDeferred = false;
        {
            std::lock_guard<std::mutex> lock(controlMutex);
            currentState = state;
            hasPendingSwitch = static_cast<bool>(pendingSwitch);
            hasDeferred = deferredThrowPending;
        }
        if (currentState == ModuleState::kUninitialized) {
            return false;
        }
        if (hasDeferred) {
            outDeadline = now;
            return true;
        }
        const bool busy = CountBusySlots() > 0;
        if (currentState == ModuleState::kTerminalError) {
            if (busy) {
                consider(AddMs(lastPollAt, config.pollIntervalMs));
            }
            if (!hasDeadline) {
                return false;
            }
            outDeadline = deadline;
            return true;
        }
        if (hasPendingSwitch) {
            consider(now);
        }
        if (!completed.empty()) {
            consider(now);
        }
        if (config.cascadeRole == CascadeRole::kSecondary) {
            if (HasReadyCascadeBatch() || CascadeNeedsSubmit()) {
                consider(now);
            }
        }
        if (busy) {
            consider(AddMs(lastPollAt, config.pollIntervalMs));
        }
        if (active && config.maxBatchWaitMs > 0 && active->hasUnbatchedSince) {
            const Clock::time_point partialDue =
                AddMs(active->oldestUnbatchedAt, config.maxBatchWaitMs);
            if (now < partialDue) {
                consider(partialDue);
            } else if (HasIdleSlot(*active)) {
                consider(now);
            }
            // If every context is busy there is nothing to submit yet; the
            // busy-poll deadline above drives re-checks instead of returning a
            // permanently-expired "now" deadline that would spin the worker.
        }
        consider(AddMs(now, config.idleWakeMs));
        outDeadline = deadline;
        return hasDeadline;
    }

    // ---- lifecycle --------------------------------------------------------

    ErrorCode Init() {
        std::lock_guard<std::mutex> lock(controlMutex);
        if (state != ModuleState::kUninitialized) {
            LOG_ERROR(MakeError("Init called while module is already initialized or terminal"));
            return ErrorCode::FAILURE;
        }
        if (!configValid || !preprocessOp || !postprocessOp) {
            LOG_ERROR(MakeError("Init called before successful Configure"));
            return ErrorCode::FAILURE;
        }
        std::string error;
        std::unique_ptr<ModelGroup> group;
        try {
            group = CreateGroup(config.modelConfig, error);
        } catch (const std::exception& e) {
            error = std::string("exception during group creation: ") + e.what();
        }
        if (!group) {
            LOG_ERROR(MakeError("Init failed: " + error));
            return ErrorCode::FAILURE;
        }
        active = std::move(group);
        draining.reset();
        completed.clear();
        cascadeBatches.clear();
        ClearPendingFrame();
        pendingDeadlineActive = false;
        nextJobId = 0;
        nextCompletionSeq = 0;
        nextCascadeSeq = 0;
        emittedThisCall = false;
        deferredThrowPending = false;
        deferredThrowMessage.clear();
        terminalMessage.clear();
        terminalIsTimeout = false;
        reloadInProgress = false;
        reloadCallerCount = 0;
        switchClaimed = false;
        switchAcked = false;
        switchError.clear();
        abortReload = false;
        deinitRequested = false;
        state = ModuleState::kRunning;
        PublishActiveLocked();
        lastPollAt = Now();
        PublishGauges();
        return ErrorCode::SUCCESS;
    }

    void DrainGroupForDeInit(ModelGroup& group, DropCategory category, bool& hadError) {
        for (std::size_t i = 0; i < group.slots.size(); ++i) {
            ContextSlot& slot = group.slots[i];
            if (!slot.job) {
                slot.state = SlotState::kIdle;
                continue;
            }
            Job& job = *slot.job;
            if (job.phase == JobPhase::kInferPending && slot.context) {
                if (!slot.context->IsFailed()) {
                    const ErrorCode waitResult = slot.context->Wait();
                    if (waitResult != ErrorCode::SUCCESS) {
                        hadError = true;
                        LOG_ERROR(MakeError(DescribeJobError(
                            group, i, job,
                            std::string("DeInit inference wait failed: ") + slot.context->GetLastError())));
                    }
                }
            } else if (job.postJob) {
                try {
                    (void)postprocessOp->WaitAndComplete(*job.postJob);
                } catch (const std::exception& e) {
                    hadError = true;
                    LOG_ERROR(MakeError(DescribeJobError(
                        group, i, job, std::string("DeInit postprocess wait failed: ") + e.what())));
                }
            }
            CountJobForDrop(job, category);
            slot.job.reset();
            slot.state = SlotState::kIdle;
        }
    }

    ErrorCode DeInit() {
        {
            std::unique_lock<std::mutex> lock(controlMutex);
            if (state == ModuleState::kUninitialized) {
                return ErrorCode::SUCCESS;
            }
            deinitRequested = true;
            abortReload = true;
            switchCv.notify_all();
            switchCv.wait(lock, [&]() { return !reloadInProgress && reloadCallerCount == 0; });
        }

        bool hadError = false;
        bool terminal = false;
        {
            std::lock_guard<std::mutex> lock(controlMutex);
            terminal = (state == ModuleState::kTerminalError);
        }
        const DropCategory category = terminal ? DropCategory::kAfterError : DropCategory::kOnStop;

        if (hasPendingInput) {
            if (category == DropCategory::kAfterError) {
                Inc("framesDroppedAfterErrorTotal");
            } else {
                Inc("framesDroppedOnStopTotal");
            }
            ClearPendingFrame();
        }
        DiscardBatcherFrames(active.get(), category);
        DiscardBatcherFrames(draining.get(), category);
        CountCompletedForDrop(category);
        if (!cascadeBatches.empty()) {
            // Cascade frames are released by CountCascadeForDrop; wait for the
            // context streams before releasing them (DeInit is the blocking
            // GPU cleanup point under scheme B).
            SynchronizeGroupStreams(active.get());
            SynchronizeGroupStreams(draining.get());
        }
        CountCascadeForDrop(category);

        if (active) {
            DrainGroupForDeInit(*active, category, hadError);
        }
        if (draining) {
            DrainGroupForDeInit(*draining, category, hadError);
        }

        {
            std::lock_guard<std::mutex> lock(controlMutex);
            if (pendingSwitch) {
                pendingSwitch->Release();
                pendingSwitch.reset();
            }
            if (draining) {
                draining->Release();
                draining.reset();
            }
            if (active) {
                active->Release();
                active.reset();
            }
            publishedCounts = TestGroupCounts();
            publishedActiveVersion.clear();
            publishedActiveEvents.clear();
            completed.clear();
            cascadeBatches.clear();
            ClearPendingFrame();
            state = ModuleState::kUninitialized;
            terminalMessage.clear();
            terminalIsTimeout = false;
            deferredThrowPending = false;
            deferredThrowMessage.clear();
            reloadInProgress = false;
            reloadCallerCount = 0;
            switchClaimed = false;
            switchAcked = false;
            switchStatus = ReloadStatus::kOk;
            switchError.clear();
            abortReload = false;
            deinitRequested = false;
            gaugeInitialized = false;
            switchCv.notify_all();
        }
        PublishGauges();
        return hadError ? ErrorCode::FAILURE : ErrorCode::SUCCESS;
    }

    void CleanupOnDestruction() {
        (void)DeInit();
        // If DeInit returned early because the module was never initialized,
        // there should still be no live groups; release defensively.
        if (active) {
            active->Release();
        }
        if (draining) {
            draining->Release();
        }
        if (pendingSwitch) {
            pendingSwitch->Release();
        }
    }
};

// The definitions below need the complete config type; the parse forward
// declaration above is resolved here.
GpuModelInferModule::GpuModelInferModule(std::string name)
    : nexusflow::Module(std::move(name)), m_impl(new Impl(this)) {
    m_impl->nextGroupId.store(1, std::memory_order_relaxed);
}

GpuModelInferModule::~GpuModelInferModule() {
    if (m_impl) {
        m_impl->CleanupOnDestruction();
    }
}

void GpuModelInferModule::BroadcastCompleted(nexusflow::Message&& message) {
    Broadcast(std::move(message));
}

ErrorCode GpuModelInferModule::Configure(const nexusflow::Config& config) {
    std::lock_guard<std::mutex> lock(m_impl->controlMutex);
    if (m_impl->state != ModuleState::kUninitialized) {
        LOG_ERROR(m_impl->MakeError("Configure must be called before Init"));
        return ErrorCode::FAILURE;
    }
    ModuleConfig parsed;
    std::string error;
    if (!ParseModuleConfig(config, parsed, error)) {
        LOG_ERROR(m_impl->MakeError("Configure failed: " + error));
        return ErrorCode::FAILURE;
    }
    std::unique_ptr<PreprocessOp> pre(new PreprocessOp());
    std::unique_ptr<PostprocessOp> post(new PostprocessOp());
    if (pre->Configure(parsed.preprocess) != ErrorCode::SUCCESS) {
        LOG_ERROR(m_impl->MakeError("Configure failed: invalid preprocess configuration"));
        return ErrorCode::FAILURE;
    }
    if (post->Configure(parsed.postprocess) != ErrorCode::SUCCESS) {
        LOG_ERROR(m_impl->MakeError("Configure failed: invalid postprocess configuration"));
        return ErrorCode::FAILURE;
    }
    m_impl->config = parsed;
    m_impl->preprocessOp = std::move(pre);
    m_impl->postprocessOp = std::move(post);
    m_impl->configValid = true;
    return ErrorCode::SUCCESS;
}

ErrorCode GpuModelInferModule::Init() {
    return m_impl->Init();
}

ErrorCode GpuModelInferModule::DeInit() {
    return m_impl->DeInit();
}

void GpuModelInferModule::Process(nexusflow::Message& inputMessage) {
    m_impl->ProcessImpl(inputMessage);
}

bool GpuModelInferModule::GetNextIdleDeadline(
    std::chrono::steady_clock::time_point& outDeadline) const {
    return m_impl->NextIdleDeadline(outDeadline);
}

void GpuModelInferModule::OnIdleTimeout() {
    m_impl->OnIdleTimeoutImpl();
}

GpuModelInferModule::ReloadStatus GpuModelInferModule::ReloadModel(
    const ModelEngineConfig& modelConfig, std::string* errorMessage) {
    std::string error;
    auto setError = [&](const std::string& message) {
        if (errorMessage) {
            *errorMessage = message;
        }
    };
    {
        std::lock_guard<std::mutex> lock(m_impl->controlMutex);
        m_impl->Inc("reloadAttemptsTotal");
        if (m_impl->state != ModuleState::kRunning || m_impl->deinitRequested) {
            setError(m_impl->MakeError("ReloadModel called while module is not running"));
            return ReloadStatus::kInvalidState;
        }
        if (m_impl->reloadInProgress || m_impl->reloadCallerCount > 0 ||
            m_impl->publishedCounts.drainingGroups > 0) {
            m_impl->Inc("reloadBusyTotal");
            setError(m_impl->MakeError("ReloadModel busy: another reload or draining group exists"));
            return ReloadStatus::kBusy;
        }
        if (modelConfig.deviceId != m_impl->config.modelConfig.deviceId) {
            m_impl->Inc("reloadLoadFailuresTotal");
            const std::string message =
                m_impl->MakeError("ReloadModel load failed: deviceId cannot change on reload");
            setError(message);
            LOG_ERROR(message);
            return ReloadStatus::kLoadFailed;
        }
        m_impl->reloadInProgress = true;
        ++m_impl->reloadCallerCount;
        m_impl->pendingSwitch.reset();
        m_impl->switchClaimed = false;
        m_impl->switchAcked = false;
        m_impl->switchStatus = ReloadStatus::kOk;
        m_impl->switchError.clear();
    }

    struct ReloadCallerGuard {
        explicit ReloadCallerGuard(Impl* implPtr) : impl(implPtr) {}
        ~ReloadCallerGuard() {
            std::lock_guard<std::mutex> lock(impl->controlMutex);
            if (impl->reloadCallerCount > 0) {
                --impl->reloadCallerCount;
            }
            impl->switchCv.notify_all();
        }
        Impl* impl;
    } callerGuard(m_impl.get());

    std::unique_ptr<ModelGroup> candidate;
    try {
        candidate = m_impl->CreateGroup(modelConfig, error);
    } catch (const std::exception& e) {
        error = std::string("exception during reload group creation: ") + e.what();
        candidate.reset();
    }
    if (!candidate) {
        {
            std::lock_guard<std::mutex> lock(m_impl->controlMutex);
            m_impl->reloadInProgress = false;
            m_impl->switchCv.notify_all();
        }
        m_impl->Inc("reloadLoadFailuresTotal");
        const std::string message = m_impl->MakeError("ReloadModel load failed: " + error);
        setError(message);
        LOG_ERROR(message);
        return ReloadStatus::kLoadFailed;
    }

    bool published = false;
    bool earlyReturn = false;
    ReloadStatus earlyStatus = ReloadStatus::kOk;
    std::string earlyError;
    {
        std::lock_guard<std::mutex> lock(m_impl->controlMutex);
        if (m_impl->state != ModuleState::kRunning || m_impl->deinitRequested ||
            m_impl->abortReload) {
            m_impl->reloadInProgress = false;
            m_impl->switchCv.notify_all();
            earlyReturn = true;
            earlyStatus = ReloadStatus::kInvalidState;
            earlyError = m_impl->MakeError("ReloadModel aborted by DeInit/state change");
        } else if (m_impl->publishedCounts.drainingGroups > 0) {
            m_impl->reloadInProgress = false;
            m_impl->switchCv.notify_all();
            m_impl->Inc("reloadBusyTotal");
            earlyReturn = true;
            earlyStatus = ReloadStatus::kBusy;
            earlyError = m_impl->MakeError("ReloadModel busy: draining group exists");
        } else {
            m_impl->pendingSwitch = std::move(candidate);
            published = true;
            m_impl->switchAcked = false;
            m_impl->switchClaimed = false;
            m_impl->switchStatus = ReloadStatus::kOk;
            m_impl->switchError.clear();
            m_impl->switchCv.notify_all();
        }
    }
    if (!published) {
        if (candidate) {
            candidate->Release();
        }
        if (earlyReturn) {
            if (earlyStatus == ReloadStatus::kInvalidState) {
                m_impl->Inc("reloadSwitchFailuresTotal");
            }
            setError(earlyError);
            LOG_ERROR(earlyError);
            return earlyStatus;
        }
    }

    const Clock::time_point deadline =
        Clock::now() +
        std::chrono::milliseconds(m_impl->config.reloadSwitchTimeoutMs);
    ReloadStatus result = ReloadStatus::kInvalidState;
    bool finished = false;
    while (!finished) {
        std::unique_lock<std::mutex> lock(m_impl->controlMutex);
        if (m_impl->switchAcked) {
            result = m_impl->switchStatus;
            error = m_impl->switchError;
            m_impl->switchClaimed = false;
            m_impl->switchAcked = false;
            m_impl->reloadInProgress = false;
            m_impl->switchCv.notify_all();
            finished = true;
            break;
        }
        if ((m_impl->abortReload || m_impl->deinitRequested) && !m_impl->switchClaimed) {
            std::unique_ptr<ModelGroup> withdrawn = std::move(m_impl->pendingSwitch);
            m_impl->pendingSwitch.reset();
            m_impl->reloadInProgress = false;
            m_impl->switchCv.notify_all();
            lock.unlock();
            if (withdrawn) {
                withdrawn->Release();
            }
            m_impl->Inc("reloadSwitchFailuresTotal");
            setError(m_impl->MakeError("ReloadModel aborted by DeInit"));
            return ReloadStatus::kInvalidState;
        }
        while (!m_impl->switchAcked && !m_impl->abortReload && !m_impl->deinitRequested) {
            if (m_impl->switchCv.wait_until(lock, deadline) == std::cv_status::timeout) {
                break;
            }
        }
        if (m_impl->switchAcked) {
            continue;
        }
        if (m_impl->abortReload || m_impl->deinitRequested) {
            if (!m_impl->switchClaimed) {
                std::unique_ptr<ModelGroup> withdrawn = std::move(m_impl->pendingSwitch);
                m_impl->pendingSwitch.reset();
                m_impl->reloadInProgress = false;
                m_impl->switchCv.notify_all();
                lock.unlock();
                if (withdrawn) {
                    withdrawn->Release();
                }
                m_impl->Inc("reloadSwitchFailuresTotal");
                setError(m_impl->MakeError("ReloadModel aborted by DeInit"));
                return ReloadStatus::kInvalidState;
            }
            // Worker has claimed the candidate: it owns completion and ack.
            m_impl->switchCv.wait(lock, [&]() { return m_impl->switchAcked; });
            continue;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            if (m_impl->switchClaimed) {
                // Candidate ownership has passed to the worker; wait for its ack.
                m_impl->switchCv.wait(lock, [&]() { return m_impl->switchAcked; });
                continue;
            }
            std::unique_ptr<ModelGroup> withdrawn = std::move(m_impl->pendingSwitch);
            m_impl->pendingSwitch.reset();
            m_impl->reloadInProgress = false;
            m_impl->switchCv.notify_all();
            lock.unlock();
            if (withdrawn) {
                withdrawn->Release();
            }
            m_impl->Inc("reloadTimeoutsTotal");
            const std::string message =
                m_impl->MakeError("ReloadModel timed out waiting for worker to switch");
            setError(message);
            LOG_ERROR(message);
            return ReloadStatus::kTimeout;
        }
    }

    if (result == ReloadStatus::kOk) {
        m_impl->Inc("reloadSuccessTotal");
    } else {
        m_impl->Inc("reloadSwitchFailuresTotal");
        if (!error.empty()) {
            LOG_ERROR(error);
        }
    }
    setError(error);
    return result;
}

bool GpuModelInferModule::IsFailed(std::string* errorMessage) const {
    std::lock_guard<std::mutex> lock(m_impl->controlMutex);
    if (m_impl->state != ModuleState::kTerminalError) {
        return false;
    }
    if (errorMessage) {
        *errorMessage = m_impl->terminalMessage;
    }
    return true;
}

std::string GpuModelInferModule::GetActiveModelVersion() const {
    std::lock_guard<std::mutex> lock(m_impl->controlMutex);
    return m_impl->publishedActiveVersion;
}

GpuModelInferModule::TestGroupCounts GpuModelInferModule::GetTestGroupCounts() const {
    std::lock_guard<std::mutex> lock(m_impl->controlMutex);
    return m_impl->publishedCounts;
}

std::shared_ptr<GpuEvent> GpuModelInferModule::GetTestActiveCompletionEvent(
    std::size_t slotIndex) const {
    std::lock_guard<std::mutex> lock(m_impl->controlMutex);
    if (slotIndex >= m_impl->publishedActiveEvents.size()) {
        return std::shared_ptr<GpuEvent>();
    }
    return m_impl->publishedActiveEvents[slotIndex];
}

} // namespace gpu
} // namespace nexusflow

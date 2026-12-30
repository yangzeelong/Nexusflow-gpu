#include "inference/InferContext.hpp"

#include "core/GpuDevice.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/InferStatus.hpp"
#include "inference/ModelEngineImpl.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

bool ComputeShapeBytes(const std::vector<std::int64_t>& shape, DataType dtype, std::size_t& bytes) {
    if (shape.empty()) {
        return false;
    }
    std::size_t elements = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        const std::int64_t dim = shape[i];
        if (dim <= 0) {
            return false;
        }
        const std::size_t udim = static_cast<std::size_t>(dim);
        if (elements > std::numeric_limits<std::size_t>::max() / udim) {
            return false;
        }
        elements *= udim;
    }
    const std::size_t elementBytes = DataTypeSizeBytes(dtype);
    if (elementBytes == 0 || elements > std::numeric_limits<std::size_t>::max() / elementBytes) {
        return false;
    }
    bytes = elements * elementBytes;
    return true;
}

bool ValidateInputTensor(const GpuTensor& input,
                         const TensorBindingSpec& spec,
                         int deviceId,
                         std::int64_t& batch,
                         std::size_t& bytes,
                         std::string& error) {
    if (input.shape.empty()) {
        error = "input tensor '" + spec.name + "' has an empty shape";
        return false;
    }
    if (input.name != spec.name) {
        error = "input tensor name mismatch: expected '" + spec.name + "', got '" + input.name + "'";
        return false;
    }
    if (input.dtype != spec.dtype) {
        error = "input tensor '" + spec.name + "' has an invalid data type";
        return false;
    }
    if (input.shape.size() != spec.shape.size()) {
        error = "input tensor '" + spec.name + "' has the wrong rank";
        return false;
    }
    for (std::size_t i = 0; i < spec.shape.size(); ++i) {
        if (spec.shape[i] == -1) {
            if (input.shape[i] <= 0) {
                error = "input tensor '" + spec.name + "' has a non-positive dynamic dimension";
                return false;
            }
        } else if (input.shape[i] != spec.shape[i]) {
            error = "input tensor '" + spec.name + "' does not match the engine shape";
            return false;
        }
    }
    if (input.shape[0] <= 0) {
        error = "input tensor '" + spec.name + "' has a non-positive batch size";
        return false;
    }
    if (!input.buffer || !input.buffer->IsValid()) {
        error = "input tensor '" + spec.name + "' has no valid buffer";
        return false;
    }
    if (input.buffer->Type() != MemoryType::kDevice) {
        error = "input tensor '" + spec.name + "' must reside in device memory";
        return false;
    }
    if (input.buffer->DeviceId() != deviceId) {
        error = "input tensor '" + spec.name + "' is on a different device";
        return false;
    }
    if (input.readyEvent && !input.readyEvent->IsValid()) {
        error = "input tensor '" + spec.name + "' has an invalid ready event";
        return false;
    }
    if (!ComputeShapeBytes(input.shape, input.dtype, bytes)) {
        error = "input tensor '" + spec.name + "' has an invalid or overflowing shape";
        return false;
    }
    if (input.buffer->SizeBytes() < bytes) {
        error = "input tensor '" + spec.name + "' buffer is smaller than its shape requires";
        return false;
    }
    batch = input.shape[0];
    return true;
}

template <typename F>
class ScopeExit {
public:
    explicit ScopeExit(F callback) : callback_(std::move(callback)) {}
    ~ScopeExit() { callback_(); }

    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;

private:
    F callback_;
};

void RetainJobBuffers(std::vector<std::shared_ptr<GpuBuffer>>& failedJobBuffers,
                      const std::vector<GpuTensor>& inputs,
                      const std::vector<GpuTensor>& outputs) {
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].buffer) {
            failedJobBuffers.push_back(inputs[i].buffer);
        }
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].buffer) {
            failedJobBuffers.push_back(outputs[i].buffer);
        }
    }
}

}  // namespace

struct InferContext::Impl {
    mutable std::mutex mutex;
    std::shared_ptr<GpuStream> stream;
    std::shared_ptr<GpuEvent> completionEvent;
    std::unique_ptr<GpuMemoryPool> pool;
    std::unique_ptr<IInferContextBackend> contextBackend;
    std::vector<GpuTensor> inFlightInputs;
    std::vector<std::shared_ptr<GpuBuffer>> failedJobBuffers;
    std::vector<GpuTensor> outputs;
    bool initialized = false;
    bool registeredWithEngine = false;
    bool inFlight = false;
    bool failed = false;
    bool retainFailedJobBuffers = false;
    std::uint64_t contextId = 0;
    int deviceId = 0;
    std::string lastError;

    void MarkFailed(const std::string& message) {
        failed = true;
        inFlight = false;
        lastError = message;
    }
};

InferContext::InferContext(std::shared_ptr<ModelEngine::Impl> engine)
    : m_engine(std::move(engine)), m_impl(new Impl()) {
    static std::atomic<std::uint64_t> nextContextId(1);
    m_impl->contextId = nextContextId.fetch_add(1, std::memory_order_relaxed);
    if (!m_engine || !m_engine->backend) {
        m_impl->MarkFailed("InferContext: engine implementation is unavailable");
        return;
    }
    m_impl->deviceId = m_engine->deviceId;

    ScopedDeviceGuard guard(m_impl->deviceId);
    if (!guard.IsValid()) {
        m_impl->MarkFailed("InferContext: failed to bind CUDA device " + std::to_string(m_impl->deviceId));
        return;
    }

    m_impl->stream = GpuStream::Create(m_impl->deviceId);
    if (!m_impl->stream || !m_impl->stream->IsValid()) {
        m_impl->stream.reset();
        m_impl->MarkFailed("InferContext: failed to create a GPU stream");
        return;
    }
    m_impl->completionEvent = GpuEvent::Create(m_impl->deviceId, false);
    if (!m_impl->completionEvent || !m_impl->completionEvent->IsValid()) {
        m_impl->completionEvent.reset();
        m_impl->MarkFailed("InferContext: failed to create a completion event");
        return;
    }
    m_impl->pool.reset(new GpuMemoryPool(m_impl->deviceId));

    std::string backendError;
    m_impl->contextBackend = m_engine->backend->CreateContext(*m_impl->stream, &backendError);
    if (!m_impl->contextBackend) {
        m_impl->MarkFailed("InferContext: " +
                           (backendError.empty() ? "backend failed to create execution context" : backendError));
        return;
    }

    m_engine->activeContexts.fetch_add(1, std::memory_order_acq_rel);
    m_impl->registeredWithEngine = true;
    m_impl->initialized = true;
}

InferContext::~InferContext() {
    ReleaseResources();
}

bool InferContext::IsInitialized() const {
    return m_impl && m_impl->initialized;
}

void InferContext::ReleaseResources() {
    if (!m_impl) {
        m_engine.reset();
        return;
    }

    // Strict destruction order:
    // ScopedDeviceGuard(deviceId) -> stream.Synchronize() -> contextBackend
    // (releases TRT IExecutionContext & profile lease before destroying
    // buffers/event/pool/stream/engine) -> outputs/inFlightInputs ->
    // completionEvent -> memoryPool -> stream -> decrement activeContexts ->
    // ModelEngine::Impl.
    ScopedDeviceGuard guard(m_impl->deviceId);
    if (m_impl->stream) {
        m_impl->stream->Synchronize();
    }
    m_impl->contextBackend.reset();
    m_impl->failedJobBuffers.clear();
    m_impl->retainFailedJobBuffers = false;
    m_impl->inFlightInputs.clear();
    m_impl->outputs.clear();
    m_impl->completionEvent.reset();
    m_impl->pool.reset();
    m_impl->stream.reset();

    if (m_engine && m_impl->registeredWithEngine) {
        m_engine->activeContexts.fetch_sub(1, std::memory_order_acq_rel);
        m_impl->registeredWithEngine = false;
    }
    m_impl.reset();
    m_engine.reset();
}

ErrorCode InferContext::InferAsync(const std::vector<GpuTensor>& inputs, std::vector<GpuTensor>& outputs) {
    if (!m_impl || !m_engine) {
        return ErrorCode::FAILURE;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    Impl& impl = *m_impl;

    const auto failJob = [&impl](const std::string& message) -> ErrorCode {
        std::string detail = message;
        if (impl.stream) {
            if (!impl.stream->Synchronize()) {
                impl.retainFailedJobBuffers = true;
                detail +=
                    "; stream synchronization failed; job buffers are retained "
                    "until context destruction";
            }
        }
        impl.MarkFailed(detail);
        return ErrorCode::FAILURE;
    };

    if (impl.failed) {
        if (impl.lastError.empty()) {
            impl.lastError = "InferContext::InferAsync: context is in a failed state";
        }
        return ErrorCode::FAILURE;
    }

    if (impl.inFlight) {
        const GpuEventStatus status =
            impl.completionEvent ? impl.completionEvent->QueryStatus() : GpuEventStatus::kError;
        if (status == GpuEventStatus::kPending) {
            impl.lastError = "InferContext::InferAsync: context is busy with an in-flight job";
            return ErrorCode::FAILURE;
        }
        if (status == GpuEventStatus::kError) {
            return failJob("InferContext::InferAsync: previous completion event reported an error");
        }
        impl.inFlight = false;
        impl.inFlightInputs.clear();
    }

    impl.retainFailedJobBuffers = false;
    impl.failedJobBuffers.clear();

    const ModelEngine::Impl& engine = *m_engine;
    if (!impl.contextBackend) {
        return failJob("InferContext::InferAsync: context backend is unavailable");
    }
    if (inputs.size() != engine.inputSpecs.size()) {
        impl.lastError = "InferContext::InferAsync: expected " + std::to_string(engine.inputSpecs.size()) +
                         " input tensor(s), got " + std::to_string(inputs.size());
        return ErrorCode::FAILURE;
    }
    if (engine.outputSpecs.empty()) {
        return failJob("InferContext::InferAsync: engine exposes no output tensors");
    }

    // Parameter validation: failures MUST NOT poison this context or disturb
    // its completed Outputs() or the caller's outputs vector.
    std::int64_t batch = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        std::int64_t inputBatch = 0;
        std::size_t bytes = 0;
        std::string error;
        if (!ValidateInputTensor(inputs[i], engine.inputSpecs[i], impl.deviceId, inputBatch, bytes, error)) {
            impl.lastError = "InferContext::InferAsync: " + error;
            return ErrorCode::FAILURE;
        }
        if (i == 0) {
            batch = inputBatch;
        } else if (inputBatch != batch) {
            impl.lastError = "InferContext::InferAsync: all input tensors must have the same batch size";
            return ErrorCode::FAILURE;
        }
    }
    if (batch < 1 || batch > static_cast<std::int64_t>(engine.maxBatchSize)) {
        impl.lastError = "InferContext::InferAsync: batch size " + std::to_string(batch) + " is outside 1.." +
                         std::to_string(engine.maxBatchSize);
        return ErrorCode::FAILURE;
    }

    // Static output batch is known at LoadModel time; reject mismatches before
    // touching the stream or backend.
    for (std::size_t i = 0; i < engine.outputSpecs.size(); ++i) {
        const TensorBindingSpec& spec = engine.outputSpecs[i];
        if (!spec.shape.empty() && spec.shape[0] > 0 && spec.shape[0] != batch) {
            impl.lastError = "InferContext::InferAsync: output tensor '" + spec.name + "' static batch " +
                             std::to_string(spec.shape[0]) + " does not match input batch size " +
                             std::to_string(batch);
            return ErrorCode::FAILURE;
        }
    }

    ScopedDeviceGuard guard(impl.deviceId);
    if (!guard.IsValid()) {
        return failJob("InferContext::InferAsync: failed to bind CUDA device " + std::to_string(impl.deviceId));
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].readyEvent) {
            continue;
        }
        if (!impl.stream->WaitEvent(*inputs[i].readyEvent)) {
            return failJob("InferContext::InferAsync: failed to wait for input '" + engine.inputSpecs[i].name +
                           "' ready event");
        }
    }

    std::vector<GpuTensor> newOutputs;
    const auto retainOnFailure = [&impl, &inputs, &newOutputs]() {
        if (impl.retainFailedJobBuffers) {
            RetainJobBuffers(impl.failedJobBuffers, inputs, newOutputs);
            impl.retainFailedJobBuffers = false;
        }
    };
    ScopeExit<decltype(retainOnFailure)> retainGuard(retainOnFailure);

    std::string backendError;
    const InferStatus status = impl.contextBackend->InferAsync(
        inputs, newOutputs, *impl.stream, *impl.pool, impl.completionEvent, &backendError);
    if (status == InferStatus::kInvalidInput) {
        impl.lastError = "InferContext::InferAsync: " + (backendError.empty() ? "invalid input" : backendError);
        return ErrorCode::FAILURE;
    }
    if (status != InferStatus::kOk) {
        return failJob("InferContext::InferAsync: " +
                       (backendError.empty() ? "backend execution error" : backendError));
    }

    if (newOutputs.size() != engine.outputSpecs.size()) {
        return failJob("InferContext::InferAsync: backend returned " + std::to_string(newOutputs.size()) +
                       " output tensor(s), expected " + std::to_string(engine.outputSpecs.size()));
    }
    for (std::size_t i = 0; i < newOutputs.size(); ++i) {
        if (!newOutputs[i].IsValid()) {
            return failJob("InferContext::InferAsync: backend returned an invalid output tensor at index " +
                           std::to_string(i));
        }
        newOutputs[i].readyEvent = impl.completionEvent;
    }

    if (!impl.completionEvent || !impl.completionEvent->Record(*impl.stream)) {
        return failJob("InferContext::InferAsync: failed to record the completion event");
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].buffer) {
            inputs[i].buffer->AttachCompletionEvent(impl.completionEvent);
        }
    }
    for (std::size_t i = 0; i < newOutputs.size(); ++i) {
        if (newOutputs[i].buffer) {
            newOutputs[i].buffer->AttachCompletionEvent(impl.completionEvent);
        }
    }

    impl.inFlightInputs = inputs;
    impl.outputs = newOutputs;
    impl.inFlight = true;
    impl.lastError.clear();
    outputs = std::move(newOutputs);
    return ErrorCode::SUCCESS;
}

bool InferContext::IsInFlight() const {
    if (!m_impl) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->inFlight;
}

GpuEventStatus InferContext::QueryStatus() const {
    if (!m_impl) {
        return GpuEventStatus::kError;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    Impl& impl = *m_impl;
    if (impl.failed) {
        return GpuEventStatus::kError;
    }
    if (!impl.inFlight) {
        return GpuEventStatus::kReady;
    }
    const GpuEventStatus status = impl.completionEvent ? impl.completionEvent->QueryStatus() : GpuEventStatus::kError;
    if (status == GpuEventStatus::kPending) {
        return GpuEventStatus::kPending;
    }
    if (status == GpuEventStatus::kError) {
        impl.MarkFailed("InferContext::QueryStatus: completion event reported an error");
        return GpuEventStatus::kError;
    }
    impl.inFlight = false;
    impl.inFlightInputs.clear();
    impl.lastError.clear();
    return GpuEventStatus::kReady;
}

ErrorCode InferContext::Wait() {
    if (!m_impl) {
        return ErrorCode::FAILURE;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    Impl& impl = *m_impl;
    if (impl.failed) {
        return ErrorCode::FAILURE;
    }
    if (!impl.inFlight) {
        return ErrorCode::SUCCESS;
    }
    if (!impl.completionEvent || !impl.completionEvent->Synchronize()) {
        if (impl.stream) {
            impl.stream->Synchronize();
        }
        impl.MarkFailed("InferContext::Wait: completion event synchronization failed");
        return ErrorCode::FAILURE;
    }
    impl.inFlight = false;
    impl.inFlightInputs.clear();
    impl.lastError.clear();
    return ErrorCode::SUCCESS;
}

const std::vector<GpuTensor>& InferContext::Outputs() const {
    static const std::vector<GpuTensor> empty;
    if (!m_impl) {
        return empty;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->outputs;
}

bool InferContext::IsFailed() const {
    if (!m_impl) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->failed;
}

const std::string& InferContext::GetLastError() const {
    static const std::string empty;
    if (!m_impl) {
        return empty;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->lastError;
}

GpuStream& InferContext::GetStream() {
    return *m_impl->stream;
}

const GpuStream& InferContext::GetStream() const {
    return *m_impl->stream;
}

GpuMemoryPool& InferContext::GetMemoryPool() {
    return *m_impl->pool;
}

const GpuMemoryPool& InferContext::GetMemoryPool() const {
    return *m_impl->pool;
}

std::shared_ptr<GpuEvent> InferContext::GetCompletionEvent() const {
    if (!m_impl) {
        return std::shared_ptr<GpuEvent>();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->completionEvent;
}

std::uint64_t InferContext::ContextId() const {
    return m_impl ? m_impl->contextId : 0;
}

int InferContext::DeviceId() const {
    return m_impl ? m_impl->deviceId : 0;
}

}  // namespace gpu
}  // namespace nexusflow

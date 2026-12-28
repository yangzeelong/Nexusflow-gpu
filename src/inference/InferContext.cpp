#include <nexusflow_gpu/inference/InferContext.hpp>

#include <nexusflow_gpu/core/GpuDevice.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
#include <NvInfer.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

bool ComputeShapeBytes(const std::vector<std::int64_t>& shape,
                       DataType dtype,
                       std::size_t& bytes) {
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
    if (elementBytes == 0 ||
        elements > std::numeric_limits<std::size_t>::max() / elementBytes) {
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
        error = "input tensor name mismatch: expected '" + spec.name + "', got '" +
                input.name + "'";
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

bool ResolveMockOutputSpec(const TensorBindingSpec& spec,
                           std::int64_t batch,
                           std::vector<std::int64_t>& shape,
                           std::size_t& bytes,
                           std::string& error) {
    shape = spec.shape;
    if (shape.empty()) {
        error = "output tensor '" + spec.name + "' has an empty shape";
        return false;
    }
    if (shape[0] == -1) {
        shape[0] = batch;
    } else if (shape[0] != batch) {
        error = "output tensor '" + spec.name + "' does not match the input batch size";
        return false;
    }
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            error = "output tensor '" + spec.name + "' has an invalid dimension";
            return false;
        }
    }
    if (!ComputeShapeBytes(shape, spec.dtype, bytes)) {
        error = "output tensor '" + spec.name + "' has an invalid or overflowing shape";
        return false;
    }
    return true;
}

bool CopyBytesAsync(const GpuBuffer& source,
                     GpuBuffer& destination,
                    std::size_t bytes,
                    const GpuStream& stream) {
    if (bytes == 0 || source.SizeBytes() < bytes || destination.SizeBytes() < bytes) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    cudaError_t err = cudaMemcpyAsync(destination.Data(), source.Data(), bytes,
                                      cudaMemcpyDeviceToDevice,
                                      static_cast<cudaStream_t>(stream.NativeHandle()));
    return err == cudaSuccess;
#else
    (void)stream;
    std::memcpy(destination.Data(), source.Data(), bytes);
    return true;
#endif
}

bool HasDynamicDim(const std::vector<std::int64_t>& shape) {
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == -1) {
            return true;
        }
    }
    return false;
}

template <typename F>
class ScopeExit {
public:
    explicit ScopeExit(F callback) : callback_(std::move(callback)) {}
    ~ScopeExit() {
        callback_();
    }

    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;

private:
    F callback_;
};

void RetainJobBuffers(std::vector<std::shared_ptr<GpuBuffer> >& failedJobBuffers,
                      const std::vector<GpuTensor>& inputs,
                      const std::vector<std::shared_ptr<GpuBuffer> >& inputStaging,
                      const std::shared_ptr<GpuBuffer>& fillStaging,
                      const std::vector<GpuTensor>& outputs) {
    // A caller-owned input may still be read by the stream if failing the job
    // could not synchronize it. Retain it until ReleaseResources() can retry.
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].buffer) {
            failedJobBuffers.push_back(inputs[i].buffer);
        }
    }
    for (std::size_t i = 0; i < inputStaging.size(); ++i) {
        if (inputStaging[i]) {
            failedJobBuffers.push_back(inputStaging[i]);
        }
    }
    if (fillStaging) {
        failedJobBuffers.push_back(fillStaging);
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].buffer) {
            failedJobBuffers.push_back(outputs[i].buffer);
        }
    }
}

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

bool ToTrtDims(const std::vector<std::int64_t>& shape, nvinfer1::Dims& dims) {
    if (shape.empty() || shape.size() > static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS)) {
        return false;
    }
    dims.nbDims = static_cast<int32_t>(shape.size());
    for (std::size_t i = 0; i < shape.size(); ++i) {
        dims.d[i] = shape[i];
    }
    return true;
}

bool ResolveTrtOutput(const TensorBindingSpec& spec,
                      const nvinfer1::Dims& dims,
                      std::int64_t batch,
                      std::vector<std::int64_t>& shape,
                      std::string& error) {
    if (dims.nbDims <= 0 ||
        static_cast<std::size_t>(dims.nbDims) != spec.shape.size()) {
        error = "output tensor '" + spec.name + "' has an unexpected rank";
        return false;
    }
    shape.resize(static_cast<std::size_t>(dims.nbDims));
    for (int32_t i = 0; i < dims.nbDims; ++i) {
        const std::int64_t dim = static_cast<std::int64_t>(dims.d[i]);
        if (dim <= 0) {
            error = "output tensor '" + spec.name + "' has an unresolved concrete shape";
            return false;
        }
        const std::size_t ui = static_cast<std::size_t>(i);
        if (spec.shape[ui] != -1 && spec.shape[ui] != dim) {
            error = "output tensor '" + spec.name + "' shape differs from the engine shape";
            return false;
        }
        shape[ui] = dim;
    }
    if (shape[0] != batch) {
        error = "output tensor '" + spec.name + "' batch size differs from the input batch size";
        return false;
    }
    return true;
}

#endif // NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

} // namespace

struct InferContext::Impl {
    mutable std::mutex mutex;
    std::shared_ptr<GpuStream> stream;
    std::shared_ptr<GpuEvent> completionEvent;
    std::unique_ptr<GpuMemoryPool> pool;
    std::vector<std::shared_ptr<GpuBuffer>> inputStaging;
    std::shared_ptr<GpuBuffer> fillStaging;
    // If failing a job cannot prove that its stream is quiescent, keep the
    // uncommitted job's buffers alive until ReleaseResources() retries the
    // synchronization. This is a last-resort safety net, not a reusable pool.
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

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
    std::unique_ptr<nvinfer1::IExecutionContext> trtContext;
#endif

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
    if (!m_engine) {
        m_impl->MarkFailed("InferContext: engine implementation is unavailable");
        return;
    }
    m_impl->deviceId = m_engine->deviceId;

    ScopedDeviceGuard guard(m_impl->deviceId);
    if (!guard.IsValid()) {
        m_impl->MarkFailed("InferContext: failed to bind CUDA device " +
                           std::to_string(m_impl->deviceId));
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

    if (m_engine->backend == "tensorrt") {
#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
        nvinfer1::ICudaEngine* trtEngine =
            static_cast<nvinfer1::ICudaEngine*>(m_engine->TrtEngineHandle());
        if (trtEngine == nullptr) {
            m_impl->MarkFailed("InferContext: TensorRT engine is unavailable");
            return;
        }
        m_impl->trtContext.reset(trtEngine->createExecutionContext());
        if (!m_impl->trtContext) {
            m_impl->MarkFailed("InferContext: TensorRT createExecutionContext failed");
            return;
        }
#else
        m_impl->MarkFailed("InferContext: TensorRT backend is unavailable in this build");
        return;
#endif
    } else if (m_engine->backend != "mock") {
        m_impl->MarkFailed("InferContext: engine has an unsupported backend");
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

    // Scheme B: ModelEngine/Stop never tears down GPU work underneath a live
    // context. The context synchronizes its own stream before releasing its
    // execution context, pool, staging buffers, event and stream.
    ScopedDeviceGuard guard(m_impl->deviceId);
    if (m_impl->stream) {
        m_impl->stream->Synchronize();
    }
    // If the stream is usable this is a second chance to retire buffers kept
    // after a failed job (including caller input buffers). If device loss makes
    // even destruction-time synchronization fail, releasing them here is a
    // documented platform-level residual risk: there is no way to prove the
    // device is done with them, and we intentionally do not retry indefinitely.
    m_impl->failedJobBuffers.clear();
    m_impl->retainFailedJobBuffers = false;
    m_impl->outputs.clear();
    m_impl->fillStaging.reset();
    m_impl->inputStaging.clear();
#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
    m_impl->trtContext.reset();
#endif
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

ErrorCode InferContext::Submit(const std::vector<GpuTensor>& inputs,
                               std::vector<GpuTensor>& outputs) {
    if (!m_impl || !m_engine) {
        return ErrorCode::FAILURE;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    Impl& impl = *m_impl;

    const auto failJob = [&impl](const std::string& message) -> ErrorCode {
        std::string detail = message;
        if (impl.stream) {
            if (!impl.stream->Synchronize()) {
                // Keep any uncommitted candidate buffers referenced until the
                // context destructor synchronizes again. This matters when the
                // completion event could not be recorded (or a launch failed):
                // outputs/inputStaging do not yet own those candidates.
                impl.retainFailedJobBuffers = true;
                detail += "; stream synchronization failed; job buffers are retained "
                          "until context destruction";
            }
        }
        impl.MarkFailed(detail);
        return ErrorCode::FAILURE;
    };

    if (impl.failed) {
        if (impl.lastError.empty()) {
            impl.lastError = "InferContext::Submit: context is in a failed state";
        }
        return ErrorCode::FAILURE;
    }

    // A completed job is observed and retired here. A busy job is left
    // completely untouched: same outputs, same completion event, same staging.
    if (impl.inFlight) {
        const GpuEventStatus status = impl.completionEvent
            ? impl.completionEvent->QueryStatus()
            : GpuEventStatus::kError;
        if (status == GpuEventStatus::kPending) {
            impl.lastError = "InferContext::Submit: context is busy with an in-flight job";
            return ErrorCode::FAILURE;
        }
        if (status == GpuEventStatus::kError) {
            return failJob("InferContext::Submit: previous completion event reported an error");
        }
        impl.inFlight = false;
    }

    // Parameter errors below leave completed outputs and the context state
    // untouched. A failed job's retained buffers can only exist on a
    // permanently failed context, so clearing them here is defensive.
    impl.retainFailedJobBuffers = false;
    impl.failedJobBuffers.clear();

    const ModelEngine::Impl& engine = *m_engine;
    if (engine.backend != "mock" && engine.backend != "tensorrt") {
        return failJob("InferContext::Submit: engine has an unsupported backend");
    }
    if (inputs.size() != engine.inputSpecs.size()) {
        impl.lastError = "InferContext::Submit: expected " +
                         std::to_string(engine.inputSpecs.size()) +
                         " input tensor(s), got " + std::to_string(inputs.size());
        return ErrorCode::FAILURE;
    }
    if (engine.outputSpecs.empty()) {
        return failJob("InferContext::Submit: engine exposes no output tensors");
    }

    // All of the following checks are parameter errors: they must not poison
    // this context or disturb its completed Outputs().
    std::int64_t batch = 0;
    std::vector<std::size_t> inputBytes(inputs.size(), 0);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        std::int64_t inputBatch = 0;
        std::size_t bytes = 0;
        std::string error;
        if (!ValidateInputTensor(inputs[i], engine.inputSpecs[i], impl.deviceId,
                                 inputBatch, bytes, error)) {
            impl.lastError = "InferContext::Submit: " + error;
            return ErrorCode::FAILURE;
        }
        if (i == 0) {
            batch = inputBatch;
        } else if (inputBatch != batch) {
            impl.lastError =
                "InferContext::Submit: all input tensors must have the same batch size";
            return ErrorCode::FAILURE;
        }
        inputBytes[i] = bytes;
    }
    if (batch < 1 || batch > static_cast<std::int64_t>(engine.maxBatchSize)) {
        impl.lastError = "InferContext::Submit: batch size " + std::to_string(batch) +
                         " is outside 1.." + std::to_string(engine.maxBatchSize);
        return ErrorCode::FAILURE;
    }
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (i >= engine.inputProfileRanges.size() ||
            engine.inputProfileRanges[i].empty()) {
            continue;
        }
        const std::vector<std::pair<std::int64_t, std::int64_t> >& ranges =
            engine.inputProfileRanges[i];
        if (ranges.size() != inputs[i].shape.size()) {
            return failJob("InferContext::Submit: engine profile metadata does not match "
                           "input '" + engine.inputSpecs[i].name + "' rank");
        }
        for (std::size_t d = 0; d < ranges.size(); ++d) {
            const std::int64_t dim = inputs[i].shape[d];
            if (dim < ranges[d].first || dim > ranges[d].second) {
                impl.lastError =
                    "InferContext::Submit: input tensor '" + engine.inputSpecs[i].name +
                    "' dimension " + std::to_string(d) + " value " + std::to_string(dim) +
                    " is outside the engine profile range [" +
                    std::to_string(ranges[d].first) + ", " +
                    std::to_string(ranges[d].second) + "]";
                return ErrorCode::FAILURE;
            }
        }
    }

    // A static output batch is known at Load time. Reject a request that cannot
    // fit it before touching the stream, completion event, or TRT input shapes.
    // Dynamic output dimensions are still checked after the backend resolves
    // their concrete shapes.
    for (std::size_t i = 0; i < engine.outputSpecs.size(); ++i) {
        if (i >= engine.outputStaticRanges.size()) {
            continue;
        }
        const std::vector<std::pair<std::int64_t, std::int64_t> >& ranges =
            engine.outputStaticRanges[i];
        if (ranges.empty()) {
            continue;
        }
        if (ranges.size() != engine.outputSpecs[i].shape.size()) {
            return failJob("InferContext::Submit: engine static output metadata does not "
                           "match output '" + engine.outputSpecs[i].name + "' rank");
        }
        const std::int64_t staticBatch = ranges[0].first;
        if (staticBatch > 0 && staticBatch != batch) {
            impl.lastError =
                "InferContext::Submit: output tensor '" + engine.outputSpecs[i].name +
                "' static batch " + std::to_string(staticBatch) +
                " does not match input batch size " + std::to_string(batch);
            return ErrorCode::FAILURE;
        }
    }

    // Resolve every mock output shape and validate the copy operands here,
    // before touching the context stream. A malformed request must not enqueue
    // a ready-event wait or otherwise disturb a previously completed job.
    std::vector<std::vector<std::int64_t> > mockOutputShapes;
    std::vector<std::size_t> mockOutputBytes;
    if (engine.backend == "mock") {
        mockOutputShapes.assign(engine.outputSpecs.size(),
                                std::vector<std::int64_t>());
        mockOutputBytes.assign(engine.outputSpecs.size(), 0);
        for (std::size_t i = 0; i < engine.outputSpecs.size(); ++i) {
            std::string error;
            if (!ResolveMockOutputSpec(engine.outputSpecs[i], batch,
                                       mockOutputShapes[i], mockOutputBytes[i], error)) {
                impl.lastError = "InferContext::Submit: " + error;
                return ErrorCode::FAILURE;
            }
            if (!engine.mockFillEnabled &&
                (inputs.size() != 1 || inputBytes[0] != mockOutputBytes[i])) {
                impl.lastError =
                    "InferContext::Submit: mock copy mode requires matching input/output bytes";
                return ErrorCode::FAILURE;
            }
        }
    }

    ScopedDeviceGuard guard(impl.deviceId);
    if (!guard.IsValid()) {
        return failJob("InferContext::Submit: failed to bind CUDA device " +
                       std::to_string(impl.deviceId));
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].readyEvent) {
            continue;
        }
        if (!impl.stream->WaitEvent(*inputs[i].readyEvent)) {
            return failJob("InferContext::Submit: failed to wait for input '" +
                           engine.inputSpecs[i].name + "' ready event");
        }
    }

    std::vector<std::shared_ptr<GpuBuffer>> newInputStaging;
    std::shared_ptr<GpuBuffer> newFillStaging;
    std::vector<GpuTensor> newOutputs;
    newOutputs.reserve(engine.outputSpecs.size());
    bool usedFillStaging = false;
    const auto retainOnFailure =
        [&impl, &inputs, &newInputStaging, &newFillStaging, &newOutputs]() {
        if (impl.retainFailedJobBuffers) {
            RetainJobBuffers(impl.failedJobBuffers, inputs, newInputStaging,
                             newFillStaging, newOutputs);
            impl.retainFailedJobBuffers = false;
        }
    };
    ScopeExit<decltype(retainOnFailure)> retainGuard(retainOnFailure);

    if (engine.backend == "mock") {
        std::size_t fillBytes = 0;
        if (engine.mockFillEnabled) {
            if (engine.outputSpecs.size() != 1) {
                return failJob("InferContext::Submit: mock fill supports exactly one output");
            }
            fillBytes = mockOutputBytes[0];
            if (!impl.fillStaging || !impl.fillStaging->IsValid() ||
                impl.fillStaging->SizeBytes() < fillBytes) {
                std::size_t stagingBytes = fillBytes;
                std::vector<std::int64_t> maxShape;
                std::size_t maxBytes = 0;
                std::string ignoredError;
                if (ResolveMockOutputSpec(engine.outputSpecs[0], engine.maxBatchSize,
                                          maxShape, maxBytes, ignoredError) &&
                    maxBytes > stagingBytes) {
                    stagingBytes = maxBytes;
                }
                std::shared_ptr<GpuBuffer> staging =
                    GpuBuffer::Allocate(stagingBytes, impl.deviceId,
                                        MemoryType::kPinnedHost);
                if (!staging || !staging->IsValid()) {
                    return failJob("InferContext::Submit: failed to allocate mock fill staging");
                }
                newFillStaging = staging;
            } else {
                newFillStaging = impl.fillStaging;
            }
            const std::size_t elementCount = fillBytes / sizeof(float);
            std::fill_n(static_cast<float*>(newFillStaging->Data()), elementCount,
                        engine.mockFillValue);
        }

        for (std::size_t i = 0; i < engine.outputSpecs.size(); ++i) {
            std::shared_ptr<GpuBuffer> buffer =
                impl.pool->Acquire(mockOutputBytes[i], MemoryType::kDevice);
            if (!buffer || !buffer->IsValid()) {
                return failJob("InferContext::Submit: failed to acquire an output buffer");
            }
            if (engine.mockFillEnabled) {
                if (!buffer->CopyFromHost(newFillStaging->Data(), mockOutputBytes[i],
                                          impl.stream.get())) {
                    return failJob("InferContext::Submit: mock fill copy enqueue failed");
                }
                usedFillStaging = true;
            } else {
                if (inputs.empty() ||
                    !CopyBytesAsync(*inputs[0].buffer, *buffer, mockOutputBytes[i],
                                    *impl.stream)) {
                    return failJob("InferContext::Submit: mock input-to-output copy failed");
                }
            }

            GpuTensor output;
            output.buffer = buffer;
            output.readyEvent = impl.completionEvent;
            output.shape = mockOutputShapes[i];
            output.dtype = engine.outputSpecs[i].dtype;
            output.name = engine.outputSpecs[i].name;
            if (!inputs.empty()) {
                output.frameId = inputs[0].frameId;
                output.streamId = inputs[0].streamId;
                output.stamp = inputs[0].stamp;
            }
            newOutputs.push_back(std::move(output));
        }
    } else {
        (void)inputBytes;
        (void)usedFillStaging;
#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
        nvinfer1::IExecutionContext* trtContext = impl.trtContext.get();
        if (trtContext == nullptr) {
            return failJob("InferContext::Submit: TensorRT execution context is unavailable");
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const TensorBindingSpec& spec = engine.inputSpecs[i];
            if (!HasDynamicDim(spec.shape)) {
                continue;
            }
            nvinfer1::Dims dims;
            if (!ToTrtDims(inputs[i].shape, dims) ||
                !trtContext->setInputShape(spec.name.c_str(), dims)) {
                return failJob("InferContext::Submit: TensorRT setInputShape failed for input '" +
                               spec.name + "'");
            }
        }

        std::vector<std::vector<std::int64_t> > outputShapes(engine.outputSpecs.size());
        std::vector<std::size_t> outputBytes(engine.outputSpecs.size(), 0);
        for (std::size_t i = 0; i < engine.outputSpecs.size(); ++i) {
            const TensorBindingSpec& spec = engine.outputSpecs[i];
            const nvinfer1::Dims dims = trtContext->getTensorShape(spec.name.c_str());
            std::string error;
            if (!ResolveTrtOutput(spec, dims, batch, outputShapes[i], error)) {
                return failJob("InferContext::Submit: " + error);
            }
            if (!ComputeShapeBytes(outputShapes[i], spec.dtype, outputBytes[i])) {
                return failJob("InferContext::Submit: output '" + spec.name +
                               "' has an invalid or overflowing concrete shape");
            }
        }

        newInputStaging.reserve(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            std::shared_ptr<GpuBuffer> staging;
            if (i < impl.inputStaging.size()) {
                staging = impl.inputStaging[i];
            }
            if (!staging || !staging->IsValid() ||
                staging->SizeBytes() < inputBytes[i]) {
                staging = impl.pool->Acquire(inputBytes[i], MemoryType::kDevice);
                if (!staging || !staging->IsValid()) {
                    return failJob("InferContext::Submit: failed to acquire input staging for '" +
                                   engine.inputSpecs[i].name + "'");
                }
            }
            newInputStaging.push_back(staging);
        }

        for (std::size_t i = 0; i < engine.outputSpecs.size(); ++i) {
            std::shared_ptr<GpuBuffer> buffer =
                impl.pool->Acquire(outputBytes[i], MemoryType::kDevice);
            if (!buffer || !buffer->IsValid()) {
                return failJob("InferContext::Submit: failed to acquire an output buffer");
            }
            GpuTensor output;
            output.buffer = buffer;
            output.readyEvent = impl.completionEvent;
            output.shape = outputShapes[i];
            output.dtype = engine.outputSpecs[i].dtype;
            output.name = engine.outputSpecs[i].name;
            if (!inputs.empty()) {
                output.frameId = inputs[0].frameId;
                output.streamId = inputs[0].streamId;
                output.stamp = inputs[0].stamp;
            }
            newOutputs.push_back(std::move(output));
        }

        // Input data is copied from the caller's tensor into context-owned
        // staging; the caller's buffer is never retained as TRT input storage.
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (!CopyBytesAsync(*inputs[i].buffer, *newInputStaging[i], inputBytes[i],
                                *impl.stream)) {
                return failJob("InferContext::Submit: input staging copy failed for '" +
                               engine.inputSpecs[i].name + "'");
            }
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (!trtContext->setTensorAddress(engine.inputSpecs[i].name.c_str(),
                                              newInputStaging[i]->Data())) {
                return failJob("InferContext::Submit: TensorRT setTensorAddress failed for input '" +
                               engine.inputSpecs[i].name + "'");
            }
        }
        for (std::size_t i = 0; i < engine.outputSpecs.size(); ++i) {
            if (!trtContext->setTensorAddress(engine.outputSpecs[i].name.c_str(),
                                              newOutputs[i].buffer->Data())) {
                return failJob("InferContext::Submit: TensorRT setTensorAddress failed for output '" +
                               engine.outputSpecs[i].name + "'");
            }
        }
        if (!trtContext->enqueueV3(static_cast<cudaStream_t>(impl.stream->NativeHandle()))) {
            return failJob("InferContext::Submit: TensorRT enqueueV3 failed");
        }
#else
        return failJob("InferContext::Submit: TensorRT backend is unavailable in this build");
#endif
    }

    // Re-record only after the previous job is known complete. All buffers used
    // by this job receive this same event pointer; the event object itself is
    // stable for the lifetime of the context (GetCompletionEvent()).
    if (!impl.completionEvent || !impl.completionEvent->Record(*impl.stream)) {
        return failJob("InferContext::Submit: failed to record the completion event");
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].buffer) {
            inputs[i].buffer->AttachCompletionEvent(impl.completionEvent);
        }
    }
    for (std::size_t i = 0; i < newInputStaging.size(); ++i) {
        newInputStaging[i]->AttachCompletionEvent(impl.completionEvent);
    }
    if (usedFillStaging && newFillStaging) {
        newFillStaging->AttachCompletionEvent(impl.completionEvent);
    }
    for (std::size_t i = 0; i < newOutputs.size(); ++i) {
        newOutputs[i].buffer->AttachCompletionEvent(impl.completionEvent);
    }

    if (newFillStaging) {
        impl.fillStaging = newFillStaging;
    }
    if (!newInputStaging.empty()) {
        impl.inputStaging = newInputStaging;
    }
    impl.outputs = newOutputs;
    impl.inFlight = true;
    impl.lastError.clear();
    outputs = newOutputs;
    return ErrorCode::SUCCESS;
}

bool InferContext::IsInFlight() const {
    if (!m_impl) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->inFlight;
}

GpuEventStatus InferContext::Status() const {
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
    const GpuEventStatus status = impl.completionEvent
        ? impl.completionEvent->QueryStatus()
        : GpuEventStatus::kError;
    if (status == GpuEventStatus::kPending) {
        return GpuEventStatus::kPending;
    }
    if (status == GpuEventStatus::kError) {
        impl.MarkFailed("InferContext::Status: completion event reported an error");
        return GpuEventStatus::kError;
    }
    impl.inFlight = false;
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

} // namespace gpu
} // namespace nexusflow

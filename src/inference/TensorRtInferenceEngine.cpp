#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/inference/TensorRtInferenceEngine.hpp>

#include <nexusflow/Logging.hpp>

#if NF_GPU_HAS_TENSORRT
#include <cuda_runtime.h>

#include <NvInfer.h>

#include <atomic>
#include <cassert>
#include <fstream>
#include <iterator>
#include <limits>
#include <utility>
#endif

namespace nexusflow {
namespace gpu {

#if NF_GPU_HAS_TENSORRT

namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        switch (severity) {
            case Severity::kINTERNAL_ERROR:
            case Severity::kERROR:
                LOG_ERROR("[TensorRT] {}", msg ? msg : "");
                break;
            case Severity::kWARNING:
                LOG_WARN("[TensorRT] {}", msg ? msg : "");
                break;
            case Severity::kINFO:
                LOG_INFO("[TensorRT] {}", msg ? msg : "");
                break;
            case Severity::kVERBOSE:
            default:
                break;
        }
    }
};

DataType FromTrtDataType(nvinfer1::DataType dt) {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT:
            return DataType::kFloat32;
        case nvinfer1::DataType::kHALF:
            return DataType::kFloat16;
        case nvinfer1::DataType::kINT32:
            return DataType::kInt32;
        case nvinfer1::DataType::kINT8:
            return DataType::kInt8;
        case nvinfer1::DataType::kUINT8:
            return DataType::kUInt8;
        default:
            return DataType::kUnknown;
    }
}

std::vector<std::int64_t> FromTrtDims(const nvinfer1::Dims& dims) {
    std::vector<std::int64_t> out;
    if (dims.nbDims <= 0) {
        return out;
    }
    out.reserve(static_cast<std::size_t>(dims.nbDims));
    for (int i = 0; i < dims.nbDims; ++i) {
        out.push_back(static_cast<std::int64_t>(dims.d[i]));
    }
    return out;
}

nvinfer1::Dims ToTrtDims(const std::vector<std::int64_t>& shape) {
    nvinfer1::Dims dims;
    const std::size_t clamped = shape.size() > static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS)
                                    ? static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS)
                                    : shape.size();
    dims.nbDims = static_cast<int>(clamped);
    for (int i = 0; i < dims.nbDims; ++i) {
        dims.d[i] = shape[static_cast<std::size_t>(i)];
    }
    return dims;
}

std::size_t VolumeBytes(const nvinfer1::Dims& dims, DataType dtype) {
    const std::size_t elemBytes = DataTypeSizeBytes(dtype);
    if (dims.nbDims <= 0 || elemBytes == 0) {
        return 0;
    }
    std::size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return 0;
        }
        const std::size_t dim = static_cast<std::size_t>(dims.d[i]);
        if (dim > std::numeric_limits<std::size_t>::max() / count) {
            return 0;
        }
        count *= dim;
    }
    if (count > std::numeric_limits<std::size_t>::max() / elemBytes) {
        return 0;
    }
    return count * elemBytes;
}

}  // namespace

struct TensorRtInferenceEngine::Impl {
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::unique_ptr<GpuMemoryPool> outputPool;
    std::shared_ptr<GpuBuffer> stagingInput;
    std::shared_ptr<GpuEvent> lastInferEvent;
    cudaStream_t lastInferStream = nullptr;
    std::atomic<bool> inferInProgress{false};

    int deviceId = 0;
    int maxBatchSize = 1;
    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
};

TensorRtInferenceEngine::TensorRtInferenceEngine() : m_impl(new Impl()) {}

TensorRtInferenceEngine::~TensorRtInferenceEngine() {
    Unload();
}

ErrorCode TensorRtInferenceEngine::Load(const InferenceEngineConfig& config) {
    Unload();

    if (config.modelPath.empty() || config.deviceId < 0 || config.maxBatchSize <= 0) {
        LOG_ERROR("TensorRtInferenceEngine::Load invalid config (modelPath='{}', deviceId={}, maxBatchSize={})",
                  config.modelPath,
                  config.deviceId,
                  config.maxBatchSize);
        return ErrorCode::FAILURE;
    }

    std::ifstream file(config.modelPath, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERROR("TensorRtInferenceEngine::Load failed to open engine file '{}'", config.modelPath);
        return ErrorCode::FAILED_TO_OPEN_FILE;
    }

    std::vector<char> engineBytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (engineBytes.empty()) {
        LOG_ERROR("TensorRtInferenceEngine::Load engine file '{}' is empty", config.modelPath);
        return ErrorCode::FAILURE;
    }

    ScopedDeviceGuard guard(config.deviceId);
    if (!guard.IsValid()) {
        return ErrorCode::FAILURE;
    }

    m_impl->deviceId = config.deviceId;
    m_impl->runtime.reset(nvinfer1::createInferRuntime(m_impl->logger));
    if (!m_impl->runtime) {
        LOG_ERROR("TensorRtInferenceEngine::Load createInferRuntime failed");
        return ErrorCode::FAILURE;
    }

    m_impl->engine.reset(m_impl->runtime->deserializeCudaEngine(engineBytes.data(), engineBytes.size()));
    if (!m_impl->engine) {
        LOG_ERROR("TensorRtInferenceEngine::Load deserializeCudaEngine failed for '{}'", config.modelPath);
        Unload();
        return ErrorCode::FAILURE;
    }

    m_impl->context.reset(m_impl->engine->createExecutionContext());
    if (!m_impl->context) {
        LOG_ERROR("TensorRtInferenceEngine::Load createExecutionContext failed");
        Unload();
        return ErrorCode::FAILURE;
    }

    const int32_t nbTensors = m_impl->engine->getNbIOTensors();
    for (int32_t i = 0; i < nbTensors; ++i) {
        const char* name = m_impl->engine->getIOTensorName(i);
        if (name == nullptr) {
            continue;
        }
        TensorBindingSpec spec;
        spec.name = name;
        spec.dtype = FromTrtDataType(m_impl->engine->getTensorDataType(name));
        spec.shape = FromTrtDims(m_impl->engine->getTensorShape(name));
        spec.isInput = (m_impl->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT);
        if (spec.isInput) {
            m_impl->inputSpecs.push_back(std::move(spec));
        } else {
            m_impl->outputSpecs.push_back(std::move(spec));
        }
    }

    const int32_t nbProfiles = m_impl->engine->getNbOptimizationProfiles();
    for (const auto& spec : m_impl->inputSpecs) {
        if (spec.shape.empty()) {
            continue;
        }
        if (spec.shape[0] > 0) {
            if (static_cast<std::int64_t>(config.maxBatchSize) > spec.shape[0]) {
                LOG_ERROR("TensorRtInferenceEngine::Load config.maxBatchSize ({}) exceeds static input '{}' batch ({})",
                          config.maxBatchSize,
                          spec.name,
                          spec.shape[0]);
                Unload();
                return ErrorCode::FAILURE;
            }
        } else if (spec.shape[0] == -1 && nbProfiles > 0) {
            const nvinfer1::Dims maxDims =
                m_impl->engine->getProfileShape(spec.name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
            if (maxDims.nbDims > 0 && maxDims.d[0] > 0 &&
                static_cast<std::int64_t>(config.maxBatchSize) > maxDims.d[0]) {
                LOG_ERROR(
                    "TensorRtInferenceEngine::Load config.maxBatchSize ({}) exceeds profile kMAX batch ({}) for '{}'",
                    config.maxBatchSize,
                    maxDims.d[0],
                    spec.name);
                Unload();
                return ErrorCode::FAILURE;
            }
        }
    }

    m_impl->maxBatchSize = config.maxBatchSize;
    m_impl->outputPool.reset(new GpuMemoryPool(config.deviceId));
    LOG_INFO("TensorRtInferenceEngine loaded '{}' ({} inputs, {} outputs, maxBatch={}, device={})",
             config.modelPath,
             m_impl->inputSpecs.size(),
             m_impl->outputSpecs.size(),
             m_impl->maxBatchSize,
             config.deviceId);
    return ErrorCode::SUCCESS;
}

void TensorRtInferenceEngine::Unload() {
    if (!m_impl) {
        return;
    }
    ScopedDeviceGuard guard(m_impl->deviceId);
    // Wait for any in-flight async work (both staged and 1-to-1) referencing
    // this engine's execution context / stagingInput before releasing GPU resources.
    bool syncOk = true;
    if (m_impl->lastInferEvent) {
        syncOk = m_impl->lastInferEvent->Synchronize();
    } else if (m_impl->lastInferStream != nullptr && guard.IsValid()) {
        syncOk = (cudaStreamSynchronize(m_impl->lastInferStream) == cudaSuccess);
    }
    if (!syncOk && guard.IsValid()) {
        const cudaError_t devErr = cudaDeviceSynchronize();
        if (devErr != cudaSuccess) {
            LOG_ERROR("TensorRtInferenceEngine::Unload: stream/event sync and cudaDeviceSynchronize() both failed: {}",
                      cudaGetErrorString(devErr));
        }
    }
    m_impl->context.reset();
    m_impl->engine.reset();
    m_impl->runtime.reset();
    m_impl->stagingInput.reset();
    m_impl->lastInferEvent.reset();
    m_impl->lastInferStream = nullptr;
    m_impl->outputPool.reset();
    m_impl->inputSpecs.clear();
    m_impl->outputSpecs.clear();
}

bool TensorRtInferenceEngine::IsLoaded() const {
    return m_impl && m_impl->context != nullptr && m_impl->engine != nullptr;
}

std::vector<TensorBindingSpec> TensorRtInferenceEngine::GetInputSpecs() const {
    return m_impl ? m_impl->inputSpecs : std::vector<TensorBindingSpec>();
}

std::vector<TensorBindingSpec> TensorRtInferenceEngine::GetOutputSpecs() const {
    return m_impl ? m_impl->outputSpecs : std::vector<TensorBindingSpec>();
}

ErrorCode TensorRtInferenceEngine::InferAsync(const std::vector<GpuTensor>& inputs,
                                              std::vector<GpuTensor>& outputs,
                                              GpuStream& stream) {
    if (!IsLoaded()) {
        LOG_ERROR("TensorRtInferenceEngine::InferAsync called before Load()");
        return ErrorCode::FAILURE;
    }
    if (inputs.empty() || m_impl->inputSpecs.empty()) {
        LOG_ERROR("TensorRtInferenceEngine::InferAsync empty inputs");
        return ErrorCode::FAILURE;
    }

    ScopedDeviceGuard guard(m_impl->deviceId);
    if (!guard.IsValid()) {
        return ErrorCode::FAILURE;
    }

    // Enforce single-caller serialized execution contract on this engine's
    // IExecutionContext and shared stagingInput buffer.
    bool expected = false;
    if (!m_impl->inferInProgress.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        assert(false && "TensorRtInferenceEngine::InferAsync does not support concurrent calls on one instance");
        LOG_ERROR("TensorRtInferenceEngine::InferAsync concurrent call rejected on single execution context");
        return ErrorCode::FAILURE;
    }
    struct InferActiveGuard {
        std::atomic<bool>& flag;
        ~InferActiveGuard() { flag.store(false, std::memory_order_release); }
    } activeGuard{m_impl->inferInProgress};

    // Bind input tensor(s). Supports:
    // - 1-to-1 binding when inputs.size() == inputSpecs.size()
    // - Single-input batched mode when inputSpecs.size() == 1 and inputs.size() > 1:
    //   packs per-frame tensors contiguously into a dedicated stream-safe staging buffer.
    cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
    // Cross-stream serialization for the shared IExecutionContext & stagingInput:
    // if the previous InferAsync (staged OR 1-to-1) ran on a different CUDA stream,
    // wait its completion event before touching context bindings or staging memory.
    if (m_impl->lastInferEvent && m_impl->lastInferStream != nullptr && m_impl->lastInferStream != rawStream) {
        if (!stream.WaitEvent(*m_impl->lastInferEvent)) {
            LOG_ERROR("TensorRtInferenceEngine failed to wait previous inference event on switched stream");
            return ErrorCode::FAILURE;
        }
    }

    // Guard that ensures any async GPU work submitted to this engine (staged
    // cudaMemcpyAsync or enqueueV3) is tracked via `lastInferEvent` (or
    // synchronized on error) even if a subsequent step fails.
    struct InferCompletionGuard {
        Impl* impl = nullptr;
        GpuStream* stream = nullptr;
        cudaStream_t rawStream = nullptr;
        bool active = false;
        ~InferCompletionGuard() {
            if (!active || !impl || !stream) {
                return;
            }
            if (!impl->lastInferEvent) {
                impl->lastInferEvent = GpuEvent::Create(impl->deviceId, false);
            }
            if (!impl->lastInferEvent || !impl->lastInferEvent->Record(*stream)) {
                const cudaError_t syncErr = cudaStreamSynchronize(rawStream);
                if (syncErr != cudaSuccess) {
                    LOG_ERROR(
                        "TensorRtInferenceEngine::InferCompletionGuard: cudaStreamSynchronize failed ({}); falling "
                        "back to cudaDeviceSynchronize",
                        cudaGetErrorString(syncErr));
                    const cudaError_t devErr = cudaDeviceSynchronize();
                    if (devErr != cudaSuccess) {
                        LOG_ERROR("TensorRtInferenceEngine::InferCompletionGuard: cudaDeviceSynchronize failed: {}",
                                  cudaGetErrorString(devErr));
                    }
                }
                impl->lastInferEvent.reset();
                impl->lastInferStream = nullptr;
                return;
            }
            impl->lastInferStream = rawStream;
        }
    } inferGuard{m_impl.get(), &stream, rawStream, false};

    if (m_impl->inputSpecs.size() == 1 && inputs.size() > 1) {
        const auto& spec = m_impl->inputSpecs[0];
        if (m_impl->maxBatchSize > 0 && inputs.size() > static_cast<std::size_t>(m_impl->maxBatchSize)) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync batch size {} exceeds configured maxBatchSize {}",
                      inputs.size(),
                      m_impl->maxBatchSize);
            return ErrorCode::FAILURE;
        }
        if (!inputs[0].IsValid()) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync input 0 is invalid");
            return ErrorCode::FAILURE;
        }
        if (inputs[0].buffer->Type() != MemoryType::kDevice) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync input 0 must reside in device memory");
            return ErrorCode::FAILURE;
        }
        if (inputs[0].shape.empty()) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync input 0 has empty shape in batched mode");
            return ErrorCode::FAILURE;
        }
        if (spec.dtype != DataType::kUnknown && inputs[0].dtype != spec.dtype) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync input 0 dtype mismatch with engine spec '{}'", spec.name);
            return ErrorCode::FAILURE;
        }
        // Derive the per-item copy size from the declared shape/dtype so that
        // oversized buffers or mismatched shapes cannot silently corrupt the batch.
        const std::size_t perItemBytes = inputs[0].ExpectedBytes();
        if (perItemBytes == 0) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync input 0 has unresolved shape or dtype");
            return ErrorCode::FAILURE;
        }
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (!inputs[i].IsValid()) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} is invalid", i);
                return ErrorCode::FAILURE;
            }
            if (inputs[i].buffer->Type() != MemoryType::kDevice) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} must reside in device memory", i);
                return ErrorCode::FAILURE;
            }
            if (spec.dtype != DataType::kUnknown && inputs[i].dtype != spec.dtype) {
                LOG_ERROR(
                    "TensorRtInferenceEngine::InferAsync input {} dtype mismatch with engine spec '{}'", i, spec.name);
                return ErrorCode::FAILURE;
            }
            // Every packed item must describe exactly one frame; the batch
            // dimension is provided by the packer, not by the caller's shape.
            if (inputs[i].shape.empty() || inputs[i].shape[0] != 1) {
                LOG_ERROR(
                    "TensorRtInferenceEngine::InferAsync input {} batch dim invalid: "
                    "batched mode requires single-frame inputs (shape[0] == 1)",
                    i);
                return ErrorCode::FAILURE;
            }
            if (inputs[i].shape != inputs[0].shape) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} shape mismatch with input 0", i);
                return ErrorCode::FAILURE;
            }
            if (inputs[i].ExpectedBytes() != perItemBytes) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} expected bytes {} mismatch item bytes {}",
                          i,
                          inputs[i].ExpectedBytes(),
                          perItemBytes);
                return ErrorCode::FAILURE;
            }
            if (inputs[i].buffer->SizeBytes() < perItemBytes) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} buffer size {} smaller than required {}",
                          i,
                          inputs[i].buffer->SizeBytes(),
                          perItemBytes);
                return ErrorCode::FAILURE;
            }
        }

        if (inputs.size() > std::numeric_limits<std::size_t>::max() / perItemBytes) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync batched input byte size overflow");
            return ErrorCode::FAILURE;
        }
        const std::size_t totalBytes = perItemBytes * inputs.size();

        // Validate shape with TensorRT before allocating staging memory or
        // launching async copies so rejected batches leave device state intact.
        std::vector<std::int64_t> batchShape = inputs[0].shape;
        batchShape[0] = static_cast<std::int64_t>(inputs.size());
        if (!m_impl->context->setInputShape(spec.name.c_str(), ToTrtDims(batchShape))) {
            LOG_ERROR("TensorRtInferenceEngine setInputShape failed for '{}'", spec.name);
            return ErrorCode::FAILURE;
        }

        if (!m_impl->stagingInput || m_impl->stagingInput->SizeBytes() < totalBytes) {
            if (m_impl->stagingInput) {
                // Ensure any previous async operations referencing the old
                // staging buffer have completed before freeing it.
                if (m_impl->lastInferEvent) {
                    if (!m_impl->lastInferEvent->Synchronize()) {
                        LOG_ERROR("TensorRtInferenceEngine inference event sync before staging realloc failed");
                        return ErrorCode::FAILURE;
                    }
                } else {
                    cudaError_t syncErr = cudaStreamSynchronize(rawStream);
                    if (syncErr != cudaSuccess) {
                        LOG_ERROR("TensorRtInferenceEngine stream sync before staging realloc failed: {}",
                                  cudaGetErrorString(syncErr));
                        return ErrorCode::FAILURE;
                    }
                }
            }
            auto newStaging = GpuBuffer::Allocate(totalBytes, m_impl->deviceId, MemoryType::kDevice);
            if (!newStaging) {
                return ErrorCode::FAILURE;
            }
            m_impl->stagingInput = std::move(newStaging);
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            char* dstPtr = static_cast<char*>(m_impl->stagingInput->Data()) + i * perItemBytes;
            cudaError_t err =
                cudaMemcpyAsync(dstPtr, inputs[i].buffer->Data(), perItemBytes, cudaMemcpyDeviceToDevice, rawStream);
            if (err != cudaSuccess) {
                LOG_ERROR("TensorRtInferenceEngine pack input failed: {}", cudaGetErrorString(err));
                return ErrorCode::FAILURE;
            }
            inferGuard.active = true;
        }
        if (!m_impl->context->setTensorAddress(spec.name.c_str(), m_impl->stagingInput->Data())) {
            LOG_ERROR("TensorRtInferenceEngine setTensorAddress failed for '{}'", spec.name);
            return ErrorCode::FAILURE;
        }
    } else {
        if (inputs.size() != m_impl->inputSpecs.size()) {
            LOG_ERROR(
                "TensorRtInferenceEngine expected {} input tensors, got {}", m_impl->inputSpecs.size(), inputs.size());
            return ErrorCode::FAILURE;
        }
        // Validate every input before touching context bindings so rejected
        // inputs leave the execution context and output vector untouched.
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& spec = m_impl->inputSpecs[i];
            if (!inputs[i].IsValid()) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} is invalid", i);
                return ErrorCode::FAILURE;
            }
            if (inputs[i].buffer->Type() != MemoryType::kDevice) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} must reside in device memory", i);
                return ErrorCode::FAILURE;
            }
            // dtype agreement is shape-independent, so enforce it even when the
            // caller omits the shape.
            if (spec.dtype != DataType::kUnknown && inputs[i].dtype != spec.dtype) {
                LOG_ERROR(
                    "TensorRtInferenceEngine::InferAsync input {} dtype mismatch with engine spec '{}'", i, spec.name);
                return ErrorCode::FAILURE;
            }
            if (!inputs[i].shape.empty()) {
                if (m_impl->maxBatchSize > 0 && !spec.shape.empty() && spec.shape[0] == -1 &&
                    inputs[i].shape[0] > static_cast<std::int64_t>(m_impl->maxBatchSize)) {
                    LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} batch dim {} exceeds maxBatchSize {}",
                              i,
                              inputs[i].shape[0],
                              m_impl->maxBatchSize);
                    return ErrorCode::FAILURE;
                }
                const std::size_t expectedBytes = inputs[i].ExpectedBytes();
                if (expectedBytes == 0) {
                    LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} has unresolved shape or dtype", i);
                    return ErrorCode::FAILURE;
                }
                if (inputs[i].buffer->SizeBytes() < expectedBytes) {
                    LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} buffer size {} smaller than expected {}",
                              i,
                              inputs[i].buffer->SizeBytes(),
                              expectedBytes);
                    return ErrorCode::FAILURE;
                }
            } else {
                const nvinfer1::Dims ctxDims = m_impl->context->getTensorShape(spec.name.c_str());
                const std::size_t requiredBytes = VolumeBytes(ctxDims, spec.dtype);
                if (requiredBytes == 0) {
                    LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} has empty shape and unresolved engine dims",
                              i);
                    return ErrorCode::FAILURE;
                }
                if (inputs[i].buffer->SizeBytes() < requiredBytes) {
                    LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} buffer size {} smaller than required {}",
                              i,
                              inputs[i].buffer->SizeBytes(),
                              requiredBytes);
                    return ErrorCode::FAILURE;
                }
            }
        }
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& spec = m_impl->inputSpecs[i];
            if (!inputs[i].shape.empty()) {
                if (!m_impl->context->setInputShape(spec.name.c_str(), ToTrtDims(inputs[i].shape))) {
                    LOG_ERROR("TensorRtInferenceEngine setInputShape failed for '{}'", spec.name);
                    return ErrorCode::FAILURE;
                }
            }
            if (!m_impl->context->setTensorAddress(spec.name.c_str(), const_cast<void*>(inputs[i].buffer->Data()))) {
                LOG_ERROR("TensorRtInferenceEngine setTensorAddress failed for '{}'", spec.name);
                return ErrorCode::FAILURE;
            }
        }
    }

    // Allocate and bind output tensors into a local vector so failures never
    // clobber the caller's `outputs`.
    std::vector<GpuTensor> localOutputs;
    localOutputs.reserve(m_impl->outputSpecs.size());
    for (std::size_t i = 0; i < m_impl->outputSpecs.size(); ++i) {
        const auto& spec = m_impl->outputSpecs[i];
        nvinfer1::Dims outDims = m_impl->context->getTensorShape(spec.name.c_str());
        const std::size_t outBytes = VolumeBytes(outDims, spec.dtype);
        if (outBytes == 0) {
            LOG_ERROR("TensorRtInferenceEngine unresolved output shape for '{}'", spec.name);
            return ErrorCode::FAILURE;
        }

        GpuTensor outTensor;
        outTensor.name = spec.name;
        outTensor.dtype = spec.dtype;
        outTensor.shape = FromTrtDims(outDims);
        outTensor.frameId = inputs[0].frameId;
        outTensor.streamId = inputs[0].streamId;
        outTensor.buffer = m_impl->outputPool->Acquire(outBytes, MemoryType::kDevice);
        if (!outTensor.buffer) {
            return ErrorCode::FAILURE;
        }
        if (!m_impl->context->setTensorAddress(spec.name.c_str(), outTensor.buffer->Data())) {
            LOG_ERROR("TensorRtInferenceEngine setTensorAddress failed for output '{}'", spec.name);
            return ErrorCode::FAILURE;
        }
        localOutputs.push_back(std::move(outTensor));
    }

    if (!m_impl->context->enqueueV3(rawStream)) {
        LOG_ERROR("TensorRtInferenceEngine enqueueV3 failed");
        return ErrorCode::FAILURE;
    }

    // Track completion for BOTH staged and 1-to-1 async enqueueV3 calls so
    // subsequent cross-stream calls and Unload() never race with in-flight GPU work.
    inferGuard.active = true;
    if (!m_impl->lastInferEvent) {
        m_impl->lastInferEvent = GpuEvent::Create(m_impl->deviceId, false);
    }
    if (!m_impl->lastInferEvent || !m_impl->lastInferEvent->Record(stream)) {
        LOG_ERROR("TensorRtInferenceEngine failed to record inference completion event; synchronizing stream");
        const cudaError_t syncErr = cudaStreamSynchronize(rawStream);
        if (syncErr != cudaSuccess) {
            LOG_ERROR(
                "TensorRtInferenceEngine: cudaStreamSynchronize fallback failed ({}); trying cudaDeviceSynchronize",
                cudaGetErrorString(syncErr));
            const cudaError_t devErr = cudaDeviceSynchronize();
            if (devErr != cudaSuccess) {
                LOG_ERROR("TensorRtInferenceEngine: cudaDeviceSynchronize failed: {}", cudaGetErrorString(devErr));
            }
        }
        m_impl->lastInferEvent.reset();
        m_impl->lastInferStream = nullptr;
        inferGuard.active = false;
        return ErrorCode::FAILURE;
    }
    m_impl->lastInferStream = rawStream;
    inferGuard.active = false;

    outputs = std::move(localOutputs);
    return ErrorCode::SUCCESS;
}

#else  // !NF_GPU_HAS_TENSORRT

struct TensorRtInferenceEngine::Impl {};

TensorRtInferenceEngine::TensorRtInferenceEngine() : m_impl(new Impl()) {}
TensorRtInferenceEngine::~TensorRtInferenceEngine() = default;

ErrorCode TensorRtInferenceEngine::Load(const InferenceEngineConfig& /*config*/) {
    LOG_ERROR("TensorRtInferenceEngine is not enabled in this build (reconfigure with -DNF_GPU_ENABLE_TENSORRT=ON)");
    return ErrorCode::FAILURE;
}

void TensorRtInferenceEngine::Unload() {}
bool TensorRtInferenceEngine::IsLoaded() const {
    return false;
}
std::vector<TensorBindingSpec> TensorRtInferenceEngine::GetInputSpecs() const {
    return {};
}
std::vector<TensorBindingSpec> TensorRtInferenceEngine::GetOutputSpecs() const {
    return {};
}

ErrorCode TensorRtInferenceEngine::InferAsync(const std::vector<GpuTensor>& /*inputs*/,
                                              std::vector<GpuTensor>& /*outputs*/,
                                              GpuStream& /*stream*/) {
    return ErrorCode::FAILURE;
}

#endif

}  // namespace gpu
}  // namespace nexusflow

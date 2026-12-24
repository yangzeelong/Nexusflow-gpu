#include <nexusflow_gpu/inference/TensorRtInferenceEngine.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>

#if NF_GPU_HAS_TENSORRT
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <fstream>
#include <iterator>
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
    const std::size_t clamped =
        shape.size() > static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS)
            ? static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS)
            : shape.size();
    dims.nbDims = static_cast<int>(clamped);
    for (int i = 0; i < dims.nbDims; ++i) {
        dims.d[i] = shape[static_cast<std::size_t>(i)];
    }
    return dims;
}

std::size_t VolumeBytes(const nvinfer1::Dims& dims, DataType dtype) {
    if (dims.nbDims <= 0) {
        return 0;
    }
    std::size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return 0;
        }
        count *= static_cast<std::size_t>(dims.d[i]);
    }
    return count * DataTypeSizeBytes(dtype);
}

} // namespace

struct TensorRtInferenceEngine::Impl {
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    std::unique_ptr<GpuMemoryPool> outputPool;
    std::shared_ptr<GpuBuffer> stagingInput;

    int deviceId = 0;
    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
};

TensorRtInferenceEngine::TensorRtInferenceEngine() : m_impl(new Impl()) {}

TensorRtInferenceEngine::~TensorRtInferenceEngine() {
    Unload();
}

ErrorCode TensorRtInferenceEngine::Load(const InferenceEngineConfig& config) {
    Unload();

    if (config.modelPath.empty() || config.deviceId < 0) {
        LOG_ERROR("TensorRtInferenceEngine::Load invalid config (modelPath='{}', deviceId={})",
                  config.modelPath, config.deviceId);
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

    m_impl->outputPool.reset(new GpuMemoryPool(config.deviceId));
    LOG_INFO("TensorRtInferenceEngine loaded '{}' ({} inputs, {} outputs, device={})",
             config.modelPath, m_impl->inputSpecs.size(), m_impl->outputSpecs.size(), config.deviceId);
    return ErrorCode::SUCCESS;
}

void TensorRtInferenceEngine::Unload() {
    if (!m_impl) {
        return;
    }
    ScopedDeviceGuard guard(m_impl->deviceId);
    m_impl->context.reset();
    m_impl->engine.reset();
    m_impl->runtime.reset();
    m_impl->stagingInput.reset();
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

    // Bind input tensor(s). Supports:
    // - 1-to-1 binding when inputs.size() == inputSpecs.size()
    // - Single-input batched mode when inputSpecs.size() == 1 and inputs.size() > 1:
    //   packs per-frame tensors contiguously into a dedicated stream-safe staging buffer.
    if (m_impl->inputSpecs.size() == 1 && inputs.size() > 1) {
        const auto& spec = m_impl->inputSpecs[0];
        if (!inputs[0].IsValid()) {
            LOG_ERROR("TensorRtInferenceEngine::InferAsync input 0 is invalid");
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
            if (spec.dtype != DataType::kUnknown && inputs[i].dtype != spec.dtype) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} dtype mismatch with engine spec '{}'",
                          i, spec.name);
                return ErrorCode::FAILURE;
            }
            // Every packed item must describe exactly one frame; the batch
            // dimension is provided by the packer, not by the caller's shape.
            if (!inputs[i].shape.empty() && inputs[i].shape[0] != 1) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} batch dim {} invalid: "
                          "batched mode requires single-frame inputs (shape[0] == 1)",
                          i, inputs[i].shape[0]);
                return ErrorCode::FAILURE;
            }
            if (inputs[i].ExpectedBytes() != perItemBytes) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} expected bytes {} mismatch item bytes {}",
                          i, inputs[i].ExpectedBytes(), perItemBytes);
                return ErrorCode::FAILURE;
            }
            if (inputs[i].buffer->SizeBytes() < perItemBytes) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} buffer size {} smaller than required {}",
                          i, inputs[i].buffer->SizeBytes(), perItemBytes);
                return ErrorCode::FAILURE;
            }
        }

        const std::size_t totalBytes = perItemBytes * inputs.size();
        if (!m_impl->stagingInput || m_impl->stagingInput->SizeBytes() < totalBytes) {
            m_impl->stagingInput = GpuBuffer::Allocate(totalBytes, m_impl->deviceId, MemoryType::kDevice);
            if (!m_impl->stagingInput) {
                return ErrorCode::FAILURE;
            }
        }
        cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            char* dstPtr = static_cast<char*>(m_impl->stagingInput->Data()) + i * perItemBytes;
            cudaError_t err = cudaMemcpyAsync(dstPtr, inputs[i].buffer->Data(), perItemBytes,
                                              cudaMemcpyDeviceToDevice, rawStream);
            if (err != cudaSuccess) {
                LOG_ERROR("TensorRtInferenceEngine pack input failed: {}", cudaGetErrorString(err));
                return ErrorCode::FAILURE;
            }
        }

        std::vector<std::int64_t> batchShape = inputs[0].shape;
        batchShape[0] = static_cast<std::int64_t>(inputs.size());
        if (!m_impl->context->setInputShape(spec.name.c_str(), ToTrtDims(batchShape))) {
            LOG_ERROR("TensorRtInferenceEngine setInputShape failed for '{}'", spec.name);
            return ErrorCode::FAILURE;
        }
        if (!m_impl->context->setTensorAddress(spec.name.c_str(), m_impl->stagingInput->Data())) {
            LOG_ERROR("TensorRtInferenceEngine setTensorAddress failed for '{}'", spec.name);
            return ErrorCode::FAILURE;
        }
    } else {
        if (inputs.size() != m_impl->inputSpecs.size()) {
            LOG_ERROR("TensorRtInferenceEngine expected {} input tensors, got {}",
                      m_impl->inputSpecs.size(), inputs.size());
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
            // dtype agreement is shape-independent, so enforce it even when the
            // caller omits the shape (dynamic engine dims cannot be resolved
            // here, hence no expected byte count is inferred in that case).
            if (spec.dtype != DataType::kUnknown && inputs[i].dtype != spec.dtype) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} dtype mismatch with engine spec '{}'",
                          i, spec.name);
                return ErrorCode::FAILURE;
            }
            if (!inputs[i].shape.empty()) {
                const std::size_t expectedBytes = inputs[i].ExpectedBytes();
                if (expectedBytes == 0) {
                    LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} has unresolved shape or dtype", i);
                    return ErrorCode::FAILURE;
                }
                if (inputs[i].buffer->SizeBytes() < expectedBytes) {
                    LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} buffer size {} smaller than expected {}",
                              i, inputs[i].buffer->SizeBytes(), expectedBytes);
                    return ErrorCode::FAILURE;
                }
            } else if (inputs[i].buffer->SizeBytes() == 0) {
                LOG_ERROR("TensorRtInferenceEngine::InferAsync input {} has empty shape and empty buffer", i);
                return ErrorCode::FAILURE;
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
            if (!m_impl->context->setTensorAddress(spec.name.c_str(),
                                                   const_cast<void*>(inputs[i].buffer->Data()))) {
                LOG_ERROR("TensorRtInferenceEngine setTensorAddress failed for '{}'", spec.name);
                return ErrorCode::FAILURE;
            }
        }
    }

    // Allocate and bind output tensors.
    outputs.clear();
    outputs.reserve(m_impl->outputSpecs.size());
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
        outputs.push_back(std::move(outTensor));
    }

    cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
    if (!m_impl->context->enqueueV3(rawStream)) {
        LOG_ERROR("TensorRtInferenceEngine enqueueV3 failed");
        return ErrorCode::FAILURE;
    }

    return ErrorCode::SUCCESS;
}

#else // !NF_GPU_HAS_TENSORRT

struct TensorRtInferenceEngine::Impl {};

TensorRtInferenceEngine::TensorRtInferenceEngine() : m_impl(new Impl()) {}
TensorRtInferenceEngine::~TensorRtInferenceEngine() = default;

ErrorCode TensorRtInferenceEngine::Load(const InferenceEngineConfig& /*config*/) {
    LOG_ERROR("TensorRtInferenceEngine is not enabled in this build (reconfigure with -DNF_GPU_ENABLE_TENSORRT=ON)");
    return ErrorCode::FAILURE;
}

void TensorRtInferenceEngine::Unload() {}
bool TensorRtInferenceEngine::IsLoaded() const { return false; }
std::vector<TensorBindingSpec> TensorRtInferenceEngine::GetInputSpecs() const { return {}; }
std::vector<TensorBindingSpec> TensorRtInferenceEngine::GetOutputSpecs() const { return {}; }

ErrorCode TensorRtInferenceEngine::InferAsync(const std::vector<GpuTensor>& /*inputs*/,
                                              std::vector<GpuTensor>& /*outputs*/,
                                              GpuStream& /*stream*/) {
    return ErrorCode::FAILURE;
}

#endif

} // namespace gpu
} // namespace nexusflow

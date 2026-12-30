#include "inference/backends/TensorRtModelBackend.hpp"

#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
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

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

namespace {

class TrtBackendLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (msg == nullptr) {
            return;
        }
        if (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR || severity == Severity::kWARNING) {
            std::fprintf(stderr, "[NexusFlowGPU][TRT] %s\n", msg);
        }
    }
};

TrtBackendLogger& GetTrtBackendLogger() {
    static TrtBackendLogger logger;
    return logger;
}

bool FromTrtDataType(nvinfer1::DataType trtType, DataType& dtype) {
    switch (trtType) {
        case nvinfer1::DataType::kFLOAT:
            dtype = DataType::kFloat32;
            return true;
        case nvinfer1::DataType::kHALF:
            dtype = DataType::kFloat16;
            return true;
        case nvinfer1::DataType::kINT8:
            dtype = DataType::kInt8;
            return true;
        case nvinfer1::DataType::kINT32:
            dtype = DataType::kInt32;
            return true;
        case nvinfer1::DataType::kUINT8:
            dtype = DataType::kUInt8;
            return true;
        default:
            return false;
    }
}

bool FromTrtDims(const nvinfer1::Dims& dims, std::vector<std::int64_t>& shape) {
    shape.clear();
    if (dims.nbDims <= 0) {
        return false;
    }
    for (int32_t i = 0; i < dims.nbDims; ++i) {
        shape.push_back(static_cast<std::int64_t>(dims.d[i]));
    }
    return true;
}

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

bool ValidateTrtBindingShape(const std::vector<std::int64_t>& shape) {
    if (shape.empty()) {
        return false;
    }
    if (shape.size() > static_cast<std::size_t>(nvinfer1::Dims::MAX_DIMS)) {
        return false;
    }
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == -1) {
            continue;
        }
        if (shape[i] <= 0) {
            return false;
        }
    }
    return true;
}

bool HasDynamicDim(const std::vector<std::int64_t>& shape) {
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == -1) {
            return true;
        }
    }
    return false;
}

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

bool CopyDeviceBytesAsync(const GpuBuffer& source, GpuBuffer& destination, std::size_t bytes, const GpuStream& stream) {
    if (bytes == 0 || source.SizeBytes() < bytes || destination.SizeBytes() < bytes) {
        return false;
    }
    const cudaError_t err = cudaMemcpyAsync(destination.Data(),
                                            source.Data(),
                                            bytes,
                                            cudaMemcpyDeviceToDevice,
                                            static_cast<cudaStream_t>(stream.NativeHandle()));
    return err == cudaSuccess;
}

bool ResolveTrtOutput(const TensorBindingSpec& spec,
                      const nvinfer1::Dims& dims,
                      std::int64_t batch,
                      std::vector<std::int64_t>& shape,
                      std::string& error) {
    if (dims.nbDims <= 0 || static_cast<std::size_t>(dims.nbDims) != spec.shape.size()) {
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

}  // namespace

struct TensorRtModelBackend::SharedState {
    int deviceId = 0;
    int maxBatchSize = 0;
    bool hasDynamicInput = false;
    int nbProfiles = 1;
    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;

    std::mutex profileMutex;
    std::vector<int> freeProfiles;

    ~SharedState() {
        ScopedDeviceGuard guard(deviceId);
        engine.reset();
        runtime.reset();
    }

    bool AcquireProfile(int& profileIndex) {
        std::lock_guard<std::mutex> lock(profileMutex);
        if (freeProfiles.empty()) {
            return false;
        }
        std::vector<int>::iterator minIt = std::min_element(freeProfiles.begin(), freeProfiles.end());
        profileIndex = *minIt;
        freeProfiles.erase(minIt);
        return true;
    }

    void ReleaseProfile(int profileIndex) {
        std::lock_guard<std::mutex> lock(profileMutex);
        freeProfiles.push_back(profileIndex);
    }
};

class TensorRtModelBackend::ContextBackend : public IInferContextBackend {
public:
    ContextBackend(std::shared_ptr<TensorRtModelBackend::SharedState> state,
                   std::unique_ptr<nvinfer1::IExecutionContext> execContext,
                   int boundProfileIndex)
        : m_state(std::move(state)), m_execContext(std::move(execContext)), m_profileIndex(boundProfileIndex) {}

    ~ContextBackend() override {
        if (m_state) {
            ScopedDeviceGuard guard(m_state->deviceId);
            m_failedStaging.clear();
            m_inputStaging.clear();
            // Destroy TensorRT IExecutionContext BEFORE releasing the profile
            // lease or the shared ICudaEngine.
            m_execContext.reset();
            if (m_profileIndex >= 0) {
                m_state->ReleaseProfile(m_profileIndex);
                m_profileIndex = -1;
            }
        } else {
            m_failedStaging.clear();
            m_inputStaging.clear();
            m_execContext.reset();
        }
    }

    InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                           std::vector<GpuTensor>& outputs,
                           GpuStream& stream,
                           GpuMemoryPool& pool,
                           const std::shared_ptr<GpuEvent>& completionEvent,
                           std::string* error) override {
        const auto setError = [error](const std::string& msg) {
            if (error != nullptr) {
                *error = msg;
            }
        };

        if (!m_state || !m_execContext) {
            setError("TensorRT execution context is unavailable");
            return InferStatus::kExecutionError;
        }
        if (inputs.size() != m_state->inputSpecs.size()) {
            setError("expected " + std::to_string(m_state->inputSpecs.size()) + " input tensor(s), got " +
                     std::to_string(inputs.size()));
            return InferStatus::kInvalidInput;
        }

        // Validate against this context's bound optimization profile BEFORE
        // touching the stream, TensorRT shapes, or output tensors.
        std::int64_t batch = 0;
        std::vector<std::size_t> inputBytes(inputs.size(), 0);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const TensorBindingSpec& spec = m_state->inputSpecs[i];
            if (inputs[i].shape.size() != spec.shape.size() || inputs[i].shape.empty()) {
                setError("input tensor '" + spec.name + "' has an invalid shape");
                return InferStatus::kInvalidInput;
            }
            if (!ComputeShapeBytes(inputs[i].shape, inputs[i].dtype, inputBytes[i])) {
                setError("input tensor '" + spec.name + "' has an invalid or overflowing shape");
                return InferStatus::kInvalidInput;
            }
            if (m_profileIndex >= 0 && static_cast<std::size_t>(m_profileIndex) < spec.profileRanges.size()) {
                const TensorProfileRange& range = spec.profileRanges[static_cast<std::size_t>(m_profileIndex)];
                if (range.minShape.size() != inputs[i].shape.size() ||
                    range.maxShape.size() != inputs[i].shape.size()) {
                    setError("engine profile metadata does not match input '" + spec.name + "' rank");
                    return InferStatus::kExecutionError;
                }
                for (std::size_t d = 0; d < range.minShape.size(); ++d) {
                    const std::int64_t dim = inputs[i].shape[d];
                    if (dim < range.minShape[d] || dim > range.maxShape[d]) {
                        setError("input tensor '" + spec.name + "' dimension " + std::to_string(d) + " value " +
                                 std::to_string(dim) + " is outside optimization profile " +
                                 std::to_string(m_profileIndex) + " profile range [" +
                                 std::to_string(range.minShape[d]) + ", " + std::to_string(range.maxShape[d]) + "]");
                        return InferStatus::kInvalidInput;
                    }
                }
            }
            if (i == 0) {
                batch = inputs[i].shape[0];
            } else if (inputs[i].shape[0] != batch) {
                setError("all input tensors must have the same batch size");
                return InferStatus::kInvalidInput;
            }
        }

        ScopedDeviceGuard guard(m_state->deviceId);
        if (!guard.IsValid()) {
            setError("failed to bind CUDA device " + std::to_string(m_state->deviceId));
            return InferStatus::kExecutionError;
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const TensorBindingSpec& spec = m_state->inputSpecs[i];
            if (!HasDynamicDim(spec.shape)) {
                continue;
            }
            nvinfer1::Dims dims;
            if (!ToTrtDims(inputs[i].shape, dims) || !m_execContext->setInputShape(spec.name.c_str(), dims)) {
                setError("TensorRT setInputShape failed for input '" + spec.name + "'");
                return InferStatus::kExecutionError;
            }
        }

        std::vector<std::vector<std::int64_t>> outputShapes(m_state->outputSpecs.size());
        std::vector<std::size_t> outputBytes(m_state->outputSpecs.size(), 0);
        for (std::size_t i = 0; i < m_state->outputSpecs.size(); ++i) {
            const TensorBindingSpec& spec = m_state->outputSpecs[i];
            const nvinfer1::Dims dims = m_execContext->getTensorShape(spec.name.c_str());
            std::string shapeError;
            if (!ResolveTrtOutput(spec, dims, batch, outputShapes[i], shapeError)) {
                setError(shapeError);
                return InferStatus::kExecutionError;
            }
            if (!ComputeShapeBytes(outputShapes[i], spec.dtype, outputBytes[i])) {
                setError("output '" + spec.name + "' has an invalid or overflowing concrete shape");
                return InferStatus::kExecutionError;
            }
        }

        std::vector<std::shared_ptr<GpuBuffer>> newInputStaging;
        newInputStaging.reserve(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            std::shared_ptr<GpuBuffer> staging;
            if (i < m_inputStaging.size()) {
                staging = m_inputStaging[i];
            }
            if (!staging || !staging->IsValid() || staging->SizeBytes() < inputBytes[i]) {
                staging = pool.Acquire(inputBytes[i], MemoryType::kDevice);
                if (!staging || !staging->IsValid()) {
                    m_failedStaging.insert(m_failedStaging.end(), newInputStaging.begin(), newInputStaging.end());
                    setError("failed to acquire input staging for '" + m_state->inputSpecs[i].name + "'");
                    return InferStatus::kExecutionError;
                }
            }
            newInputStaging.push_back(staging);
        }

        std::vector<GpuTensor> newOutputs;
        newOutputs.reserve(m_state->outputSpecs.size());
        for (std::size_t i = 0; i < m_state->outputSpecs.size(); ++i) {
            std::shared_ptr<GpuBuffer> buffer = pool.Acquire(outputBytes[i], MemoryType::kDevice);
            if (!buffer || !buffer->IsValid()) {
                m_failedStaging.insert(m_failedStaging.end(), newInputStaging.begin(), newInputStaging.end());
                setError("failed to acquire an output buffer");
                return InferStatus::kExecutionError;
            }
            GpuTensor output;
            output.buffer = buffer;
            output.readyEvent = completionEvent;
            output.shape = outputShapes[i];
            output.dtype = m_state->outputSpecs[i].dtype;
            output.name = m_state->outputSpecs[i].name;
            if (!inputs.empty()) {
                output.frameId = inputs[0].frameId;
                output.streamId = inputs[0].streamId;
                output.stamp = inputs[0].stamp;
            }
            newOutputs.push_back(std::move(output));
        }

        const auto retainStagingOnError = [this, &newInputStaging, &newOutputs]() {
            m_failedStaging.insert(m_failedStaging.end(), newInputStaging.begin(), newInputStaging.end());
            for (std::size_t i = 0; i < newOutputs.size(); ++i) {
                if (newOutputs[i].buffer) {
                    m_failedStaging.push_back(newOutputs[i].buffer);
                }
            }
        };

        // Copy caller inputs into context-owned device staging buffers so TRT
        // never retains caller buffers directly.
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (!CopyDeviceBytesAsync(*inputs[i].buffer, *newInputStaging[i], inputBytes[i], stream)) {
                retainStagingOnError();
                setError("input staging copy failed for '" + m_state->inputSpecs[i].name + "'");
                return InferStatus::kExecutionError;
            }
        }

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (!m_execContext->setTensorAddress(m_state->inputSpecs[i].name.c_str(), newInputStaging[i]->Data())) {
                retainStagingOnError();
                setError("TensorRT setTensorAddress failed for input '" + m_state->inputSpecs[i].name + "'");
                return InferStatus::kExecutionError;
            }
        }
        for (std::size_t i = 0; i < m_state->outputSpecs.size(); ++i) {
            if (!m_execContext->setTensorAddress(m_state->outputSpecs[i].name.c_str(), newOutputs[i].buffer->Data())) {
                retainStagingOnError();
                setError("TensorRT setTensorAddress failed for output '" + m_state->outputSpecs[i].name + "'");
                return InferStatus::kExecutionError;
            }
        }
        if (!m_execContext->enqueueV3(static_cast<cudaStream_t>(stream.NativeHandle()))) {
            retainStagingOnError();
            setError("TensorRT enqueueV3 failed");
            return InferStatus::kExecutionError;
        }

        if (completionEvent) {
            for (std::size_t i = 0; i < newInputStaging.size(); ++i) {
                newInputStaging[i]->AttachCompletionEvent(completionEvent);
            }
            for (std::size_t i = 0; i < newOutputs.size(); ++i) {
                newOutputs[i].buffer->AttachCompletionEvent(completionEvent);
            }
        }

        m_inputStaging = std::move(newInputStaging);
        outputs = std::move(newOutputs);
        return InferStatus::kOk;
    }

private:
    std::shared_ptr<TensorRtModelBackend::SharedState> m_state;
    std::unique_ptr<nvinfer1::IExecutionContext> m_execContext;
    int m_profileIndex = -1;
    std::vector<std::shared_ptr<GpuBuffer>> m_inputStaging;
    std::vector<std::shared_ptr<GpuBuffer>> m_failedStaging;
};

#else

struct TensorRtModelBackend::SharedState {
    int deviceId = 0;
    int maxBatchSize = 0;
    int nbProfiles = 0;
    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
};

#endif  // NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

std::string TensorRtModelBackend::BackendName() const {
    return "tensorrt";
}

ErrorCode TensorRtModelBackend::LoadModel(const ModelEngineConfig& config, std::string* error) {
    const auto fail = [error](const std::string& msg) -> ErrorCode {
        if (error != nullptr) {
            *error = msg;
        }
        return ErrorCode::FAILURE;
    };

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_state) {
        return fail("TensorRT backend is already loaded");
    }
    if (config.maxBatchSize < 1) {
        return fail("maxBatchSize must be >= 1");
    }
    if (config.deviceId < 0) {
        return fail("deviceId must be >= 0");
    }

    const int deviceCount = GpuDevice::GetDeviceCount();
    if (config.deviceId >= deviceCount) {
        return fail("requested deviceId " + std::to_string(config.deviceId) + " is unavailable (device count " +
                    std::to_string(deviceCount) + ")");
    }

    std::ifstream engineFile(config.modelPath, std::ios::binary | std::ios::ate);
    if (!engineFile.is_open()) {
        return fail("cannot open TensorRT engine file '" + config.modelPath + "'");
    }
    const std::streamoff fileSize = engineFile.tellg();
    if (fileSize <= 0) {
        return fail("TensorRT engine file is empty '" + config.modelPath + "'");
    }
    std::vector<char> serialized(static_cast<std::size_t>(fileSize));
    engineFile.seekg(0, std::ios::beg);
    if (!engineFile.read(serialized.data(), static_cast<std::streamsize>(serialized.size()))) {
        return fail("failed to read TensorRT engine file '" + config.modelPath + "'");
    }

    ScopedDeviceGuard deviceGuard(config.deviceId);
    if (!deviceGuard.IsValid()) {
        return fail("failed to bind CUDA device " + std::to_string(config.deviceId));
    }

    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(GetTrtBackendLogger()));
    if (!runtime) {
        return fail("createInferRuntime failed");
    }
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
    if (!engine) {
        return fail("deserializeCudaEngine failed for '" + config.modelPath + "'");
    }

    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
    std::set<std::string> ioNames;
    const int32_t nbTensors = engine->getNbIOTensors();
    if (nbTensors <= 0) {
        return fail("TensorRT engine exposes no I/O tensors");
    }
    bool hasDynamicInput = false;
    for (int32_t i = 0; i < nbTensors; ++i) {
        const char* rawName = engine->getIOTensorName(i);
        if (rawName == nullptr || rawName[0] == '\0') {
            return fail("TensorRT engine has an unnamed I/O tensor");
        }
        const std::string name(rawName);
        if (!ioNames.insert(name).second) {
            return fail("duplicate TensorRT I/O tensor name '" + name + "'");
        }

        TensorBindingSpec spec;
        spec.name = name;
        if (!FromTrtDataType(engine->getTensorDataType(name.c_str()), spec.dtype)) {
            return fail("unsupported TensorRT data type for tensor '" + name + "'");
        }
        if (!FromTrtDims(engine->getTensorShape(name.c_str()), spec.shape) || !ValidateTrtBindingShape(spec.shape)) {
            return fail("invalid TensorRT shape for tensor '" + name + "'");
        }

        const nvinfer1::TensorIOMode mode = engine->getTensorIOMode(name.c_str());
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            spec.isInput = true;
            if (HasDynamicDim(spec.shape)) {
                hasDynamicInput = true;
            }
            inputSpecs.push_back(std::move(spec));
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            spec.isInput = false;
            outputSpecs.push_back(std::move(spec));
        } else {
            return fail("TensorRT tensor '" + name + "' has no input/output mode");
        }
    }
    if (inputSpecs.empty() || outputSpecs.empty()) {
        return fail("TensorRT engine must expose at least one input and one output");
    }

    const std::int64_t maxBatch = static_cast<std::int64_t>(config.maxBatchSize);
    const int32_t nbProfiles = engine->getNbOptimizationProfiles();
    if (hasDynamicInput && nbProfiles <= 0) {
        return fail("TensorRT engine has a dynamic input dimension but exposes no optimization profile");
    }

    std::int64_t staticInputBatch = 0;
    for (std::size_t i = 0; i < inputSpecs.size(); ++i) {
        TensorBindingSpec& spec = inputSpecs[i];
        const bool inputIsDynamic = HasDynamicDim(spec.shape);
        if (hasDynamicInput) {
            spec.profileRanges.resize(static_cast<std::size_t>(nbProfiles));
            for (int32_t p = 0; p < nbProfiles; ++p) {
                TensorProfileRange& range = spec.profileRanges[static_cast<std::size_t>(p)];
                range.minShape.resize(spec.shape.size(), 0);
                range.maxShape.resize(spec.shape.size(), 0);

                nvinfer1::Dims minProfileDims = {};
                nvinfer1::Dims maxProfileDims = {};
                if (inputIsDynamic) {
                    minProfileDims = engine->getProfileShape(spec.name.c_str(), p, nvinfer1::OptProfileSelector::kMIN);
                    maxProfileDims = engine->getProfileShape(spec.name.c_str(), p, nvinfer1::OptProfileSelector::kMAX);
                    if (minProfileDims.nbDims != static_cast<int32_t>(spec.shape.size()) ||
                        maxProfileDims.nbDims != static_cast<int32_t>(spec.shape.size())) {
                        return fail("TensorRT profile " + std::to_string(p) + " rank does not match input '" +
                                    spec.name + "'");
                    }
                }

                for (std::size_t d = 0; d < spec.shape.size(); ++d) {
                    if (spec.shape[d] > 0) {
                        range.minShape[d] = spec.shape[d];
                        range.maxShape[d] = spec.shape[d];
                    } else {
                        const std::int64_t minDim = static_cast<std::int64_t>(minProfileDims.d[d]);
                        const std::int64_t maxDim = static_cast<std::int64_t>(maxProfileDims.d[d]);
                        if (minDim <= 0 || maxDim <= 0 || minDim > maxDim) {
                            return fail("TensorRT profile " + std::to_string(p) +
                                        " kMIN/kMAX range is invalid for input '" + spec.name + "' dimension " +
                                        std::to_string(d));
                        }
                        range.minShape[d] = minDim;
                        range.maxShape[d] = maxDim;
                    }
                }
            }
            spec.minShape = spec.profileRanges[0].minShape;
            spec.maxShape = spec.profileRanges[0].maxShape;
        }

        if (spec.shape[0] > 0) {
            if (staticInputBatch == 0) {
                staticInputBatch = spec.shape[0];
            } else if (staticInputBatch != spec.shape[0]) {
                return fail("TensorRT input tensors have differing static batch sizes");
            }
            if (maxBatch != spec.shape[0]) {
                return fail("static TensorRT input '" + spec.name + "' batch " + std::to_string(spec.shape[0]) +
                            " must equal maxBatchSize " + std::to_string(maxBatch));
            }
        } else if (spec.shape[0] == -1) {
            // Validate maxBatchSize against the overall [min, max] batch envelope
            // across optimization profiles (for single-profile engines this is
            // profile 0's exact [kMIN, kMAX]).
            std::int64_t minBatch = std::numeric_limits<std::int64_t>::max();
            std::int64_t maxAllowedBatch = 0;
            for (std::size_t p = 0; p < spec.profileRanges.size(); ++p) {
                minBatch = std::min(minBatch, spec.profileRanges[p].minShape[0]);
                maxAllowedBatch = std::max(maxAllowedBatch, spec.profileRanges[p].maxShape[0]);
            }
            if (maxBatch > maxAllowedBatch) {
                return fail("maxBatchSize exceeds TensorRT profile kMAX batch for '" + spec.name + "'");
            }
            if (maxBatch < minBatch) {
                return fail("maxBatchSize is below TensorRT profile kMIN batch for '" + spec.name + "'");
            }
        }
    }

    std::int64_t staticOutputBatch = 0;
    for (std::size_t i = 0; i < outputSpecs.size(); ++i) {
        const TensorBindingSpec& spec = outputSpecs[i];
        if (spec.shape[0] <= 0) {
            continue;
        }
        if (spec.shape[0] > maxBatch) {
            return fail("static TensorRT output '" + spec.name + "' batch exceeds maxBatchSize");
        }
        if (staticOutputBatch == 0) {
            staticOutputBatch = spec.shape[0];
        } else if (staticOutputBatch != spec.shape[0]) {
            return fail("TensorRT output tensors have differing static batch sizes");
        }
        if (staticInputBatch > 0 && staticOutputBatch != staticInputBatch) {
            return fail("static TensorRT input and output batches differ");
        }
    }

    std::shared_ptr<SharedState> state(new SharedState());
    state->deviceId = config.deviceId;
    state->maxBatchSize = config.maxBatchSize;
    state->hasDynamicInput = hasDynamicInput;
    state->nbProfiles =
        hasDynamicInput ? static_cast<int>(nbProfiles) : (nbProfiles > 0 ? static_cast<int>(nbProfiles) : 1);
    state->inputSpecs = std::move(inputSpecs);
    state->outputSpecs = std::move(outputSpecs);
    state->runtime = std::move(runtime);
    state->engine = std::move(engine);
    if (hasDynamicInput) {
        state->freeProfiles.reserve(static_cast<std::size_t>(nbProfiles));
        for (int p = 0; p < static_cast<int>(nbProfiles); ++p) {
            state->freeProfiles.push_back(p);
        }
    }

    m_state = std::move(state);
    return ErrorCode::SUCCESS;
#else
    (void)config;
    return fail("TensorRT backend is unavailable in this build (requires NF_GPU_HAS_TENSORRT=1 and NF_GPU_HAS_CUDA=1)");
#endif
}

bool TensorRtModelBackend::IsLoaded() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return static_cast<bool>(m_state);
}

int TensorRtModelBackend::DeviceId() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->deviceId : 0;
}

int TensorRtModelBackend::MaxBatchSize() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->maxBatchSize : 0;
}

std::vector<TensorBindingSpec> TensorRtModelBackend::GetInputSpecs() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->inputSpecs : std::vector<TensorBindingSpec>();
}

std::vector<TensorBindingSpec> TensorRtModelBackend::GetOutputSpecs() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->outputSpecs : std::vector<TensorBindingSpec>();
}

int TensorRtModelBackend::OptimizationProfileCount() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->nbProfiles : 0;
}

std::unique_ptr<IInferContextBackend> TensorRtModelBackend::CreateContext(GpuStream& stream, std::string* error) {
    const auto fail = [error](const std::string& msg) -> std::unique_ptr<IInferContextBackend> {
        if (error != nullptr) {
            *error = msg;
        }
        return std::unique_ptr<IInferContextBackend>();
    };

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
    std::shared_ptr<SharedState> state;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        state = m_state;
    }
    if (!state || !state->engine) {
        return fail("TensorRT backend is not loaded");
    }

    int profileIndex = -1;
    if (state->hasDynamicInput) {
        if (!state->AcquireProfile(profileIndex)) {
            return fail("dynamic TensorRT engine exposes " + std::to_string(state->nbProfiles) +
                        " optimization profile(s); cannot create more than " + std::to_string(state->nbProfiles) +
                        " concurrent contexts (rebuild engine with additional optimization profiles)");
        }
    }

    ScopedDeviceGuard guard(state->deviceId);
    if (!guard.IsValid()) {
        if (profileIndex >= 0) {
            state->ReleaseProfile(profileIndex);
        }
        return fail("failed to bind CUDA device " + std::to_string(state->deviceId));
    }

    std::unique_ptr<nvinfer1::IExecutionContext> execContext(state->engine->createExecutionContext());
    if (!execContext) {
        if (profileIndex >= 0) {
            state->ReleaseProfile(profileIndex);
        }
        return fail("TensorRT createExecutionContext failed");
    }

    if (profileIndex >= 0) {
        if (!execContext->setOptimizationProfileAsync(profileIndex, static_cast<cudaStream_t>(stream.NativeHandle()))) {
            execContext.reset();
            state->ReleaseProfile(profileIndex);
            return fail("TensorRT setOptimizationProfileAsync(" + std::to_string(profileIndex) + ") failed");
        }
        if (!stream.Synchronize()) {
            execContext.reset();
            state->ReleaseProfile(profileIndex);
            return fail("stream synchronize failed after TensorRT setOptimizationProfileAsync(" +
                        std::to_string(profileIndex) + ")");
        }
    }

    return std::unique_ptr<IInferContextBackend>(
        new ContextBackend(std::move(state), std::move(execContext), profileIndex));
#else
    (void)stream;
    return fail("TensorRT backend is unavailable in this build (requires NF_GPU_HAS_TENSORRT=1 and NF_GPU_HAS_CUDA=1)");
#endif
}

}  // namespace gpu
}  // namespace nexusflow

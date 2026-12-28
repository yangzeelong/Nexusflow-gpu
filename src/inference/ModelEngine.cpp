#include <nexusflow_gpu/inference/ModelEngine.hpp>

#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/InferContext.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
#include <NvInfer.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

std::string TrimCopy(const std::string& value) {
    std::size_t begin = 0;
    while (begin < value.size() &&
           std::isspace(static_cast<unsigned char>(value[begin])) != 0) {
        ++begin;
    }
    std::size_t end = value.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return value.substr(begin, end - begin);
}

bool ParseShapeOption(const std::string& text,
                      bool allowNonBatchDynamic,
                      std::vector<std::int64_t>& shape,
                      std::string& error) {
    shape.clear();
    const std::string trimmed = TrimCopy(text);
    if (trimmed.empty()) {
        error = "shape option must not be empty";
        return false;
    }

    std::size_t start = 0;
    while (true) {
        const std::size_t comma = trimmed.find(',', start);
        const std::string token = TrimCopy(
            trimmed.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (token.empty()) {
            error = "shape option contains an empty dimension";
            return false;
        }

        errno = 0;
        char* end = nullptr;
        const long long value = std::strtoll(token.c_str(), &end, 10);
        if (errno == ERANGE || end == token.c_str() || *end != '\0') {
            error = "shape option contains a non-integer dimension '" + token + "'";
            return false;
        }
        if (value == 0 || value < -1) {
            error = "shape dimensions must be positive, or -1 for a dynamic dimension";
            return false;
        }
        if (value == -1 && !shape.empty() && !allowNonBatchDynamic) {
            error = "only the leading batch dimension may be dynamic (-1)";
            return false;
        }
        shape.push_back(static_cast<std::int64_t>(value));

        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }

    if (shape.empty()) {
        error = "shape option must contain at least one dimension";
        return false;
    }
    return true;
}

bool ParseFloatOption(const std::string& text, float& value, std::string& error) {
    const std::string trimmed = TrimCopy(text);
    if (trimmed.empty()) {
        error = "mock.output.fill must not be empty";
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(trimmed.c_str(), &end);
    if (errno == ERANGE || end == trimmed.c_str() || *end != '\0' ||
        !std::isfinite(parsed)) {
        error = "mock.output.fill must be a finite floating-point constant";
        return false;
    }
    value = static_cast<float>(parsed);
    return true;
}

bool ComputeResolvedShapeBytes(const std::vector<std::int64_t>& shape,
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

bool ResolveMockShape(const std::vector<std::int64_t>& spec,
                      std::int64_t batch,
                      std::vector<std::int64_t>& resolved) {
    if (spec.empty() || batch <= 0) {
        return false;
    }
    resolved = spec;
    if (resolved[0] == -1) {
        resolved[0] = batch;
    } else if (resolved[0] != batch) {
        return false;
    }
    for (std::size_t i = 1; i < resolved.size(); ++i) {
        if (resolved[i] <= 0) {
            return false;
        }
    }
    return true;
}

bool ValidateMockShape(const std::vector<std::int64_t>& shape,
                       bool allowNonBatchDynamic,
                       std::string& error) {
    if (shape.empty()) {
        error = "shape must have at least one dimension";
        return false;
    }
    if (shape[0] <= 0 && shape[0] != -1) {
        error = "the leading batch dimension must be positive or -1";
        return false;
    }
    for (std::size_t i = 1; i < shape.size(); ++i) {
        if (shape[i] == -1 && allowNonBatchDynamic) {
            continue;
        }
        if (shape[i] <= 0) {
            error = allowNonBatchDynamic
                ? "dimensions must be positive or -1"
                : "only the leading batch dimension may be dynamic (-1)";
            return false;
        }
    }
    return true;
}

std::vector<std::pair<std::int64_t, std::int64_t> > BuildStaticOutputRanges(
    const std::vector<std::int64_t>& shape) {
    std::vector<std::pair<std::int64_t, std::int64_t> > ranges(shape.size());
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] > 0) {
            ranges[d] = std::make_pair(shape[d], shape[d]);
        } else {
            ranges[d] = std::make_pair(static_cast<std::int64_t>(-1),
                                       static_cast<std::int64_t>(-1));
        }
    }
    return ranges;
}

bool BuildMockProfileRanges(
    const TensorBindingSpec& input,
    int maxBatchSize,
    const std::vector<std::int64_t>& minShape,
    const std::vector<std::int64_t>& maxShape,
    std::vector<std::pair<std::int64_t, std::int64_t> >& ranges,
    std::string& error) {
    ranges.clear();
    if (minShape.size() != input.shape.size() || maxShape.size() != input.shape.size()) {
        error = "profile min/max shapes must have the same rank as the input";
        return false;
    }
    const std::int64_t maxBatch = static_cast<std::int64_t>(maxBatchSize);
    ranges.resize(input.shape.size());
    for (std::size_t i = 0; i < input.shape.size(); ++i) {
        if (minShape[i] <= 0 || maxShape[i] <= 0) {
            error = "profile dimensions must be positive";
            return false;
        }
        if (minShape[i] > maxShape[i]) {
            error = "profile min shape must not exceed max shape";
            return false;
        }
        if (input.shape[i] > 0) {
            if (minShape[i] != input.shape[i] || maxShape[i] != input.shape[i]) {
                error = "profile range for static input dimension " + std::to_string(i) +
                        " must equal " + std::to_string(input.shape[i]);
                return false;
            }
        } else if (i == 0) {
            if (maxBatch < minShape[0]) {
                error = "maxBatchSize is below the profile kMIN batch";
                return false;
            }
            if (maxBatch > maxShape[0]) {
                error = "maxBatchSize exceeds the profile kMAX batch";
                return false;
            }
        }
        ranges[i] = std::make_pair(minShape[i], maxShape[i]);
    }
    return true;
}

const std::string& LookupOption(const std::unordered_map<std::string, std::string>& options,
                                const char* key) {
    static const std::string empty;
    const auto it = options.find(key);
    return it == options.end() ? empty : it->second;
}

bool HasOption(const std::unordered_map<std::string, std::string>& options, const char* key) {
    return options.find(key) != options.end();
}

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (msg == nullptr) {
            return;
        }
        if (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR ||
            severity == Severity::kWARNING) {
            std::fprintf(stderr, "[NexusFlowGPU][TRT] %s\n", msg);
        }
    }
};

TrtLogger& GetTrtLogger() {
    static TrtLogger logger;
    return logger;
}

struct TrtBackendState {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
};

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

#endif // NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

} // namespace

void* ModelEngine::Impl::TrtEngineHandle() const {
#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
    if (!backendState) {
        return nullptr;
    }
    TrtBackendState* state = static_cast<TrtBackendState*>(backendState.get());
    return state->engine.get();
#else
    return nullptr;
#endif
}

ModelEngine::ModelEngine()
    : m_impl(new Impl()) {}

ModelEngine::~ModelEngine() {
    if (!m_impl) {
        return;
    }
    int deviceId = 0;
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        deviceId = m_impl->deviceId;
    }
    // When no InferContext outlives the handle, this releases the last
    // reference to the shared engine. TensorRT resources belong to the load
    // device, so bind it even when the handle is destroyed on another thread.
    ScopedDeviceGuard guard(deviceId);
    m_impl.reset();
}

ModelEngine::ModelEngine(ModelEngine&& other) noexcept
    : m_impl(std::move(other.m_impl)) {}

ModelEngine& ModelEngine::operator=(ModelEngine&& other) noexcept {
    if (this != &other) {
        if (!m_impl) {
            m_impl = std::move(other.m_impl);
            return *this;
        }
        int deviceId = 0;
        {
            std::lock_guard<std::mutex> lock(m_impl->mutex);
            deviceId = m_impl->deviceId;
        }
        ScopedDeviceGuard guard(deviceId);
        m_impl = std::move(other.m_impl);
    }
    return *this;
}

ErrorCode ModelEngine::Load(const ModelEngineConfig& config) {
    if (!m_impl) {
        m_impl.reset(new Impl());
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);

    if (m_impl->loaded) {
        m_impl->lastError =
            "ModelEngine::Load: engine is already loaded; construct a new ModelEngine to load another model";
        return ErrorCode::FAILURE;
    }

    const auto fail = [this](const std::string& message) -> ErrorCode {
        m_impl->loaded = false;
        m_impl->backendState.reset();
        m_impl->backend.clear();
        m_impl->deviceId = 0;
        m_impl->maxBatchSize = 0;
        m_impl->modelVersion.clear();
        m_impl->inputSpecs.clear();
        m_impl->outputSpecs.clear();
        m_impl->inputProfileRanges.clear();
        m_impl->outputStaticRanges.clear();
        m_impl->mockFillEnabled = false;
        m_impl->mockFillValue = 0.0f;
        m_impl->lastError = message;
        return ErrorCode::FAILURE;
    };

    if (config.backend != "mock" && config.backend != "tensorrt") {
        return fail("ModelEngine::Load: unsupported backend '" + config.backend +
                    "' (expected 'tensorrt' or 'mock')");
    }
    if (config.maxBatchSize < 1) {
        return fail("ModelEngine::Load: maxBatchSize must be >= 1");
    }
    if (config.deviceId < 0) {
        return fail("ModelEngine::Load: deviceId must be >= 0");
    }

    if (config.backend == "mock") {
        TensorBindingSpec input;
        input.name = "input";
        input.dtype = DataType::kFloat32;
        input.shape = {-1, 3, 8, 8};
        input.isInput = true;

        std::string error;
        if (HasOption(config.backendOptions, "mock.input.shape")) {
            if (!ParseShapeOption(LookupOption(config.backendOptions, "mock.input.shape"),
                                  true,
                                  input.shape, error)) {
                return fail("ModelEngine::Load: invalid mock.input.shape: " + error);
            }
        }
        if (!ValidateMockShape(input.shape, true, error)) {
            return fail("ModelEngine::Load: invalid mock input shape: " + error);
        }

        TensorBindingSpec output;
        output.name = "output";
        output.dtype = DataType::kFloat32;
        output.shape = input.shape;
        output.isInput = false;
        if (HasOption(config.backendOptions, "mock.output.shape")) {
            if (!ParseShapeOption(LookupOption(config.backendOptions, "mock.output.shape"),
                                  false,
                                  output.shape, error)) {
                return fail("ModelEngine::Load: invalid mock.output.shape: " + error);
            }
        }
        if (!ValidateMockShape(output.shape, false, error)) {
            return fail("ModelEngine::Load: invalid mock output shape: " + error);
        }

        const std::int64_t maxBatch = static_cast<std::int64_t>(config.maxBatchSize);
        if (input.shape[0] > 0 && input.shape[0] != maxBatch) {
            return fail("ModelEngine::Load: static mock input batch " +
                        std::to_string(input.shape[0]) + " must equal maxBatchSize " +
                        std::to_string(maxBatch));
        }
        if (output.shape[0] > 0 && output.shape[0] > maxBatch) {
            return fail("ModelEngine::Load: static mock output batch exceeds maxBatchSize");
        }
        if (input.shape[0] > 0 && output.shape[0] > 0 && input.shape[0] != output.shape[0]) {
            return fail("ModelEngine::Load: static mock input and output batches differ");
        }

        std::vector<std::vector<std::pair<std::int64_t, std::int64_t> > > inputProfileRanges;
        const bool hasMinProfile =
            HasOption(config.backendOptions, "mock.input.profile.minShape");
        const bool hasMaxProfile =
            HasOption(config.backendOptions, "mock.input.profile.maxShape");
        if (hasMinProfile != hasMaxProfile) {
            return fail("ModelEngine::Load: mock.input.profile.minShape and maxShape "
                        "must be provided together");
        }
        if (hasMinProfile) {
            std::vector<std::int64_t> minShape;
            std::vector<std::int64_t> maxShape;
            if (!ParseShapeOption(
                    LookupOption(config.backendOptions, "mock.input.profile.minShape"),
                    false, minShape, error)) {
                return fail("ModelEngine::Load: invalid mock.input.profile.minShape: " + error);
            }
            if (!ParseShapeOption(
                    LookupOption(config.backendOptions, "mock.input.profile.maxShape"),
                    false, maxShape, error)) {
                return fail("ModelEngine::Load: invalid mock.input.profile.maxShape: " + error);
            }
            std::vector<std::pair<std::int64_t, std::int64_t> > ranges;
            if (!BuildMockProfileRanges(input, config.maxBatchSize, minShape, maxShape,
                                        ranges, error)) {
                return fail("ModelEngine::Load: invalid mock input profile: " + error);
            }
            inputProfileRanges.push_back(std::move(ranges));
        }

        bool fillEnabled = false;
        float fillValue = 0.0f;
        if (HasOption(config.backendOptions, "mock.output.fill")) {
            if (!ParseFloatOption(LookupOption(config.backendOptions, "mock.output.fill"),
                                  fillValue, error)) {
                return fail("ModelEngine::Load: invalid mock.output.fill: " + error);
            }
            fillEnabled = true;
        }

        // In copy mode the per-job host-side size check is authoritative. When
        // both shapes are concrete after resolving their batch dimension, also
        // reject a configuration that cannot produce matching bytes. Shapes
        // with non-batch dynamic dimensions are checked per Submit instead.
        std::int64_t candidateBatch = 1;
        if (input.shape[0] > 0) {
            candidateBatch = input.shape[0];
        }
        if (output.shape[0] > 0) {
            if (input.shape[0] > 0 && input.shape[0] != output.shape[0]) {
                return fail("ModelEngine::Load: mock shapes do not share a batch size");
            }
            candidateBatch = output.shape[0];
        }
        std::vector<std::int64_t> resolvedInput;
        std::vector<std::int64_t> resolvedOutput;
        if (ResolveMockShape(input.shape, candidateBatch, resolvedInput) &&
            ResolveMockShape(output.shape, candidateBatch, resolvedOutput)) {
            std::size_t inputBytes = 0;
            std::size_t outputBytes = 0;
            if (!ComputeResolvedShapeBytes(resolvedInput, input.dtype, inputBytes) ||
                !ComputeResolvedShapeBytes(resolvedOutput, output.dtype, outputBytes)) {
                return fail("ModelEngine::Load: mock shape byte size overflows or is invalid");
            }
            if (!fillEnabled && inputBytes != outputBytes) {
                return fail("ModelEngine::Load: mock copy mode requires matching input/output byte sizes");
            }
        }

        std::vector<std::vector<std::pair<std::int64_t, std::int64_t> > > outputStaticRanges;
        outputStaticRanges.push_back(BuildStaticOutputRanges(output.shape));

        m_impl->backend = "mock";
        m_impl->deviceId = config.deviceId;
        m_impl->maxBatchSize = config.maxBatchSize;
        m_impl->modelVersion = config.modelVersion;
        m_impl->inputSpecs.push_back(std::move(input));
        m_impl->outputSpecs.push_back(std::move(output));
        m_impl->inputProfileRanges = std::move(inputProfileRanges);
        m_impl->outputStaticRanges = std::move(outputStaticRanges);
        m_impl->mockFillEnabled = fillEnabled;
        m_impl->mockFillValue = fillValue;
        m_impl->loaded = true;
        m_impl->lastError.clear();
        return ErrorCode::SUCCESS;
    }

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
    const int deviceCount = GpuDevice::GetDeviceCount();
    if (config.deviceId >= deviceCount) {
        return fail("ModelEngine::Load: requested deviceId " + std::to_string(config.deviceId) +
                    " is unavailable (device count " + std::to_string(deviceCount) + ")");
    }

    std::ifstream engineFile(config.modelPath, std::ios::binary | std::ios::ate);
    if (!engineFile.is_open()) {
        return fail("ModelEngine::Load: cannot open TensorRT engine file '" + config.modelPath + "'");
    }
    const std::streamoff fileSize = engineFile.tellg();
    if (fileSize <= 0) {
        return fail("ModelEngine::Load: TensorRT engine file is empty '" + config.modelPath + "'");
    }
    std::vector<char> serialized(static_cast<std::size_t>(fileSize));
    engineFile.seekg(0, std::ios::beg);
    if (!engineFile.read(serialized.data(), static_cast<std::streamsize>(serialized.size()))) {
        return fail("ModelEngine::Load: failed to read TensorRT engine file '" + config.modelPath + "'");
    }

    ScopedDeviceGuard deviceGuard(config.deviceId);
    if (!deviceGuard.IsValid()) {
        return fail("ModelEngine::Load: failed to bind CUDA device " +
                    std::to_string(config.deviceId));
    }

    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(GetTrtLogger()));
    if (!runtime) {
        return fail("ModelEngine::Load: createInferRuntime failed");
    }
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
    if (!engine) {
        return fail("ModelEngine::Load: deserializeCudaEngine failed for '" + config.modelPath + "'");
    }

    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
    std::set<std::string> ioNames;
    const int32_t nbTensors = engine->getNbIOTensors();
    if (nbTensors <= 0) {
        return fail("ModelEngine::Load: TensorRT engine exposes no I/O tensors");
    }
    for (int32_t i = 0; i < nbTensors; ++i) {
        const char* rawName = engine->getIOTensorName(i);
        if (rawName == nullptr || rawName[0] == '\0') {
            return fail("ModelEngine::Load: TensorRT engine has an unnamed I/O tensor");
        }
        const std::string name(rawName);
        if (!ioNames.insert(name).second) {
            return fail("ModelEngine::Load: duplicate TensorRT I/O tensor name '" + name + "'");
        }

        TensorBindingSpec spec;
        spec.name = name;
        if (!FromTrtDataType(engine->getTensorDataType(name.c_str()), spec.dtype)) {
            return fail("ModelEngine::Load: unsupported TensorRT data type for tensor '" + name + "'");
        }
        if (!FromTrtDims(engine->getTensorShape(name.c_str()), spec.shape) ||
            !ValidateTrtBindingShape(spec.shape)) {
            return fail("ModelEngine::Load: invalid TensorRT shape for tensor '" + name + "'");
        }

        const nvinfer1::TensorIOMode mode = engine->getTensorIOMode(name.c_str());
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            spec.isInput = true;
            inputSpecs.push_back(std::move(spec));
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            spec.isInput = false;
            outputSpecs.push_back(std::move(spec));
        } else {
            return fail("ModelEngine::Load: TensorRT tensor '" + name + "' has no input/output mode");
        }
    }
    if (inputSpecs.empty() || outputSpecs.empty()) {
        return fail("ModelEngine::Load: TensorRT engine must expose at least one input and one output");
    }

    const std::int64_t maxBatch = static_cast<std::int64_t>(config.maxBatchSize);
    const int32_t nbProfiles = engine->getNbOptimizationProfiles();
    std::vector<std::vector<std::pair<std::int64_t, std::int64_t> > > inputProfileRanges;
    inputProfileRanges.resize(inputSpecs.size());
    std::int64_t staticInputBatch = 0;
    for (std::size_t i = 0; i < inputSpecs.size(); ++i) {
        const TensorBindingSpec& spec = inputSpecs[i];
        std::vector<std::pair<std::int64_t, std::int64_t> >& ranges =
            inputProfileRanges[i];
        ranges.resize(spec.shape.size());
        nvinfer1::Dims minProfileDims = {};
        nvinfer1::Dims maxProfileDims = {};
        bool hasProfileDims = false;
        for (std::size_t d = 0; d < spec.shape.size(); ++d) {
            if (spec.shape[d] > 0) {
                ranges[d] = std::make_pair(spec.shape[d], spec.shape[d]);
                continue;
            }
            if (!hasProfileDims) {
                if (nbProfiles <= 0) {
                    return fail("ModelEngine::Load: TensorRT input '" + spec.name +
                                "' has a dynamic dimension but the engine exposes no "
                                "optimization profile");
                }
                minProfileDims = engine->getProfileShape(
                    spec.name.c_str(), 0, nvinfer1::OptProfileSelector::kMIN);
                maxProfileDims = engine->getProfileShape(
                    spec.name.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
                if (minProfileDims.nbDims != static_cast<int32_t>(spec.shape.size()) ||
                    maxProfileDims.nbDims != static_cast<int32_t>(spec.shape.size())) {
                    return fail("ModelEngine::Load: TensorRT profile rank does not match "
                                "input '" + spec.name + "'");
                }
                hasProfileDims = true;
            }
            const std::int64_t minDim = static_cast<std::int64_t>(minProfileDims.d[d]);
            const std::int64_t maxDim = static_cast<std::int64_t>(maxProfileDims.d[d]);
            if (minDim <= 0 || maxDim <= 0 || minDim > maxDim) {
                return fail("ModelEngine::Load: TensorRT profile kMIN/kMAX range is invalid "
                            "for input '" + spec.name + "' dimension " + std::to_string(d));
            }
            ranges[d] = std::make_pair(minDim, maxDim);
        }

        if (spec.shape[0] > 0) {
            if (staticInputBatch == 0) {
                staticInputBatch = spec.shape[0];
            } else if (staticInputBatch != spec.shape[0]) {
                return fail("ModelEngine::Load: TensorRT input tensors have differing static batch sizes");
            }
            if (maxBatch != spec.shape[0]) {
                return fail("ModelEngine::Load: static TensorRT input '" + spec.name +
                            "' batch " + std::to_string(spec.shape[0]) +
                            " must equal maxBatchSize " + std::to_string(maxBatch));
            }
        } else if (spec.shape[0] == -1) {
            const std::pair<std::int64_t, std::int64_t>& batchRange = ranges[0];
            if (maxBatch > batchRange.second) {
                return fail("ModelEngine::Load: maxBatchSize exceeds TensorRT profile "
                            "kMAX batch for '" + spec.name + "'");
            }
            if (maxBatch < batchRange.first) {
                return fail("ModelEngine::Load: maxBatchSize is below TensorRT profile "
                            "kMIN batch for '" + spec.name + "'");
            }
        }
    }

    // Static outputs follow the mock/copy rules: they must fit the configured
    // maximum batch, agree with each other, and agree with a static input
    // batch. A static output smaller than maxBatchSize is allowed; Submit will
    // only accept the concrete batch size that the output can actually serve.
    std::int64_t staticOutputBatch = 0;
    for (std::size_t i = 0; i < outputSpecs.size(); ++i) {
        const TensorBindingSpec& spec = outputSpecs[i];
        if (spec.shape[0] <= 0) {
            continue;
        }
        if (spec.shape[0] > maxBatch) {
            return fail("ModelEngine::Load: static TensorRT output '" + spec.name +
                        "' batch exceeds maxBatchSize");
        }
        if (staticOutputBatch == 0) {
            staticOutputBatch = spec.shape[0];
        } else if (staticOutputBatch != spec.shape[0]) {
            return fail("ModelEngine::Load: TensorRT output tensors have differing static batch sizes");
        }
        if (staticInputBatch > 0 && staticOutputBatch != staticInputBatch) {
            return fail("ModelEngine::Load: static TensorRT input and output batches differ");
        }
    }

    std::vector<std::vector<std::pair<std::int64_t, std::int64_t> > > outputStaticRanges;
    outputStaticRanges.reserve(outputSpecs.size());
    for (std::size_t i = 0; i < outputSpecs.size(); ++i) {
        outputStaticRanges.push_back(BuildStaticOutputRanges(outputSpecs[i].shape));
    }

    std::shared_ptr<TrtBackendState> state(new TrtBackendState());
    state->runtime = std::move(runtime);
    state->engine = std::move(engine);

    m_impl->backendState = std::shared_ptr<void>(state);
    m_impl->backend = "tensorrt";
    m_impl->deviceId = config.deviceId;
    m_impl->maxBatchSize = config.maxBatchSize;
    m_impl->modelVersion = config.modelVersion;
    m_impl->inputSpecs = std::move(inputSpecs);
    m_impl->outputSpecs = std::move(outputSpecs);
    m_impl->inputProfileRanges = std::move(inputProfileRanges);
    m_impl->outputStaticRanges = std::move(outputStaticRanges);
    m_impl->mockFillEnabled = false;
    m_impl->mockFillValue = 0.0f;
    m_impl->loaded = true;
    m_impl->lastError.clear();
    return ErrorCode::SUCCESS;
#else
    return fail("ModelEngine::Load: TensorRT backend is unavailable in this build "
                "(requires NF_GPU_HAS_TENSORRT=1 and NF_GPU_HAS_CUDA=1)");
#endif
}

bool ModelEngine::IsLoaded() const {
    if (!m_impl) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->loaded;
}

std::string ModelEngine::BackendName() const {
    if (!m_impl) {
        return std::string();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->backend;
}

std::string ModelEngine::ModelVersion() const {
    if (!m_impl) {
        return std::string();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->modelVersion;
}

int ModelEngine::MaxBatchSize() const {
    if (!m_impl) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->maxBatchSize;
}

std::vector<TensorBindingSpec> ModelEngine::GetInputSpecs() const {
    if (!m_impl) {
        return std::vector<TensorBindingSpec>();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->inputSpecs;
}

std::vector<TensorBindingSpec> ModelEngine::GetOutputSpecs() const {
    if (!m_impl) {
        return std::vector<TensorBindingSpec>();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->outputSpecs;
}

std::unique_ptr<InferContext> ModelEngine::CreateContext() {
    std::shared_ptr<Impl> impl = m_impl;
    if (!impl) {
        return std::unique_ptr<InferContext>();
    }
    std::lock_guard<std::mutex> lock(impl->mutex);
    if (!impl->loaded) {
        impl->lastError = "ModelEngine::CreateContext: engine is not loaded";
        return std::unique_ptr<InferContext>();
    }
    if (impl->backend == "tensorrt" && impl->TrtEngineHandle() == nullptr) {
        impl->lastError = "ModelEngine::CreateContext: TensorRT engine state is unavailable";
        return std::unique_ptr<InferContext>();
    }

    std::unique_ptr<InferContext> context(new InferContext(impl));
    if (!context->IsInitialized()) {
        impl->lastError = "ModelEngine::CreateContext: " + context->GetLastError();
        return std::unique_ptr<InferContext>();
    }
    impl->lastError.clear();
    return context;
}

std::size_t ModelEngine::ContextCount() const {
    std::shared_ptr<Impl> impl = m_impl;
    if (!impl) {
        return 0;
    }
    return impl->activeContexts.load(std::memory_order_acquire);
}

std::string ModelEngine::GetLastError() const {
    if (!m_impl) {
        return std::string();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->lastError;
}

} // namespace gpu
} // namespace nexusflow

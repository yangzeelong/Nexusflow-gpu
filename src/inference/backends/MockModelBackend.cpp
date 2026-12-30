#include "inference/backends/MockModelBackend.hpp"

#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

std::string TrimCopy(const std::string& value) {
    std::size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin])) != 0) {
        ++begin;
    }
    std::size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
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
        const std::string token =
            TrimCopy(trimmed.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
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
    if (errno == ERANGE || end == trimmed.c_str() || *end != '\0' || !std::isfinite(parsed)) {
        error = "mock.output.fill must be a finite floating-point constant";
        return false;
    }
    value = static_cast<float>(parsed);
    return true;
}

bool ComputeResolvedShapeBytes(const std::vector<std::int64_t>& shape, DataType dtype, std::size_t& bytes) {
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

bool ResolveMockShape(const std::vector<std::int64_t>& spec, std::int64_t batch, std::vector<std::int64_t>& resolved) {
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

bool ValidateMockShape(const std::vector<std::int64_t>& shape, bool allowNonBatchDynamic, std::string& error) {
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
            error = allowNonBatchDynamic ? "dimensions must be positive or -1"
                                         : "only the leading batch dimension may be dynamic (-1)";
            return false;
        }
    }
    return true;
}

bool BuildMockProfileRange(const TensorBindingSpec& input,
                           int maxBatchSize,
                           const std::vector<std::int64_t>& minShape,
                           const std::vector<std::int64_t>& maxShape,
                           TensorProfileRange& range,
                           std::string& error) {
    range.minShape.clear();
    range.maxShape.clear();
    if (minShape.size() != input.shape.size() || maxShape.size() != input.shape.size()) {
        error = "profile min/max shapes must have the same rank as the input";
        return false;
    }
    const std::int64_t maxBatch = static_cast<std::int64_t>(maxBatchSize);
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
                error = "profile range for static input dimension " + std::to_string(i) + " must equal " +
                        std::to_string(input.shape[i]);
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
    }
    range.minShape = minShape;
    range.maxShape = maxShape;
    return true;
}

const std::string& LookupOption(const std::unordered_map<std::string, std::string>& options, const char* key) {
    static const std::string empty;
    const auto it = options.find(key);
    return it == options.end() ? empty : it->second;
}

bool HasOption(const std::unordered_map<std::string, std::string>& options, const char* key) {
    return options.find(key) != options.end();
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
    if (!ComputeResolvedShapeBytes(shape, spec.dtype, bytes)) {
        error = "output tensor '" + spec.name + "' has an invalid or overflowing shape";
        return false;
    }
    return true;
}

bool CopyBytesAsync(const GpuBuffer& source, GpuBuffer& destination, std::size_t bytes, const GpuStream& stream) {
    if (bytes == 0 || source.SizeBytes() < bytes || destination.SizeBytes() < bytes) {
        return false;
    }
#if NF_GPU_HAS_CUDA
    const cudaError_t err = cudaMemcpyAsync(destination.Data(),
                                            source.Data(),
                                            bytes,
                                            cudaMemcpyDeviceToDevice,
                                            static_cast<cudaStream_t>(stream.NativeHandle()));
    return err == cudaSuccess;
#else
    (void)stream;
    std::memcpy(destination.Data(), source.Data(), bytes);
    return true;
#endif
}

}  // namespace

struct MockModelBackend::SharedState {
    int deviceId = 0;
    int maxBatchSize = 0;
    std::vector<TensorBindingSpec> inputSpecs;
    std::vector<TensorBindingSpec> outputSpecs;
    bool fillEnabled = false;
    float fillValue = 0.0f;
};

class MockModelBackend::ContextBackend : public IInferContextBackend {
public:
    explicit ContextBackend(std::shared_ptr<MockModelBackend::SharedState> state) : m_state(std::move(state)) {}

    ~ContextBackend() override {
        m_failedStaging.clear();
        m_fillStaging.reset();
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

        if (!m_state) {
            setError("mock backend state is unavailable");
            return InferStatus::kExecutionError;
        }
        if (inputs.size() != m_state->inputSpecs.size()) {
            setError("expected " + std::to_string(m_state->inputSpecs.size()) + " input tensor(s), got " +
                     std::to_string(inputs.size()));
            return InferStatus::kInvalidInput;
        }

        // Validate profile bounds and compute input byte sizes before touching stream/outputs.
        std::int64_t batch = 0;
        std::vector<std::size_t> inputBytes(inputs.size(), 0);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const TensorBindingSpec& spec = m_state->inputSpecs[i];
            if (inputs[i].shape.size() != spec.shape.size() || inputs[i].shape.empty()) {
                setError("input tensor '" + spec.name + "' has an invalid shape");
                return InferStatus::kInvalidInput;
            }
            if (!ComputeResolvedShapeBytes(inputs[i].shape, inputs[i].dtype, inputBytes[i])) {
                setError("input tensor '" + spec.name + "' has an invalid or overflowing shape");
                return InferStatus::kInvalidInput;
            }
            if (!spec.profileRanges.empty()) {
                const TensorProfileRange& range = spec.profileRanges[0];
                if (range.minShape.size() != inputs[i].shape.size() ||
                    range.maxShape.size() != inputs[i].shape.size()) {
                    setError("engine profile metadata does not match input '" + spec.name + "' rank");
                    return InferStatus::kExecutionError;
                }
                for (std::size_t d = 0; d < range.minShape.size(); ++d) {
                    const std::int64_t dim = inputs[i].shape[d];
                    if (dim < range.minShape[d] || dim > range.maxShape[d]) {
                        setError("input tensor '" + spec.name + "' dimension " + std::to_string(d) + " value " +
                                 std::to_string(dim) + " is outside the engine profile range [" +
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

        std::vector<std::vector<std::int64_t>> outputShapes(m_state->outputSpecs.size());
        std::vector<std::size_t> outputBytes(m_state->outputSpecs.size(), 0);
        for (std::size_t i = 0; i < m_state->outputSpecs.size(); ++i) {
            std::string shapeError;
            if (!ResolveMockOutputSpec(m_state->outputSpecs[i], batch, outputShapes[i], outputBytes[i], shapeError)) {
                setError(shapeError);
                return InferStatus::kInvalidInput;
            }
            if (!m_state->fillEnabled && (inputs.size() != 1 || inputBytes[0] != outputBytes[i])) {
                setError("mock copy mode requires matching input/output bytes");
                return InferStatus::kInvalidInput;
            }
        }

        // Execution phase: allocate staging/outputs and enqueue copies on stream.
        std::shared_ptr<GpuBuffer> activeFillStaging;
        if (m_state->fillEnabled) {
            if (m_state->outputSpecs.size() != 1) {
                setError("mock fill supports exactly one output");
                return InferStatus::kExecutionError;
            }
            const std::size_t fillBytes = outputBytes[0];
            if (!m_fillStaging || !m_fillStaging->IsValid() || m_fillStaging->SizeBytes() < fillBytes) {
                std::size_t stagingBytes = fillBytes;
                std::vector<std::int64_t> maxShape;
                std::size_t maxBytes = 0;
                std::string ignoredError;
                if (ResolveMockOutputSpec(
                        m_state->outputSpecs[0], m_state->maxBatchSize, maxShape, maxBytes, ignoredError) &&
                    maxBytes > stagingBytes) {
                    stagingBytes = maxBytes;
                }
                std::shared_ptr<GpuBuffer> staging =
                    GpuBuffer::Allocate(stagingBytes, m_state->deviceId, MemoryType::kPinnedHost);
                if (!staging || !staging->IsValid()) {
                    setError("failed to allocate mock fill staging");
                    return InferStatus::kExecutionError;
                }
                activeFillStaging = staging;
            } else {
                activeFillStaging = m_fillStaging;
            }
            const std::size_t elementCount = fillBytes / sizeof(float);
            std::fill_n(static_cast<float*>(activeFillStaging->Data()), elementCount, m_state->fillValue);
        }

        std::vector<GpuTensor> newOutputs;
        newOutputs.reserve(m_state->outputSpecs.size());
        for (std::size_t i = 0; i < m_state->outputSpecs.size(); ++i) {
            std::shared_ptr<GpuBuffer> buffer = pool.Acquire(outputBytes[i], MemoryType::kDevice);
            if (!buffer || !buffer->IsValid()) {
                if (activeFillStaging) {
                    m_failedStaging.push_back(activeFillStaging);
                }
                setError("failed to acquire an output buffer");
                return InferStatus::kExecutionError;
            }
            if (m_state->fillEnabled) {
                if (!buffer->CopyFromHost(activeFillStaging->Data(), outputBytes[i], &stream)) {
                    m_failedStaging.push_back(activeFillStaging);
                    m_failedStaging.push_back(buffer);
                    setError("mock fill copy enqueue failed");
                    return InferStatus::kExecutionError;
                }
            } else {
                if (inputs.empty() || !CopyBytesAsync(*inputs[0].buffer, *buffer, outputBytes[i], stream)) {
                    m_failedStaging.push_back(buffer);
                    setError("mock input-to-output copy failed");
                    return InferStatus::kExecutionError;
                }
            }

            if (completionEvent) {
                buffer->AttachCompletionEvent(completionEvent);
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

        if (activeFillStaging) {
            if (completionEvent) {
                activeFillStaging->AttachCompletionEvent(completionEvent);
            }
            m_fillStaging = activeFillStaging;
        }
        outputs = std::move(newOutputs);
        return InferStatus::kOk;
    }

private:
    std::shared_ptr<MockModelBackend::SharedState> m_state;
    std::shared_ptr<GpuBuffer> m_fillStaging;
    std::vector<std::shared_ptr<GpuBuffer>> m_failedStaging;
};

std::string MockModelBackend::BackendName() const {
    return "mock";
}

ErrorCode MockModelBackend::LoadModel(const ModelEngineConfig& config, std::string* error) {
    const auto fail = [error](const std::string& msg) -> ErrorCode {
        if (error != nullptr) {
            *error = msg;
        }
        return ErrorCode::FAILURE;
    };

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_state) {
        return fail("mock backend is already loaded");
    }
    if (config.maxBatchSize < 1) {
        return fail("maxBatchSize must be >= 1");
    }
    if (config.deviceId < 0) {
        return fail("deviceId must be >= 0");
    }

    TensorBindingSpec input;
    input.name = "input";
    input.dtype = DataType::kFloat32;
    input.shape = {-1, 3, 8, 8};
    input.isInput = true;

    std::string parseError;
    if (HasOption(config.backendOptions, "mock.input.shape")) {
        if (!ParseShapeOption(LookupOption(config.backendOptions, "mock.input.shape"), true, input.shape, parseError)) {
            return fail("invalid mock.input.shape: " + parseError);
        }
    }
    if (!ValidateMockShape(input.shape, true, parseError)) {
        return fail("invalid mock input shape: " + parseError);
    }

    TensorBindingSpec output;
    output.name = "output";
    output.dtype = DataType::kFloat32;
    output.shape = input.shape;
    output.isInput = false;
    if (HasOption(config.backendOptions, "mock.output.shape")) {
        if (!ParseShapeOption(
                LookupOption(config.backendOptions, "mock.output.shape"), false, output.shape, parseError)) {
            return fail("invalid mock.output.shape: " + parseError);
        }
    }
    if (!ValidateMockShape(output.shape, false, parseError)) {
        return fail("invalid mock output shape: " + parseError);
    }

    const std::int64_t maxBatch = static_cast<std::int64_t>(config.maxBatchSize);
    if (input.shape[0] > 0 && input.shape[0] != maxBatch) {
        return fail("static mock input batch " + std::to_string(input.shape[0]) + " must equal maxBatchSize " +
                    std::to_string(maxBatch));
    }
    if (output.shape[0] > 0 && output.shape[0] > maxBatch) {
        return fail("static mock output batch exceeds maxBatchSize");
    }
    if (input.shape[0] > 0 && output.shape[0] > 0 && input.shape[0] != output.shape[0]) {
        return fail("static mock input and output batches differ");
    }

    const bool hasMinProfile = HasOption(config.backendOptions, "mock.input.profile.minShape");
    const bool hasMaxProfile = HasOption(config.backendOptions, "mock.input.profile.maxShape");
    if (hasMinProfile != hasMaxProfile) {
        return fail("mock.input.profile.minShape and maxShape must be provided together");
    }
    if (hasMinProfile) {
        std::vector<std::int64_t> minShape;
        std::vector<std::int64_t> maxShape;
        if (!ParseShapeOption(
                LookupOption(config.backendOptions, "mock.input.profile.minShape"), false, minShape, parseError)) {
            return fail("invalid mock.input.profile.minShape: " + parseError);
        }
        if (!ParseShapeOption(
                LookupOption(config.backendOptions, "mock.input.profile.maxShape"), false, maxShape, parseError)) {
            return fail("invalid mock.input.profile.maxShape: " + parseError);
        }
        TensorProfileRange range;
        if (!BuildMockProfileRange(input, config.maxBatchSize, minShape, maxShape, range, parseError)) {
            return fail("invalid mock input profile: " + parseError);
        }
        input.minShape = range.minShape;
        input.maxShape = range.maxShape;
        input.profileRanges.push_back(std::move(range));
    }

    bool fillEnabled = false;
    float fillValue = 0.0f;
    if (HasOption(config.backendOptions, "mock.output.fill")) {
        if (!ParseFloatOption(LookupOption(config.backendOptions, "mock.output.fill"), fillValue, parseError)) {
            return fail("invalid mock.output.fill: " + parseError);
        }
        fillEnabled = true;
    }

    std::int64_t candidateBatch = 1;
    if (input.shape[0] > 0) {
        candidateBatch = input.shape[0];
    }
    if (output.shape[0] > 0) {
        if (input.shape[0] > 0 && input.shape[0] != output.shape[0]) {
            return fail("mock shapes do not share a batch size");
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
            return fail("mock shape byte size overflows or is invalid");
        }
        if (!fillEnabled && inputBytes != outputBytes) {
            return fail("mock copy mode requires matching input/output byte sizes");
        }
    }

    std::shared_ptr<SharedState> state(new SharedState());
    state->deviceId = config.deviceId;
    state->maxBatchSize = config.maxBatchSize;
    state->inputSpecs.push_back(std::move(input));
    state->outputSpecs.push_back(std::move(output));
    state->fillEnabled = fillEnabled;
    state->fillValue = fillValue;
    m_state = std::move(state);
    return ErrorCode::SUCCESS;
}

bool MockModelBackend::IsLoaded() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return static_cast<bool>(m_state);
}

int MockModelBackend::DeviceId() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->deviceId : 0;
}

int MockModelBackend::MaxBatchSize() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->maxBatchSize : 0;
}

std::vector<TensorBindingSpec> MockModelBackend::GetInputSpecs() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->inputSpecs : std::vector<TensorBindingSpec>();
}

std::vector<TensorBindingSpec> MockModelBackend::GetOutputSpecs() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_state ? m_state->outputSpecs : std::vector<TensorBindingSpec>();
}

int MockModelBackend::OptimizationProfileCount() const {
    return 1;
}

std::unique_ptr<IInferContextBackend> MockModelBackend::CreateContext(GpuStream& /*stream*/, std::string* error) {
    std::shared_ptr<SharedState> state;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        state = m_state;
    }
    if (!state) {
        if (error != nullptr) {
            *error = "mock backend is not loaded";
        }
        return std::unique_ptr<IInferContextBackend>();
    }
    return std::unique_ptr<IInferContextBackend>(new ContextBackend(std::move(state)));
}

}  // namespace gpu
}  // namespace nexusflow

#ifndef NEXUSFLOW_GPU_INFERENCE_I_INFERENCE_ENGINE_HPP
#define NEXUSFLOW_GPU_INFERENCE_I_INFERENCE_ENGINE_HPP

#include <nexusflow/ErrorCode.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Describes one input or output tensor binding of an inference engine.
/// Dynamic dimensions (e.g. dynamic batch) are represented by -1.
struct TensorBindingSpec {
    std::string name;
    DataType dtype = DataType::kFloat32;
    std::vector<std::int64_t> shape;
    bool isInput = true;
};

/// Backend-agnostic configuration for loading an inference model.
/// Backend-specific knobs (e.g. TensorRT workspace/fp16, Ascend AIPP,
/// RKNN core_mask, ONNX Runtime EP options) go into @ref backendOptions.
struct InferenceEngineConfig {
    std::string modelPath;
    int deviceId = 0;
    int maxBatchSize = 1;
    std::unordered_map<std::string, std::string> backendOptions;
};

/// Abstract accelerator-agnostic inference engine interface.
///
/// Designed so NVIDIA TensorRT, ONNX Runtime, and third-party NPU runtimes
/// (Ascend CANN, RKNN, QNN, OpenVINO, etc.) can all plug into GpuInferModule
/// without changing pipeline topology or core module code.
class IInferenceEngine {
public:
    virtual ~IInferenceEngine() = default;

    /// Backend identifier (e.g. "tensorrt", "onnxruntime", "rknn", "ascend", "mock").
    virtual std::string BackendName() const = 0;

    /// Loads model artifacts and allocates execution context on config.deviceId.
    virtual ErrorCode Load(const InferenceEngineConfig& config) = 0;

    /// Releases model and device execution resources. Must be idempotent.
    virtual void Unload() = 0;

    /// True after a successful Load() and before Unload().
    virtual bool IsLoaded() const = 0;

    /// Metadata for expected input and output tensor bindings.
    virtual std::vector<TensorBindingSpec> GetInputSpecs() const = 0;
    virtual std::vector<TensorBindingSpec> GetOutputSpecs() const = 0;

    /// Enqueues asynchronous inference on @p stream.
    ///
    /// Contract:
    /// - @p inputs carry device-side (or accelerator-accessible) buffers ready on @p stream.
    /// - If @p outputs is empty, the engine allocates output GpuTensor(s) and populates @p outputs.
    /// - If @p outputs is pre-allocated by the caller, the engine may reuse those buffers.
    /// - The engine should avoid blocking the host CPU; completion is tracked via @p stream.
    virtual ErrorCode InferAsync(const std::vector<GpuTensor>& inputs,
                                 std::vector<GpuTensor>& outputs,
                                 GpuStream& stream) = 0;
};

/// Registry/factory for inference backends.
/// Third-party NPU plugins register their creator function under a unique string key.
class InferenceEngineFactory {
public:
    using CreatorFunc = std::function<std::unique_ptr<IInferenceEngine>()>;

    static InferenceEngineFactory& GetInstance();

    InferenceEngineFactory(const InferenceEngineFactory&) = delete;
    InferenceEngineFactory& operator=(const InferenceEngineFactory&) = delete;

    void Register(const std::string& backendName, CreatorFunc creator);
    bool HasBackend(const std::string& backendName) const;
    std::unique_ptr<IInferenceEngine> Create(const std::string& backendName) const;
    std::vector<std::string> ListBackends() const;

private:
    InferenceEngineFactory() = default;

    std::unordered_map<std::string, CreatorFunc> m_creators;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_INFERENCE_I_INFERENCE_ENGINE_HPP

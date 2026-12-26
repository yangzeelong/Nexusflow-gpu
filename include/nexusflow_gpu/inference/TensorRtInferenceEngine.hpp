#ifndef NEXUSFLOW_GPU_INFERENCE_TENSORRT_INFERENCE_ENGINE_HPP
#define NEXUSFLOW_GPU_INFERENCE_TENSORRT_INFERENCE_ENGINE_HPP

#include <nexusflow_gpu/inference/IInferenceEngine.hpp>

#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// NVIDIA TensorRT 10/11 inference backend registered under `"tensorrt"`.
///
/// Uses the modern TensorRT enqueueV3 / named-tensor API (no legacy bindings).
/// Compiled only when NF_GPU_ENABLE_TENSORRT=ON (NF_GPU_HAS_TENSORRT=1).
class TensorRtInferenceEngine : public IInferenceEngine {
public:
    TensorRtInferenceEngine();
    ~TensorRtInferenceEngine() override;

    std::string BackendName() const override { return "tensorrt"; }

    ErrorCode Load(const InferenceEngineConfig& config) override;
    void Unload() override;
    bool IsLoaded() const override;

    std::vector<TensorBindingSpec> GetInputSpecs() const override;
    std::vector<TensorBindingSpec> GetOutputSpecs() const override;

    /// Enqueues one inference pass on @p stream.
    ///
    /// Threading / stream contract:
    /// - A single `TensorRtInferenceEngine` instance owns one `nvinfer1::IExecutionContext`
    ///   and one internal batched `stagingInput` buffer. Concurrent `InferAsync()`
    ///   calls on the same instance are prohibited and rejected at runtime (and
    ///   asserted in Debug builds).
    /// - Serialized calls on the same CUDA stream are pipelined asynchronously;
    ///   if a subsequent serialized call switches to a different CUDA stream,
    ///   the engine inserts a GPU stream-wait on the previous staging completion
    ///   event before reusing `stagingInput`.
    ///
    /// Accepted input layouts:
    /// - 1-to-1: `inputs.size() == GetInputSpecs().size()`, each tensor bound directly.
    /// - Batched packing: one engine input and `inputs.size() > 1`; every item is
    ///   copied contiguously into an internal staging buffer and the batch dim is
    ///   set from `inputs.size()`.
    ///
    /// Batched packing requires every item to describe exactly one frame
    /// (`shape[0] == 1`) and every item to report the same `ExpectedBytes()`.
    /// Inputs are fully validated before any context binding is touched; when
    /// validation fails, `InferAsync` returns `ErrorCode::FAILURE` and leaves the
    /// caller's @p outputs untouched.
    ErrorCode InferAsync(const std::vector<GpuTensor>& inputs,
                         std::vector<GpuTensor>& outputs,
                         GpuStream& stream) override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_INFERENCE_TENSORRT_INFERENCE_ENGINE_HPP

#ifndef NEXUSFLOW_GPU_INFERENCE_I_MODEL_BACKEND_HPP
#define NEXUSFLOW_GPU_INFERENCE_I_MODEL_BACKEND_HPP

#include "core/GpuEvent.hpp"
#include "core/GpuMemoryPool.hpp"
#include "core/GpuStream.hpp"
#include "inference/InferStatus.hpp"
#include "inference/ModelEngine.hpp"
#include "inference/TensorSpec.hpp"
#include "payload/GpuPayload.hpp"

#include <nexusflow/ErrorCode.hpp>

#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Per-execution-context backend created by IModelBackend::CreateContext().
///
/// Each InferContext owns one IInferContextBackend instance alongside its
/// independent stream, memory pool, and completion event.
class IInferContextBackend {
public:
    virtual ~IInferContextBackend() = default;

    /// Validates backend-specific constraints and enqueues asynchronous inference
    /// on @p stream.
    ///
    /// Contract:
    /// - @p stream's CUDA device is bound before this call, and input readyEvents
    ///   have been awaited on @p stream by InferContext.
    /// - @p completionEvent is the InferContext's completion event, which will be
    ///   recorded on @p stream immediately after this call returns kOk. Backends
    ///   SHOULD attach @p completionEvent to any internal staging/scratch/output
    ///   buffers acquired from @p pool (and keep staging buffers alive across the
    ///   call) so pool recycling is safe.
    /// - Returning InferStatus::kInvalidInput leaves @p outputs untouched and
    ///   MUST NOT poison the owning InferContext.
    /// - Returning InferStatus::kExecutionError signals a real runtime/GPU failure
    ///   and causes the owning InferContext to enter a permanent failed state.
    virtual InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                                   std::vector<GpuTensor>& outputs,
                                   GpuStream& stream,
                                   GpuMemoryPool& pool,
                                   const std::shared_ptr<GpuEvent>& completionEvent,
                                   std::string* error) = 0;
};

/// Shared model backend supporting a 1-Engine : N-Context architecture.
///
/// Built-in implementations ("mock", "tensorrt") are self-registered in
/// ModelBackendFactory. Third-party accelerators (ONNX Runtime, Ascend CANN,
/// RKNN, etc.) can register custom implementations via ModelBackendFactory.
class IModelBackend {
public:
    virtual ~IModelBackend() = default;

    virtual std::string BackendName() const = 0;
    virtual ErrorCode LoadModel(const ModelEngineConfig& config, std::string* error) = 0;
    virtual bool IsLoaded() const = 0;
    virtual int DeviceId() const = 0;
    virtual int MaxBatchSize() const = 0;
    virtual std::vector<TensorBindingSpec> GetInputSpecs() const = 0;
    virtual std::vector<TensorBindingSpec> GetOutputSpecs() const = 0;

    /// Number of optimization profiles exposed by the loaded model (default 1).
    virtual int OptimizationProfileCount() const { return 1; }

    /// Creates an independent context backend bound to @p stream.
    /// Dynamic multi-profile backends manage their own thread-safe profile slot
    /// lease and fail fast (returning nullptr with a diagnostic in @p error) when
    /// no free optimization profile remains.
    virtual std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& stream, std::string* error) = 0;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_I_MODEL_BACKEND_HPP

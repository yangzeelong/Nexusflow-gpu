#ifndef NEXUSFLOW_GPU_INFERENCE_INFER_STATUS_HPP
#define NEXUSFLOW_GPU_INFERENCE_INFER_STATUS_HPP

namespace nexusflow {
namespace gpu {

/// Execution status returned by IInferContextBackend::InferAsync().
///
/// Strict separation between caller parameter errors and device execution errors:
/// - kOk: inference was enqueued asynchronously on stream and outputs were populated.
/// - kInvalidInput: caller/parameter/shape/dtype/profile/batch validation failed
///   before modifying execution state. InferContext MUST NOT be poisoned and
///   MUST preserve previously completed Outputs().
/// - kExecutionError: real GPU/driver/runtime execution error occurred.
///   InferContext MUST mark itself permanently failed.
enum class InferStatus {
    kOk = 0,
    kInvalidInput,
    kExecutionError,
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_INFER_STATUS_HPP

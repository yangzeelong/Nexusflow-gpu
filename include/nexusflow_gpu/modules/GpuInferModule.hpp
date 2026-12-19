#ifndef NEXUSFLOW_GPU_MODULES_GPU_INFER_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_INFER_MODULE_HPP

#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Backend-agnostic asynchronous inference module.
///
/// Works with any accelerator implementing IInferenceEngine (NVIDIA TensorRT,
/// ONNX Runtime, Ascend CANN, RKNN, QNN, or MockInferenceEngine).
///
/// Two ways to supply an engine:
/// 1. Declarative (YAML / Config): set `backend` (default `"mock"`), `modelPath`,
///    `maxBatchSize` (alias: `batchSize`), `deviceId`. Init() creates the engine
///    via InferenceEngineFactory.
/// 2. Programmatic (DI): call SetEngine(...) before Init() to inject a custom
///    or third-party NPU engine directly.
///
/// Supported inputs:
/// - `GpuTensor`: runs InferAsync({tensor}, outputs, stream). Emits `GpuTensor`
///   if outputs.size() == 1, or `GpuBatch` if outputs.size() > 1.
/// - `GpuBatch`: runs InferAsync(batch.tensors, outputs, stream). Emits one
///   `GpuBatch` preserving `batchId` and attaching a new `readyEvent`.
class GpuInferModule : public GpuModuleBase {
public:
    explicit GpuInferModule(std::string name, int defaultDeviceId = 0);
    ~GpuInferModule() override = default;

    ErrorCode Configure(const Config& config) override;

    /// Injects a custom IInferenceEngine before Init().
    void SetEngine(std::unique_ptr<IInferenceEngine> engine);

    /// Sets the InferenceEngineConfig programmatically (optional alternative to Configure()).
    void SetEngineConfig(const InferenceEngineConfig& config);

    const std::string& GetBackendName() const { return m_backendName; }

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void ReapCompletedInputs();

    std::string m_backendName = "mock";
    InferenceEngineConfig m_engineConfig;
    std::unique_ptr<IInferenceEngine> m_engine;

    // Retains input GpuBuffers until the recorded stream event completes so
    // upstream GpuMemoryPools cannot recycle & overwrite them across streams.
    std::deque<std::pair<std::shared_ptr<GpuEvent>, std::vector<std::shared_ptr<GpuBuffer>>>> m_inFlightInputs;

    std::string m_metricInferCallsTotal;
    std::string m_metricInferItemsTotal;
    std::string m_metricInferFailedTotal;
    std::string m_metricInferMs;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_INFER_MODULE_HPP

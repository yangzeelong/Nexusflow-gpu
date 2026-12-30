#ifndef NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_HPP
#define NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_HPP

#include "inference/TensorSpec.hpp"

#include <nexusflow/ErrorCode.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

class InferContext;

/// Configuration for a shared ModelEngine.
///
/// Built-in backends registered in ModelBackendFactory:
/// - "tensorrt" (default): deserializes a TensorRT engine file. Requires a
///   build with both TensorRT and CUDA enabled.
/// - "mock": deterministic host/GPU-copy-only backend for tests. It never
///   reads modelPath and works in every build.
/// Third-party backends can also be registered via ModelBackendFactory.
struct ModelEngineConfig {
    std::string backend = "tensorrt";
    std::string modelPath;
    int deviceId = 0;
    int maxBatchSize = 1;
    std::string modelVersion;
    // Backend-specific options. For mock backend: "mock.input.shape" ("-1" is
    // dynamic in any dimension), "mock.output.shape" (leading "-1" is dynamic
    // batch), "mock.output.fill", and the optional test-only pair
    // "mock.input.profile.minShape"/"mock.input.profile.maxShape".
    std::unordered_map<std::string, std::string> backendOptions;
};

/// Owns one shared model backend (1 Engine : N Contexts) and creates
/// independent InferContext execution slots.
///
/// ModelEngine is move-only: contexts keep the shared implementation alive, so
/// moving or destroying the ModelEngine handle never copies model weights and
/// never invalidates contexts that were already created from it.
///
/// LoadModel() is intentionally non-reloadable. Calling LoadModel() on an
/// already loaded engine returns ErrorCode::FAILURE and preserves the existing
/// loaded model. Construct a new ModelEngine to load a different model.
class ModelEngine {
public:
    ModelEngine();
    ~ModelEngine();

    ModelEngine(const ModelEngine&) = delete;
    ModelEngine& operator=(const ModelEngine&) = delete;
    ModelEngine(ModelEngine&& other) noexcept;
    ModelEngine& operator=(ModelEngine&& other) noexcept;

    /// Loads the configured model via ModelBackendFactory. Returns SUCCESS or
    /// FAILURE. Failed loads leave the engine unloaded and update
    /// GetLastError(); a later LoadModel() may retry. Loading an already loaded
    /// engine fails without changing it.
    ErrorCode LoadModel(const ModelEngineConfig& config);

    bool IsLoaded() const;
    std::string BackendName() const;
    std::string ModelVersion() const;
    int MaxBatchSize() const;
    int OptimizationProfileCount() const;
    std::vector<TensorBindingSpec> GetInputSpecs() const;
    std::vector<TensorBindingSpec> GetOutputSpecs() const;

    /// Creates an independent execution context. Returns nullptr (and records
    /// GetLastError()) when the engine is not loaded, optimization profiles are
    /// exhausted, or GPU resources cannot be created. Each context owns its
    /// stream, event, memory pool, buffers and backend execution context.
    std::unique_ptr<InferContext> CreateContext();

    /// Number of live contexts created from this shared model.
    std::size_t ContextCount() const;

    /// Diagnostic for the most recent LoadModel()/CreateContext() failure.
    /// Successful operations clear it.
    std::string GetLastError() const;

private:
    friend class InferContext;

    struct Impl;

    std::shared_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_HPP

#ifndef NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_HPP
#define NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_HPP

#include <nexusflow/ErrorCode.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

class InferContext;

/// Configuration for a shared ModelEngine.
///
/// Supported backends:
/// - "tensorrt" (default): deserializes a TensorRT engine file. Requires a
///   build with both TensorRT and CUDA enabled.
/// - "mock": deterministic host/GPU-copy-only backend for tests. It never
///   reads modelPath and works in every build.
struct ModelEngineConfig {
    std::string backend = "tensorrt";
    std::string modelPath;
    int deviceId = 0;
    int maxBatchSize = 1;
    std::string modelVersion;
    // Mock backend options: "mock.input.shape" ("-1" is dynamic in any
    // dimension), "mock.output.shape" (leading "-1" is dynamic batch),
    // "mock.output.fill", and the optional test-only pair
    // "mock.input.profile.minShape"/"mock.input.profile.maxShape".
    std::unordered_map<std::string, std::string> backendOptions;
};

/// Owns one shared model (one TensorRT runtime + ICudaEngine, or one mock
/// model definition) and creates independent InferContext execution slots.
///
/// ModelEngine is move-only: contexts keep the shared implementation alive, so
/// moving or destroying the ModelEngine handle never copies model weights and
/// never invalidates contexts that were already created from it.
///
/// Load() is intentionally non-reloadable. Calling Load() on an already loaded
/// engine returns ErrorCode::FAILURE and preserves the existing loaded model.
/// Construct a new ModelEngine to load a different model or configuration.
class ModelEngine {
public:
    ModelEngine();
    ~ModelEngine();

    ModelEngine(const ModelEngine&) = delete;
    ModelEngine& operator=(const ModelEngine&) = delete;
    ModelEngine(ModelEngine&& other) noexcept;
    ModelEngine& operator=(ModelEngine&& other) noexcept;

    /// Loads the configured model. Returns SUCCESS or FAILURE. Failed loads
    /// leave the engine unloaded and update GetLastError(); a later Load() may
    /// retry. Loading an already loaded engine fails without changing it.
    ErrorCode Load(const ModelEngineConfig& config);

    bool IsLoaded() const;
    std::string BackendName() const;
    std::string ModelVersion() const;
    int MaxBatchSize() const;
    std::vector<TensorBindingSpec> GetInputSpecs() const;
    std::vector<TensorBindingSpec> GetOutputSpecs() const;

    /// Creates an independent execution context. Returns nullptr (and records
    /// GetLastError()) when the engine is not loaded or GPU resources cannot be
    /// created. Each context owns its stream, event, memory pool, buffers and
    /// execution context.
    std::unique_ptr<InferContext> CreateContext();

    /// Number of live contexts created from this shared model.
    std::size_t ContextCount() const;

    /// Diagnostic for the most recent Load()/CreateContext() failure. Successful
    /// operations clear it.
    std::string GetLastError() const;

private:
    friend class InferContext;

    struct Impl {
        mutable std::mutex mutex;
        bool loaded = false;
        std::string lastError;
        std::string backend;
        int deviceId = 0;
        int maxBatchSize = 0;
        std::string modelVersion;
        std::vector<TensorBindingSpec> inputSpecs;
        std::vector<TensorBindingSpec> outputSpecs;
        // Per input tensor and dimension, the inclusive [min, max] shape range
        // admitted by TensorRT optimization profile 0 (or a mock test profile).
        // Empty when the backend has no profile constraints.
        std::vector<std::vector<std::pair<std::int64_t, std::int64_t> > >
            inputProfileRanges;
        // Per output tensor and dimension, the static [v, v] constraint declared
        // by the backend, or [-1, -1] when the output dimension is dynamic.
        // Submit checks a declared static output batch before touching the
        // stream; non-batch dynamic output dimensions are checked after shape
        // inference when the backend resolves concrete output shapes.
        std::vector<std::vector<std::pair<std::int64_t, std::int64_t> > >
            outputStaticRanges;
        bool mockFillEnabled = false;
        float mockFillValue = 0.0f;
        std::shared_ptr<void> backendState;
        std::atomic<std::size_t> activeContexts{0};

        // Returns the single TensorRT ICudaEngine owned by backendState.
        // Implemented in ModelEngine.cpp; returns nullptr for non-TRT builds.
        void* TrtEngineHandle() const;
    };

    std::shared_ptr<Impl> m_impl;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_INFERENCE_MODEL_ENGINE_HPP

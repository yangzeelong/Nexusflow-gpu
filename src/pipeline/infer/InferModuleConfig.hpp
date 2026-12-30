#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_INFER_MODULE_CONFIG_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_INFER_MODULE_CONFIG_HPP

#include "inference/ModelEngine.hpp"
#include "processing/FrameBatcher.hpp"

#include <nexusflow/Config.hpp>

#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Immutable configuration snapshot for GpuInferModule.
/// Parsed and eagerly validated (including backend, preprocessor, and
/// postprocessor factory lookup and sub-config validation) during Configure().
struct InferModuleConfig {
    std::string backend = "tensorrt";
    std::string modelPath;
    std::string modelVersion;
    int deviceId = 0;
    int maxBatchSize = 1;
    int numContexts = 1;
    FrameBatcherOverflowPolicy overflowPolicy = FrameBatcherOverflowPolicy::kDropOldest;
    int maxBufferedFramesPerRoute = 0;
    int maxBatchWaitMs = 5;
    int pollIntervalMs = 1;
    int blockWaitTimeoutMs = 5000;
    int reloadSwitchTimeoutMs = 5000;
    int idleWakeMs = 10;

    bool cropFromObjects = false;
    std::vector<int> filterClassIds;
    std::string filterModelName;
    int maxPendingCropBatches = 4;

    std::string preprocessor = "resize_norm";
    Config preprocessConfig;
    std::string postprocessor = "yolov8_det";
    Config postprocessConfig;

    std::unordered_map<std::string, std::string> backendOptions;

    /// Parses and validates @p config into @p out.
    /// Does not modify @p out on failure.
    static bool Parse(const Config& config, InferModuleConfig& out, std::string* error = nullptr);

    /// Builds a ModelEngineConfig from this snapshot.
    ModelEngineConfig BuildModelEngineConfig() const;

    /// Builds a FrameBatcherConfig with the specified @p effectiveMaxBatchSize.
    FrameBatcherConfig BuildFrameBatcherConfig(int effectiveMaxBatchSize) const;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_INFER_MODULE_CONFIG_HPP

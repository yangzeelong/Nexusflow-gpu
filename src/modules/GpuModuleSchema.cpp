#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>

#include <utility>

namespace nexusflow {
namespace gpu {

GpuModuleSchemaRegistry& GpuModuleSchemaRegistry::GetInstance() {
    static GpuModuleSchemaRegistry instance;
    return instance;
}

void GpuModuleSchemaRegistry::Register(ModuleSchema schema) {
    if (schema.typeName.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_schemas[schema.typeName] = std::move(schema);
}

bool GpuModuleSchemaRegistry::Find(const std::string& typeName, ModuleSchema& outSchema) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto it = m_schemas.find(typeName);
    if (it == m_schemas.end()) {
        return false;
    }
    outSchema = it->second;
    return true;
}

std::vector<ModuleSchema> GpuModuleSchemaRegistry::GetAll() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    std::vector<ModuleSchema> out;
    out.reserve(m_schemas.size());
    for (const auto& entry : m_schemas) {
        out.push_back(entry.second);
    }
    return out;
}

ModuleSchema BuildGpuModelInferModuleSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuModelInferModule";
    schema.description =
        "Single-worker v0.3 batch inference pipeline with FrameBatcher, PreprocessOp, N InferContexts, PostprocessOp "
        "and primary/secondary cascade support.";
    schema.params = {
        {"backend", ParamType::kString, "tensorrt", "Inference backend ('tensorrt' or 'mock').", false},
        {"modelPath",
         ParamType::kString,
         "",
         "Model/engine path; required by the tensorrt backend when loading.",
         false},
        {"modelVersion", ParamType::kString, "", "Optional model identity/version label.", false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"maxBatchSize", ParamType::kInt, "1", "Model batch capacity (>= 1).", false},
        {"numContexts", ParamType::kInt, "1", "Number of independent InferContext execution slots (>= 1).", false},
        {"maxBufferedFramesPerCamera",
         ParamType::kInt,
         "0",
         "Per-camera FrameBatcher buffer cap (>= 0; 0 selects maxBatchSize).",
         false},
        {"bufferPolicy",
         ParamType::kString,
         "dropOldest",
         "FrameBatcher overflow policy: 'dropOldest' or 'block'.",
         false},
        {"blockWaitTimeoutMs", ParamType::kInt, "1000", "Bounded wait timeout for block mode (>= 0 ms).", false},
        {"maxBatchWaitMs", ParamType::kInt, "5", "Maximum frame-batching coalescing wait (>= 0 ms).", false},
        {"pollIntervalMs", ParamType::kInt, "1", "Completion polling interval (>= 1 ms).", false},
        {"idleWakeMs", ParamType::kInt, "10", "Idle recheck interval (>= 1 ms).", false},
        {"reloadSwitchTimeoutMs", ParamType::kInt, "5000", "Hot-switch old-group drain timeout (>= 1 ms).", false},
        {"targetWidth", ParamType::kInt, "640", "Preprocess target width (> 0).", false},
        {"targetHeight", ParamType::kInt, "640", "Preprocess target height (> 0).", false},
        {"swapRB", ParamType::kBool, "false", "Swap R and B before normalization.", false},
        {"scale", ParamType::kFloat, "0.00392156862745098", "Finite preprocess scale factor (default 1/255).", false},
        {"meanR", ParamType::kFloat, "0", "Finite R channel mean.", false},
        {"meanG", ParamType::kFloat, "0", "Finite G channel mean.", false},
        {"meanB", ParamType::kFloat, "0", "Finite B channel mean.", false},
        {"stdR", ParamType::kFloat, "1", "Finite nonzero R channel standard deviation.", false},
        {"stdG", ParamType::kFloat, "1", "Finite nonzero G channel standard deviation.", false},
        {"stdB", ParamType::kFloat, "1", "Finite nonzero B channel standard deviation.", false},
        {"outputName", ParamType::kString, "input", "Preprocess output tensor name.", false},
        {"postprocessKind",
         ParamType::kString,
         "detection",
         "Postprocess kind: 'detection', 'pose' or 'classification'.",
         false},
        {"format", ParamType::kString, "xyxy6", "Detection tensor layout: 'xyxy6' or 'yolov8'.", false},
        {"scoreThreshold", ParamType::kFloat, "0.25", "Finite decode score threshold.", false},
        {"nmsIouThreshold", ParamType::kFloat, "0.45", "Finite decode NMS IoU threshold.", false},
        {"maxDetections", ParamType::kInt, "100", "Maximum detections/poses kept per frame (>= 1).", false},
        {"nmsBackend", ParamType::kString, "cpu", "Detection NMS backend: 'cpu' or 'gpu'.", false},
        {"cascadeRole",
         ParamType::kString,
         "standalone",
         "Cascade role: 'standalone', 'primary' or 'secondary'.",
         false},
        {"maxPendingCascadeBatches", ParamType::kInt, "4", "Bounded pending cascade batches (>= 1).", false},
        {"backendOption.<name>",
         ParamType::kString,
         "",
         "Optional backend-specific string option; <name> is forwarded to the backend.",
         false},
    };
    return schema;
}

ModuleSchema BuildGpuPosePostprocessModuleSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuPosePostprocessModule";
    schema.description =
        "Single-route YOLOv8-pose decoder preserving FrameStamp/FrameRef; shares the batch-capable PosePostprocessOp "
        "while rejecting batches larger than 1.";
    schema.params = {
        {"scoreThreshold", ParamType::kFloat, "0.25", "Person score threshold in [0, 1].", false},
        {"nmsIouThreshold", ParamType::kFloat, "0.45", "Greedy single-class NMS IoU threshold in [0, 1].", false},
        {"maxDetections", ParamType::kInt, "100", "Maximum poses kept per frame (>= 1).", false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"enableGpuTiming", ParamType::kBool, "false", "Enable per-call GPU timing metrics.", false},
    };
    return schema;
}

ModuleSchema BuildGpuPostprocessModuleSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuPostprocessModule";
    schema.description =
        "Detection postprocess module using PostprocessOp (xyxy6 or yolov8 decode, score filtering, NMS and top-K).";
    schema.params = {
        {"format", ParamType::kString, "xyxy6", "Detection tensor layout: 'xyxy6' or 'yolov8'.", false},
        {"scoreThreshold", ParamType::kFloat, "0.25", "Finite detection score threshold.", false},
        {"nmsIouThreshold", ParamType::kFloat, "0.45", "Finite NMS IoU threshold.", false},
        {"nmsBackend",
         ParamType::kString,
         "cpu",
         "NMS backend: 'cpu' or 'gpu' (GPU requires CUDA device tensors).",
         false},
        {"maxDetections", ParamType::kInt, "100", "Maximum detections kept per frame (>= 1).", false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"enableGpuTiming", ParamType::kBool, "false", "Enable per-call GPU timing metrics.", false},
    };
    return schema;
}

ModuleSchema BuildGpuPreprocessModuleSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuPreprocessModule";
    schema.description =
        "Single-frame GPU preprocessing (resize/ROI crop, channel swap, affine normalization) emitting an NCHW "
        "GpuTensor.";
    schema.params = {
        {"targetWidth", ParamType::kInt, "640", "Output width (> 0).", false},
        {"targetHeight", ParamType::kInt, "640", "Output height (> 0).", false},
        {"swapRB", ParamType::kBool, "false", "Swap R and B before normalization.", false},
        {"scale", ParamType::kFloat, "0.00392156862745098", "Finite scale factor (default 1/255).", false},
        {"meanR", ParamType::kFloat, "0", "Finite R channel mean.", false},
        {"meanG", ParamType::kFloat, "0", "Finite G channel mean.", false},
        {"meanB", ParamType::kFloat, "0", "Finite B channel mean.", false},
        {"stdR", ParamType::kFloat, "1", "Finite nonzero R channel standard deviation.", false},
        {"stdG", ParamType::kFloat, "1", "Finite nonzero G channel standard deviation.", false},
        {"stdB", ParamType::kFloat, "1", "Finite nonzero B channel standard deviation.", false},
        {"outputName", ParamType::kString, "input", "Output tensor name.", false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"enableGpuTiming", ParamType::kBool, "false", "Enable per-call GPU timing metrics.", false},
    };
    return schema;
}

}  // namespace gpu
}  // namespace nexusflow

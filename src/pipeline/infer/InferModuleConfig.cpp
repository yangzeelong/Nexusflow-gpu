#include "pipeline/infer/InferModuleConfig.hpp"

#include "inference/ModelBackendFactory.hpp"
#include "ops/PostprocessorFactory.hpp"
#include "ops/PreprocessorFactory.hpp"
#include "pipeline/framework/ConfigReader.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool ParseOverflowPolicy(const std::string& value, FrameBatcherOverflowPolicy& out) {
    if (value == "dropOldest") {
        out = FrameBatcherOverflowPolicy::kDropOldest;
        return true;
    }
    if (value == "block") {
        out = FrameBatcherOverflowPolicy::kBlock;
        return true;
    }
    return false;
}

bool ConvertScalarOptionToString(const Any& value, std::string& out, std::string* error) {
    if (ConfigReader::TryConvertString(value, &out, nullptr)) {
        return true;
    }
    bool boolVal = false;
    if (ConfigReader::TryConvertBool(value, &boolVal, nullptr)) {
        out = boolVal ? "true" : "false";
        return true;
    }
    std::int64_t intVal = 0;
    if (ConfigReader::TryConvertInt64(value, &intVal, nullptr)) {
        out = std::to_string(intVal);
        return true;
    }
    double doubleVal = 0.0;
    if (ConfigReader::TryConvertDouble(value, &doubleVal, nullptr)) {
        std::ostringstream oss;
        oss << doubleVal;
        out = oss.str();
        return true;
    }
    SetError(error, "must be a scalar string, boolean, or finite number");
    return false;
}

}  // namespace

bool InferModuleConfig::Parse(const Config& config, InferModuleConfig& out, std::string* error) {
    InferModuleConfig parsed;
    const ConfigReader reader(config);

    std::string policyText = "dropOldest";
    std::string readError;
    if (!reader.ReadString("backend", parsed.backend, &parsed.backend, &readError) ||
        !reader.ReadString("modelPath", parsed.modelPath, &parsed.modelPath, &readError) ||
        !reader.ReadString("modelVersion", parsed.modelVersion, &parsed.modelVersion, &readError) ||
        !reader.ReadInt("deviceId", parsed.deviceId, &parsed.deviceId, &readError) ||
        !reader.ReadInt("maxBatchSize", parsed.maxBatchSize, &parsed.maxBatchSize, &readError) ||
        !reader.ReadInt("numContexts", parsed.numContexts, &parsed.numContexts, &readError) ||
        !reader.ReadString("overflowPolicy", policyText, &policyText, &readError) ||
        !reader.ReadInt("maxBufferedFramesPerRoute",
                        parsed.maxBufferedFramesPerRoute,
                        &parsed.maxBufferedFramesPerRoute,
                        &readError) ||
        !reader.ReadInt("maxBatchWaitMs", parsed.maxBatchWaitMs, &parsed.maxBatchWaitMs, &readError) ||
        !reader.ReadInt("pollIntervalMs", parsed.pollIntervalMs, &parsed.pollIntervalMs, &readError) ||
        !reader.ReadInt("blockWaitTimeoutMs", parsed.blockWaitTimeoutMs, &parsed.blockWaitTimeoutMs, &readError) ||
        !reader.ReadInt(
            "reloadSwitchTimeoutMs", parsed.reloadSwitchTimeoutMs, &parsed.reloadSwitchTimeoutMs, &readError) ||
        !reader.ReadInt("idleWakeMs", parsed.idleWakeMs, &parsed.idleWakeMs, &readError) ||
        !reader.ReadBool("cropFromObjects", parsed.cropFromObjects, &parsed.cropFromObjects, &readError) ||
        !reader.ReadIntList("filterClassIds", parsed.filterClassIds, &parsed.filterClassIds, &readError) ||
        !reader.ReadString("filterModelName", parsed.filterModelName, &parsed.filterModelName, &readError) ||
        !reader.ReadInt(
            "maxPendingCropBatches", parsed.maxPendingCropBatches, &parsed.maxPendingCropBatches, &readError) ||
        !reader.ReadString("preprocessor", parsed.preprocessor, &parsed.preprocessor, &readError) ||
        !reader.ReadString("postprocessor", parsed.postprocessor, &parsed.postprocessor, &readError)) {
        SetError(error, readError);
        return false;
    }

    if (parsed.backend.empty()) {
        SetError(error, "config key 'backend' must not be empty");
        return false;
    }
    if (!ModelBackendFactory::GetInstance().HasBackend(parsed.backend)) {
        SetError(error, "config key 'backend' references unregistered backend '" + parsed.backend + "'");
        return false;
    }
    if (parsed.backend == "tensorrt" && parsed.modelPath.empty()) {
        SetError(error, "config key 'modelPath' must not be empty when backend is 'tensorrt'");
        return false;
    }
    if (parsed.deviceId < 0) {
        SetError(error, "config key 'deviceId' must be >= 0");
        return false;
    }
    if (parsed.maxBatchSize < 1) {
        SetError(error, "config key 'maxBatchSize' must be >= 1");
        return false;
    }
    if (parsed.numContexts < 1) {
        SetError(error, "config key 'numContexts' must be >= 1");
        return false;
    }
    if (!ParseOverflowPolicy(policyText, parsed.overflowPolicy)) {
        SetError(error, "config key 'overflowPolicy' must be 'dropOldest' or 'block'");
        return false;
    }
    if (parsed.maxBufferedFramesPerRoute < 0) {
        SetError(error, "config key 'maxBufferedFramesPerRoute' must be >= 0");
        return false;
    }
    if (parsed.maxBatchWaitMs < 0) {
        SetError(error, "config key 'maxBatchWaitMs' must be >= 0");
        return false;
    }
    if (parsed.pollIntervalMs < 1) {
        SetError(error, "config key 'pollIntervalMs' must be >= 1");
        return false;
    }
    if (parsed.blockWaitTimeoutMs < 1) {
        SetError(error, "config key 'blockWaitTimeoutMs' must be >= 1");
        return false;
    }
    if (parsed.reloadSwitchTimeoutMs < 1) {
        SetError(error, "config key 'reloadSwitchTimeoutMs' must be >= 1");
        return false;
    }
    if (parsed.idleWakeMs < 1) {
        SetError(error, "config key 'idleWakeMs' must be >= 1");
        return false;
    }
    if (parsed.maxPendingCropBatches < 1) {
        SetError(error, "config key 'maxPendingCropBatches' must be >= 1");
        return false;
    }

    if (reader.HasKey("backendOption.")) {
        SetError(error, "config key 'backendOption.' has an empty option name");
        return false;
    }

    const Config backendOptSub = ConfigReader::SubConfig(config, "backendOption");
    const auto& backendOptMap = backendOptSub.GetConfigMap();
    for (auto it = backendOptMap.begin(); it != backendOptMap.end(); ++it) {
        if (it->first.empty()) {
            SetError(error, "config key 'backendOption.' has an empty option name");
            return false;
        }
        std::string optionValue;
        std::string convertErr;
        if (!ConvertScalarOptionToString(it->second, optionValue, &convertErr)) {
            SetError(error, "config key 'backendOption." + it->first + "' " + convertErr);
            return false;
        }
        parsed.backendOptions[it->first] = std::move(optionValue);
    }

    parsed.preprocessConfig = ConfigReader::SubConfig(config, "preprocess");
    parsed.postprocessConfig = ConfigReader::SubConfig(config, "postprocess");

    if (parsed.preprocessor.empty() || !PreprocessorFactory::GetInstance().HasPreprocessor(parsed.preprocessor)) {
        SetError(error, "config key 'preprocessor' references unregistered preprocessor '" + parsed.preprocessor + "'");
        return false;
    }
    std::unique_ptr<IPreprocessor> preCheck = PreprocessorFactory::GetInstance().Create(parsed.preprocessor);
    if (!preCheck) {
        SetError(error, "failed to create preprocessor '" + parsed.preprocessor + "'");
        return false;
    }
    std::string preErr;
    if (preCheck->Configure(parsed.preprocessConfig, &preErr) != ErrorCode::SUCCESS) {
        SetError(error,
                 "preprocessor '" + parsed.preprocessor + "' configuration failed" +
                     (preErr.empty() ? std::string() : (": " + preErr)));
        return false;
    }

    if (parsed.postprocessor.empty() || !PostprocessorFactory::GetInstance().HasPostprocessor(parsed.postprocessor)) {
        SetError(error,
                 "config key 'postprocessor' references unregistered postprocessor '" + parsed.postprocessor + "'");
        return false;
    }
    std::unique_ptr<IPostprocessor> postCheck = PostprocessorFactory::GetInstance().Create(parsed.postprocessor);
    if (!postCheck) {
        SetError(error, "failed to create postprocessor '" + parsed.postprocessor + "'");
        return false;
    }
    std::string postErr;
    if (postCheck->Configure(parsed.postprocessConfig, &postErr) != ErrorCode::SUCCESS) {
        SetError(error,
                 "postprocessor '" + parsed.postprocessor + "' configuration failed" +
                     (postErr.empty() ? std::string() : (": " + postErr)));
        return false;
    }

    out = std::move(parsed);
    return true;
}

ModelEngineConfig InferModuleConfig::BuildModelEngineConfig() const {
    ModelEngineConfig cfg;
    cfg.backend = backend;
    cfg.modelPath = modelPath;
    cfg.deviceId = deviceId;
    cfg.maxBatchSize = maxBatchSize;
    cfg.modelVersion = modelVersion;
    cfg.backendOptions = backendOptions;
    return cfg;
}

FrameBatcherConfig InferModuleConfig::BuildFrameBatcherConfig(int effectiveMaxBatchSize) const {
    FrameBatcherConfig cfg;
    cfg.maxBatchSize = static_cast<std::size_t>(std::max(1, effectiveMaxBatchSize));
    cfg.maxBufferedFramesPerCamera = static_cast<std::size_t>(std::max(0, maxBufferedFramesPerRoute));
    cfg.overflowPolicy = overflowPolicy;
    return cfg;
}

}  // namespace gpu
}  // namespace nexusflow

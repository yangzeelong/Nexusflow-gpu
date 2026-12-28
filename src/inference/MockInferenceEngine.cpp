#include <nexusflow_gpu/inference/MockInferenceEngine.hpp>

#include <nexusflow/Logging.hpp>

namespace nexusflow {
namespace gpu {

ErrorCode MockInferenceEngine::Load(const InferenceEngineConfig& config) {
    if (config.deviceId < 0 || config.maxBatchSize <= 0) {
        LOG_ERROR("MockInferenceEngine::Load invalid config (deviceId={}, maxBatchSize={})",
                  config.deviceId,
                  config.maxBatchSize);
        return ErrorCode::FAILURE;
    }

    m_config = config;
    m_outputPool.reset(new GpuMemoryPool(config.deviceId));

    TensorBindingSpec inSpec;
    inSpec.name = "input";
    inSpec.dtype = DataType::kFloat32;
    inSpec.shape = {-1};
    inSpec.isInput = true;

    TensorBindingSpec outSpec;
    outSpec.name = "output";
    outSpec.dtype = DataType::kFloat32;
    outSpec.shape = {-1};
    outSpec.isInput = false;

    m_inputSpecs.assign(1, inSpec);
    m_outputSpecs.assign(1, outSpec);
    m_loaded = true;
    return ErrorCode::SUCCESS;
}

void MockInferenceEngine::Unload() {
    m_loaded = false;
    m_inputSpecs.clear();
    m_outputSpecs.clear();
    m_outputPool.reset();
}

ErrorCode MockInferenceEngine::InferAsync(const std::vector<GpuTensor>& inputs,
                                          std::vector<GpuTensor>& outputs,
                                          GpuStream& stream) {
    if (!m_loaded || !m_outputPool) {
        LOG_ERROR("MockInferenceEngine::InferAsync called before Load()");
        return ErrorCode::FAILURE;
    }
    if (inputs.empty()) {
        LOG_ERROR("MockInferenceEngine::InferAsync received empty inputs");
        return ErrorCode::FAILURE;
    }

    const bool reusePreallocated = (outputs.size() == inputs.size());
    if (!reusePreallocated) {
        outputs.clear();
        outputs.reserve(inputs.size());
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& inTensor = inputs[i];
        if (!inTensor.IsValid()) {
            LOG_ERROR("MockInferenceEngine::InferAsync input tensor {} is invalid", i);
            return ErrorCode::FAILURE;
        }

        GpuTensor outTensor;
        if (reusePreallocated && outputs[i].buffer && outputs[i].buffer->SizeBytes() >= inTensor.buffer->SizeBytes()) {
            outTensor = outputs[i];
        } else {
            outTensor.buffer = m_outputPool->Acquire(inTensor.buffer->SizeBytes(), inTensor.buffer->Type());
            if (!outTensor.buffer) {
                LOG_ERROR("MockInferenceEngine::InferAsync failed to acquire output buffer");
                return ErrorCode::FAILURE;
            }
        }

        if (!outTensor.buffer->CopyFrom(*inTensor.buffer, &stream)) {
            LOG_ERROR("MockInferenceEngine::InferAsync CopyFrom failed on input {}", i);
            return ErrorCode::FAILURE;
        }

        outTensor.shape = inTensor.shape;
        outTensor.dtype = inTensor.dtype;
        outTensor.name = inTensor.name.empty() ? "output" : (inTensor.name + "_out");
        outTensor.stamp = inTensor.EffectiveStamp();
        outTensor.frameId = outTensor.stamp.key.frameIndex;
        outTensor.streamId = outTensor.stamp.key.sourceId;

        if (reusePreallocated) {
            outputs[i] = std::move(outTensor);
        } else {
            outputs.push_back(std::move(outTensor));
        }
    }

    return ErrorCode::SUCCESS;
}

}  // namespace gpu
}  // namespace nexusflow

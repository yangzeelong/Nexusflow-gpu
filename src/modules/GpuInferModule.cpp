#include <nexusflow_gpu/modules/GpuInferModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <chrono>
#include <stdexcept>
#include <vector>

namespace nexusflow {
namespace gpu {

GpuInferModule::GpuInferModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricInferCallsTotal(GetModuleName() + ".inferCallsTotal"),
      m_metricInferItemsTotal(GetModuleName() + ".inferItemsTotal"),
      m_metricInferFailedTotal(GetModuleName() + ".inferFailedTotal"),
      m_metricInferMs(GetModuleName() + ".inferMs") {
    m_engineConfig.deviceId = defaultDeviceId;
}

ErrorCode GpuInferModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    m_backendName = config.GetValueOrDefault<std::string>("backend", m_backendName);
    m_engineConfig.modelPath = config.GetValueOrDefault<std::string>("modelPath", m_engineConfig.modelPath);
    const bool hasMaxBatchSize = config.GetConfigMap().find("maxBatchSize") != config.GetConfigMap().end();
    m_engineConfig.maxBatchSize = hasMaxBatchSize
                                      ? config.GetValueOrDefault<int>("maxBatchSize", m_engineConfig.maxBatchSize)
                                      : config.GetValueOrDefault<int>("batchSize", m_engineConfig.maxBatchSize);
    m_engineConfig.deviceId = GetDeviceId();

    if (m_engineConfig.maxBatchSize <= 0) {
        LOG_ERROR("GpuInferModule '{}': invalid batchSize {}", GetModuleName(), m_engineConfig.maxBatchSize);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

void GpuInferModule::SetEngine(std::unique_ptr<IInferenceEngine> engine) {
    m_engine = std::move(engine);
    if (m_engine) {
        m_backendName = m_engine->BackendName();
    }
}

void GpuInferModule::SetEngineConfig(const InferenceEngineConfig& config) {
    m_engineConfig = config;
}

ErrorCode GpuInferModule::OnGpuInit() {
    m_engineConfig.deviceId = GetDeviceId();

    if (!m_engine) {
        m_engine = InferenceEngineFactory::GetInstance().Create(m_backendName);
        if (!m_engine) {
            LOG_ERROR("GpuInferModule '{}': failed to create inference backend '{}'", GetModuleName(), m_backendName);
            return ErrorCode::FAILURE;
        }
    }

    if (!m_engine->IsLoaded()) {
        ErrorCode code = m_engine->Load(m_engineConfig);
        if (code != ErrorCode::SUCCESS) {
            LOG_ERROR("GpuInferModule '{}': backend '{}' failed to load model '{}'",
                      GetModuleName(),
                      m_engine->BackendName(),
                      m_engineConfig.modelPath);
            return code;
        }
    }

    return ErrorCode::SUCCESS;
}

ErrorCode GpuInferModule::OnGpuDeInit() {
    if (m_engine && m_engine->IsLoaded()) {
        m_engine->Unload();
    }
    return ErrorCode::SUCCESS;
}

void GpuInferModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        Broadcast(MakeMessage(*ctrl, GetModuleName()));
        return;
    }

    if (!m_engine || !m_engine->IsLoaded()) {
        throw std::logic_error("GpuInferModule '" + GetModuleName() + "' engine is not loaded");
    }

    auto ctx = GetContext();

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& inTensor = inputMessage.Borrow<GpuTensor>();
        RequireInputReady(inTensor.readyEvent);
        const FrameStamp inStamp = inTensor.EffectiveStamp();

        std::vector<GpuTensor> inputs;
        inputs.push_back(inTensor);
        std::vector<GpuTensor> outputs;

        auto t0 = std::chrono::steady_clock::now();
        ErrorCode code = m_engine->InferAsync(inputs, outputs, stream);
        auto t1 = std::chrono::steady_clock::now();

        if (code != ErrorCode::SUCCESS) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricInferFailedTotal, 1);
            }
            throw std::runtime_error("GpuInferModule '" + GetModuleName() + "' InferAsync failed");
        }

        auto readyEvent = RecordOutputReady();
        RetainInputUntil(inTensor.buffer, readyEvent);
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            if (outputs[i].buffer) {
                outputs[i].buffer->AttachCompletionEvent(readyEvent);
            }
        }

        if (outputs.size() == 1) {
            outputs[0].stamp = inStamp;
            outputs[0].frameRef = inTensor.frameRef;
            outputs[0].frameId = inStamp.key.frameIndex;
            outputs[0].streamId = inStamp.key.sourceId;
            outputs[0].readyEvent = readyEvent;
            Broadcast(MakeMessage(std::move(outputs[0]), GetModuleName()));
        } else {
            GpuMultiOutput multiOut;
            multiOut.stamp = inStamp;
            multiOut.frameRef = inTensor.frameRef;
            multiOut.readyEvent = readyEvent;
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                outputs[i].stamp = inStamp;
                outputs[i].frameRef = inTensor.frameRef;
                outputs[i].frameId = inStamp.key.frameIndex;
                outputs[i].streamId = inStamp.key.sourceId;
                outputs[i].readyEvent = readyEvent;
            }
            multiOut.outputs = std::move(outputs);
            Broadcast(MakeMessage(std::move(multiOut), GetModuleName()));
        }

        if (ctx) {
            double inferMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricInferCallsTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricInferItemsTotal, 1);
            ctx->GetMetrics().AddSample(m_metricInferMs, inferMs, 1);
        }
        return;
    }

    if (inputMessage.HasType<GpuBatch>()) {
        const auto& inBatch = inputMessage.Borrow<GpuBatch>();
        std::vector<GpuTensor> inputTensors;
        std::vector<const GpuBatchItem*> tensorItems;
        inputTensors.reserve(inBatch.items.size());
        tensorItems.reserve(inBatch.items.size());

        RequireInputReady(inBatch.readyEvent);
        for (std::size_t i = 0; i < inBatch.items.size(); ++i) {
            if (!inBatch.items[i].IsTensor()) {
                continue;
            }
            RequireInputReady(inBatch.items[i].tensor.readyEvent);
            inputTensors.push_back(inBatch.items[i].tensor);
            tensorItems.push_back(&inBatch.items[i]);
        }

        if (inputTensors.empty()) {
            LOG_WARN("GpuInferModule '{}': received GpuBatch without tensor items (batchId={})",
                     GetModuleName(),
                     inBatch.batchId);
            return;
        }

        std::vector<GpuTensor> outputs;
        auto t0 = std::chrono::steady_clock::now();
        ErrorCode code = m_engine->InferAsync(inputTensors, outputs, stream);
        auto t1 = std::chrono::steady_clock::now();

        if (code != ErrorCode::SUCCESS) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricInferFailedTotal, 1);
            }
            throw std::runtime_error("GpuInferModule '" + GetModuleName() + "' batch InferAsync failed");
        }

        auto readyEvent = RecordOutputReady();
        for (std::size_t i = 0; i < inputTensors.size(); ++i) {
            RetainInputUntil(inputTensors[i].buffer, readyEvent);
        }
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            if (outputs[i].buffer) {
                outputs[i].buffer->AttachCompletionEvent(readyEvent);
            }
        }

        GpuBatch outBatch;
        outBatch.batchId = inBatch.batchId;
        outBatch.hasRouteIds = inBatch.hasRouteIds;
        outBatch.readyEvent = readyEvent;
        outBatch.items.reserve(tensorItems.size());

        if (outputs.size() == tensorItems.size()) {
            for (std::size_t i = 0; i < tensorItems.size(); ++i) {
                const FrameStamp stamp = tensorItems[i]->stamp;
                outputs[i].stamp = stamp;
                outputs[i].frameRef = tensorItems[i]->frameRef;
                outputs[i].frameId = stamp.key.frameIndex;
                outputs[i].streamId = inBatch.hasRouteIds ? tensorItems[i]->routeId : stamp.key.sourceId;
                outputs[i].readyEvent = readyEvent;

                GpuBatchItem item;
                item.kind = GpuBatchItemKind::kTensor;
                item.stamp = stamp;
                item.frameRef = tensorItems[i]->frameRef;
                item.routeId = tensorItems[i]->routeId;
                item.tensor = std::move(outputs[i]);
                outBatch.items.push_back(std::move(item));
            }
        } else {
            // Packed batched inference output(s): preserve per-item FrameStamp/FrameRef/routeId
            // in outBatch.items and store packed [B, ...] tensor(s) in packedOutputs.
            for (std::size_t i = 0; i < tensorItems.size(); ++i) {
                GpuBatchItem item;
                item.kind = GpuBatchItemKind::kTensor;
                item.stamp = tensorItems[i]->stamp;
                item.frameRef = tensorItems[i]->frameRef;
                item.routeId = tensorItems[i]->routeId;
                outBatch.items.push_back(std::move(item));
            }
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                outputs[i].readyEvent = readyEvent;
            }
            outBatch.packedOutputs = std::move(outputs);
        }

        Broadcast(MakeMessage(std::move(outBatch), GetModuleName()));

        if (ctx) {
            const std::uint64_t itemCount = static_cast<std::uint64_t>(tensorItems.size());
            double inferMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricInferCallsTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricInferItemsTotal, itemCount);
            ctx->GetMetrics().AddSample(m_metricInferMs, inferMs, itemCount);
        }
        return;
    }

    LOG_WARN(
        "GpuInferModule '{}': ignoring unsupported message payload ({})", GetModuleName(), inputMessage.ToString());
}

}  // namespace gpu
}  // namespace nexusflow

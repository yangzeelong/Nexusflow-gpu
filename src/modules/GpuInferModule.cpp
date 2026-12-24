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
            LOG_ERROR("GpuInferModule '{}': failed to create inference backend '{}'",
                      GetModuleName(), m_backendName);
            return ErrorCode::FAILURE;
        }
    }

    if (!m_engine->IsLoaded()) {
        ErrorCode code = m_engine->Load(m_engineConfig);
        if (code != ErrorCode::SUCCESS) {
            LOG_ERROR("GpuInferModule '{}': backend '{}' failed to load model '{}'",
                      GetModuleName(), m_engine->BackendName(), m_engineConfig.modelPath);
            return code;
        }
    }

    return ErrorCode::SUCCESS;
}

ErrorCode GpuInferModule::OnGpuDeInit() {
    m_inFlightInputs.clear();
    if (m_engine && m_engine->IsLoaded()) {
        m_engine->Unload();
    }
    return ErrorCode::SUCCESS;
}

void GpuInferModule::ReapCompletedInputs() {
    while (!m_inFlightInputs.empty()) {
        const auto& front = m_inFlightInputs.front();
        if (front.first && !front.first->Query()) {
            break;
        }
        m_inFlightInputs.pop_front();
    }
}

void GpuInferModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (!m_engine || !m_engine->IsLoaded()) {
        throw std::logic_error("GpuInferModule '" + GetModuleName() + "' engine is not loaded");
    }

    ReapCompletedInputs();
    auto ctx = GetContext();

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& inTensor = inputMessage.Borrow<GpuTensor>();
        WaitInputReady(inTensor.readyEvent);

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
        if (inTensor.buffer && readyEvent) {
            std::vector<std::shared_ptr<GpuBuffer>> retained;
            retained.push_back(inTensor.buffer);
            m_inFlightInputs.emplace_back(readyEvent, std::move(retained));
        }

        if (outputs.size() == 1) {
            outputs[0].readyEvent = readyEvent;
            Broadcast(MakeMessage(std::move(outputs[0]), GetModuleName()));
        } else {
            GpuBatch outBatch;
            outBatch.tensors = std::move(outputs);
            outBatch.readyEvent = readyEvent;
            Broadcast(MakeMessage(std::move(outBatch), GetModuleName()));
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
        if (inBatch.tensors.empty()) {
            LOG_WARN("GpuInferModule '{}': received GpuBatch without tensors (batchId={})",
                     GetModuleName(), inBatch.batchId);
            return;
        }

        WaitInputReady(inBatch.readyEvent);
        std::vector<std::shared_ptr<GpuBuffer>> retained;
        retained.reserve(inBatch.tensors.size());
        for (std::size_t i = 0; i < inBatch.tensors.size(); ++i) {
            WaitInputReady(inBatch.tensors[i].readyEvent);
            if (inBatch.tensors[i].buffer) {
                retained.push_back(inBatch.tensors[i].buffer);
            }
        }

        std::vector<GpuTensor> outputs;
        auto t0 = std::chrono::steady_clock::now();
        ErrorCode code = m_engine->InferAsync(inBatch.tensors, outputs, stream);
        auto t1 = std::chrono::steady_clock::now();

        if (code != ErrorCode::SUCCESS) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricInferFailedTotal, 1);
            }
            throw std::runtime_error("GpuInferModule '" + GetModuleName() + "' batch InferAsync failed");
        }

        auto readyEvent = RecordOutputReady();
        if (!retained.empty() && readyEvent) {
            m_inFlightInputs.emplace_back(readyEvent, std::move(retained));
        }

        GpuBatch outBatch;
        outBatch.batchId = inBatch.batchId;
        outBatch.tensors = std::move(outputs);
        outBatch.readyEvent = readyEvent;
        // Preserve per-item identity: the engine reports only the first input's
        // frameId on its output tensors, and downstream stages need the route
        // and frameId of every item to split results back per stream.
        outBatch.routeIds = inBatch.routeIds;
        outBatch.frameIds = inBatch.frameIds;
        Broadcast(MakeMessage(std::move(outBatch), GetModuleName()));

        if (ctx) {
            const std::uint64_t itemCount = static_cast<std::uint64_t>(inBatch.tensors.size());
            double inferMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricInferCallsTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricInferItemsTotal, itemCount);
            ctx->GetMetrics().AddSample(m_metricInferMs, inferMs, itemCount);
        }
        return;
    }

    LOG_WARN("GpuInferModule '{}': ignoring unsupported message payload ({})",
             GetModuleName(), inputMessage.ToString());
}

} // namespace gpu
} // namespace nexusflow

#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <chrono>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

FrameDetections ToFrameDetections(DetectResult&& result) {
    FrameDetections out;
    out.frameId = result.frameId;
    out.streamId = result.streamId;
    out.stamp = result.stamp;
    out.frameRef = std::move(result.frameRef);
    out.detections = std::move(result.detections);
    return out;
}

PostprocessItem ToPostprocessItem(const FrameStamp& stamp,
                                 const FrameRef& frameRef,
                                 std::uint32_t routeId) {
    PostprocessItem item;
    item.stamp = stamp;
    item.frameRef = frameRef;
    item.routeId = routeId;
    return item;
}

} // namespace

GpuPostprocessModule::GpuPostprocessModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricItemsTotal(GetModuleName() + ".postprocessItemsTotal"),
      m_metricDetectionsTotal(GetModuleName() + ".detectionsTotal"),
      m_metricPostprocessMs(GetModuleName() + ".postprocessMs") {
    PostprocessConfig config;
    config.kind = PostprocessKind::kDetection;
    m_postprocess.Configure(config);
}

ErrorCode GpuPostprocessModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    PostprocessConfig opConfig = m_postprocess.GetConfig();
    opConfig.kind = PostprocessKind::kDetection;
    opConfig.format = config.GetValueOrDefault<std::string>("format", opConfig.format);
    opConfig.scoreThreshold = config.GetValueOrDefault<float>("scoreThreshold", opConfig.scoreThreshold);
    opConfig.nmsIouThreshold = config.GetValueOrDefault<float>("nmsIouThreshold", opConfig.nmsIouThreshold);
    opConfig.nmsBackend = config.GetValueOrDefault<std::string>("nmsBackend", opConfig.nmsBackend);
    const int maxDet = config.GetValueOrDefault<int>("maxDetections", static_cast<int>(opConfig.maxDetections));
    if (maxDet > 0) {
        opConfig.maxDetections = static_cast<std::size_t>(maxDet);
    }

    if (maxDet <= 0 || m_postprocess.Configure(opConfig) != ErrorCode::SUCCESS) {
        LOG_ERROR("GpuPostprocessModule '{}': invalid config (format='{}', nmsIou={}, maxDetections={}, nmsBackend='{}')",
                  GetModuleName(), opConfig.format, opConfig.nmsIouThreshold, maxDet, opConfig.nmsBackend);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode GpuPostprocessModule::OnGpuInit() {
    m_scratchPool.reset(new GpuMemoryPool(GetDeviceId()));
    return ErrorCode::SUCCESS;
}

ErrorCode GpuPostprocessModule::OnGpuDeInit() {
    m_scratchPool.reset();
    return ErrorCode::SUCCESS;
}

float GpuPostprocessModule::ComputeIoU(const BoundingBox& a, const BoundingBox& b) {
    return PostprocessOp::ComputeIoU(a, b);
}

std::vector<Detection> GpuPostprocessModule::ApplyNms(const std::vector<Detection>& raw,
                                                      float scoreThreshold,
                                                      float iouThreshold,
                                                      std::size_t maxDetections) {
    return PostprocessOp::ApplyNms(raw, scoreThreshold, iouThreshold, maxDetections);
}

void GpuPostprocessModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        Broadcast(MakeMessage(*ctrl, GetModuleName()));
        return;
    }

    auto ctx = GetContext();
    const auto t0 = std::chrono::steady_clock::now();

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        RequireInputReady(tensor.readyEvent);

        PostprocessInput input;
        input.tensor = tensor;
        input.items.push_back(ToPostprocessItem(tensor.EffectiveStamp(), tensor.frameRef, 0));
        input.hasRouteIds = false;

        const std::shared_ptr<PostprocessJob> job = m_postprocess.Submit(input, stream, *m_scratchPool);
        PostprocessOutput output = m_postprocess.WaitAndComplete(*job);
        if (output.detections.empty()) {
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' produced no result for a single-frame input");
        }
        FrameDetections detections = ToFrameDetections(std::move(output.detections[0]));
        const std::uint64_t detCount = static_cast<std::uint64_t>(detections.detections.size());
        Broadcast(MakeMessage(std::move(detections), GetModuleName()));

        if (ctx) {
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricDetectionsTotal, detCount);
            ctx->GetMetrics().AddSample(m_metricPostprocessMs, ms, 1);
        }
        return;
    }

    if (inputMessage.HasType<GpuBatch>()) {
        const auto& batch = inputMessage.Borrow<GpuBatch>();
        RequireInputReady(batch.readyEvent);

        DetectionBatch outBatch;
        outBatch.batchId = batch.batchId;
        outBatch.items.reserve(batch.items.size());
        if (batch.hasRouteIds) {
            outBatch.routeIds.reserve(batch.items.size());
        }

        std::uint64_t totalDetCount = 0;
        if (batch.HasPackedOutputs()) {
            if (batch.packedOutputs.size() != 1) {
                throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                         "' expects exactly 1 packed output tensor in GpuBatch, got " +
                                         std::to_string(batch.packedOutputs.size()));
            }
            const auto& packed = batch.packedOutputs[0];
            RequireInputReady(packed.readyEvent);

            PostprocessInput input;
            input.tensor = packed;
            input.items.reserve(batch.items.size());
            for (std::size_t i = 0; i < batch.items.size(); ++i) {
                input.items.push_back(ToPostprocessItem(batch.items[i].stamp,
                                                        batch.items[i].frameRef,
                                                        batch.items[i].routeId));
            }
            input.hasRouteIds = batch.hasRouteIds;

            const std::shared_ptr<PostprocessJob> job = m_postprocess.Submit(input, stream, *m_scratchPool);
            PostprocessOutput output = m_postprocess.WaitAndComplete(*job);
            for (std::size_t i = 0; i < output.detections.size(); ++i) {
                FrameDetections decoded = ToFrameDetections(std::move(output.detections[i]));
                if (batch.hasRouteIds && i < batch.items.size()) {
                    outBatch.routeIds.push_back(batch.items[i].routeId);
                }
                totalDetCount += static_cast<std::uint64_t>(decoded.detections.size());
                outBatch.items.push_back(std::move(decoded));
            }
        } else {
            for (std::size_t i = 0; i < batch.items.size(); ++i) {
                const auto& item = batch.items[i];
                if (!item.IsTensor()) {
                    throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                             "' received non-tensor GpuBatchItem at index " + std::to_string(i));
                }
                RequireInputReady(item.tensor.readyEvent);

                PostprocessInput input;
                input.tensor = item.tensor;
                input.items.push_back(ToPostprocessItem(item.stamp, item.frameRef, item.routeId));
                input.hasRouteIds = batch.hasRouteIds;

                const std::shared_ptr<PostprocessJob> job = m_postprocess.Submit(input, stream, *m_scratchPool);
                PostprocessOutput output = m_postprocess.WaitAndComplete(*job);
                if (output.detections.empty()) {
                    throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                             "' produced no result for batch item " + std::to_string(i));
                }
                FrameDetections decoded = ToFrameDetections(std::move(output.detections[0]));
                if (batch.hasRouteIds) {
                    outBatch.routeIds.push_back(item.routeId);
                }
                totalDetCount += static_cast<std::uint64_t>(decoded.detections.size());
                outBatch.items.push_back(std::move(decoded));
            }
        }

        const std::uint64_t itemCount = static_cast<std::uint64_t>(outBatch.items.size());
        Broadcast(MakeMessage(std::move(outBatch), GetModuleName()));

        if (ctx) {
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, itemCount);
            ctx->GetMetrics().IncrementCounter(m_metricDetectionsTotal, totalDetCount);
            ctx->GetMetrics().AddSample(m_metricPostprocessMs, ms, itemCount > 0 ? itemCount : 1);
        }
        return;
    }

    LOG_WARN("GpuPostprocessModule '{}': ignoring unsupported message ({})",
             GetModuleName(), inputMessage.ToString());
}

} // namespace gpu
} // namespace nexusflow

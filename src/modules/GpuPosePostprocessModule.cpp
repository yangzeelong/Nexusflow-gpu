#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <chrono>
#include <stdexcept>
#include <utility>

namespace nexusflow {
namespace gpu {

GpuPosePostprocessModule::GpuPosePostprocessModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricPoseItemsTotal(GetModuleName() + ".poseItemsTotal"),
      m_metricPosesTotal(GetModuleName() + ".posesTotal"),
      m_metricPostprocessMs(GetModuleName() + ".posePostprocessMs"),
      m_metricUnsupportedBatchTotal(GetModuleName() + ".unsupportedBatchTotal") {
    PostprocessConfig config;
    config.kind = PostprocessKind::kPose;
    m_postprocess.Configure(config);
}

ErrorCode GpuPosePostprocessModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    PostprocessConfig opConfig = m_postprocess.GetConfig();
    opConfig.kind = PostprocessKind::kPose;
    opConfig.scoreThreshold = config.GetValueOrDefault<float>("scoreThreshold", opConfig.scoreThreshold);
    opConfig.nmsIouThreshold = config.GetValueOrDefault<float>("nmsIouThreshold", opConfig.nmsIouThreshold);
    const int maxDet = config.GetValueOrDefault<int>("maxDetections", static_cast<int>(opConfig.maxDetections));
    if (maxDet > 0) {
        opConfig.maxDetections = static_cast<std::size_t>(maxDet);
    }
    if (maxDet <= 0 || opConfig.scoreThreshold < 0.0f || opConfig.scoreThreshold > 1.0f ||
        opConfig.nmsIouThreshold < 0.0f || opConfig.nmsIouThreshold > 1.0f ||
        m_postprocess.Configure(opConfig) != ErrorCode::SUCCESS) {
        LOG_ERROR("GpuPosePostprocessModule '{}': invalid config (score={}, nmsIou={}, maxDetections={})",
                  GetModuleName(), opConfig.scoreThreshold, opConfig.nmsIouThreshold, maxDet);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode GpuPosePostprocessModule::OnGpuInit() {
    m_scratchPool.reset(new GpuMemoryPool(GetDeviceId()));
    return ErrorCode::SUCCESS;
}

ErrorCode GpuPosePostprocessModule::OnGpuDeInit() {
    m_scratchPool.reset();
    return ErrorCode::SUCCESS;
}

void GpuPosePostprocessModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        Broadcast(MakeMessage(*ctrl, GetModuleName()));
        return;
    }

    auto ctx = GetContext();
    const auto t0 = std::chrono::steady_clock::now();

    if (inputMessage.HasType<GpuBatch>()) {
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricUnsupportedBatchTotal, 1);
        }
        LOG_ERROR("GpuPosePostprocessModule '{}': GpuBatch input is not supported (single-frame GpuTensor only)",
                  GetModuleName());
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                 "' does not support GpuBatch input");
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        RequireInputReady(tensor.readyEvent);

        // The split pose module keeps its original single-frame contract even
        // though the shared operator supports dynamic batches.
        if (tensor.shape.size() == 3 && tensor.shape[0] != 1) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricUnsupportedBatchTotal, 1);
            }
            throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                     "' supports batch 1 only (single-route pose decoding)");
        }

        PostprocessInput input;
        input.tensor = tensor;
        PostprocessItem item;
        item.stamp = tensor.EffectiveStamp();
        item.frameRef = tensor.frameRef;
        input.items.push_back(item);
        input.hasRouteIds = false;

        const std::shared_ptr<PostprocessJob> job = m_postprocess.Submit(input, stream, *m_scratchPool);
        PostprocessOutput output = m_postprocess.WaitAndComplete(*job);
        if (output.poses.empty()) {
            throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                     "' produced no pose result");
        }

        PoseResult& poseResult = output.poses[0];
        FramePoses poses;
        poses.frameId = poseResult.frameId;
        poses.streamId = poseResult.streamId;
        poses.stamp = poseResult.stamp;
        poses.frameRef = std::move(poseResult.frameRef);
        poses.poses = std::move(poseResult.poses);
        const std::uint64_t poseCount = static_cast<std::uint64_t>(poses.poses.size());
        Broadcast(MakeMessage(std::move(poses), GetModuleName()));

        if (ctx) {
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricPoseItemsTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricPosesTotal, poseCount);
            ctx->GetMetrics().AddSample(m_metricPostprocessMs, ms, 1);
        }
        return;
    }

    LOG_WARN("GpuPosePostprocessModule '{}': ignoring unsupported message ({})",
             GetModuleName(), inputMessage.ToString());
}

} // namespace gpu
} // namespace nexusflow

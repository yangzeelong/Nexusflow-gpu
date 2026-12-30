#include "pipeline/tracker/ByteTrackModule.hpp"

#include "pipeline/framework/ConfigReader.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <cmath>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

ByteTrackModule::ByteTrackModule(std::string name)
    : Module(std::move(name)),
      m_metricTrackedFramesTotal(GetModuleName() + ".trackedFramesTotal"),
      m_metricTrackedObjectsTotal(GetModuleName() + ".trackedObjectsTotal"),
      m_metricStaleRouteEpochDroppedTotal(GetModuleName() + ".staleRouteEpochDroppedTotal"),
      m_metricImplicitRouteEpochAdvanceTotal(GetModuleName() + ".implicitRouteEpochAdvanceTotal"),
      m_metricUnknownMessagesTotal(GetModuleName() + ".unknownMessagesTotal") {}

ModuleSchema ByteTrackModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "ByteTrackModule";
    schema.description =
        "Per-route two-stage IoU multi-object tracker (ByteTrack) updating top-level ObjectInfo::trackId "
        "(parentIndex == -1) on FrameResultBatch.";
    schema.params = {
        {"highThreshold", ParamType::kFloat, "0.5", "Stage-1 high-confidence detection score threshold [0, 1].", false},
        {"lowThreshold",
         ParamType::kFloat,
         "0.1",
         "Stage-2 low-confidence detection score threshold [0, highThreshold].",
         false},
        {"matchIou", ParamType::kFloat, "0.3", "Minimum IoU for detection-to-track association (0, 1].", false},
        {"maxMissCount",
         ParamType::kInt,
         "30",
         "Maximum consecutive missed frames before dropping a track (>= 0).",
         false},
    };
    return schema;
}

ErrorCode ByteTrackModule::Configure(const Config& config) {
    ConfigReader reader(config);
    float highThresh = m_params.highThreshold;
    float lowThresh = m_params.lowThreshold;
    float matchIou = m_params.matchIou;
    int maxMiss = m_params.maxMissCount;
    std::string err;

    if (!reader.ReadFloat("highThreshold", highThresh, &highThresh, &err) ||
        !reader.ReadFloat("lowThreshold", lowThresh, &lowThresh, &err) ||
        !reader.ReadFloat("matchIou", matchIou, &matchIou, &err) ||
        !reader.ReadInt("maxMissCount", maxMiss, &maxMiss, &err)) {
        LOG_ERROR("ByteTrackModule '{}': invalid config value: {}", GetModuleName(), err);
        return ErrorCode::FAILURE;
    }

    if (!std::isfinite(highThresh) || !std::isfinite(lowThresh) || !std::isfinite(matchIou) || highThresh < 0.0f ||
        highThresh > 1.0f || lowThresh < 0.0f || lowThresh > highThresh || matchIou <= 0.0f || matchIou > 1.0f ||
        maxMiss < 0) {
        LOG_ERROR("ByteTrackModule '{}': invalid params (high={}, low={}, iou={}, maxMiss={})",
                  GetModuleName(),
                  highThresh,
                  lowThresh,
                  matchIou,
                  maxMiss);
        return ErrorCode::FAILURE;
    }

    m_params.highThreshold = highThresh;
    m_params.lowThreshold = lowThresh;
    m_params.matchIou = matchIou;
    m_params.maxMissCount = maxMiss;
    return ErrorCode::SUCCESS;
}

ErrorCode ByteTrackModule::Init() {
    m_activeRoutes.clear();
    m_epochTracker.Reset();
    return ErrorCode::SUCCESS;
}

ErrorCode ByteTrackModule::DeInit() {
    m_activeRoutes.clear();
    m_epochTracker.Reset();
    return ErrorCode::SUCCESS;
}

void ByteTrackModule::HandleRouteControl(const GpuRouteControlSignal& ctrl) {
    auto ctx = GetContext();
    if (ctrl.kind == GpuRouteControlKind::kRouteAdded) {
        if (m_epochTracker.OnRouteAdded(ctrl.routeId, ctrl.routeEpoch)) {
            m_activeRoutes[ctrl.routeId] = ByteTracker(m_params);
        } else if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
        }
        Broadcast(MakeMessage(ctrl, GetModuleName()));
        return;
    }

    if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
        if (m_epochTracker.OnRouteRemoved(ctrl.routeId, ctrl.routeEpoch)) {
            m_activeRoutes.erase(ctrl.routeId);
        }
        Broadcast(MakeMessage(ctrl, GetModuleName()));
        return;
    }
}

bool ByteTrackModule::EvaluateAndPrepareRoute(std::uint32_t routeId, std::uint64_t routeEpoch) {
    auto ctx = GetContext();
    std::uint64_t prevEpoch = 0;
    const RouteEpochVerdict verdict = m_epochTracker.EvaluateFrame(routeId, routeEpoch, &prevEpoch);
    if (verdict == RouteEpochVerdict::kDropStale) {
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
        }
        return false;
    }
    if (verdict == RouteEpochVerdict::kImplicitAdvance) {
        LOG_WARN("ByteTrackModule '{}': implicit routeEpoch advance for route {} ({} -> {})",
                 GetModuleName(),
                 routeId,
                 prevEpoch,
                 routeEpoch);
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricImplicitRouteEpochAdvanceTotal, 1);
        }
        m_activeRoutes[routeId] = ByteTracker(m_params);
        return true;
    }
    if (m_activeRoutes.find(routeId) == m_activeRoutes.end()) {
        m_activeRoutes.emplace(routeId, ByteTracker(m_params));
    }
    return true;
}

FrameResult
ByteTrackModule::TrackFrame(std::uint32_t routeId, const FrameResult& frame, std::uint64_t& activeTracksOut) {
    auto it = m_activeRoutes.find(routeId);
    if (it == m_activeRoutes.end()) {
        it = m_activeRoutes.emplace(routeId, ByteTracker(m_params)).first;
    }

    // Shallow-copy CPU metadata; FrameRef shares the underlying GPU buffer with zero VRAM copy.
    FrameResult out = frame;
    const std::vector<int> ids = it->second.Update(out.objects);
    for (std::size_t i = 0; i < out.objects.size(); ++i) {
        if (out.objects[i].parentIndex != -1) {
            continue;
        }
        const int tid = (i < ids.size()) ? ids[i] : -1;
        out.objects[i].trackId = tid;
        if (tid >= 0) {
            ++activeTracksOut;
        }
    }
    return out;
}

void ByteTrackModule::Process(Message& inputMessage) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        HandleRouteControl(*ctrl);
        return;
    }

    auto ctx = GetContext();
    if (const auto* batch = inputMessage.BorrowPtr<FrameResultBatch>()) {
        FrameResultBatch outBatch;
        outBatch.reserve(batch->size());

        std::uint64_t activeTracks = 0;
        for (std::size_t i = 0; i < batch->size(); ++i) {
            const FrameResult& frame = (*batch)[i];
            const std::uint32_t routeId = frame.routeId;
            std::uint64_t routeEpoch = frame.stamp.key.routeEpoch;
            if (routeEpoch == 0 && frame.frameRef) {
                routeEpoch = frame.frameRef->stamp.key.routeEpoch;
            }
            if (!EvaluateAndPrepareRoute(routeId, routeEpoch)) {
                continue;
            }
            outBatch.push_back(TrackFrame(routeId, frame, activeTracks));
        }

        if (outBatch.empty()) {
            return;
        }

        const std::uint64_t frameCount = static_cast<std::uint64_t>(outBatch.size());
        Broadcast(MakeMessage(std::move(outBatch), GetModuleName()));
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricTrackedFramesTotal, frameCount);
            ctx->GetMetrics().IncrementCounter(m_metricTrackedObjectsTotal, activeTracks);
        }
        return;
    }

    LOG_WARN("ByteTrackModule '{}': expected FrameResultBatch or GpuRouteControlSignal, got {}",
             GetModuleName(),
             inputMessage.ToString());
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricUnknownMessagesTotal, 1);
    }
}

}  // namespace gpu
}  // namespace nexusflow

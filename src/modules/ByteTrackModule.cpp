#include <nexusflow_gpu/modules/ByteTrackModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace nexusflow {
namespace gpu {

ByteTracker::ByteTracker() : m_params() {}

ByteTracker::ByteTracker(Params params) : m_params(params) {}

void ByteTracker::Reset() {
    m_tracks.clear();
    m_nextId = 1;
}

namespace {

bool IsValidDetection(const Detection& d) {
    return std::isfinite(d.score) && d.score >= 0.0f &&
           std::isfinite(d.box.x1) && std::isfinite(d.box.y1) &&
           std::isfinite(d.box.x2) && std::isfinite(d.box.y2) &&
           d.box.x2 > d.box.x1 && d.box.y2 > d.box.y1;
}

} // namespace

float ByteTracker::IoU(const BoundingBox& a, const BoundingBox& b) {
    if (!std::isfinite(a.x1) || !std::isfinite(a.y1) || !std::isfinite(a.x2) || !std::isfinite(a.y2) ||
        !std::isfinite(b.x1) || !std::isfinite(b.y1) || !std::isfinite(b.x2) || !std::isfinite(b.y2)) {
        return 0.0f;
    }
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float w = x2 - x1;
    const float h = y2 - y1;
    if (w <= 0.0f || h <= 0.0f) {
        return 0.0f;
    }
    const float intersection = w * h;
    const float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float uni = areaA + areaB - intersection;
    if (uni <= 0.0f) {
        return 0.0f;
    }
    return intersection / uni;
}

void ByteTracker::MatchStage(const std::vector<Detection>& detections,
                             const std::vector<std::size_t>& order,
                             float minScore,
                             float maxScore,
                             std::vector<bool>& trackMatched,
                             std::vector<int>& trackIds) {
    for (std::size_t k = 0; k < order.size(); ++k) {
        const std::size_t di = order[k];
        const float score = detections[di].score;
        if (score < minScore || score >= maxScore) {
            continue;
        }

        int best = -1;
        float bestIou = 0.0f;
        for (std::size_t t = 0; t < trackMatched.size(); ++t) {
            if (trackMatched[t]) {
                continue;
            }
            const float iou = IoU(detections[di].box, m_tracks[t].box);
            if (iou < m_params.matchIou) {
                continue;
            }
            if (best < 0 || iou > bestIou) {
                best = static_cast<int>(t);
                bestIou = iou;
            }
        }
        if (best < 0) {
            continue;
        }

        Track& track = m_tracks[static_cast<std::size_t>(best)];
        track.box = detections[di].box;
        track.score = score;
        track.missCount = 0;
        ++track.age;
        trackMatched[static_cast<std::size_t>(best)] = true;
        trackIds[di] = track.id;
    }
}

std::vector<int> ByteTracker::Update(const std::vector<Detection>& detections) {
    const std::size_t count = detections.size();
    std::vector<int> trackIds(count, -1);

    std::vector<std::size_t> order;
    order.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (IsValidDetection(detections[i])) {
            order.push_back(i);
        }
    }
    std::stable_sort(order.begin(), order.end(),
                     [&detections](std::size_t a, std::size_t b) {
                         return detections[a].score > detections[b].score;
                     });

    const std::size_t trackCount = m_tracks.size();
    std::vector<bool> trackMatched(trackCount, false);

    MatchStage(detections, order, m_params.highThreshold,
               std::numeric_limits<float>::max(), trackMatched, trackIds);
    MatchStage(detections, order, m_params.lowThreshold, m_params.highThreshold,
               trackMatched, trackIds);

    for (std::size_t k = 0; k < order.size(); ++k) {
        const std::size_t di = order[k];
        if (detections[di].score < m_params.highThreshold || trackIds[di] >= 0) {
            continue;
        }
        Track track;
        track.id = m_nextId++;
        track.box = detections[di].box;
        track.score = detections[di].score;
        track.missCount = 0;
        track.age = 1;
        m_tracks.push_back(track);
        trackIds[di] = track.id;
    }

    for (std::size_t t = 0; t < trackCount; ++t) {
        if (!trackMatched[t]) {
            ++m_tracks[t].missCount;
        }
    }
    m_tracks.erase(std::remove_if(m_tracks.begin(), m_tracks.end(),
                                  [this](const Track& track) {
                                      return track.missCount > m_params.maxMissCount;
                                  }),
                   m_tracks.end());

    return trackIds;
}

ByteTrackModule::ByteTrackModule(std::string name)
    : Module(std::move(name)),
      m_metricTrackedFramesTotal(GetModuleName() + ".trackedFramesTotal"),
      m_metricTrackedObjectsTotal(GetModuleName() + ".trackedObjectsTotal"),
      m_metricStaleRouteEpochDroppedTotal(GetModuleName() + ".staleRouteEpochDroppedTotal"),
      m_metricImplicitRouteEpochAdvanceTotal(GetModuleName() + ".implicitRouteEpochAdvanceTotal") {}

ModuleSchema ByteTrackModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "ByteTrackModule";
    schema.description = "Per-stream two-stage IoU multi-object tracker (ByteTrack) preserving FrameStamp/FrameRef.";
    schema.params = {
        {"highThreshold", ParamType::kFloat, "0.5", "Stage-1 high-confidence detection score threshold [0, 1].", false},
        {"lowThreshold", ParamType::kFloat, "0.1", "Stage-2 low-confidence detection score threshold [0, highThreshold].", false},
        {"matchIou", ParamType::kFloat, "0.3", "Minimum IoU for detection-to-track association (0, 1].", false},
        {"maxMissCount", ParamType::kInt, "30", "Maximum consecutive missed frames before dropping a track (>= 0).", false},
    };
    return schema;
}

ErrorCode ByteTrackModule::Configure(const Config& config) {
    const float highThresh = config.GetValueOrDefault<float>("highThreshold", m_params.highThreshold);
    const float lowThresh = config.GetValueOrDefault<float>("lowThreshold", m_params.lowThreshold);
    const float matchIou = config.GetValueOrDefault<float>("matchIou", m_params.matchIou);
    const int maxMiss = config.GetValueOrDefault<int>("maxMissCount", m_params.maxMissCount);

    if (!std::isfinite(highThresh) || !std::isfinite(lowThresh) || !std::isfinite(matchIou) ||
        highThresh < 0.0f || highThresh > 1.0f ||
        lowThresh < 0.0f || lowThresh > highThresh ||
        matchIou <= 0.0f || matchIou > 1.0f ||
        maxMiss < 0) {
        LOG_ERROR("ByteTrackModule '{}': invalid params (high={}, low={}, iou={}, maxMiss={})",
                  GetModuleName(), highThresh, lowThresh, matchIou, maxMiss);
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
                 GetModuleName(), routeId, prevEpoch, routeEpoch);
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

TrackedFrameDetections ByteTrackModule::TrackSingle(std::uint32_t routeId,
                                                    const FrameDetections& dets) {
    auto it = m_activeRoutes.find(routeId);
    if (it == m_activeRoutes.end()) {
        it = m_activeRoutes.emplace(routeId, ByteTracker(m_params)).first;
    }

    const std::vector<int> ids = it->second.Update(dets.detections);

    TrackedFrameDetections out;
    out.frameId = dets.frameId;
    out.streamId = routeId;
    out.stamp = dets.stamp;
    out.frameRef = dets.frameRef;
    out.detections = dets.detections;
    out.trackIds = ids;
    return out;
}

void ByteTrackModule::Process(Message& inputMessage) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        HandleRouteControl(*ctrl);
        return;
    }

    auto ctx = GetContext();
    if (const auto* single = inputMessage.BorrowPtr<FrameDetections>()) {
        const std::uint32_t routeId =
            (single->streamId != 0 || single->stamp.key.sourceId == 0)
                ? single->streamId
                : single->stamp.key.sourceId;
        const std::uint64_t routeEpoch = single->stamp.key.routeEpoch;
        if (!EvaluateAndPrepareRoute(routeId, routeEpoch)) {
            return;
        }
        TrackedFrameDetections out = TrackSingle(routeId, *single);
        std::uint64_t activeTracks = 0;
        for (std::size_t i = 0; i < out.trackIds.size(); ++i) {
            if (out.trackIds[i] >= 0) {
                ++activeTracks;
            }
        }
        Broadcast(MakeMessage(std::move(out), GetModuleName()));
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricTrackedFramesTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricTrackedObjectsTotal, activeTracks);
        }
        return;
    }

    if (const auto* batch = inputMessage.BorrowPtr<DetectionBatch>()) {
        TrackedDetectionBatch outBatch;
        outBatch.batchId = batch->batchId;
        outBatch.items.reserve(batch->items.size());
        const bool hasRouteIds = batch->routeIds.size() == batch->items.size();
        if (hasRouteIds) {
            outBatch.routeIds.reserve(batch->items.size());
        }

        std::uint64_t activeTracks = 0;
        for (std::size_t i = 0; i < batch->items.size(); ++i) {
            const std::uint32_t routeId = hasRouteIds ? batch->routeIds[i] : batch->items[i].streamId;
            const std::uint64_t routeEpoch = batch->items[i].stamp.key.routeEpoch;
            if (!EvaluateAndPrepareRoute(routeId, routeEpoch)) {
                continue;
            }
            TrackedFrameDetections tracked = TrackSingle(routeId, batch->items[i]);
            for (std::size_t j = 0; j < tracked.trackIds.size(); ++j) {
                if (tracked.trackIds[j] >= 0) {
                    ++activeTracks;
                }
            }
            outBatch.items.push_back(std::move(tracked));
            if (hasRouteIds) {
                outBatch.routeIds.push_back(routeId);
            }
        }

        if (outBatch.items.empty() && !batch->items.empty()) {
            return;
        }

        const std::uint64_t frameCount = static_cast<std::uint64_t>(outBatch.items.size());
        Broadcast(MakeMessage(std::move(outBatch), GetModuleName()));
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricTrackedFramesTotal, frameCount);
            ctx->GetMetrics().IncrementCounter(m_metricTrackedObjectsTotal, activeTracks);
        }
        return;
    }

    LOG_WARN("ByteTrackModule '{}': ignoring unsupported message payload ({})",
             GetModuleName(), inputMessage.ToString());
}

} // namespace gpu
} // namespace nexusflow

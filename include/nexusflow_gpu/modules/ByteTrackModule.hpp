#ifndef NEXUSFLOW_GPU_MODULES_BYTE_TRACK_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_BYTE_TRACK_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Config.hpp>
#include <nexusflow/Module.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Minimal CPU-only ByteTrack: two-stage IoU association that turns per-frame
/// detections into stable track ids (zero static mutable state).
class ByteTracker {
public:
    struct Params {
        /// Detections at or above this score take part in stage 1.
        float highThreshold = 0.5f;
        /// Detections in [lowThreshold, highThreshold) only take part in stage 2.
        float lowThreshold = 0.1f;
        /// Minimum IoU for a detection/track pair to be considered a match.
        float matchIou = 0.3f;
        /// A track is dropped once it has been unmatched for more frames than this.
        int maxMissCount = 30;
    };

    ByteTracker();
    explicit ByteTracker(Params params);

    /// Associates @p detections with live tracks and returns one track id per
    /// detection in the same order (-1 = unmatched low-score detection).
    std::vector<int> Update(const std::vector<Detection>& detections);

    /// Drops every track and restarts id numbering at 1.
    void Reset();

    const Params& GetParams() const { return m_params; }

private:
    struct Track {
        int id = -1;
        BoundingBox box;
        float score = 0.0f;
        int missCount = 0;
        int age = 0;
    };

    static float IoU(const BoundingBox& a, const BoundingBox& b);

    void MatchStage(const std::vector<Detection>& detections,
                    const std::vector<std::size_t>& order,
                    float minScore,
                    float maxScore,
                    std::vector<bool>& trackMatched,
                    std::vector<int>& trackIds);

    Params m_params;
    std::vector<Track> m_tracks;
    int m_nextId = 1;
};

/// Tracked detections for a single frame (preserves FrameStamp and FrameRef).
struct TrackedFrameDetections {
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    std::vector<Detection> detections;
    std::vector<int> trackIds;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Batched tracked detections corresponding to a DetectionBatch.
struct TrackedDetectionBatch {
    std::uint64_t batchId = 0;
    std::vector<TrackedFrameDetections> items;
    std::vector<std::uint32_t> routeIds;

    void ReleaseImageRefs() {
        for (std::size_t i = 0; i < items.size(); ++i) {
            items[i].ReleaseImageRef();
        }
    }
};

/// Formal NexusFlow module wrapping per-stream ByteTracker instances.
///
/// Accepts `FrameDetections` (emits `TrackedFrameDetections`) or
/// `DetectionBatch` (emits `TrackedDetectionBatch`), preserving `FrameStamp`
/// and `FrameRef` with zero FrameCache dependency and zero static mutable state.
class ByteTrackModule : public Module {
public:
    explicit ByteTrackModule(std::string name);
    ~ByteTrackModule() override = default;

    ErrorCode Configure(const Config& config) override;
    ErrorCode Init() override;
    ErrorCode DeInit() override;
    void Process(Message& inputMessage) override;

    static ModuleSchema GetSchema();

    std::size_t ActiveRouteCount() const { return m_activeRoutes.size(); }

private:
    void HandleRouteControl(const GpuRouteControlSignal& ctrl);
    bool EvaluateAndPrepareRoute(std::uint32_t routeId, std::uint64_t routeEpoch);
    TrackedFrameDetections TrackSingle(std::uint32_t routeId, const FrameDetections& dets);

    ByteTracker::Params m_params;
    std::unordered_map<std::uint32_t, ByteTracker> m_activeRoutes;
    RouteEpochTracker m_epochTracker;
    std::string m_metricTrackedFramesTotal;
    std::string m_metricTrackedObjectsTotal;
    std::string m_metricStaleRouteEpochDroppedTotal;
    std::string m_metricImplicitRouteEpochAdvanceTotal;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_BYTE_TRACK_MODULE_HPP

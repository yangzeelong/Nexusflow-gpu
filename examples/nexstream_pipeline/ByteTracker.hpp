#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_BYTE_TRACKER_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_BYTE_TRACKER_HPP

#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

/// Minimal CPU-only ByteTrack: two-stage IoU association that turns per-frame
/// detections into stable track ids.
///
/// Stage 1 associates high-score detections with every live track; stage 2
/// gives the remaining tracks a second chance against low-score detections
/// (that is what keeps ids stable when an object is briefly occluded or
/// blurred). High-score detections that matched nothing start a new track.
///
/// Not thread safe by design: it is owned by DisplaySink and only touched from
/// that module's worker thread.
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

    explicit ByteTracker(Params params = Params());

    /// Associates `detections` with the current tracks and returns one track id
    /// per detection, in the same order. -1 means "no track" (only possible for
    /// low-score detections that matched nothing).
    std::vector<int> Update(const std::vector<Detection>& detections);

    /// Drops every track and restarts id numbering at 1.
    void Reset();

private:
    struct Track {
        int id = -1;
        BoundingBox box;
        float score = 0.0f;
        int missCount = 0;
        int age = 0;
    };

    static float IoU(const BoundingBox& a, const BoundingBox& b);

    /// Greedy IoU association of the detections in `order` whose score falls in
    /// [minScore, maxScore) against the tracks not yet matched in this frame.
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

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_BYTE_TRACKER_HPP

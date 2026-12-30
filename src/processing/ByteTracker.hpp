#ifndef NEXUSFLOW_GPU_PROCESSING_BYTE_TRACKER_HPP
#define NEXUSFLOW_GPU_PROCESSING_BYTE_TRACKER_HPP

#include "geometry/GeometryTypes.hpp"
#include "payload/ObjectInfoTypes.hpp"

#include <cstddef>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Pure CPU-only ByteTrack: two-stage IoU association that turns per-frame
/// detections into stable track ids with zero module/framework dependencies
/// and zero static mutable state.
class ByteTracker {
public:
    struct Params {
        /// Candidates at or above this score take part in stage 1.
        float highThreshold = 0.5f;
        /// Candidates in [lowThreshold, highThreshold) take part in stage 2.
        float lowThreshold = 0.1f;
        /// Minimum IoU for a candidate/track pair to be considered a match.
        float matchIou = 0.3f;
        /// A track is dropped once it has been unmatched for more frames than this.
        int maxMissCount = 30;
    };

    ByteTracker();
    explicit ByteTracker(Params params);

    /// Associates top-level objects (`parentIndex == -1`) with live tracks and
    /// returns one track id per input object in the same order.
    /// Non-top-level objects (`parentIndex >= 0`) are ignored and receive -1.
    std::vector<int> Update(const std::vector<ObjectInfo>& objects);

    /// Associates parallel box/score arrays with live tracks and returns one
    /// track id per entry in the same order (-1 = invalid or unmatched low-score).
    std::vector<int> UpdateBoxes(const std::vector<BoundingBox>& boxes, const std::vector<float>& scores);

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

    void MatchStage(const std::vector<BoundingBox>& boxes,
                    const std::vector<float>& scores,
                    const std::vector<std::size_t>& order,
                    float minScore,
                    bool hasUpperBound,
                    float maxScoreExclusive,
                    std::vector<bool>& trackMatched,
                    std::vector<int>& trackIds);

    Params m_params;
    std::vector<Track> m_tracks;
    int m_nextId = 1;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PROCESSING_BYTE_TRACKER_HPP

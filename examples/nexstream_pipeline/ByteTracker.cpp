#include "ByteTracker.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace nexusflow {
namespace gpu {
namespace demo {

ByteTracker::ByteTracker(Params params) : m_params(params) {}

void ByteTracker::Reset() {
    m_tracks.clear();
    m_nextId = 1;
}

float ByteTracker::IoU(const BoundingBox& a, const BoundingBox& b) {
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

        // Greedy: take the best-IoU track that is still free this frame.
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

    // Process detections from the most to the least confident so that strong
    // boxes win the association before weak ones can steal a track.
    std::vector<std::size_t> order(count);
    for (std::size_t i = 0; i < count; ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&detections](std::size_t a, std::size_t b) {
                         return detections[a].score > detections[b].score;
                     });

    const std::size_t trackCount = m_tracks.size();
    std::vector<bool> trackMatched(trackCount, false);

    // Stage 1: high-score detections against every live track.
    MatchStage(detections, order, m_params.highThreshold,
               std::numeric_limits<float>::max(), trackMatched, trackIds);
    // Stage 2: low-score detections against the tracks stage 1 left over.
    MatchStage(detections, order, m_params.lowThreshold, m_params.highThreshold,
               trackMatched, trackIds);

    // High-score detections that matched nothing start a new track.
    for (std::size_t k = 0; k < count; ++k) {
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

    // Tracks that were not matched this frame age; drop the stale ones.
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

} // namespace demo
} // namespace gpu
} // namespace nexusflow

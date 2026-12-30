#include "processing/ByteTracker.hpp"

#include "geometry/BoxOps.hpp"

#include <algorithm>
#include <cmath>

namespace nexusflow {
namespace gpu {

namespace {

bool IsValidCandidate(const BoundingBox& box, float score) {
    return std::isfinite(score) && score >= 0.0f && std::isfinite(box.x1) && std::isfinite(box.y1) &&
           std::isfinite(box.x2) && std::isfinite(box.y2) && box.x2 > box.x1 && box.y2 > box.y1;
}

}  // namespace

ByteTracker::ByteTracker() : m_params() {}

ByteTracker::ByteTracker(Params params) : m_params(params) {}

void ByteTracker::Reset() {
    m_tracks.clear();
    m_nextId = 1;
}

void ByteTracker::MatchStage(const std::vector<BoundingBox>& boxes,
                             const std::vector<float>& scores,
                             const std::vector<std::size_t>& order,
                             float minScore,
                             bool hasUpperBound,
                             float maxScoreExclusive,
                             std::vector<bool>& trackMatched,
                             std::vector<int>& trackIds) {
    for (std::size_t k = 0; k < order.size(); ++k) {
        const std::size_t di = order[k];
        const float score = scores[di];
        if (score < minScore) {
            continue;
        }
        if (hasUpperBound && score >= maxScoreExclusive) {
            continue;
        }

        int best = -1;
        float bestIou = 0.0f;
        for (std::size_t t = 0; t < trackMatched.size(); ++t) {
            if (trackMatched[t]) {
                continue;
            }
            const float iou = BoxOps::ComputeIoU(boxes[di], m_tracks[t].box);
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
        track.box = boxes[di];
        track.score = score;
        track.missCount = 0;
        ++track.age;
        trackMatched[static_cast<std::size_t>(best)] = true;
        trackIds[di] = track.id;
    }
}

std::vector<int> ByteTracker::UpdateBoxes(const std::vector<BoundingBox>& boxes, const std::vector<float>& scores) {
    const std::size_t count = boxes.size();
    std::vector<int> trackIds(count, -1);
    if (boxes.size() != scores.size()) {
        return trackIds;
    }

    std::vector<std::size_t> order;
    order.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (IsValidCandidate(boxes[i], scores[i])) {
            order.push_back(i);
        }
    }
    std::stable_sort(
        order.begin(), order.end(), [&scores](std::size_t a, std::size_t b) { return scores[a] > scores[b]; });

    const std::size_t trackCount = m_tracks.size();
    std::vector<bool> trackMatched(trackCount, false);

    // Stage 1: high-confidence candidates [highThreshold, +inf)
    MatchStage(boxes, scores, order, m_params.highThreshold, false, 0.0f, trackMatched, trackIds);
    // Stage 2: low-confidence candidates [lowThreshold, highThreshold)
    MatchStage(boxes, scores, order, m_params.lowThreshold, true, m_params.highThreshold, trackMatched, trackIds);

    for (std::size_t k = 0; k < order.size(); ++k) {
        const std::size_t di = order[k];
        if (scores[di] < m_params.highThreshold || trackIds[di] >= 0) {
            continue;
        }
        Track track;
        track.id = m_nextId++;
        track.box = boxes[di];
        track.score = scores[di];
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
    m_tracks.erase(std::remove_if(m_tracks.begin(),
                                  m_tracks.end(),
                                  [this](const Track& track) { return track.missCount > m_params.maxMissCount; }),
                   m_tracks.end());

    return trackIds;
}

std::vector<int> ByteTracker::Update(const std::vector<ObjectInfo>& objects) {
    std::vector<int> trackIds(objects.size(), -1);
    std::vector<std::size_t> topLevelIndices;
    std::vector<BoundingBox> boxes;
    std::vector<float> scores;
    topLevelIndices.reserve(objects.size());
    boxes.reserve(objects.size());
    scores.reserve(objects.size());

    for (std::size_t i = 0; i < objects.size(); ++i) {
        if (objects[i].parentIndex != -1) {
            continue;
        }
        topLevelIndices.push_back(i);
        boxes.push_back(objects[i].box);
        scores.push_back(objects[i].score);
    }

    // Always invoke UpdateBoxes even when there are 0 top-level objects so
    // existing tracks still age and expire deterministically.
    const std::vector<int> topLevelIds = UpdateBoxes(boxes, scores);
    for (std::size_t k = 0; k < topLevelIndices.size() && k < topLevelIds.size(); ++k) {
        trackIds[topLevelIndices[k]] = topLevelIds[k];
    }
    return trackIds;
}

}  // namespace gpu
}  // namespace nexusflow

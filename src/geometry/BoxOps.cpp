#include "geometry/BoxOps.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nexusflow {
namespace gpu {
namespace BoxOps {

namespace {

bool IsFiniteBox(const BoundingBox& box) {
    return std::isfinite(box.x1) && std::isfinite(box.y1) && std::isfinite(box.x2) && std::isfinite(box.y2);
}

std::vector<std::size_t> RunGreedyNms(const std::vector<BoundingBox>& boxes,
                                      const std::vector<float>& scores,
                                      bool applyScoreThreshold,
                                      float scoreThreshold,
                                      float iouThreshold,
                                      std::size_t maxDetections,
                                      const std::vector<int>* classIds) {
    std::vector<std::size_t> kept;
    if (maxDetections == 0 || boxes.empty() || boxes.size() != scores.size()) {
        return kept;
    }
    if (classIds != nullptr && classIds->size() != boxes.size()) {
        return kept;
    }
    if (std::isnan(iouThreshold) || (applyScoreThreshold && std::isnan(scoreThreshold))) {
        return kept;
    }

    std::vector<std::size_t> order;
    order.reserve(boxes.size());
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const float score = scores[i];
        if (!std::isfinite(score)) {
            continue;
        }
        if (applyScoreThreshold && score < scoreThreshold) {
            continue;
        }
        order.push_back(i);
    }

    std::sort(order.begin(), order.end(), [&scores](std::size_t lhs, std::size_t rhs) {
        if (scores[lhs] != scores[rhs]) {
            return scores[lhs] > scores[rhs];
        }
        return lhs < rhs;
    });

    kept.reserve(std::min(order.size(), maxDetections));
    std::vector<unsigned char> suppressed(order.size(), 0);
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (suppressed[i] != 0) {
            continue;
        }
        const std::size_t keepIdx = order[i];
        kept.push_back(keepIdx);
        if (kept.size() >= maxDetections) {
            break;
        }
        for (std::size_t j = i + 1; j < order.size(); ++j) {
            if (suppressed[j] != 0) {
                continue;
            }
            const std::size_t candIdx = order[j];
            if (classIds != nullptr && (*classIds)[candIdx] != (*classIds)[keepIdx]) {
                continue;
            }
            if (ComputeIoU(boxes[keepIdx], boxes[candIdx]) > iouThreshold) {
                suppressed[j] = 1;
            }
        }
    }
    return kept;
}

}  // namespace

float ComputeIoU(const BoundingBox& a, const BoundingBox& b) {
    if (!IsFiniteBox(a) || !IsFiniteBox(b)) {
        return 0.0f;
    }
    const float wA = a.x2 - a.x1;
    const float hA = a.y2 - a.y1;
    const float wB = b.x2 - b.x1;
    const float hB = b.y2 - b.y1;
    if (wA <= 0.0f || hA <= 0.0f || wB <= 0.0f || hB <= 0.0f) {
        return 0.0f;
    }

    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float iw = ix2 - ix1;
    const float ih = iy2 - iy1;
    if (iw <= 0.0f || ih <= 0.0f) {
        return 0.0f;
    }

    const float inter = iw * ih;
    if (!(inter > 0.0f) || !std::isfinite(inter)) {
        return 0.0f;
    }
    const float areaA = wA * hA;
    const float areaB = wB * hB;
    const float uni = areaA + areaB - inter;
    if (!(uni > 0.0f) || !std::isfinite(uni)) {
        return 0.0f;
    }
    return inter / uni;
}

std::vector<std::size_t> ApplyNmsIndices(const std::vector<BoundingBox>& boxes,
                                         const std::vector<float>& scores,
                                         float iouThreshold,
                                         std::size_t maxDetections,
                                         const std::vector<int>* classIds) {
    return RunGreedyNms(
        boxes, scores, false, -std::numeric_limits<float>::infinity(), iouThreshold, maxDetections, classIds);
}

std::vector<std::size_t> ApplyNms(const std::vector<BoundingBox>& boxes,
                                  const std::vector<float>& scores,
                                  float scoreThreshold,
                                  float iouThreshold,
                                  std::size_t maxDetections,
                                  const std::vector<int>* classIds) {
    return RunGreedyNms(boxes, scores, true, scoreThreshold, iouThreshold, maxDetections, classIds);
}

}  // namespace BoxOps
}  // namespace gpu
}  // namespace nexusflow

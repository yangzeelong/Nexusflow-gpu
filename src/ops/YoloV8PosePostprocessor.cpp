#include "ops/YoloV8PosePostprocessor.hpp"

#include "geometry/BoxOps.hpp"
#include "pipeline/framework/ConfigReader.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

bool CheckedMulSize(std::size_t a, std::size_t b, std::size_t* out) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

}  // namespace

ErrorCode YoloV8PosePostprocessor::Configure(const Config& config, std::string* error) {
    ConfigReader reader(config);
    YoloV8PoseConfig candidate;

    if (!reader.ReadFloat("scoreThreshold", 0.25f, &candidate.scoreThreshold, error)) {
        return ErrorCode::FAILURE;
    }
    if (!std::isfinite(candidate.scoreThreshold)) {
        if (error != nullptr) {
            *error = "yolov8_pose: scoreThreshold must be finite";
        }
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadFloat("nmsIouThreshold", 0.45f, &candidate.nmsIouThreshold, error)) {
        return ErrorCode::FAILURE;
    }
    if (!std::isfinite(candidate.nmsIouThreshold)) {
        if (error != nullptr) {
            *error = "yolov8_pose: nmsIouThreshold must be finite";
        }
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadSize("maxDetections", 100u, &candidate.maxDetections, error)) {
        return ErrorCode::FAILURE;
    }
    if (candidate.maxDetections == 0u) {
        if (error != nullptr) {
            *error = "yolov8_pose: maxDetections must be > 0";
        }
        return ErrorCode::FAILURE;
    }

    const std::vector<std::string> defaultClassNames;
    if (!reader.ReadStringList("classNames", defaultClassNames, &candidate.classNames, error)) {
        return ErrorCode::FAILURE;
    }

    m_config = std::move(candidate);
    return ErrorCode::SUCCESS;
}

ErrorCode YoloV8PosePostprocessor::DecodeSampleOnHost(std::size_t /*sampleIndex*/,
                                                      const std::vector<HostTensorSlice>& sampleSlices,
                                                      const CoordTransform& transform,
                                                      PostprocessSample& outSample,
                                                      std::string* error) const {
    if (sampleSlices.size() != 1u) {
        if (error != nullptr) {
            *error = "yolov8_pose: expected exactly one output tensor";
        }
        return ErrorCode::FAILURE;
    }
    const HostTensorSlice& slice = sampleSlices[0];
    if (slice.dtype != DataType::kFloat32) {
        if (error != nullptr) {
            *error = "yolov8_pose: output tensor must be FP32";
        }
        return ErrorCode::FAILURE;
    }

    std::size_t channels = 0;
    std::size_t numAnchors = 0;
    if (slice.shape.size() == 3u) {
        if (slice.shape[0] != 1 || slice.shape[1] < 8 || slice.shape[2] < 0) {
            if (error != nullptr) {
                *error = "yolov8_pose: invalid 3D slice shape (expected [1, C >= 8, A >= 0])";
            }
            return ErrorCode::FAILURE;
        }
        channels = static_cast<std::size_t>(slice.shape[1]);
        numAnchors = static_cast<std::size_t>(slice.shape[2]);
    } else if (slice.shape.size() == 2u) {
        if (slice.shape[0] < 8 || slice.shape[1] < 0) {
            if (error != nullptr) {
                *error = "yolov8_pose: invalid 2D slice shape (expected [C >= 8, A >= 0])";
            }
            return ErrorCode::FAILURE;
        }
        channels = static_cast<std::size_t>(slice.shape[0]);
        numAnchors = static_cast<std::size_t>(slice.shape[1]);
    } else {
        if (error != nullptr) {
            *error = "yolov8_pose: tensor must be 2D [C, A] or 3D [B, C, A]";
        }
        return ErrorCode::FAILURE;
    }

    if (((channels - 5u) % 3u) != 0u) {
        if (error != nullptr) {
            *error = "yolov8_pose: invalid channel count (must satisfy C >= 8 and (C - 5) % 3 == 0)";
        }
        return ErrorCode::FAILURE;
    }

    outSample.objects.clear();
    outSample.attrs.clear();
    if (numAnchors == 0u || slice.sizeBytes == 0u) {
        return ErrorCode::SUCCESS;
    }

    std::size_t elementCount = 0;
    std::size_t requiredBytes = 0;
    if (!CheckedMulSize(channels, numAnchors, &elementCount) ||
        !CheckedMulSize(elementCount, sizeof(float), &requiredBytes)) {
        if (error != nullptr) {
            *error = "yolov8_pose: size overflow computing required slice bytes";
        }
        return ErrorCode::FAILURE;
    }
    if (slice.data == nullptr || slice.sizeBytes < requiredBytes) {
        if (error != nullptr) {
            *error = "yolov8_pose: host slice is missing or smaller than expected";
        }
        return ErrorCode::FAILURE;
    }

    const std::size_t numKeypoints = (channels - 5u) / 3u;
    const float* base = static_cast<const float*>(slice.data);
    const float* cxRow = base;
    const float* cyRow = base + numAnchors;
    const float* wRow = base + 2u * numAnchors;
    const float* hRow = base + 3u * numAnchors;
    const float* scoreRow = base + 4u * numAnchors;

    std::vector<BoundingBox> boxes;
    std::vector<float> scores;
    std::vector<std::vector<Keypoint>> rawKeypoints;
    boxes.reserve(numAnchors);
    scores.reserve(numAnchors);
    rawKeypoints.reserve(numAnchors);

    for (std::size_t a = 0; a < numAnchors; ++a) {
        const float score = scoreRow[a];
        if (!std::isfinite(score) || score < m_config.scoreThreshold) {
            continue;
        }
        const float halfW = 0.5f * wRow[a];
        const float halfH = 0.5f * hRow[a];
        BoundingBox box;
        box.x1 = cxRow[a] - halfW;
        box.y1 = cyRow[a] - halfH;
        box.x2 = cxRow[a] + halfW;
        box.y2 = cyRow[a] + halfH;
        boxes.push_back(box);
        scores.push_back(score);

        std::vector<Keypoint> kps(numKeypoints);
        for (std::size_t k = 0; k < numKeypoints; ++k) {
            const float* kbase = base + (5u + 3u * k) * numAnchors;
            kps[k].x = kbase[a];
            kps[k].y = kbase[numAnchors + a];
            kps[k].score = kbase[2u * numAnchors + a];
        }
        rawKeypoints.push_back(std::move(kps));
    }

    // Class-agnostic NMS across person poses.
    const std::vector<std::size_t> kept =
        BoxOps::ApplyNmsIndices(boxes, scores, m_config.nmsIouThreshold, m_config.maxDetections, nullptr);
    outSample.objects.reserve(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
        const std::size_t idx = kept[i];
        ObjectInfo obj;
        obj.box = boxes[idx];
        transform.MapBoxToSource(obj.box.x1, obj.box.y1, obj.box.x2, obj.box.y2);
        obj.score = scores[idx];
        obj.classId = 0;
        if (!m_config.classNames.empty()) {
            obj.label = m_config.classNames[0];
        }
        obj.keypoints = std::move(rawKeypoints[idx]);
        for (std::size_t k = 0; k < obj.keypoints.size(); ++k) {
            transform.MapPointToSource(obj.keypoints[k].x, obj.keypoints[k].y);
        }
        outSample.objects.push_back(std::move(obj));
    }
    return ErrorCode::SUCCESS;
}

}  // namespace gpu
}  // namespace nexusflow

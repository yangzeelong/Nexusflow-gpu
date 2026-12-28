#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_OSD_STYLE_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_OSD_STYLE_HPP

#include <nexusflow_gpu/core/GpuOsd.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

inline const char* CocoClassName(int classId) {
    static const char* const kNames[80] = {
        "person",        "bicycle",      "car",
        "motorcycle",    "airplane",     "bus",
        "train",         "truck",        "boat",
        "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench",        "bird",
        "cat",           "dog",          "horse",
        "sheep",         "cow",          "elephant",
        "bear",          "zebra",        "giraffe",
        "backpack",      "umbrella",     "handbag",
        "tie",           "suitcase",     "frisbee",
        "skis",          "snowboard",    "sports ball",
        "kite",          "baseball bat", "baseball glove",
        "skateboard",    "surfboard",    "tennis racket",
        "bottle",        "wine glass",   "cup",
        "fork",          "knife",        "spoon",
        "bowl",          "banana",       "apple",
        "sandwich",      "orange",       "broccoli",
        "carrot",        "hot dog",      "pizza",
        "donut",         "cake",         "chair",
        "couch",         "potted plant", "bed",
        "dining table",  "toilet",       "tv",
        "laptop",        "mouse",        "remote",
        "keyboard",      "cell phone",   "microwave",
        "oven",          "toaster",      "sink",
        "refrigerator",  "book",         "clock",
        "vase",          "scissors",     "teddy bear",
        "hair drier",    "toothbrush",
    };
    if (classId >= 0 && classId < 80) {
        return kNames[classId];
    }
    return "unknown";
}

/// 8-color BGR+Alpha palette indexed by `trackId % 8`.
inline OsdColor TrackOsdColor(int trackId) {
    static const OsdColor kPalette[8] = {
        {64, 64, 255, 255},    // red
        {64, 255, 64, 255},    // green
        {255, 128, 64, 255},   // blue
        {0, 200, 255, 255},    // yellow
        {255, 64, 255, 255},   // magenta
        {220, 220, 0, 255},    // cyan
        {255, 120, 180, 255},  // lavender
        {0, 140, 255, 255},    // orange
    };
    if (trackId < 0) {
        return OsdColor{160, 160, 160, 255};
    }
    return kPalette[static_cast<std::size_t>(trackId) % 8u];
}

inline bool FiniteCoordToInt(float v, int& out) {
    if (!std::isfinite(v)) {
        return false;
    }
    constexpr double kCoordLimit = 1000000.0;
    const double d = static_cast<double>(v);
    if (d < -kCoordLimit) {
        out = static_cast<int>(-kCoordLimit);
    } else if (d > kCoordLimit) {
        out = static_cast<int>(kCoordLimit);
    } else {
        out = static_cast<int>(std::llround(d));
    }
    return true;
}

inline void
AppendDetectionOsd(const Detection& det, int trackId, std::vector<OsdRect>& rects, std::vector<OsdText>& texts) {
    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;
    if (!FiniteCoordToInt(det.box.x1, x1) || !FiniteCoordToInt(det.box.y1, y1) || !FiniteCoordToInt(det.box.x2, x2) ||
        !FiniteCoordToInt(det.box.y2, y2)) {
        return;
    }
    const int w = x2 - x1;
    const int h = y2 - y1;
    if (w <= 0 || h <= 0) {
        return;
    }

    const OsdColor color = TrackOsdColor(trackId);
    OsdRect boxRect;
    boxRect.x = x1;
    boxRect.y = y1;
    boxRect.width = w;
    boxRect.height = h;
    boxRect.thickness = 2;
    boxRect.color = color;
    boxRect.filled = false;
    rects.push_back(boxRect);

    const float safeScore = std::isfinite(det.score) ? det.score : 0.0f;
    char label[64];
    std::snprintf(label, sizeof(label), "%s #%d %.2f", CocoClassName(det.classId), trackId, safeScore);

    OsdText txt;
    txt.x = x1;
    txt.y = y1 >= 18 ? (y1 - 18) : y1;
    txt.utf8Text = label;
    txt.textColor = OsdColor{255, 255, 255, 255};
    txt.bgColor = OsdColor{color.b, color.g, color.r, 180};
    txt.drawBg = true;
    texts.push_back(std::move(txt));
}

inline void AppendPoseOsd(const PoseDetection& pose,
                          int trackId,
                          std::vector<OsdRect>& rects,
                          std::vector<OsdLine>& lines,
                          std::vector<OsdText>& texts) {
    static const int kPoseSkeleton[][2] = {
        {0, 1},
        {0, 2},
        {1, 3},
        {2, 4},
        {5, 6},
        {5, 7},
        {7, 9},
        {6, 8},
        {8, 10},
        {5, 11},
        {6, 12},
        {11, 12},
        {11, 13},
        {13, 15},
        {12, 14},
        {14, 16},
    };
    const float kMinKptScore = 0.3f;
    const int kDotRadius = 3;

    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;
    const bool validBox = FiniteCoordToInt(pose.box.x1, x1) && FiniteCoordToInt(pose.box.y1, y1) &&
                          FiniteCoordToInt(pose.box.x2, x2) && FiniteCoordToInt(pose.box.y2, y2);
    const OsdColor color = TrackOsdColor(trackId);

    if (validBox && x2 > x1 && y2 > y1) {
        OsdRect boxRect;
        boxRect.x = x1;
        boxRect.y = y1;
        boxRect.width = x2 - x1;
        boxRect.height = y2 - y1;
        boxRect.thickness = 2;
        boxRect.color = color;
        boxRect.filled = false;
        rects.push_back(boxRect);
    }

    const std::size_t kptCount = pose.keypoints.size();
    for (std::size_t b = 0; b < sizeof(kPoseSkeleton) / sizeof(kPoseSkeleton[0]); ++b) {
        const std::size_t from = static_cast<std::size_t>(kPoseSkeleton[b][0]);
        const std::size_t to = static_cast<std::size_t>(kPoseSkeleton[b][1]);
        if (from >= kptCount || to >= kptCount) {
            continue;
        }
        const Keypoint& ka = pose.keypoints[from];
        const Keypoint& kb = pose.keypoints[to];
        if (!std::isfinite(ka.score) || !std::isfinite(kb.score) || ka.score < kMinKptScore ||
            kb.score < kMinKptScore) {
            continue;
        }
        int ax = 0;
        int ay = 0;
        int bx = 0;
        int by = 0;
        if (!FiniteCoordToInt(ka.x, ax) || !FiniteCoordToInt(ka.y, ay) || !FiniteCoordToInt(kb.x, bx) ||
            !FiniteCoordToInt(kb.y, by)) {
            continue;
        }
        OsdLine bone;
        bone.x1 = ax;
        bone.y1 = ay;
        bone.x2 = bx;
        bone.y2 = by;
        bone.thickness = 2;
        bone.color = color;
        lines.push_back(bone);
    }

    for (std::size_t k = 0; k < kptCount; ++k) {
        const Keypoint& kpt = pose.keypoints[k];
        if (!std::isfinite(kpt.score) || kpt.score < kMinKptScore) {
            continue;
        }
        int kx = 0;
        int ky = 0;
        if (!FiniteCoordToInt(kpt.x, kx) || !FiniteCoordToInt(kpt.y, ky)) {
            continue;
        }
        OsdRect dot;
        dot.x = kx - kDotRadius;
        dot.y = ky - kDotRadius;
        dot.width = kDotRadius * 2 + 1;
        dot.height = kDotRadius * 2 + 1;
        dot.thickness = 1;
        dot.color = color;
        dot.filled = true;
        rects.push_back(dot);
    }

    if (validBox) {
        const float safeScore = std::isfinite(pose.score) ? pose.score : 0.0f;
        char label[64];
        std::snprintf(label, sizeof(label), "pose #%d %.2f", trackId, safeScore);
        OsdText txt;
        txt.x = x1;
        txt.y = y1 >= 18 ? (y1 - 18) : y1;
        txt.utf8Text = label;
        txt.textColor = OsdColor{255, 255, 255, 255};
        txt.bgColor = OsdColor{color.b, color.g, color.r, 180};
        txt.drawBg = true;
        texts.push_back(std::move(txt));
    }
}

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_OSD_STYLE_HPP

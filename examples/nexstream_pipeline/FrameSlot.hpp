#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_SLOT_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_SLOT_HPP

#include <nexusflow_gpu/ops/CascadeTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

/// One frame ready for on-screen display: BGR24 in host memory (the byte order
/// Windows DIB expects) plus the detections or poses that belong to it.
///
/// The two result vectors are mutually exclusive: the detection branch fills
/// `detections`/`trackIds`, the pose branch fills `poses`/`poseTrackIds`.
struct DisplayFrame {
    std::uint64_t frameId = 0;
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;
    std::vector<Detection> detections;
    /// Track id per detection, same order and length as `detections`.
    std::vector<int> trackIds;
    std::vector<PoseDetection> poses;
    /// Track id per pose, same order and length as `poses`.
    std::vector<int> poseTrackIds;
    /// Lossless final cascade records in complete-source-frame coordinates.
    /// `detections`/`poses` above are display-space conveniences for cascade
    /// frames; these records retain model versions, classes/scores, transforms,
    /// and the primary/secondary association without silent field loss.
    std::vector<DetectionAttr> detectionAttrs;
};

/// Single-slot hand-off between the pipeline worker and the UI thread.
///
/// The producer overwrites the slot with the newest frame; the consumer takes
/// it at most once. Dropping intermediate frames is intentional: the window
/// only ever needs the latest picture.
class FrameSlot {
public:
    void Publish(DisplayFrame frame) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_frame = std::move(frame);
        m_hasNew = true;
    }

    bool TryTake(DisplayFrame& out) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_hasNew) {
            return false;
        }
        out = std::move(m_frame);
        m_hasNew = false;
        return true;
    }

private:
    std::mutex m_mutex;
    DisplayFrame m_frame;
    bool m_hasNew = false;
};

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_FRAME_SLOT_HPP

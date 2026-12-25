#include "DisplaySink.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

namespace {

/// Tracker parameters for the pose branch. Pose scores are already filtered at
/// the postprocess threshold (0.25), so the high-score stage starts there: with
/// ByteTracker's default 0.5 a pose below 0.5 that matches no track would be
/// dropped, which would hide most poses on the first frames.
ByteTracker::Params PoseTrackerParams() {
    ByteTracker::Params params;
    params.highThreshold = 0.25f;
    params.lowThreshold = 0.1f;
    return params;
}

} // namespace

DisplaySink::DisplaySink(std::string name,
                         std::shared_ptr<FrameSlot> slot,
                         std::shared_ptr<FrameCache> cache,
                         int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_slot(std::move(slot)),
      m_cache(std::move(cache)),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal"),
      m_poseTracker(PoseTrackerParams()) {}

ErrorCode DisplaySink::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }
    m_modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    m_modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);
    if (m_modelWidth <= 0 || m_modelHeight <= 0) {
        LOG_ERROR("DisplaySink '{}': invalid model size {}x{}",
                  GetModuleName(), m_modelWidth, m_modelHeight);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

void DisplaySink::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    // The pose branch replaces the postprocess stage, so the payload type tells
    // the two topologies apart without any extra configuration.
    if (inputMessage.HasType<FrameDetections>()) {
        ProcessDetections(inputMessage.Borrow<FrameDetections>(), stream);
        return;
    }
    if (inputMessage.HasType<FramePoses>()) {
        ProcessPoses(inputMessage.Borrow<FramePoses>(), stream);
        return;
    }
    LOG_WARN("DisplaySink '{}': expected FrameDetections or FramePoses, got {}",
             GetModuleName(), inputMessage.ToString());
}

bool DisplaySink::DownloadFrame(std::uint64_t frameId, GpuStream& stream, DisplayFrame& out) {
    GpuFrame frame;
    if (!m_cache->Take(frameId, frame)) {
        // The frame was already evicted (slow branch) or has not been parked yet.
        return false;
    }
    if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
        LOG_WARN("DisplaySink '{}': invalid frame {} from cache", GetModuleName(), frameId);
        return false;
    }

    WaitInputReady(frame.readyEvent);

    const int width = frame.width;
    const int height = frame.height;
    if (frame.pitch < 0) {
        LOG_WARN("DisplaySink '{}': negative pitch={} for frame {}",
                 GetModuleName(), frame.pitch, frame.frameId);
        return false;
    }
    if (static_cast<std::size_t>(width) > (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
        LOG_WARN("DisplaySink '{}': width {} overflows DIB stride for frame {}",
                 GetModuleName(), width, frame.frameId);
        return false;
    }
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 3u;
    const std::size_t dibStride = (rowBytes + 3u) & ~static_cast<std::size_t>(3u);
    const std::size_t pitchBytes =
        frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : rowBytes;
    if (pitchBytes < rowBytes ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / dibStride) {
        LOG_WARN("DisplaySink '{}': invalid geometry {}x{} pitch={} for frame {}",
                 GetModuleName(), width, height, frame.pitch, frame.frameId);
        return false;
    }
    const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
    if (frame.buffer->SizeBytes() < rawBytes) {
        LOG_WARN("DisplaySink '{}': buffer size {} smaller than required {} for frame {}",
                 GetModuleName(), frame.buffer->SizeBytes(), rawBytes, frame.frameId);
        return false;
    }

    std::vector<std::uint8_t> raw(rawBytes, 0);
    if (!frame.buffer->CopyToHost(raw.data(), rawBytes, &stream)) {
        LOG_ERROR("DisplaySink '{}': failed to download frame {}", GetModuleName(), frame.frameId);
        return false;
    }
    if (!stream.Synchronize()) {
        LOG_ERROR("DisplaySink '{}': stream synchronization failed for frame {}",
                  GetModuleName(), frame.frameId);
        return false;
    }

    out.frameId = frame.frameId;
    out.width = width;
    out.height = height;
    const std::size_t dstBytes = dibStride * static_cast<std::size_t>(height);
    out.rgb.assign(dstBytes, 0);
    if (pitchBytes == dibStride && dibStride == rowBytes) {
        std::memcpy(out.rgb.data(), raw.data(), dstBytes);
    } else {
        for (int y = 0; y < height; ++y) {
            std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * dibStride,
                        raw.data() + static_cast<std::size_t>(y) * pitchBytes,
                        rowBytes);
        }
    }
    return true;
}

void DisplaySink::ProcessDetections(const FrameDetections& detections, GpuStream& stream) {
    DisplayFrame out;
    if (!DownloadFrame(detections.frameId, stream, out)) {
        return;
    }

    // Track in the model space the boxes were produced in: it is identical for
    // every frame, so IoU association stays consistent.
    const std::vector<int> trackIds = m_tracker.Update(detections.detections);

    // Detections are in the preprocessed model space (e.g. 640x640); map them
    // back onto the source frame before the window draws them. Detections that
    // got no track (low score, nothing to associate with) are dropped so that
    // `detections` and `trackIds` stay index-aligned.
    const double scaleX = static_cast<double>(out.width) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(out.height) / static_cast<double>(m_modelHeight);
    out.detections.reserve(detections.detections.size());
    out.trackIds.reserve(detections.detections.size());
    for (std::size_t i = 0; i < detections.detections.size(); ++i) {
        const int trackId = i < trackIds.size() ? trackIds[i] : -1;
        if (trackId < 0) {
            continue;
        }
        Detection detection = detections.detections[i];
        detection.box.x1 = static_cast<float>(detection.box.x1 * scaleX);
        detection.box.y1 = static_cast<float>(detection.box.y1 * scaleY);
        detection.box.x2 = static_cast<float>(detection.box.x2 * scaleX);
        detection.box.y2 = static_cast<float>(detection.box.y2 * scaleY);
        out.detections.push_back(detection);
        out.trackIds.push_back(trackId);
    }

    PublishFrame(std::move(out));
}

void DisplaySink::ProcessPoses(const FramePoses& poses, GpuStream& stream) {
    DisplayFrame out;
    if (!DownloadFrame(poses.frameId, stream, out)) {
        return;
    }

    // The tracker associates boxes, so the pose boxes are handed over as person
    // detections (classId 0) to reuse the same IoU association.
    std::vector<Detection> boxes;
    boxes.reserve(poses.poses.size());
    for (const PoseDetection& pose : poses.poses) {
        Detection detection;
        detection.box = pose.box;
        detection.classId = 0; // person
        detection.score = pose.score;
        boxes.push_back(detection);
    }
    const std::vector<int> trackIds = m_poseTracker.Update(boxes);

    // Boxes and keypoints share the preprocessed model space, so both are mapped
    // back onto the source frame with the same scale. Poses without a track are
    // dropped so that `poses` and `poseTrackIds` stay index-aligned.
    const double scaleX = static_cast<double>(out.width) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(out.height) / static_cast<double>(m_modelHeight);
    out.poses.reserve(poses.poses.size());
    out.poseTrackIds.reserve(poses.poses.size());
    for (std::size_t i = 0; i < poses.poses.size(); ++i) {
        const int trackId = i < trackIds.size() ? trackIds[i] : -1;
        if (trackId < 0) {
            continue;
        }
        PoseDetection pose = poses.poses[i];
        pose.box.x1 = static_cast<float>(pose.box.x1 * scaleX);
        pose.box.y1 = static_cast<float>(pose.box.y1 * scaleY);
        pose.box.x2 = static_cast<float>(pose.box.x2 * scaleX);
        pose.box.y2 = static_cast<float>(pose.box.y2 * scaleY);
        for (Keypoint& keypoint : pose.keypoints) {
            keypoint.x = static_cast<float>(keypoint.x * scaleX);
            keypoint.y = static_cast<float>(keypoint.y * scaleY);
        }
        out.poses.push_back(std::move(pose));
        out.poseTrackIds.push_back(trackId);
    }

    PublishFrame(std::move(out));
}

void DisplaySink::PublishFrame(DisplayFrame frame) {
    m_slot->Publish(std::move(frame));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, 1);
    }
}

} // namespace demo
} // namespace gpu
} // namespace nexusflow

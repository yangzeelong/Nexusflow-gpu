#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_DISPLAY_SINK_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_DISPLAY_SINK_HPP

#include "ByteTracker.hpp"
#include "FrameCache.hpp"
#include "FrameSlot.hpp"

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include <memory>
#include <string>

namespace nexusflow {
namespace gpu {
namespace demo {

/// Sink that turns `FrameDetections` or `FramePoses` into a displayable picture.
///
/// The results carry only a frameId, so the matching `GpuFrame` is taken from
/// the shared FrameCache (the source parked it when it broadcast the frame).
/// Pixels are downloaded once and published to a FrameSlot; drawing happens in
/// the window layer (GDI).
class DisplaySink : public GpuModuleBase {
public:
    DisplaySink(std::string name,
                std::shared_ptr<FrameSlot> slot,
                std::shared_ptr<FrameCache> cache,
                int defaultDeviceId = 0);

    ErrorCode Configure(const Config& config) override;

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    /// Takes the frame @p frameId from the cache, downloads its pixels and fills
    /// `frameId`/`width`/`height`/`rgb` of @p out. Returns false when the frame
    /// is gone or the copy failed; the caller then skips the frame.
    bool DownloadFrame(std::uint64_t frameId, GpuStream& stream, DisplayFrame& out);

    /// Detection branch: `FrameDetections` -> boxes with track ids.
    void ProcessDetections(const FrameDetections& detections, GpuStream& stream);

    /// Pose branch: `FramePoses` -> boxes with track ids plus keypoints.
    void ProcessPoses(const FramePoses& poses, GpuStream& stream);

    /// Hands @p frame to the UI thread and counts it.
    void PublishFrame(DisplayFrame frame);

    std::shared_ptr<FrameSlot> m_slot;
    std::shared_ptr<FrameCache> m_cache;
    std::string m_metricDisplayedTotal;

    /// Assigns stable ids to the detections of every published frame. Only
    /// touched from this module's worker thread.
    ByteTracker m_tracker;

    /// Assigns stable ids to the pose boxes of every published frame. Kept
    /// separate from `m_tracker` because pose scores are already filtered at the
    /// postprocess threshold (0.25), so its high-score stage has to start there
    /// instead of at ByteTracker's default 0.5.
    ByteTracker m_poseTracker;

    /// Model input size the results were produced in. GpuPostprocessModule and
    /// GpuPosePostprocessModule report boxes (and keypoints) in the preprocessed
    /// tensor space, so they must be scaled back to the source frame before
    /// drawing.
    int m_modelWidth = 640;
    int m_modelHeight = 640;
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_DISPLAY_SINK_HPP

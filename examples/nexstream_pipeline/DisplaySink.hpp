#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_DISPLAY_SINK_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_DISPLAY_SINK_HPP

#include "ByteTracker.hpp"
#include "FrameCache.hpp"
#include "FrameSlot.hpp"

#include <nexusflow_gpu/core/GpuOsd.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

/// Single-route sink that turns `FrameDetections` or `FramePoses` into a
/// finished BGR24 `DisplayFrame` with GPU OSD (boxes, skeletons, labels)
/// already baked in on the GPU before a single D2H transfer.
class DisplaySink : public GpuModuleBase {
public:
    DisplaySink(std::string name,
                std::shared_ptr<FrameSlot> slot,
                std::shared_ptr<FrameCache> cache,
                int defaultDeviceId = 0);

    ErrorCode Configure(const Config& config) override;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    bool FetchFrame(std::uint64_t frameId, GpuFrame& outFrame);

    /// Copies @p frame into `m_workCanvas`, renders GPU OSD primitives, performs
    /// a single D2H into `m_pinnedFrame`, and populates `out.rgb`/`width`/`height`.
    bool RenderAndDownload(const GpuFrame& frame,
                           const std::vector<OsdRect>& rects,
                           const std::vector<OsdLine>& lines,
                           const std::vector<OsdText>& texts,
                           GpuStream& stream,
                           DisplayFrame& out);

    /// Detection branch: `FrameDetections` -> boxes with track ids.
    void ProcessDetections(const FrameDetections& detections, GpuStream& stream);

    /// Pose branch: `FramePoses` -> boxes with track ids plus keypoints.
    void ProcessPoses(const FramePoses& poses, GpuStream& stream);

    /// Hands @p frame to the UI thread and counts it.
    void PublishFrame(DisplayFrame frame);

    std::shared_ptr<FrameSlot> m_slot;
    std::shared_ptr<FrameCache> m_cache;
    std::string m_metricDisplayedTotal;

    ByteTracker m_tracker;
    ByteTracker m_poseTracker;

    GpuOsdRenderer m_osdRenderer;
    std::shared_ptr<GpuBuffer> m_workCanvas;
    std::shared_ptr<GpuBuffer> m_pinnedFrame;

    bool m_consumeCache = true;
    int m_modelWidth = 640;
    int m_modelHeight = 640;
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_DISPLAY_SINK_HPP

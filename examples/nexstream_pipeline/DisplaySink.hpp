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

/// Sink that turns `FrameDetections` into a displayable picture.
///
/// The detections carry only a frameId, so the matching `GpuFrame` is taken from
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
    std::shared_ptr<FrameSlot> m_slot;
    std::shared_ptr<FrameCache> m_cache;
    std::string m_metricDisplayedTotal;

    /// Assigns stable ids to the detections of every published frame. Only
    /// touched from this module's worker thread.
    ByteTracker m_tracker;

    /// Model input size the detections were produced in. GpuPostprocessModule
    /// reports boxes in the preprocessed tensor space, so they must be scaled
    /// back to the source frame before drawing.
    int m_modelWidth = 640;
    int m_modelHeight = 640;
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_DISPLAY_SINK_HPP

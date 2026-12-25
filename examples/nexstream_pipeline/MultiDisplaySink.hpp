#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP

#include "ByteTracker.hpp"
#include "FrameCache.hpp"
#include "FrameSlot.hpp"

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

/// Sink that splits a multi-route `DetectionBatch` back into one picture per
/// route.
///
/// A multi-route pipeline aggregates N streams into one batched inference, so
/// the detections of every route arrive in a single `DetectionBatch`. This sink
/// groups the items by `DetectionBatch::routeIds` (parallel to `items`) and, for
/// every item:
///  - takes the matching `GpuFrame` from that route's FrameCache,
///  - downloads the pixels once,
///  - maps the boxes from the model space back onto the source frame,
///  - assigns track ids with a per-route ByteTracker,
///  - publishes the result to that route's FrameSlot.
///
/// Each route owns its own FrameCache: every source numbers its frames from 1,
/// so a cache shared by all routes would let one route overwrite another
/// route's frame. Each route also owns its own ByteTracker, because track ids
/// are only meaningful within one stream.
///
/// Route resolution per item, in order:
///  1. `DetectionBatch::routeIds[i]` when the batch carries it;
///  2. otherwise the item index, when the batch holds exactly one item per
///     route (a multi-route batch is ordered by route index, see
///     GpuBatcherModule);
///  3. otherwise route 0 (single-route producer).
class MultiDisplaySink : public GpuModuleBase {
public:
    MultiDisplaySink(std::string name,
                     std::vector<std::shared_ptr<FrameSlot>> slots,
                     std::vector<std::shared_ptr<FrameCache>> caches,
                     int defaultDeviceId = 0);

    ErrorCode Configure(const Config& config) override;

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    /// Publishes one already-downloaded frame to route @p routeId.
    void PublishRoute(std::uint32_t routeId,
                      const FrameDetections& detections,
                      const std::vector<std::uint8_t>& raw,
                      int width,
                      int height,
                      int pitch);

    /// One slot per route; the window layer takes the newest frame from it.
    std::vector<std::shared_ptr<FrameSlot>> m_slots;
    /// One frame cache per route, parallel to `m_slots`.
    std::vector<std::shared_ptr<FrameCache>> m_caches;
    /// One tracker per route: track ids must not mix between streams.
    std::vector<ByteTracker> m_trackers;
    /// Set once per route when a frameId is missing from that route's cache, so
    /// a broken frame-id hand-off is reported instead of showing a black window.
    std::vector<bool> m_missingFrameReported;
    std::string m_metricDisplayedTotal;

    /// Model input size the detections were produced in. GpuPostprocessModule
    /// reports boxes in the preprocessed tensor space, so they must be scaled
    /// back to the source frame before drawing.
    int m_modelWidth = 640;
    int m_modelHeight = 640;
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP

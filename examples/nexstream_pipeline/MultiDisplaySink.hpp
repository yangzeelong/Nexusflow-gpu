#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP

#include "ByteTracker.hpp"
#include "FrameCache.hpp"
#include "FrameSlot.hpp"

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

/// Sink that renders a multi-route `DetectionBatch` either into one FrameSlot
/// per route (legacy mode) or into a single GPU-tiled composite canvas
/// (recommended multi-route mode, analogous to DeepStream's `nvmultistreamtiler`).
///
/// In GPU Tiling mode:
///  - A single persistent device canvas (`m_gpuCanvas`) and pinned staging buffer
///    (`m_pinnedCanvas`) are allocated once in `OnGpuInit()`.
///  - Each ready route in the batch is asynchronously resized and blitted into
///    its grid cell on the GPU via `ResizeBlitBgr24()`.
///  - Only ONE D2H copy and ONE `stream.Synchronize()` occur per batch, after
///    which per-route `ByteTracker` instances update canvas-space detections
///    (cached per route so partial batches keep non-updated tiles and boxes
///    flicker-free) and publish a single composite `DisplayFrame`.
class MultiDisplaySink : public GpuModuleBase {
public:
    /// Per-route mode: publishes one DisplayFrame per route to `slots[route]`.
    MultiDisplaySink(std::string name,
                     std::vector<std::shared_ptr<FrameSlot>> slots,
                     std::vector<std::shared_ptr<FrameCache>> caches,
                     int defaultDeviceId = 0);

    /// GPU Tiling composite mode: blits every ready route onto a single
    /// `(gridCols * tileWidth) x (gridRows * tileHeight)` GPU canvas and
    /// publishes the composite BGR24 frame + canvas-space boxes to `compositeSlot`.
    MultiDisplaySink(std::string name,
                     std::shared_ptr<FrameSlot> compositeSlot,
                     std::vector<std::shared_ptr<FrameCache>> caches,
                     int gridCols,
                     int gridRows,
                     int tileWidth,
                     int tileHeight,
                     int defaultDeviceId = 0);

    ErrorCode Configure(const Config& config) override;

    std::size_t RouteCount() const { return m_caches.size(); }
    int GetCanvasWidth() const { return m_canvasWidth; }
    int GetCanvasHeight() const { return m_canvasHeight; }

    /// Thread-safe snapshot of per-route displayed frame counts.
    std::vector<std::uint64_t> GetRouteFrameCounts() const;
    /// Thread-safe total displayed frames summed across all routes.
    std::uint64_t GetTotalDisplayedFrames() const;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void InitCounters(std::size_t routeCount);
    void ProcessPerRoute(const DetectionBatch& batch, GpuStream& stream);
    void ProcessComposite(const DetectionBatch& batch, GpuStream& stream);

    /// Publishes one already-downloaded frame to route @p routeId (per-route mode).
    void PublishRoute(std::uint32_t routeId,
                      const FrameDetections& detections,
                      const std::uint8_t* raw,
                      std::size_t rawBytes,
                      int width,
                      int height,
                      std::size_t pitchBytes);

    /// Per-route slots (used only when `m_compositeSlot` is null).
    std::vector<std::shared_ptr<FrameSlot>> m_slots;
    /// Single composite slot (non-null enables GPU Tiling mode).
    std::shared_ptr<FrameSlot> m_compositeSlot;
    /// One frame cache per route.
    std::vector<std::shared_ptr<FrameCache>> m_caches;
    /// Reusable pinned host staging buffers (per-route mode).
    std::vector<std::shared_ptr<GpuBuffer>> m_pinnedBuffers;
    /// One tracker per route: track ids must not mix between streams.
    std::vector<ByteTracker> m_trackers;
    /// Set once per route when a frameId is missing from that route's cache.
    std::vector<bool> m_missingFrameReported;

    // GPU Tiling composite state.
    int m_gridCols = 0;
    int m_gridRows = 0;
    int m_tileWidth = 0;
    int m_tileHeight = 0;
    int m_canvasWidth = 0;
    int m_canvasHeight = 0;
    std::size_t m_canvasPitch = 0;
    std::size_t m_canvasBytes = 0;
    std::shared_ptr<GpuBuffer> m_gpuCanvas;
    std::shared_ptr<GpuBuffer> m_pinnedCanvas;
    std::vector<std::vector<Detection>> m_routeDetections;
    std::vector<std::vector<int>> m_routeTrackIds;
    std::uint64_t m_compositeFrameId = 0;

    // Thread-safe per-route and aggregate frame counters.
    std::vector<std::unique_ptr<std::atomic<std::uint64_t>>> m_routeFrameCounts;
    std::atomic<std::uint64_t> m_totalDisplayedFrames{0};

    std::string m_metricDisplayedTotal;
    std::string m_metricCacheMissTotal;

    int m_modelWidth = 640;
    int m_modelHeight = 640;
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP

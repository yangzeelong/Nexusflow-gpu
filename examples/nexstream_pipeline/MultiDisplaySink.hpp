#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_MULTI_DISPLAY_SINK_HPP

#include "ByteTracker.hpp"
#include "FrameSlot.hpp"

#include <nexusflow_gpu/core/GpuOsd.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/ops/CascadeTypes.hpp>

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
                     int defaultDeviceId = 0);

    /// GPU Tiling composite mode: blits every ready route onto a single
    /// `(gridCols * tileWidth) x (gridRows * tileHeight)` GPU canvas and
    /// publishes the composite BGR24 frame + canvas-space boxes to `compositeSlot`.
    MultiDisplaySink(std::string name,
                     std::shared_ptr<FrameSlot> compositeSlot,
                     std::size_t routeCount,
                     int gridCols,
                     int gridRows,
                     int tileWidth,
                     int tileHeight,
                     int defaultDeviceId = 0);

    ErrorCode Configure(const Config& config) override;

    std::size_t RouteCount() const { return m_routeCount; }
    int GetCanvasWidth() const { return m_canvasWidth; }
    int GetCanvasHeight() const { return m_canvasHeight; }

    /// Thread-safe pagination and single-route focus controls (composite mode).
    void NextPage();
    void PrevPage();
    void SetPage(int page);
    void SetFocusedRoute(int routeId);
    void ClearFocus();
    void HandleCanvasClick(int canvasX, int canvasY);

    int GetCurrentPage() const {
        return UnpackPage(m_viewState.load(std::memory_order_acquire));
    }
    int GetTotalPages() const { return m_totalPages; }
    int GetFocusedRoute() const {
        return UnpackFocusedRoute(m_viewState.load(std::memory_order_acquire));
    }

    /// Thread-safe snapshot of per-route displayed frame counts.
    std::vector<std::uint64_t> GetRouteFrameCounts() const;
    /// Thread-safe total displayed frames summed across all routes.
    std::uint64_t GetTotalDisplayedFrames() const;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    static std::uint64_t PackViewState(int page, int focusedRoute) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(page)) << 32) |
               static_cast<std::uint64_t>(
                   static_cast<std::uint32_t>(static_cast<std::int32_t>(focusedRoute)));
    }
    static int UnpackPage(std::uint64_t packed) {
        return static_cast<int>(static_cast<std::int32_t>(packed >> 32));
    }
    static int UnpackFocusedRoute(std::uint64_t packed) {
        return static_cast<int>(static_cast<std::int32_t>(packed & 0xFFFFFFFFu));
    }

    void InitCounters(std::size_t routeCount);
    void ProcessPerRoute(const DetectionBatch& batch, GpuStream& stream);
    void ProcessComposite(const DetectionBatch& batch, GpuStream& stream);
    void ProcessCascadeAttrs(const DetectionAttrBatch& attrs, GpuStream& stream);
    void ProcessCascadePerRoute(const DetectionAttrBatch& attrs, GpuStream& stream);
    void ProcessCascadeComposite(const DetectionAttrBatch& attrs, GpuStream& stream);

    /// Publishes one already-downloaded frame to route @p routeId (per-route mode).
    void PublishRoute(std::uint32_t routeId,
                      const FrameDetections& detections,
                      const std::uint8_t* raw,
                      std::size_t rawBytes,
                      int width,
                      int height,
                      std::size_t pitchBytes);
    void PublishCascadeRoute(std::uint32_t routeId,
                             const std::vector<DetectionAttr>& attrs,
                             const std::uint8_t* raw,
                             std::size_t rawBytes,
                             int width,
                             int height,
                             std::size_t pitchBytes);

    /// Per-route slots (used only when `m_compositeSlot` is null).
    std::vector<std::shared_ptr<FrameSlot>> m_slots;
    /// Single composite slot (non-null enables GPU Tiling mode).
    std::shared_ptr<FrameSlot> m_compositeSlot;
    /// Number of routes managed by this sink.
    std::size_t m_routeCount = 0;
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
    std::size_t m_pageSize = 0;
    int m_totalPages = 1;
    /// Atomically packed `(currentPage, focusedRoute)`: high 32 bits hold
    /// `currentPage`, low 32 bits hold `focusedRoute` (-1 = grid mode).
    std::atomic<std::uint64_t> m_viewState{PackViewState(0, -1)};
    // Worker-thread-only rendered layout tracking (eliminates cross-thread dirty-flag races).
    bool m_hasRenderedLayout = false;
    int m_lastRenderedPage = 0;
    int m_lastRenderedFocusedRoute = -1;
    std::size_t m_canvasPitch = 0;
    std::size_t m_canvasBytes = 0;
    /// Persistent clean video-only GPU canvas (updated by ResizeBlitBgr24).
    std::shared_ptr<GpuBuffer> m_cleanCanvas;
    /// Per-batch OSD output GPU canvas (D2D copy from m_cleanCanvas + GpuOsdRenderer)
    /// so partial batches never accumulate ghost boxes on un-updated tiles.
    std::shared_ptr<GpuBuffer> m_osdCanvas;
    std::shared_ptr<GpuBuffer> m_pinnedCanvas;
    GpuOsdRenderer m_osdRenderer;
    /// Per-route cached detections in model coordinate space (tracked, trackId >= 0)
    /// plus last known source frame dimensions, so page turns and focus switches
    /// remap OSD boxes immediately without misalignment.
    std::vector<std::vector<Detection>> m_routeModelDetections;
    std::vector<std::vector<int>> m_routeTrackIds;
    std::vector<int> m_routeSrcWidth;
    std::vector<int> m_routeSrcHeight;
    /// Final cascade display cache, per route. Empty means legacy mode.
    std::vector<std::vector<DetectionAttr>> m_routeCascadeAttrs;
    /// Track id parallel to m_routeCascadeAttrs (marker entries carry -1).
    std::vector<std::vector<int>> m_routeCascadeTrackIds;
    std::vector<int> m_cascadeSrcWidth;
    std::vector<int> m_cascadeSrcHeight;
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

#ifndef NEXUSFLOW_GPU_MODULES_GPU_TILING_OSD_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_TILING_OSD_MODULE_HPP

#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuOsd.hpp>
#include <nexusflow_gpu/modules/ByteTrackModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Formal M1 GPU tiling + GPU OSD composite module (ADR-001).
///
/// Consumes `DetectionBatch` (or `FrameDetections`), reads original BGR24 frames
/// strictly from `FrameRef` (zero FrameCache), blits visible routes onto a
/// GPU-tiled canvas with `ResizeBlitBgr24()`, renders boxes/labels/grid lines
/// via `GpuOsdRenderer`, retains source buffers via `RetainInputUntil()`,
/// records an output `GpuEvent` via `RecordOutputReady()`, and broadcasts a
/// zero-copy `GpuFrame` downstream (zero UI/SDL3/Win32 dependency).
class GpuTilingOsdModule : public GpuModuleBase {
public:
    explicit GpuTilingOsdModule(std::string name, int defaultDeviceId = 0);
    ~GpuTilingOsdModule() override = default;

    ErrorCode Configure(const Config& config) override;

    static ModuleSchema GetSchema();

    std::size_t RouteCount() const { return m_routeCount; }
    int GetCanvasWidth() const { return m_canvasWidth; }
    int GetCanvasHeight() const { return m_canvasHeight; }
    int GetCurrentPage() const { return UnpackPage(m_viewState.load(std::memory_order_acquire)); }
    int GetTotalPages() const { return m_totalPages; }
    int GetFocusedRoute() const { return UnpackFocusedRoute(m_viewState.load(std::memory_order_acquire)); }

    void NextPage();
    void PrevPage();
    void SetPage(int page);
    void SetFocusedRoute(int routeId);
    void ClearFocus();

    std::uint64_t GetTotalRenderedFrames() const {
        return m_totalRenderedFrames.load(std::memory_order_relaxed);
    }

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

    void RenderBatch(const DetectionBatch& batch, GpuStream& stream);

    std::size_t m_routeCount = 1;
    int m_gridCols = 1;
    int m_gridRows = 1;
    int m_tileWidth = 640;
    int m_tileHeight = 360;
    int m_modelWidth = 640;
    int m_modelHeight = 640;
    std::size_t m_pageSize = 1;
    int m_totalPages = 1;
    int m_canvasWidth = 640;
    int m_canvasHeight = 360;
    std::size_t m_canvasPitch = 0;
    std::size_t m_canvasBytes = 0;

    std::atomic<std::uint64_t> m_viewState{PackViewState(0, -1)};
    bool m_hasRenderedLayout = false;
    int m_lastRenderedPage = 0;
    int m_lastRenderedFocusedRoute = -1;

    std::shared_ptr<GpuBuffer> m_cleanCanvas;
    std::unique_ptr<GpuMemoryPool> m_outputPool;
    GpuOsdRenderer m_osdRenderer;

    std::vector<ByteTracker> m_trackers;
    std::vector<std::vector<Detection>> m_routeModelDetections;
    std::vector<std::vector<int>> m_routeTrackIds;
    std::vector<bool> m_routeHasCanvasTile;

    std::uint64_t m_compositeFrameId = 0;
    std::atomic<std::uint64_t> m_totalRenderedFrames{0};
    std::string m_metricRenderedTotal;
    std::string m_metricMissingFrameRefTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_TILING_OSD_MODULE_HPP

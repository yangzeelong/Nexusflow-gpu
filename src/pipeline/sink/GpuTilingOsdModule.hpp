#ifndef NEXUSFLOW_GPU_MODULES_GPU_TILING_OSD_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_TILING_OSD_MODULE_HPP

#include "core/GpuMemoryPool.hpp"
#include "core/GpuOsd.hpp"
#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/framework/GpuModuleBase.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Formal GPU tiling + GPU OSD composite module (v0.4.0).
///
/// Consumes `FrameResultBatch` (read-only via `BorrowPtr`) and in-band
/// `GpuRouteControlSignal`, reads original BGR24 frames strictly from
/// `FrameResult::frameRef` (zero FrameCache), blits visible routes onto a
/// GPU-tiled canvas with `ResizeBlitBgr24()`, renders source-pixel `ObjectInfo`
/// boxes, track IDs, labels, attributes, keypoints/skeletons, and frame-level
/// attributes via `GpuOsdRenderer`, retains source buffers via
/// `RetainInputUntil()`, records an output `GpuEvent` via
/// `RecordOutputReady()`, and broadcasts a zero-copy `GpuFrame` downstream
/// (zero UI/SDL3/Win32 dependency, zero embedded tracker).
///
/// Dynamic route hotplug (Scheme B):
/// - Maintains dynamic `routeId -> slot` mapping with stable slot order.
/// - Separates active slots from persistent `closedEpochs` tombstones until `DeInit()`.
/// - On `kRouteRemoved(r, E)`: clears cached metadata and blacks out the
///   removed tile in-place without shifting remaining routes.
/// - Cleans slot state before slot reuse and drops late `<= closedEpoch` frames so
///   stale epochs never overwrite a reused slot.
/// - All `ObjectInfo` geometry is in complete-source-frame pixels and is mapped
///   directly from source frame dimensions to the tile/canvas region.
class GpuTilingOsdModule : public GpuModuleBase {
public:
    explicit GpuTilingOsdModule(std::string name, int defaultDeviceId = 0);
    ~GpuTilingOsdModule() override = default;

    ErrorCode Configure(const Config& config) override;

    static ModuleSchema GetSchema();

    std::size_t RouteCount() const { return m_routeCount; }
    std::size_t ActiveRouteCount() const { return m_routeToSlot.size(); }
    int GetGridCols() const { return m_gridCols; }
    int GetGridRows() const { return m_gridRows; }
    int GetTileWidth() const { return m_tileWidth; }
    int GetTileHeight() const { return m_tileHeight; }
    std::size_t GetPageSize() const { return m_pageSize; }
    int GetCanvasWidth() const { return m_canvasWidth; }
    int GetCanvasHeight() const { return m_canvasHeight; }
    int GetCurrentPage() const { return UnpackPage(m_viewState.load(std::memory_order_acquire)); }
    int GetTotalPages() const { return m_totalPages.load(std::memory_order_acquire); }
    int GetFocusedRoute() const { return UnpackFocusedRoute(m_viewState.load(std::memory_order_acquire)); }

    void NextPage();
    void PrevPage();
    void SetPage(int page);
    void SetFocusedRoute(int routeId);
    void ClearFocus();

    std::uint64_t GetTotalRenderedFrames() const { return m_totalRenderedFrames.load(std::memory_order_relaxed); }

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    struct TileSlot {
        bool occupied = false;
        std::uint32_t routeId = 0;
        std::uint64_t routeEpoch = 0;
        std::vector<ObjectInfo> objects;
        std::vector<AttrInfo> frameAttrs;
        int sourceWidth = 0;
        int sourceHeight = 0;
        bool hasCanvasTile = false;
    };

    static std::uint64_t PackViewState(int page, int focusedRoute) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(page)) << 32) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(focusedRoute)));
    }
    static int UnpackPage(std::uint64_t packed) { return static_cast<int>(static_cast<std::int32_t>(packed >> 32)); }
    static int UnpackFocusedRoute(std::uint64_t packed) {
        return static_cast<int>(static_cast<std::int32_t>(packed & 0xFFFFFFFFu));
    }

    void UpdateTotalPages();
    void ClearVisibleSlotOnCanvas(std::size_t slotIdx, GpuStream& stream);
    std::size_t AllocateOrResetSlot(std::uint32_t routeId, std::uint64_t routeEpoch, GpuStream& stream);
    void HandleRouteControl(const GpuRouteControlSignal& ctrl, GpuStream& stream);
    void RenderBatch(const FrameResultBatch& batch, GpuStream& stream);

    std::size_t m_routeCount = 1;
    bool m_dynamicMode = false;
    int m_gridCols = 1;
    int m_gridRows = 1;
    int m_tileWidth = 640;
    int m_tileHeight = 360;
    std::size_t m_pageSize = 1;
    std::atomic<int> m_totalPages{1};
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

    std::vector<TileSlot> m_slots;
    std::unordered_map<std::uint32_t, std::size_t> m_routeToSlot;
    RouteEpochTracker m_epochTracker;

    std::uint64_t m_compositeFrameId = 0;
    std::atomic<std::uint64_t> m_totalRenderedFrames{0};
    std::string m_metricRenderedTotal;
    std::string m_metricMissingFrameRefTotal;
    std::string m_metricStaleRouteEpochDroppedTotal;
    std::string m_metricImplicitRouteEpochAdvanceTotal;
    std::string m_metricUnknownMessagesTotal;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_GPU_TILING_OSD_MODULE_HPP

#include <nexusflow_gpu/core/GpuImageOps.hpp>
#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nexusflow {
namespace gpu {

namespace {

OsdColor PaletteColor(int trackId) {
    static const OsdColor kPalette[8] = {
        {64, 64, 255, 255},
        {64, 255, 64, 255},
        {255, 128, 64, 255},
        {0, 200, 255, 255},
        {255, 64, 255, 255},
        {220, 220, 0, 255},
        {255, 120, 180, 255},
        {0, 140, 255, 255},
    };
    if (trackId < 0) {
        return OsdColor{160, 160, 160, 255};
    }
    return kPalette[static_cast<std::size_t>(trackId) % 8u];
}

bool FiniteCoordToInt(float v, int& out) {
    if (!std::isfinite(v)) {
        return false;
    }
    constexpr double kLimit = 1000000.0;
    const double d = static_cast<double>(v);
    if (d < -kLimit) {
        out = static_cast<int>(-kLimit);
    } else if (d > kLimit) {
        out = static_cast<int>(kLimit);
    } else {
        out = static_cast<int>(std::llround(d));
    }
    return true;
}

struct StreamSyncGuard {
    GpuStream& stream;
    bool active = false;
    ~StreamSyncGuard() {
        if (active) {
            stream.Synchronize();
        }
    }
    void Activate() { active = true; }
    void Dismiss() { active = false; }
};

bool SameCascadeFrame(const DetectionAttr& a, const DetectionAttr& b) {
    if (a.frameId != b.frameId || a.cameraId != b.cameraId || a.streamId != b.streamId || a.stamp != b.stamp) {
        return false;
    }
    return !a.frameRef || !b.frameRef || a.frameRef.get() == b.frameRef.get();
}

FrameRef FirstValidCascadeRef(const std::vector<DetectionAttr>& attrs) {
    for (std::size_t i = 0; i < attrs.size(); ++i) {
        if (attrs[i].frameRef && attrs[i].frameRef->IsValid()) {
            return attrs[i].frameRef;
        }
    }
    return attrs.empty() ? FrameRef() : attrs.front().frameRef;
}

}  // namespace

GpuTilingOsdModule::GpuTilingOsdModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricRenderedTotal(GetModuleName() + ".renderedTotal"),
      m_metricMissingFrameRefTotal(GetModuleName() + ".missingFrameRefTotal"),
      m_metricStaleRouteEpochDroppedTotal(GetModuleName() + ".staleRouteEpochDroppedTotal"),
      m_metricImplicitRouteEpochAdvanceTotal(GetModuleName() + ".implicitRouteEpochAdvanceTotal") {}

ModuleSchema GpuTilingOsdModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuTilingOsdModule";
    schema.description =
        "GPU-tiled multi-route video compositor with built-in GPU OSD rendering, pagination/focus, and dynamic route "
        "hotplug (zero FrameCache, zero UI dependency).";
    schema.params = {
        {"routeCount", ParamType::kInt, "1", "Initial static route count (>= 0; 0 for dynamic-only mode).", false},
        {"gridCols", ParamType::kInt, "1", "Number of columns in the tiling grid (>= 1).", false},
        {"gridRows", ParamType::kInt, "1", "Number of rows in the tiling grid (>= 1).", false},
        {"tileWidth", ParamType::kInt, "640", "Width in pixels of each grid tile (>= 1).", false},
        {"tileHeight", ParamType::kInt, "360", "Height in pixels of each grid tile (>= 1).", false},
        {"pageSize", ParamType::kInt, "0", "Max visible tiles per page (0 = gridCols * gridRows).", false},
        {"modelWidth", ParamType::kInt, "640", "Model input width used to map detection boxes (> 0).", false},
        {"modelHeight", ParamType::kInt, "640", "Model input height used to map detection boxes (> 0).", false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"enableGpuTiming", ParamType::kBool, "false", "Enable per-call GPU timing metrics.", false},
    };
    return schema;
}

ErrorCode GpuTilingOsdModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    const int routeCount = config.GetValueOrDefault<int>("routeCount", static_cast<int>(m_routeCount));
    const int gridCols = config.GetValueOrDefault<int>("gridCols", m_gridCols);
    const int gridRows = config.GetValueOrDefault<int>("gridRows", m_gridRows);
    const int tileWidth = config.GetValueOrDefault<int>("tileWidth", m_tileWidth);
    const int tileHeight = config.GetValueOrDefault<int>("tileHeight", m_tileHeight);
    const int modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    const int modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);

    if (routeCount < 0 || gridCols < 1 || gridRows < 1 || tileWidth < 1 || tileHeight < 1 || modelWidth < 1 ||
        modelHeight < 1) {
        LOG_ERROR("GpuTilingOsdModule '{}': invalid config (routes={}, grid={}x{}, tile={}x{}, model={}x{})",
                  GetModuleName(),
                  routeCount,
                  gridCols,
                  gridRows,
                  tileWidth,
                  tileHeight,
                  modelWidth,
                  modelHeight);
        return ErrorCode::FAILURE;
    }
    if (gridCols > std::numeric_limits<int>::max() / gridRows ||
        tileWidth > std::numeric_limits<int>::max() / gridCols ||
        tileHeight > std::numeric_limits<int>::max() / gridRows) {
        LOG_ERROR("GpuTilingOsdModule '{}': canvas dimensions overflow int", GetModuleName());
        return ErrorCode::FAILURE;
    }

    const int gridCapacity = gridCols * gridRows;
    const int rawPageSize = config.GetValueOrDefault<int>("pageSize", 0);
    if (rawPageSize < 0) {
        LOG_ERROR("GpuTilingOsdModule '{}': invalid pageSize {} (must be >= 0)", GetModuleName(), rawPageSize);
        return ErrorCode::FAILURE;
    }
    const std::size_t pageSize = (rawPageSize == 0) ? static_cast<std::size_t>(gridCapacity)
                                                    : static_cast<std::size_t>(std::min(rawPageSize, gridCapacity));

    const int canvasWidth = gridCols * tileWidth;
    const int canvasHeight = gridRows * tileHeight;
    if (static_cast<std::size_t>(canvasWidth) > (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
        return ErrorCode::FAILURE;
    }
    const std::size_t canvasPitch = ((static_cast<std::size_t>(canvasWidth) * 3u) + 3u) & ~static_cast<std::size_t>(3u);
    if (static_cast<std::size_t>(canvasHeight) > std::numeric_limits<std::size_t>::max() / canvasPitch) {
        return ErrorCode::FAILURE;
    }

    m_routeCount = static_cast<std::size_t>(routeCount);
    m_dynamicMode = (m_routeCount == 0);
    m_gridCols = gridCols;
    m_gridRows = gridRows;
    m_tileWidth = tileWidth;
    m_tileHeight = tileHeight;
    m_modelWidth = modelWidth;
    m_modelHeight = modelHeight;
    m_pageSize = pageSize;
    const std::size_t initialSlots = std::max<std::size_t>(m_routeCount, 1u);
    m_totalPages.store(static_cast<int>((initialSlots + m_pageSize - 1u) / m_pageSize), std::memory_order_release);
    m_canvasWidth = canvasWidth;
    m_canvasHeight = canvasHeight;
    m_canvasPitch = canvasPitch;
    m_canvasBytes = canvasPitch * static_cast<std::size_t>(canvasHeight);
    m_viewState.store(PackViewState(0, -1), std::memory_order_relaxed);
    return ErrorCode::SUCCESS;
}

void GpuTilingOsdModule::UpdateTotalPages() {
    const std::size_t slotCount = std::max<std::size_t>(m_slots.size(), 1u);
    const int pages = static_cast<int>((slotCount + m_pageSize - 1u) / m_pageSize);
    m_totalPages.store(std::max(1, pages), std::memory_order_release);
}

void GpuTilingOsdModule::NextPage() {
    const int totalPages = m_totalPages.load(std::memory_order_acquire);
    if (totalPages <= 1) {
        ClearFocus();
        return;
    }
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        int page = UnpackPage(cur);
        if (page < 0 || page >= totalPages) {
            page = 0;
        }
        const std::uint64_t desired = PackViewState((page + 1) % totalPages, -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void GpuTilingOsdModule::PrevPage() {
    const int totalPages = m_totalPages.load(std::memory_order_acquire);
    if (totalPages <= 1) {
        ClearFocus();
        return;
    }
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        int page = UnpackPage(cur);
        if (page < 0 || page >= totalPages) {
            page = 0;
        }
        const std::uint64_t desired = PackViewState((page - 1 + totalPages) % totalPages, -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void GpuTilingOsdModule::SetPage(int page) {
    const int totalPages = m_totalPages.load(std::memory_order_acquire);
    if (totalPages <= 0) {
        return;
    }
    const int clamped = std::max(0, std::min(page, totalPages - 1));
    m_viewState.store(PackViewState(clamped, -1), std::memory_order_release);
}

void GpuTilingOsdModule::SetFocusedRoute(int routeId) {
    if (routeId < 0) {
        ClearFocus();
        return;
    }
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        const std::uint64_t desired = PackViewState(UnpackPage(cur), routeId);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void GpuTilingOsdModule::ClearFocus() {
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        if (UnpackFocusedRoute(cur) == -1) {
            return;
        }
        const std::uint64_t desired = PackViewState(UnpackPage(cur), -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
    }
}

ErrorCode GpuTilingOsdModule::OnGpuInit() {
    if (m_canvasBytes == 0) {
        Config empty;
        if (Configure(empty) != ErrorCode::SUCCESS) {
            return ErrorCode::FAILURE;
        }
    }

    if (!m_osdRenderer.Init(GetDeviceId(), OsdGlyphAtlas::CreateBuiltinAscii(), GetStream())) {
        LOG_ERROR("GpuTilingOsdModule '{}': failed to initialize GpuOsdRenderer", GetModuleName());
        return ErrorCode::FAILURE;
    }

    m_cleanCanvas = GpuBuffer::Allocate(m_canvasBytes, GetDeviceId(), MemoryType::kDevice);
    m_outputPool.reset(new GpuMemoryPool(GetDeviceId()));
    if (!m_cleanCanvas || !m_cleanCanvas->IsValid() || !m_outputPool) {
        m_osdRenderer.Reset();
        m_cleanCanvas.reset();
        m_outputPool.reset();
        return ErrorCode::FAILURE;
    }

    if (!ClearBufferZero(*m_cleanCanvas, GetStream()) || !GetStream().Synchronize()) {
        m_osdRenderer.Reset();
        m_cleanCanvas.reset();
        m_outputPool.reset();
        return ErrorCode::FAILURE;
    }

    m_slots.clear();
    m_routeToSlot.clear();
    m_epochTracker.Reset();
    m_dynamicMode = (m_routeCount == 0);
    if (m_routeCount > 0) {
        m_slots.resize(m_routeCount);
        for (std::size_t r = 0; r < m_routeCount; ++r) {
            const std::uint32_t routeId = static_cast<std::uint32_t>(r);
            m_slots[r].occupied = true;
            m_slots[r].routeId = routeId;
            m_slots[r].routeEpoch = 0u;
            m_routeToSlot.emplace(routeId, r);
            m_epochTracker.OnRouteAdded(routeId, 0u);
        }
    }
    UpdateTotalPages();
    m_compositeFrameId = 0;
    m_totalRenderedFrames.store(0, std::memory_order_relaxed);
    m_hasRenderedLayout = false;
    return ErrorCode::SUCCESS;
}

ErrorCode GpuTilingOsdModule::OnGpuDeInit() {
    m_osdRenderer.Reset();
    m_cleanCanvas.reset();
    m_outputPool.reset();
    for (std::size_t s = 0; s < m_slots.size(); ++s) {
        m_slots[s].cascadeAttrs.clear();
    }
    m_slots.clear();
    m_routeToSlot.clear();
    m_epochTracker.Reset();
    return ErrorCode::SUCCESS;
}

void GpuTilingOsdModule::ClearVisibleSlotOnCanvas(std::size_t slotIdx, GpuStream& stream) {
    if (!m_cleanCanvas || !m_hasRenderedLayout || m_lastRenderedFocusedRoute >= 0) {
        return;
    }
    const std::size_t pageStart = static_cast<std::size_t>(std::max(0, m_lastRenderedPage)) * m_pageSize;
    const std::size_t pageEnd = pageStart + m_pageSize;
    if (slotIdx < pageStart || slotIdx >= pageEnd) {
        return;
    }
    const std::size_t relSlot = slotIdx - pageStart;
    const int dstX = (static_cast<int>(relSlot) % m_gridCols) * m_tileWidth;
    const int dstY = (static_cast<int>(relSlot) / m_gridCols) * m_tileHeight;
    if (!ClearRectZeroBgr24(*m_cleanCanvas,
                            m_canvasWidth,
                            m_canvasHeight,
                            m_canvasPitch,
                            dstX,
                            dstY,
                            m_tileWidth,
                            m_tileHeight,
                            stream)) {
        throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() + "' failed to clear slot tile");
    }
}

std::size_t
GpuTilingOsdModule::AllocateOrResetSlot(std::uint32_t routeId, std::uint64_t routeEpoch, GpuStream& stream) {
    std::size_t slotIdx = 0;
    const auto existingIt = m_routeToSlot.find(routeId);
    if (existingIt != m_routeToSlot.end()) {
        slotIdx = existingIt->second;
    } else if (routeId < m_slots.size() && !m_slots[routeId].occupied) {
        slotIdx = static_cast<std::size_t>(routeId);
    } else {
        bool foundFree = false;
        for (std::size_t i = 0; i < m_slots.size(); ++i) {
            if (!m_slots[i].occupied) {
                slotIdx = i;
                foundFree = true;
                break;
            }
        }
        if (!foundFree) {
            slotIdx = m_slots.size();
            m_slots.emplace_back();
        }
    }

    TileSlot& slot = m_slots[slotIdx];
    slot.tracker.Reset();
    slot.modelDetections.clear();
    slot.trackIds.clear();
    slot.cascadeAttrs.clear();
    slot.cascadeMode = false;
    slot.sourceWidth = 0;
    slot.sourceHeight = 0;
    slot.hasCanvasTile = false;
    slot.occupied = true;
    slot.routeId = routeId;
    slot.routeEpoch = routeEpoch;
    m_routeToSlot[routeId] = slotIdx;
    UpdateTotalPages();

    // Always black out the slot before reuse if visible on the current canvas.
    ClearVisibleSlotOnCanvas(slotIdx, stream);
    return slotIdx;
}

void GpuTilingOsdModule::HandleRouteControl(const GpuRouteControlSignal& ctrl, GpuStream& stream) {
    m_dynamicMode = true;
    auto ctx = GetContext();

    if (ctrl.kind == GpuRouteControlKind::kRouteAdded) {
        if (m_epochTracker.OnRouteAdded(ctrl.routeId, ctrl.routeEpoch)) {
            AllocateOrResetSlot(ctrl.routeId, ctrl.routeEpoch, stream);
        } else if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
        }
        Broadcast(MakeMessage(ctrl, GetModuleName()));
        return;
    }

    if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
        if (m_epochTracker.OnRouteRemoved(ctrl.routeId, ctrl.routeEpoch)) {
            const auto it = m_routeToSlot.find(ctrl.routeId);
            if (it != m_routeToSlot.end()) {
                const std::size_t slotIdx = it->second;
                if (slotIdx < m_slots.size() && m_slots[slotIdx].routeId == ctrl.routeId &&
                    ctrl.routeEpoch >= m_slots[slotIdx].routeEpoch) {
                    TileSlot& slot = m_slots[slotIdx];
                    slot.tracker.Reset();
                    slot.modelDetections.clear();
                    slot.trackIds.clear();
                    slot.cascadeAttrs.clear();
                    slot.cascadeMode = false;
                    slot.sourceWidth = 0;
                    slot.sourceHeight = 0;
                    slot.hasCanvasTile = false;
                    slot.occupied = false;
                    slot.routeEpoch = 0u;
                    m_routeToSlot.erase(it);

                    // In-place clear to black while preserving slot order for all other routes.
                    if (m_cleanCanvas && m_hasRenderedLayout) {
                        if (m_lastRenderedFocusedRoute == static_cast<int>(ctrl.routeId)) {
                            if (!ClearBufferZero(*m_cleanCanvas, stream)) {
                                throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() +
                                                         "' failed to clear focused canvas on route removal");
                            }
                        } else {
                            ClearVisibleSlotOnCanvas(slotIdx, stream);
                        }
                    }
                }
            }
        }
        Broadcast(MakeMessage(ctrl, GetModuleName()));
        return;
    }
}

void GpuTilingOsdModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        HandleRouteControl(*ctrl, stream);
        return;
    }
    if (const auto* batch = inputMessage.BorrowPtr<DetectionBatch>()) {
        RenderBatch(*batch, stream);
        return;
    }
    if (const auto* single = inputMessage.BorrowPtr<FrameDetections>()) {
        DetectionBatch wrapped;
        wrapped.batchId = single->frameId;
        wrapped.items.push_back(*single);
        const std::uint32_t routeId =
            (single->streamId != 0 || single->stamp.key.sourceId == 0) ? single->streamId : single->stamp.key.sourceId;
        wrapped.routeIds.push_back(routeId);
        RenderBatch(wrapped, stream);
        return;
    }
    if (const auto* attrs = inputMessage.BorrowPtr<DetectionAttrBatch>()) {
        if (attrs->empty()) {
            return;
        }
        DetectionBatch wrapped;
        std::vector<std::vector<DetectionAttr>> groups;
        std::size_t start = 0;
        while (start < attrs->size()) {
            std::size_t end = start + 1u;
            while (end < attrs->size() && SameCascadeFrame((*attrs)[start], (*attrs)[end])) {
                ++end;
            }
            std::vector<DetectionAttr> group(attrs->begin() + static_cast<std::ptrdiff_t>(start),
                                             attrs->begin() + static_cast<std::ptrdiff_t>(end));
            const std::uint32_t routeId = group.front().streamId != 0 ? group.front().streamId : group.front().cameraId;
            FrameDetections frame;
            frame.frameId = group.front().frameId;
            frame.streamId = routeId;
            frame.stamp = group.front().stamp;
            frame.frameRef = FirstValidCascadeRef(group);
            for (std::size_t i = 0; i < group.size(); ++i) {
                if (group[i].hasPrimary) {
                    frame.detections.push_back(group[i].primary);
                }
            }
            wrapped.items.push_back(std::move(frame));
            wrapped.routeIds.push_back(routeId);
            groups.push_back(std::move(group));
            start = end;
        }
        RenderBatch(wrapped, stream, &groups);
        return;
    }
    if (inputMessage.HasType<DetectBatchResult>()) {
        LOG_WARN(
            "GpuTilingOsdModule '{}': internal DetectBatchResult is not a public sink input; "
            "connect the final DetectionAttrBatch (got {})",
            GetModuleName(),
            inputMessage.ToString());
        return;
    }
    if (inputMessage.HasType<PoseResult>() || inputMessage.HasType<PoseBatchResult>() ||
        inputMessage.HasType<ClassifyResult>() || inputMessage.HasType<ClassifyBatchResult>()) {
        LOG_WARN(
            "GpuTilingOsdModule '{}': raw cascade payload is not a public sink input; "
            "connect the final DetectionAttrBatch (got {})",
            GetModuleName(),
            inputMessage.ToString());
        return;
    }
    LOG_WARN("GpuTilingOsdModule '{}': expected DetectionBatch, FrameDetections or DetectionAttrBatch, got {}",
             GetModuleName(),
             inputMessage.ToString());
}

void GpuTilingOsdModule::RenderBatch(const DetectionBatch& batch,
                                     GpuStream& stream,
                                     const std::vector<std::vector<DetectionAttr>>* cascadeGroups) {
    if (!m_cleanCanvas || !m_outputPool || !m_osdRenderer.IsInitialized()) {
        throw std::logic_error("GpuTilingOsdModule '" + GetModuleName() + "' is not initialized");
    }

    auto ctx = GetContext();
    const bool hasRouteIds = batch.routeIds.size() == batch.items.size();
    const int totalPages = std::max(1, m_totalPages.load(std::memory_order_acquire));
    const std::uint64_t viewState = m_viewState.load(std::memory_order_acquire);
    int currentPage = UnpackPage(viewState);
    if (currentPage < 0 || currentPage >= totalPages) {
        currentPage = 0;
    }
    const int rawFocused = UnpackFocusedRoute(viewState);
    const bool focusMode =
        (rawFocused >= 0 && m_routeToSlot.find(static_cast<std::uint32_t>(rawFocused)) != m_routeToSlot.end());
    const int focusedRoute = focusMode ? rawFocused : -1;

    if (!m_hasRenderedLayout || currentPage != m_lastRenderedPage || focusedRoute != m_lastRenderedFocusedRoute) {
        if (!ClearBufferZero(*m_cleanCanvas, stream)) {
            throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() + "' failed to clear canvas");
        }
        // Reset per-slot canvas tile presence so stale detections from before
        // the layout/page switch are NEVER drawn onto cleared blank tiles.
        for (std::size_t s = 0; s < m_slots.size(); ++s) {
            m_slots[s].hasCanvasTile = false;
        }
        m_hasRenderedLayout = true;
        m_lastRenderedPage = currentPage;
        m_lastRenderedFocusedRoute = focusedRoute;
    }

    const std::size_t pageStart = static_cast<std::size_t>(currentPage) * m_pageSize;
    const std::size_t pageEnd = std::min(pageStart + m_pageSize, m_slots.size());

    // Declare syncGuard AFTER retainedInputs and outCanvas so stack unwinding on
    // any exception synchronizes `stream` BEFORE releasing either buffer.
    std::vector<std::shared_ptr<GpuBuffer>> retainedInputs;
    retainedInputs.reserve(batch.items.size());
    std::shared_ptr<GpuBuffer> outCanvas;
    StreamSyncGuard syncGuard{stream, false};
    bool blittedAny = false;

    for (std::size_t i = 0; i < batch.items.size(); ++i) {
        std::uint32_t routeId = 0;
        if (hasRouteIds) {
            routeId = batch.routeIds[i];
        } else if (!m_dynamicMode && batch.items.size() == m_routeCount) {
            routeId = static_cast<std::uint32_t>(i);
        } else {
            routeId = batch.items[i].streamId;
        }

        const FrameRef& ref = batch.items[i].frameRef;
        std::uint64_t routeEpoch = batch.items[i].stamp.key.routeEpoch;
        if (routeEpoch == 0 && ref) {
            routeEpoch = ref->stamp.key.routeEpoch;
        }

        // Reject stale epochs before touching any slot or creating state.
        if (m_epochTracker.IsClosedOrStale(routeId, routeEpoch)) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
            }
            continue;
        }

        // Static out-of-range guard when not in dynamic mode.
        if (!m_dynamicMode && routeEpoch == 0 && m_routeToSlot.find(routeId) == m_routeToSlot.end()) {
            continue;
        }

        std::uint64_t prevEpoch = 0;
        const RouteEpochVerdict verdict = m_epochTracker.EvaluateFrame(routeId, routeEpoch, &prevEpoch);
        if (verdict == RouteEpochVerdict::kDropStale) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
            }
            continue;
        }

        std::size_t slotIdx = 0;
        if (verdict == RouteEpochVerdict::kImplicitAdvance) {
            LOG_WARN("GpuTilingOsdModule '{}': implicit routeEpoch advance for route {} ({} -> {})",
                     GetModuleName(),
                     routeId,
                     prevEpoch,
                     routeEpoch);
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricImplicitRouteEpochAdvanceTotal, 1);
            }
            slotIdx = AllocateOrResetSlot(routeId, routeEpoch, stream);
        } else {
            const auto slotIt = m_routeToSlot.find(routeId);
            if (slotIt == m_routeToSlot.end()) {
                slotIdx = AllocateOrResetSlot(routeId, routeEpoch, stream);
            } else {
                slotIdx = slotIt->second;
            }
        }

        TileSlot& slot = m_slots[slotIdx];
        if (!slot.occupied || slot.routeId != routeId || slot.routeEpoch != routeEpoch) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
            }
            continue;
        }

        const std::size_t dynamicPageEnd = std::min(pageStart + m_pageSize, m_slots.size());
        const bool isVisible = focusMode ? (static_cast<int>(routeId) == focusedRoute)
                                         : (slotIdx >= pageStart && slotIdx < dynamicPageEnd);

        std::size_t srcPitch = 0;
        bool validVisibleFrame = false;
        if (isVisible) {
            if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0 || ref->pitch < 0) {
                if (ctx) {
                    ctx->GetMetrics().IncrementCounter(m_metricMissingFrameRefTotal, 1);
                }
                continue;
            }
            const std::size_t minRowBytes = static_cast<std::size_t>(ref->width) * 3u;
            srcPitch = ref->pitch > 0 ? static_cast<std::size_t>(ref->pitch) : minRowBytes;
            if (srcPitch < minRowBytes || ref->buffer->SizeBytes() < srcPitch * static_cast<std::size_t>(ref->height)) {
                if (ctx) {
                    ctx->GetMetrics().IncrementCounter(m_metricMissingFrameRefTotal, 1);
                }
                continue;
            }
            validVisibleFrame = true;
        }

        const auto& dets = batch.items[i].detections;
        const std::vector<int> ids = slot.tracker.Update(dets);
        slot.modelDetections.clear();
        slot.trackIds.clear();
        slot.cascadeAttrs.clear();
        const bool cascadeMode = cascadeGroups != nullptr && i < cascadeGroups->size();
        slot.cascadeMode = cascadeMode;
        if (cascadeMode) {
            slot.cascadeAttrs = (*cascadeGroups)[i];
            // The slot only needs detection geometry for subsequent OSD
            // refreshes; drop the source image reference so long-lived slots
            // do not retain frame buffers.
            for (std::size_t a = 0; a < slot.cascadeAttrs.size(); ++a) {
                slot.cascadeAttrs[a].ReleaseImageRef();
            }
            slot.sourceWidth = ref ? ref->width : 0;
            slot.sourceHeight = ref ? ref->height : 0;
        } else {
            slot.sourceWidth = 0;
            slot.sourceHeight = 0;
        }
        for (std::size_t j = 0; j < dets.size(); ++j) {
            const int tid = j < ids.size() ? ids[j] : -1;
            if (cascadeMode || tid >= 0) {
                slot.modelDetections.push_back(dets[j]);
                slot.trackIds.push_back(tid);
            }
        }

        if (!validVisibleFrame) {
            continue;
        }

        RequireInputReady(ref->readyEvent);

        int dstX = 0;
        int dstY = 0;
        int dstW = m_canvasWidth;
        int dstH = m_canvasHeight;
        if (!focusMode) {
            const std::size_t relSlot = slotIdx - pageStart;
            const int col = static_cast<int>(relSlot) % m_gridCols;
            const int row = static_cast<int>(relSlot) / m_gridCols;
            dstX = col * m_tileWidth;
            dstY = row * m_tileHeight;
            dstW = m_tileWidth;
            dstH = m_tileHeight;
        }

        retainedInputs.push_back(ref->buffer);
        syncGuard.Activate();
        if (!ResizeBlitBgr24(*ref->buffer,
                             ref->width,
                             ref->height,
                             srcPitch,
                             *m_cleanCanvas,
                             m_canvasWidth,
                             m_canvasHeight,
                             m_canvasPitch,
                             dstX,
                             dstY,
                             dstW,
                             dstH,
                             stream)) {
            throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() + "' ResizeBlitBgr24 failed");
        }
        slot.hasCanvasTile = true;
        blittedAny = true;
    }

    if (!blittedAny) {
        return;
    }

    outCanvas = m_outputPool->Acquire(m_canvasBytes, MemoryType::kDevice);
    if (!outCanvas || !outCanvas->IsValid()) {
        throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() + "' failed to acquire output canvas");
    }
    if (!outCanvas->CopyFrom(*m_cleanCanvas, &stream)) {
        throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() + "' failed to copy clean canvas");
    }

    std::vector<OsdRect> rects;
    std::vector<OsdLine> lines;
    std::vector<OsdText> texts;

    auto appendSlotOsd = [&](std::size_t slotIdx) {
        if (slotIdx >= m_slots.size()) {
            return;
        }
        const TileSlot& slot = m_slots[slotIdx];
        if (!slot.occupied || !slot.hasCanvasTile) {
            return;
        }
        int offX = 0;
        int offY = 0;
        int regionW = m_canvasWidth;
        int regionH = m_canvasHeight;
        if (!focusMode) {
            const std::size_t relSlot = slotIdx - pageStart;
            offX = (static_cast<int>(relSlot) % m_gridCols) * m_tileWidth;
            offY = (static_cast<int>(relSlot) / m_gridCols) * m_tileHeight;
            regionW = m_tileWidth;
            regionH = m_tileHeight;
        }

        if (slot.cascadeMode) {
            const double sx = static_cast<double>(regionW) / static_cast<double>(std::max(1, slot.sourceWidth));
            const double sy = static_cast<double>(regionH) / static_cast<double>(std::max(1, slot.sourceHeight));
            auto mapRect = [&](const BoundingBox& box, OsdRect& rect) -> bool {
                int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
                if (!FiniteCoordToInt(static_cast<float>(offX + box.x1 * sx), x1) ||
                    !FiniteCoordToInt(static_cast<float>(offY + box.y1 * sy), y1) ||
                    !FiniteCoordToInt(static_cast<float>(offX + box.x2 * sx), x2) ||
                    !FiniteCoordToInt(static_cast<float>(offY + box.y2 * sy), y2) || x2 <= x1 || y2 <= y1) {
                    return false;
                }
                rect.x = x1;
                rect.y = y1;
                rect.width = x2 - x1;
                rect.height = y2 - y1;
                rect.thickness = 2;
                rect.filled = false;
                return true;
            };
            auto appendLabel = [&](int x, int y, const char* label, const OsdColor& color) {
                OsdText txt;
                txt.x = x;
                txt.y = y >= 18 ? (y - 18) : y;
                txt.utf8Text = label;
                txt.textColor = OsdColor{255, 255, 255, 255};
                txt.bgColor = OsdColor{color.b, color.g, color.r, 180};
                txt.drawBg = true;
                texts.push_back(std::move(txt));
            };

            std::size_t primaryIndex = 0;
            for (std::size_t a = 0; a < slot.cascadeAttrs.size(); ++a) {
                const DetectionAttr& attr = slot.cascadeAttrs[a];
                if (!attr.hasPrimary) {
                    continue;
                }
                const int tid = primaryIndex < slot.trackIds.size() ? slot.trackIds[primaryIndex] : -1;
                ++primaryIndex;
                const OsdColor color = PaletteColor(tid);
                OsdRect primaryRect;
                const bool hasRect = mapRect(attr.primary.box, primaryRect);
                if (hasRect) {
                    primaryRect.color = color;
                    rects.push_back(primaryRect);
                    char label[64];
                    std::snprintf(label, sizeof(label), "cls:%d #%d", attr.primary.classId, tid);
                    appendLabel(primaryRect.x, primaryRect.y, label, color);
                }
                if (!attr.hasSecondary) {
                    continue;
                }
                if (attr.kind == DetectionAttrKind::kClassification && hasRect) {
                    char label[64];
                    std::snprintf(label,
                                  sizeof(label),
                                  "attr:%d %.2f",
                                  attr.classId,
                                  std::isfinite(attr.score) ? attr.score : 0.0f);
                    OsdText txt;
                    txt.x = primaryRect.x;
                    txt.y = primaryRect.y >= 36 ? (primaryRect.y - 36) : primaryRect.y;
                    txt.utf8Text = label;
                    txt.textColor = OsdColor{255, 255, 255, 255};
                    txt.bgColor = OsdColor{255, 128, 64, 180};
                    txt.drawBg = true;
                    texts.push_back(std::move(txt));
                } else if (attr.kind == DetectionAttrKind::kPose) {
                    const OsdColor poseColor = PaletteColor(tid);
                    for (std::size_t p = 0; p < attr.poses.size(); ++p) {
                        const PoseDetection& pose = attr.poses[p];
                        OsdRect poseRect;
                        int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
                        if (!FiniteCoordToInt(static_cast<float>(offX + pose.box.x1 * sx), x1) ||
                            !FiniteCoordToInt(static_cast<float>(offY + pose.box.y1 * sy), y1) ||
                            !FiniteCoordToInt(static_cast<float>(offX + pose.box.x2 * sx), x2) ||
                            !FiniteCoordToInt(static_cast<float>(offY + pose.box.y2 * sy), y2) || x2 <= x1 ||
                            y2 <= y1) {
                            continue;
                        }
                        poseRect.x = x1;
                        poseRect.y = y1;
                        poseRect.width = x2 - x1;
                        poseRect.height = y2 - y1;
                        poseRect.thickness = 2;
                        poseRect.color = poseColor;
                        poseRect.filled = false;
                        rects.push_back(poseRect);

                        int mappedX[17] = {};
                        int mappedY[17] = {};
                        bool mappedValid[17] = {};
                        const std::size_t count = std::min<std::size_t>(pose.keypoints.size(), 17u);
                        for (std::size_t k = 0; k < count; ++k) {
                            const Keypoint& kp = pose.keypoints[k];
                            const float x = static_cast<float>(offX + kp.x * sx);
                            const float y = static_cast<float>(offY + kp.y * sy);
                            mappedValid[k] = FiniteCoordToInt(x, mappedX[k]) && FiniteCoordToInt(y, mappedY[k]);
                        }
                        static const int kSkeleton[][2] = {
                            {0, 1},
                            {0, 2},
                            {1, 3},
                            {2, 4},
                            {5, 6},
                            {5, 7},
                            {7, 9},
                            {6, 8},
                            {8, 10},
                            {5, 11},
                            {6, 12},
                            {11, 12},
                            {11, 13},
                            {13, 15},
                            {12, 14},
                            {14, 16},
                        };
                        for (std::size_t b = 0; b < sizeof(kSkeleton) / sizeof(kSkeleton[0]); ++b) {
                            const std::size_t from = static_cast<std::size_t>(kSkeleton[b][0]);
                            const std::size_t to = static_cast<std::size_t>(kSkeleton[b][1]);
                            if (from >= count || to >= count || !mappedValid[from] || !mappedValid[to] ||
                                !std::isfinite(pose.keypoints[from].score) ||
                                !std::isfinite(pose.keypoints[to].score) || pose.keypoints[from].score < 0.3f ||
                                pose.keypoints[to].score < 0.3f) {
                                continue;
                            }
                            OsdLine line;
                            line.x1 = mappedX[from];
                            line.y1 = mappedY[from];
                            line.x2 = mappedX[to];
                            line.y2 = mappedY[to];
                            line.thickness = 2;
                            line.color = poseColor;
                            lines.push_back(line);
                        }
                        for (std::size_t k = 0; k < count; ++k) {
                            if (!mappedValid[k] || !std::isfinite(pose.keypoints[k].score) ||
                                pose.keypoints[k].score < 0.3f) {
                                continue;
                            }
                            OsdRect dot;
                            dot.x = mappedX[k] - 3;
                            dot.y = mappedY[k] - 3;
                            dot.width = 7;
                            dot.height = 7;
                            dot.thickness = 1;
                            dot.color = poseColor;
                            dot.filled = true;
                            rects.push_back(dot);
                        }
                    }
                } else if (attr.kind == DetectionAttrKind::kSubDetection) {
                    for (std::size_t s = 0; s < attr.subDetections.size(); ++s) {
                        OsdRect subRect;
                        if (!mapRect(attr.subDetections[s].box, subRect)) {
                            continue;
                        }
                        const OsdColor subColor = PaletteColor(-1);
                        subRect.color = subColor;
                        rects.push_back(subRect);
                        char label[64];
                        std::snprintf(label, sizeof(label), "sub:%d", attr.subDetections[s].classId);
                        appendLabel(subRect.x, subRect.y, label, subColor);
                    }
                }
            }
            return;
        }

        const double sx = static_cast<double>(regionW) / static_cast<double>(m_modelWidth);
        const double sy = static_cast<double>(regionH) / static_cast<double>(m_modelHeight);

        const auto& dets = slot.modelDetections;
        const auto& tids = slot.trackIds;
        for (std::size_t j = 0; j < dets.size(); ++j) {
            int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
            if (!FiniteCoordToInt(static_cast<float>(offX + dets[j].box.x1 * sx), x1) ||
                !FiniteCoordToInt(static_cast<float>(offY + dets[j].box.y1 * sy), y1) ||
                !FiniteCoordToInt(static_cast<float>(offX + dets[j].box.x2 * sx), x2) ||
                !FiniteCoordToInt(static_cast<float>(offY + dets[j].box.y2 * sy), y2)) {
                continue;
            }
            if (x2 <= x1 || y2 <= y1) {
                continue;
            }
            const int tid = j < tids.size() ? tids[j] : -1;
            const OsdColor color = PaletteColor(tid);

            OsdRect rect;
            rect.x = x1;
            rect.y = y1;
            rect.width = x2 - x1;
            rect.height = y2 - y1;
            rect.thickness = 2;
            rect.color = color;
            rect.filled = false;
            rects.push_back(rect);

            char label[48];
            std::snprintf(label, sizeof(label), "cls:%d #%d", dets[j].classId, tid);
            OsdText txt;
            txt.x = x1;
            txt.y = y1 >= 18 ? (y1 - 18) : y1;
            txt.utf8Text = label;
            txt.textColor = OsdColor{255, 255, 255, 255};
            txt.bgColor = OsdColor{color.b, color.g, color.r, 180};
            txt.drawBg = true;
            texts.push_back(std::move(txt));
        }
    };

    if (focusMode) {
        const auto it = m_routeToSlot.find(static_cast<std::uint32_t>(focusedRoute));
        if (it != m_routeToSlot.end()) {
            appendSlotOsd(it->second);
        }
    } else {
        const std::size_t finalPageEnd = std::min(pageStart + m_pageSize, m_slots.size());
        for (std::size_t s = pageStart; s < finalPageEnd; ++s) {
            appendSlotOsd(s);
        }
    }

    if (!m_osdRenderer.Render(*outCanvas, m_canvasWidth, m_canvasHeight, m_canvasPitch, rects, lines, texts, stream)) {
        throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() + "' GpuOsdRenderer::Render failed");
    }

    auto readyEvent = RecordOutputReady();
    outCanvas->AttachCompletionEvent(readyEvent);
    for (std::size_t i = 0; i < retainedInputs.size(); ++i) {
        RetainInputUntil(retainedInputs[i], readyEvent);
    }
    syncGuard.Dismiss();

    const std::uint64_t outFrameId = ++m_compositeFrameId;
    FrameStamp outStamp;
    outStamp.key.sourceId = 0;
    outStamp.key.epoch = 0;
    outStamp.key.frameIndex = outFrameId;

    GpuFrame outFrame;
    outFrame.buffer = std::move(outCanvas);
    outFrame.readyEvent = std::move(readyEvent);
    outFrame.stamp = outStamp;
    outFrame.frameId = outFrameId;
    outFrame.streamId = 0;
    outFrame.width = m_canvasWidth;
    outFrame.height = m_canvasHeight;
    outFrame.pitch = static_cast<int>(m_canvasPitch);
    outFrame.format = PixelFormat::kBGR8;

    Broadcast(MakeMessage(std::move(outFrame), GetModuleName()));

    m_totalRenderedFrames.fetch_add(1, std::memory_order_relaxed);
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricRenderedTotal, 1);
    }
}

}  // namespace gpu
}  // namespace nexusflow

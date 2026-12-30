#include "pipeline/sink/GpuTilingOsdModule.hpp"

#include "core/GpuImageOps.hpp"
#include "pipeline/framework/ConfigReader.hpp"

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

OsdColor ObjectColor(const ObjectInfo& obj) {
    if (obj.parentIndex >= 0) {
        return OsdColor{0, 200, 255, 255};
    }
    if (obj.trackId >= 0) {
        return PaletteColor(obj.trackId);
    }
    if (obj.classId >= 0) {
        return PaletteColor(obj.classId);
    }
    return PaletteColor(-1);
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

std::string FormatScore(float score) {
    char buf[32];
    const float safeScore = std::isfinite(score) ? score : 0.0f;
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(safeScore));
    return std::string(buf);
}

std::string FormatAttrSummary(const AttrInfo& attr) {
    std::string text;
    if (!attr.label.empty()) {
        text = attr.label;
    } else {
        text = "A" + std::to_string(attr.classId);
    }
    text += " ";
    text += FormatScore(attr.score);
    return text;
}

std::string FormatObjectLabel(const ObjectInfo& obj) {
    std::string text;
    if (obj.parentIndex >= 0) {
        text += "sub:";
    }
    if (!obj.label.empty()) {
        text += obj.label;
    } else {
        text += "C" + std::to_string(obj.classId);
    }
    if (obj.trackId >= 0) {
        text += " #";
        text += std::to_string(obj.trackId);
    }
    text += " ";
    text += FormatScore(obj.score);
    for (std::size_t i = 0; i < obj.attrs.size(); ++i) {
        text += " | ";
        text += FormatAttrSummary(obj.attrs[i]);
    }
    return text;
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

}  // namespace

GpuTilingOsdModule::GpuTilingOsdModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricRenderedTotal(GetModuleName() + ".renderedTotal"),
      m_metricMissingFrameRefTotal(GetModuleName() + ".missingFrameRefTotal"),
      m_metricStaleRouteEpochDroppedTotal(GetModuleName() + ".staleRouteEpochDroppedTotal"),
      m_metricImplicitRouteEpochAdvanceTotal(GetModuleName() + ".implicitRouteEpochAdvanceTotal"),
      m_metricUnknownMessagesTotal(GetModuleName() + ".unknownMessagesTotal") {}

ModuleSchema GpuTilingOsdModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuTilingOsdModule";
    schema.description =
        "GPU-tiled multi-route video compositor with built-in GPU OSD rendering from FrameResultBatch, "
        "pagination/focus, and dynamic route hotplug (zero FrameCache, zero UI dependency, zero embedded tracker).";
    schema.params = {
        {"routeCount", ParamType::kInt, "1", "Initial static route count (>= 0; 0 for dynamic-only mode).", false},
        {"gridCols", ParamType::kInt, "1", "Number of columns in the tiling grid (>= 1).", false},
        {"gridRows", ParamType::kInt, "1", "Number of rows in the tiling grid (>= 1).", false},
        {"tileWidth", ParamType::kInt, "640", "Width in pixels of each grid tile (>= 1).", false},
        {"tileHeight", ParamType::kInt, "360", "Height in pixels of each grid tile (>= 1).", false},
        {"pageSize", ParamType::kInt, "0", "Max visible tiles per page (0 = gridCols * gridRows).", false},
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

    ConfigReader reader(config);
    int routeCount = static_cast<int>(m_routeCount);
    int gridCols = m_gridCols;
    int gridRows = m_gridRows;
    int tileWidth = m_tileWidth;
    int tileHeight = m_tileHeight;
    int rawPageSize = 0;
    std::string err;

    if (!reader.ReadInt("routeCount", routeCount, &routeCount, &err) ||
        !reader.ReadInt("gridCols", gridCols, &gridCols, &err) ||
        !reader.ReadInt("gridRows", gridRows, &gridRows, &err) ||
        !reader.ReadInt("tileWidth", tileWidth, &tileWidth, &err) ||
        !reader.ReadInt("tileHeight", tileHeight, &tileHeight, &err) ||
        !reader.ReadInt("pageSize", rawPageSize, &rawPageSize, &err)) {
        LOG_ERROR("GpuTilingOsdModule '{}': invalid config value: {}", GetModuleName(), err);
        return ErrorCode::FAILURE;
    }

    if (routeCount < 0 || gridCols < 1 || gridRows < 1 || tileWidth < 1 || tileHeight < 1) {
        LOG_ERROR("GpuTilingOsdModule '{}': invalid config (routes={}, grid={}x{}, tile={}x{})",
                  GetModuleName(),
                  routeCount,
                  gridCols,
                  gridRows,
                  tileWidth,
                  tileHeight);
        return ErrorCode::FAILURE;
    }
    if (gridCols > std::numeric_limits<int>::max() / gridRows ||
        tileWidth > std::numeric_limits<int>::max() / gridCols ||
        tileHeight > std::numeric_limits<int>::max() / gridRows) {
        LOG_ERROR("GpuTilingOsdModule '{}': canvas dimensions overflow int", GetModuleName());
        return ErrorCode::FAILURE;
    }

    const int gridCapacity = gridCols * gridRows;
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
    slot.objects.clear();
    slot.frameAttrs.clear();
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
                    slot.objects.clear();
                    slot.frameAttrs.clear();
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
    if (const auto* batch = inputMessage.BorrowPtr<FrameResultBatch>()) {
        RenderBatch(*batch, stream);
        return;
    }

    auto ctx = GetContext();
    LOG_WARN("GpuTilingOsdModule '{}': expected FrameResultBatch or GpuRouteControlSignal, got {}",
             GetModuleName(),
             inputMessage.ToString());
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricUnknownMessagesTotal, 1);
    }
}

void GpuTilingOsdModule::RenderBatch(const FrameResultBatch& batch, GpuStream& stream) {
    if (!m_cleanCanvas || !m_outputPool || !m_osdRenderer.IsInitialized()) {
        throw std::logic_error("GpuTilingOsdModule '" + GetModuleName() + "' is not initialized");
    }
    if (batch.empty()) {
        return;
    }

    auto ctx = GetContext();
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
        // Reset per-slot canvas tile presence so stale objects from before
        // the layout/page switch are NEVER drawn onto cleared blank tiles.
        for (std::size_t s = 0; s < m_slots.size(); ++s) {
            m_slots[s].hasCanvasTile = false;
        }
        m_hasRenderedLayout = true;
        m_lastRenderedPage = currentPage;
        m_lastRenderedFocusedRoute = focusedRoute;
    }

    const std::size_t pageStart = static_cast<std::size_t>(currentPage) * m_pageSize;

    // Declare syncGuard AFTER retainedInputs and outCanvas so stack unwinding on
    // any exception synchronizes `stream` BEFORE releasing either buffer.
    std::vector<std::shared_ptr<GpuBuffer>> retainedInputs;
    retainedInputs.reserve(batch.size());
    std::shared_ptr<GpuBuffer> outCanvas;
    StreamSyncGuard syncGuard{stream, false};
    bool blittedAny = false;

    for (std::size_t i = 0; i < batch.size(); ++i) {
        const FrameResult& frame = batch[i];
        const std::uint32_t routeId = frame.routeId;
        const FrameRef& ref = frame.frameRef;

        std::uint64_t routeEpoch = frame.stamp.key.routeEpoch;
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

        // Copy only lightweight CPU metadata (never retain FrameRef in persistent slots).
        slot.objects = frame.objects;
        slot.frameAttrs = frame.attrs;
        slot.sourceWidth = frame.frameWidth > 0 ? frame.frameWidth : (ref ? ref->width : 0);
        slot.sourceHeight = frame.frameHeight > 0 ? frame.frameHeight : (ref ? ref->height : 0);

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

    static const int kCocoSkeleton[][2] = {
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

        const double sx = static_cast<double>(regionW) / static_cast<double>(std::max(1, slot.sourceWidth));
        const double sy = static_cast<double>(regionH) / static_cast<double>(std::max(1, slot.sourceHeight));

        if (!slot.frameAttrs.empty()) {
            std::string header;
            for (std::size_t a = 0; a < slot.frameAttrs.size(); ++a) {
                if (a > 0) {
                    header += " | ";
                }
                header += FormatAttrSummary(slot.frameAttrs[a]);
            }
            OsdText headerTxt;
            headerTxt.x = offX + 4;
            headerTxt.y = offY + 4;
            headerTxt.utf8Text = std::move(header);
            headerTxt.textColor = OsdColor{255, 255, 255, 255};
            headerTxt.bgColor = OsdColor{32, 32, 32, 180};
            headerTxt.drawBg = true;
            texts.push_back(std::move(headerTxt));
        }

        for (std::size_t i = 0; i < slot.objects.size(); ++i) {
            const ObjectInfo& obj = slot.objects[i];
            const OsdColor color = ObjectColor(obj);

            int x1 = 0;
            int y1 = 0;
            int x2 = 0;
            int y2 = 0;
            if (FiniteCoordToInt(static_cast<float>(offX + static_cast<double>(obj.box.x1) * sx), x1) &&
                FiniteCoordToInt(static_cast<float>(offY + static_cast<double>(obj.box.y1) * sy), y1) &&
                FiniteCoordToInt(static_cast<float>(offX + static_cast<double>(obj.box.x2) * sx), x2) &&
                FiniteCoordToInt(static_cast<float>(offY + static_cast<double>(obj.box.y2) * sy), y2) && x2 > x1 &&
                y2 > y1) {
                OsdRect rect;
                rect.x = x1;
                rect.y = y1;
                rect.width = x2 - x1;
                rect.height = y2 - y1;
                rect.thickness = (obj.parentIndex >= 0) ? 1 : 2;
                rect.color = color;
                rect.filled = false;
                rects.push_back(rect);

                OsdText txt;
                txt.x = x1;
                txt.y = (y1 >= 18) ? (y1 - 18) : y1;
                txt.utf8Text = FormatObjectLabel(obj);
                txt.textColor = OsdColor{255, 255, 255, 255};
                txt.bgColor = OsdColor{color.b, color.g, color.r, 180};
                txt.drawBg = true;
                texts.push_back(std::move(txt));
            }

            if (!obj.keypoints.empty()) {
                const std::size_t kpCount = obj.keypoints.size();
                std::vector<int> mappedX(kpCount, 0);
                std::vector<int> mappedY(kpCount, 0);
                std::vector<bool> mappedValid(kpCount, false);
                for (std::size_t k = 0; k < kpCount; ++k) {
                    const Keypoint& kp = obj.keypoints[k];
                    const float kx = static_cast<float>(offX + static_cast<double>(kp.x) * sx);
                    const float ky = static_cast<float>(offY + static_cast<double>(kp.y) * sy);
                    mappedValid[k] = FiniteCoordToInt(kx, mappedX[k]) && FiniteCoordToInt(ky, mappedY[k]);
                }

                if (kpCount == 17u) {
                    const std::size_t boneCount = sizeof(kCocoSkeleton) / sizeof(kCocoSkeleton[0]);
                    for (std::size_t b = 0; b < boneCount; ++b) {
                        const std::size_t from = static_cast<std::size_t>(kCocoSkeleton[b][0]);
                        const std::size_t to = static_cast<std::size_t>(kCocoSkeleton[b][1]);
                        if (!mappedValid[from] || !mappedValid[to] || !std::isfinite(obj.keypoints[from].score) ||
                            !std::isfinite(obj.keypoints[to].score) || obj.keypoints[from].score < 0.3f ||
                            obj.keypoints[to].score < 0.3f) {
                            continue;
                        }
                        OsdLine line;
                        line.x1 = mappedX[from];
                        line.y1 = mappedY[from];
                        line.x2 = mappedX[to];
                        line.y2 = mappedY[to];
                        line.thickness = 2;
                        line.color = color;
                        lines.push_back(line);
                    }
                }

                for (std::size_t k = 0; k < kpCount; ++k) {
                    if (!mappedValid[k] || !std::isfinite(obj.keypoints[k].score) || obj.keypoints[k].score < 0.3f) {
                        continue;
                    }
                    OsdRect dot;
                    dot.x = mappedX[k] - 3;
                    dot.y = mappedY[k] - 3;
                    dot.width = 7;
                    dot.height = 7;
                    dot.thickness = 1;
                    dot.color = color;
                    dot.filled = true;
                    rects.push_back(dot);
                }
            }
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

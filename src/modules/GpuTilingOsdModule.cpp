#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/core/GpuImageOps.hpp>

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

} // namespace

GpuTilingOsdModule::GpuTilingOsdModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricRenderedTotal(GetModuleName() + ".renderedTotal"),
      m_metricMissingFrameRefTotal(GetModuleName() + ".missingFrameRefTotal") {}

ModuleSchema GpuTilingOsdModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuTilingOsdModule";
    schema.description = "GPU-tiled multi-route video compositor with built-in GPU OSD rendering and pagination/focus (zero FrameCache, zero UI dependency).";
    schema.params = {
        {"routeCount", ParamType::kInt, "1", "Total number of input routes (>= 1).", false},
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

    if (routeCount < 1 || gridCols < 1 || gridRows < 1 ||
        tileWidth < 1 || tileHeight < 1 || modelWidth < 1 || modelHeight < 1) {
        LOG_ERROR("GpuTilingOsdModule '{}': invalid config (routes={}, grid={}x{}, tile={}x{}, model={}x{})",
                  GetModuleName(), routeCount, gridCols, gridRows, tileWidth, tileHeight, modelWidth, modelHeight);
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
    const std::size_t pageSize =
        (rawPageSize == 0) ? static_cast<std::size_t>(gridCapacity)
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
    m_gridCols = gridCols;
    m_gridRows = gridRows;
    m_tileWidth = tileWidth;
    m_tileHeight = tileHeight;
    m_modelWidth = modelWidth;
    m_modelHeight = modelHeight;
    m_pageSize = pageSize;
    m_totalPages = static_cast<int>((m_routeCount + m_pageSize - 1u) / m_pageSize);
    m_canvasWidth = canvasWidth;
    m_canvasHeight = canvasHeight;
    m_canvasPitch = canvasPitch;
    m_canvasBytes = canvasPitch * static_cast<std::size_t>(canvasHeight);
    m_viewState.store(PackViewState(0, -1), std::memory_order_relaxed);
    return ErrorCode::SUCCESS;
}

void GpuTilingOsdModule::NextPage() {
    if (m_totalPages <= 1) {
        ClearFocus();
        return;
    }
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        int page = UnpackPage(cur);
        if (page < 0 || page >= m_totalPages) {
            page = 0;
        }
        const std::uint64_t desired = PackViewState((page + 1) % m_totalPages, -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void GpuTilingOsdModule::PrevPage() {
    if (m_totalPages <= 1) {
        ClearFocus();
        return;
    }
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        int page = UnpackPage(cur);
        if (page < 0 || page >= m_totalPages) {
            page = 0;
        }
        const std::uint64_t desired = PackViewState((page - 1 + m_totalPages) % m_totalPages, -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void GpuTilingOsdModule::SetPage(int page) {
    if (m_totalPages <= 0) {
        return;
    }
    const int clamped = std::max(0, std::min(page, m_totalPages - 1));
    m_viewState.store(PackViewState(clamped, -1), std::memory_order_release);
}

void GpuTilingOsdModule::SetFocusedRoute(int routeId) {
    if (routeId < 0 || static_cast<std::size_t>(routeId) >= m_routeCount) {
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
        // Compute default geometry if Configure() was not explicitly called.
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

    m_trackers.assign(m_routeCount, ByteTracker());
    m_routeModelDetections.assign(m_routeCount, std::vector<Detection>());
    m_routeTrackIds.assign(m_routeCount, std::vector<int>());
    m_routeHasCanvasTile.assign(m_routeCount, false);
    m_compositeFrameId = 0;
    m_totalRenderedFrames.store(0, std::memory_order_relaxed);
    m_hasRenderedLayout = false;
    return ErrorCode::SUCCESS;
}

ErrorCode GpuTilingOsdModule::OnGpuDeInit() {
    m_osdRenderer.Reset();
    m_cleanCanvas.reset();
    m_outputPool.reset();
    m_trackers.clear();
    m_routeModelDetections.clear();
    m_routeTrackIds.clear();
    return ErrorCode::SUCCESS;
}

void GpuTilingOsdModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* batch = inputMessage.BorrowPtr<DetectionBatch>()) {
        RenderBatch(*batch, stream);
        return;
    }
    if (const auto* single = inputMessage.BorrowPtr<FrameDetections>()) {
        DetectionBatch wrapped;
        wrapped.batchId = single->frameId;
        wrapped.items.push_back(*single);
        wrapped.routeIds.push_back(single->streamId < m_routeCount ? single->streamId : 0u);
        RenderBatch(wrapped, stream);
        return;
    }
    LOG_WARN("GpuTilingOsdModule '{}': expected DetectionBatch or FrameDetections, got {}",
             GetModuleName(), inputMessage.ToString());
}

void GpuTilingOsdModule::RenderBatch(const DetectionBatch& batch, GpuStream& stream) {
    if (!m_cleanCanvas || !m_outputPool || !m_osdRenderer.IsInitialized()) {
        throw std::logic_error("GpuTilingOsdModule '" + GetModuleName() + "' is not initialized");
    }

    auto ctx = GetContext();
    const bool hasRouteIds = batch.routeIds.size() == batch.items.size();
    const std::uint64_t viewState = m_viewState.load(std::memory_order_acquire);
    int currentPage = UnpackPage(viewState);
    if (currentPage < 0 || currentPage >= m_totalPages) {
        currentPage = 0;
    }
    const int rawFocused = UnpackFocusedRoute(viewState);
    const bool focusMode = (rawFocused >= 0 && static_cast<std::size_t>(rawFocused) < m_routeCount);
    const int focusedRoute = focusMode ? rawFocused : -1;

    if (!m_hasRenderedLayout || currentPage != m_lastRenderedPage || focusedRoute != m_lastRenderedFocusedRoute) {
        if (!ClearBufferZero(*m_cleanCanvas, stream)) {
            throw std::runtime_error("GpuTilingOsdModule '" + GetModuleName() + "' failed to clear canvas");
        }
        // Reset per-route canvas tile presence so stale detections from before
        // the layout/page switch are NEVER drawn onto cleared blank tiles.
        m_routeHasCanvasTile.assign(m_routeCount, false);
        m_hasRenderedLayout = true;
        m_lastRenderedPage = currentPage;
        m_lastRenderedFocusedRoute = focusedRoute;
    }

    const std::size_t pageStart = static_cast<std::size_t>(currentPage) * m_pageSize;
    const std::size_t pageEnd = std::min(pageStart + m_pageSize, m_routeCount);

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
        } else if (batch.items.size() == m_routeCount) {
            routeId = static_cast<std::uint32_t>(i);
        } else {
            routeId = batch.items[i].streamId;
        }
        if (routeId >= m_routeCount) {
            continue;
        }

        const bool isVisible =
            focusMode ? (static_cast<int>(routeId) == focusedRoute) : (routeId >= pageStart && routeId < pageEnd);

        const FrameRef& ref = batch.items[i].frameRef;
        std::size_t srcPitch = 0;
        bool validVisibleFrame = false;
        if (isVisible) {
            if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0 || ref->pitch < 0) {
                if (ctx) {
                    ctx->GetMetrics().IncrementCounter(m_metricMissingFrameRefTotal, 1);
                }
                // Hold-last-valid-frame contract: do NOT update this visible route's
                // cached detections when its FrameRef is missing/invalid, so new boxes
                // are never drawn on top of stale pixels in `m_cleanCanvas`.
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

        // Update per-route tracker and cached detections for off-page routes and
        // for visible routes whose FrameRef is valid and about to be blitted.
        const auto& dets = batch.items[i].detections;
        const std::vector<int> ids = m_trackers[routeId].Update(dets);
        m_routeModelDetections[routeId].clear();
        m_routeTrackIds[routeId].clear();
        for (std::size_t j = 0; j < dets.size(); ++j) {
            const int tid = j < ids.size() ? ids[j] : -1;
            if (tid >= 0) {
                m_routeModelDetections[routeId].push_back(dets[j]);
                m_routeTrackIds[routeId].push_back(tid);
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
            const std::size_t slot = static_cast<std::size_t>(routeId) - pageStart;
            const int col = static_cast<int>(slot) % m_gridCols;
            const int row = static_cast<int>(slot) / m_gridCols;
            dstX = col * m_tileWidth;
            dstY = row * m_tileHeight;
            dstW = m_tileWidth;
            dstH = m_tileHeight;
        }

        // Retain input and arm StreamSyncGuard BEFORE launching GPU work so that
        // any exception thrown during submission or subsequent steps always
        // synchronizes `stream` before releasing `retainedInputs` / `outCanvas`.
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
        m_routeHasCanvasTile[routeId] = true;
        blittedAny = true;
    }

    if (!blittedAny) {
        return;
    }

    // Acquire a fresh pooled output canvas per frame so downstream async readers
    // never race with the next frame's CopyFrom / OSD render (ADR-001).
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

    const std::size_t visBegin = focusMode ? static_cast<std::size_t>(focusedRoute) : pageStart;
    const std::size_t visEnd = focusMode ? (static_cast<std::size_t>(focusedRoute) + 1u) : pageEnd;

    for (std::size_t r = visBegin; r < visEnd; ++r) {
        if (r >= m_routeHasCanvasTile.size() || !m_routeHasCanvasTile[r]) {
            continue;
        }
        int offX = 0;
        int offY = 0;
        int regionW = m_canvasWidth;
        int regionH = m_canvasHeight;
        if (!focusMode) {
            const std::size_t slot = r - pageStart;
            offX = (static_cast<int>(slot) % m_gridCols) * m_tileWidth;
            offY = (static_cast<int>(slot) / m_gridCols) * m_tileHeight;
            regionW = m_tileWidth;
            regionH = m_tileHeight;
        }

        const double sx = static_cast<double>(regionW) / static_cast<double>(m_modelWidth);
        const double sy = static_cast<double>(regionH) / static_cast<double>(m_modelHeight);

        const auto& dets = m_routeModelDetections[r];
        const auto& tids = m_routeTrackIds[r];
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

} // namespace gpu
} // namespace nexusflow

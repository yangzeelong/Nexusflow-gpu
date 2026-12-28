#include "MultiDisplaySink.hpp"
#include <nexusflow_gpu/core/GpuImageOps.hpp>

#include "OsdStyle.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

namespace {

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

std::uint32_t CascadeRouteId(const DetectionAttr& attr) {
    return attr.streamId != 0 ? attr.streamId : attr.cameraId;
}

bool SameCascadeFrame(const DetectionAttr& a, const DetectionAttr& b) {
    if (a.frameId != b.frameId || a.cameraId != b.cameraId || a.streamId != b.streamId || a.stamp != b.stamp) {
        return false;
    }
    return !a.frameRef || !b.frameRef || a.frameRef.get() == b.frameRef.get();
}

/// Maps final DetectionAttr geometry directly from complete-source pixels into
/// the display rectangle. There is no model-input resize on this path: ROI
/// transforms were already applied exactly once by the cascade producer.
void AppendCascadeOsd(const std::vector<DetectionAttr>& attrs,
                      const std::vector<int>& attrTrackIds,
                      int srcWidth,
                      int srcHeight,
                      int dstX,
                      int dstY,
                      int drawW,
                      int drawH,
                      int labelClipY,
                      std::vector<OsdRect>& rects,
                      std::vector<OsdLine>& lines,
                      std::vector<OsdText>& texts,
                      std::vector<Detection>& outDetections,
                      std::vector<int>& outTrackIds,
                      std::vector<PoseDetection>& outPoses,
                      std::vector<int>& outPoseTrackIds,
                      std::vector<DetectionAttr>& outAttrs) {
    const double sx = static_cast<double>(drawW) / static_cast<double>(std::max(1, srcWidth));
    const double sy = static_cast<double>(drawH) / static_cast<double>(std::max(1, srcHeight));
    auto mapBox = [&](BoundingBox box) -> BoundingBox {
        box.x1 = static_cast<float>(dstX + box.x1 * sx);
        box.y1 = static_cast<float>(dstY + box.y1 * sy);
        box.x2 = static_cast<float>(dstX + box.x2 * sx);
        box.y2 = static_cast<float>(dstY + box.y2 * sy);
        return box;
    };
    auto mapPose = [&](const PoseDetection& input) {
        PoseDetection pose = input;
        pose.box = mapBox(pose.box);
        for (std::size_t k = 0; k < pose.keypoints.size(); ++k) {
            pose.keypoints[k].x = static_cast<float>(dstX + pose.keypoints[k].x * sx);
            pose.keypoints[k].y = static_cast<float>(dstY + pose.keypoints[k].y * sy);
        }
        return pose;
    };

    for (std::size_t a = 0; a < attrs.size(); ++a) {
        const DetectionAttr& attr = attrs[a];
        const int tid = a < attrTrackIds.size() ? attrTrackIds[a] : -1;

        DetectionAttr retained = attr;
        retained.ReleaseImageRef();
        outAttrs.push_back(std::move(retained));

        Detection primary;
        bool hasPrimaryBox = false;
        if (attr.hasPrimary) {
            primary = attr.primary;
            primary.box = mapBox(primary.box);
            const std::size_t before = texts.size();
            AppendDetectionOsd(primary, tid, rects, texts);
            if (texts.size() > before && texts.back().y < labelClipY) {
                texts.back().y = labelClipY;
            }
            if (primary.box.x2 > primary.box.x1 && primary.box.y2 > primary.box.y1) {
                hasPrimaryBox = true;
            }
            outDetections.push_back(primary);
            outTrackIds.push_back(tid);
        }
        if (!attr.hasSecondary) {
            continue;
        }
        if (attr.kind == DetectionAttrKind::kClassification && hasPrimaryBox) {
            char label[96];
            std::snprintf(
                label, sizeof(label), "attr:%d %.2f", attr.classId, std::isfinite(attr.score) ? attr.score : 0.0f);
            OsdText summary;
            summary.x = static_cast<int>(primary.box.x1);
            summary.y = std::max(labelClipY, static_cast<int>(primary.box.y1) - 36);
            summary.utf8Text = label;
            summary.textColor = OsdColor{255, 255, 255, 255};
            summary.bgColor = OsdColor{255, 128, 64, 180};
            summary.drawBg = true;
            texts.push_back(std::move(summary));
        } else if (attr.kind == DetectionAttrKind::kPose) {
            // Preserve the primary track id for all poses attached to it.
            for (std::size_t p = 0; p < attr.poses.size(); ++p) {
                PoseDetection pose = mapPose(attr.poses[p]);
                const std::size_t before = texts.size();
                AppendPoseOsd(pose, tid, rects, lines, texts);
                if (texts.size() > before && texts.back().y < labelClipY) {
                    texts.back().y = labelClipY;
                }
                outPoses.push_back(pose);
                outPoseTrackIds.push_back(tid);
            }
        } else if (attr.kind == DetectionAttrKind::kSubDetection) {
            for (std::size_t s = 0; s < attr.subDetections.size(); ++s) {
                Detection sub = attr.subDetections[s];
                sub.box = mapBox(sub.box);
                AppendDetectionOsd(sub, tid, rects, texts);
                if (!texts.empty() && texts.back().y < labelClipY) {
                    texts.back().y = labelClipY;
                }
            }
        }
    }
}

}  // namespace

MultiDisplaySink::MultiDisplaySink(std::string name, std::vector<std::shared_ptr<FrameSlot>> slots, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_slots(std::move(slots)),
      m_routeCount(m_slots.size()),
      m_pinnedBuffers(m_routeCount),
      m_trackers(m_routeCount),
      m_missingFrameReported(m_routeCount, false),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal"),
      m_metricCacheMissTotal(GetModuleName() + ".cacheMissTotal") {
    InitCounters(m_routeCount);
}

MultiDisplaySink::MultiDisplaySink(std::string name,
                                   std::shared_ptr<FrameSlot> compositeSlot,
                                   std::size_t routeCount,
                                   int gridCols,
                                   int gridRows,
                                   int tileWidth,
                                   int tileHeight,
                                   int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_compositeSlot(std::move(compositeSlot)),
      m_routeCount(routeCount),
      m_trackers(routeCount),
      m_missingFrameReported(routeCount, false),
      m_gridCols(gridCols),
      m_gridRows(gridRows),
      m_tileWidth(tileWidth),
      m_tileHeight(tileHeight),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal"),
      m_metricCacheMissTotal(GetModuleName() + ".cacheMissTotal") {
    InitCounters(routeCount);
}

void MultiDisplaySink::InitCounters(std::size_t routeCount) {
    m_routeFrameCounts.clear();
    m_routeFrameCounts.reserve(routeCount);
    for (std::size_t i = 0; i < routeCount; ++i) {
        m_routeFrameCounts.emplace_back(new std::atomic<std::uint64_t>(0));
    }
    m_totalDisplayedFrames.store(0, std::memory_order_relaxed);
}

std::vector<std::uint64_t> MultiDisplaySink::GetRouteFrameCounts() const {
    std::vector<std::uint64_t> counts;
    counts.reserve(m_routeFrameCounts.size());
    for (const auto& counter : m_routeFrameCounts) {
        counts.push_back(counter ? counter->load(std::memory_order_relaxed) : 0u);
    }
    return counts;
}

std::uint64_t MultiDisplaySink::GetTotalDisplayedFrames() const {
    return m_totalDisplayedFrames.load(std::memory_order_relaxed);
}

void MultiDisplaySink::NextPage() {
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
        const int nextPage = (page + 1) % m_totalPages;
        const std::uint64_t desired = PackViewState(nextPage, -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void MultiDisplaySink::PrevPage() {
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
        const int prevPage = (page - 1 + m_totalPages) % m_totalPages;
        const std::uint64_t desired = PackViewState(prevPage, -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void MultiDisplaySink::SetPage(int page) {
    if (m_totalPages <= 0) {
        return;
    }
    const int clamped = std::max(0, std::min(page, m_totalPages - 1));
    m_viewState.store(PackViewState(clamped, -1), std::memory_order_release);
}

void MultiDisplaySink::SetFocusedRoute(int routeId) {
    if (routeId < 0 || static_cast<std::size_t>(routeId) >= m_routeCount) {
        ClearFocus();
        return;
    }
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        const int page = UnpackPage(cur);
        const std::uint64_t desired = PackViewState(page, routeId);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

void MultiDisplaySink::ClearFocus() {
    std::uint64_t cur = m_viewState.load(std::memory_order_relaxed);
    for (;;) {
        if (UnpackFocusedRoute(cur) == -1) {
            return;
        }
        const int page = UnpackPage(cur);
        const std::uint64_t desired = PackViewState(page, -1);
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
    }
}

void MultiDisplaySink::HandleCanvasClick(int canvasX, int canvasY) {
    if (!m_compositeSlot || m_gridCols <= 0 || m_gridRows <= 0 || m_tileWidth <= 0 || m_tileHeight <= 0 ||
        m_pageSize == 0) {
        return;
    }
    if (canvasX < 0 || canvasY < 0 || canvasX >= m_canvasWidth || canvasY >= m_canvasHeight) {
        return;
    }
    const int col = canvasX / m_tileWidth;
    const int row = canvasY / m_tileHeight;
    if (col < 0 || col >= m_gridCols || row < 0 || row >= m_gridRows) {
        return;
    }
    const std::size_t slot = static_cast<std::size_t>(row * m_gridCols + col);

    std::uint64_t cur = m_viewState.load(std::memory_order_acquire);
    for (;;) {
        int page = UnpackPage(cur);
        if (page < 0 || page >= m_totalPages) {
            page = 0;
        }
        if (UnpackFocusedRoute(cur) >= 0) {
            const std::uint64_t desired = PackViewState(page, -1);
            if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return;
            }
            continue;
        }
        if (slot >= m_pageSize) {
            return;
        }
        const std::size_t routeId = static_cast<std::size_t>(page) * m_pageSize + slot;
        if (routeId >= m_routeCount) {
            return;
        }
        const std::uint64_t desired = PackViewState(page, static_cast<int>(routeId));
        if (m_viewState.compare_exchange_weak(cur, desired, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return;
        }
    }
}

ErrorCode MultiDisplaySink::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }
    m_modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    m_modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);
    if (m_modelWidth <= 0 || m_modelHeight <= 0) {
        LOG_ERROR("MultiDisplaySink '{}': invalid model size {}x{}", GetModuleName(), m_modelWidth, m_modelHeight);
        return ErrorCode::FAILURE;
    }

    if (m_compositeSlot) {
        m_gridCols = config.GetValueOrDefault<int>("gridCols", m_gridCols);
        m_gridRows = config.GetValueOrDefault<int>("gridRows", m_gridRows);
        m_tileWidth = config.GetValueOrDefault<int>("tileWidth", m_tileWidth);
        m_tileHeight = config.GetValueOrDefault<int>("tileHeight", m_tileHeight);

        if (m_routeCount == 0) {
            LOG_ERROR("MultiDisplaySink '{}': routeCount must be >= 1", GetModuleName());
            return ErrorCode::FAILURE;
        }
        if (m_gridCols <= 0 || m_gridRows <= 0 || m_tileWidth <= 0 || m_tileHeight <= 0) {
            LOG_ERROR("MultiDisplaySink '{}': invalid tiling grid {}x{} tile {}x{}",
                      GetModuleName(),
                      m_gridCols,
                      m_gridRows,
                      m_tileWidth,
                      m_tileHeight);
            return ErrorCode::FAILURE;
        }
        if (m_gridCols > std::numeric_limits<int>::max() / m_gridRows) {
            LOG_ERROR("MultiDisplaySink '{}': grid cell count overflow {}x{}", GetModuleName(), m_gridCols, m_gridRows);
            return ErrorCode::FAILURE;
        }
        const int gridCapacity = m_gridCols * m_gridRows;
        const int configuredPageSize = config.GetValueOrDefault<int>("pageSize", gridCapacity);
        if (configuredPageSize < 1) {
            LOG_ERROR("MultiDisplaySink '{}': invalid pageSize {} (must be >= 1)", GetModuleName(), configuredPageSize);
            return ErrorCode::FAILURE;
        }
        m_pageSize = static_cast<std::size_t>(std::min(configuredPageSize, gridCapacity));
        m_totalPages = static_cast<int>((m_routeCount + m_pageSize - 1u) / m_pageSize);
        m_viewState.store(PackViewState(0, -1), std::memory_order_relaxed);
        if (m_tileWidth > std::numeric_limits<int>::max() / m_gridCols ||
            m_tileHeight > std::numeric_limits<int>::max() / m_gridRows) {
            LOG_ERROR("MultiDisplaySink '{}': canvas dimensions overflow int", GetModuleName());
            return ErrorCode::FAILURE;
        }
        m_canvasWidth = m_gridCols * m_tileWidth;
        m_canvasHeight = m_gridRows * m_tileHeight;
        if (static_cast<std::size_t>(m_canvasWidth) > (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
            LOG_ERROR("MultiDisplaySink '{}': canvas pitch overflow", GetModuleName());
            return ErrorCode::FAILURE;
        }
        // Win32 24bpp BI_RGB DIB scanlines must be 4-byte aligned.
        m_canvasPitch = ((static_cast<std::size_t>(m_canvasWidth) * 3u) + 3u) & ~static_cast<std::size_t>(3u);
        if (static_cast<std::size_t>(m_canvasHeight) > std::numeric_limits<std::size_t>::max() / m_canvasPitch) {
            LOG_ERROR("MultiDisplaySink '{}': canvas byte size overflow", GetModuleName());
            return ErrorCode::FAILURE;
        }
        m_canvasBytes = m_canvasPitch * static_cast<std::size_t>(m_canvasHeight);
        return ErrorCode::SUCCESS;
    }

    if (m_slots.empty()) {
        LOG_ERROR("MultiDisplaySink '{}': no FrameSlot configured", GetModuleName());
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode MultiDisplaySink::OnGpuInit() {
    for (auto& counter : m_routeFrameCounts) {
        if (counter) {
            counter->store(0, std::memory_order_relaxed);
        }
    }
    m_totalDisplayedFrames.store(0, std::memory_order_relaxed);
    m_compositeFrameId = 0;

    if (!m_osdRenderer.Init(GetDeviceId(), OsdGlyphAtlas::CreateBuiltinAscii(), GetStream())) {
        LOG_ERROR("MultiDisplaySink '{}': failed to initialize GpuOsdRenderer", GetModuleName());
        return ErrorCode::FAILURE;
    }

    if (m_compositeSlot) {
        m_cleanCanvas = GpuBuffer::Allocate(m_canvasBytes, GetDeviceId(), MemoryType::kDevice);
        m_osdCanvas = GpuBuffer::Allocate(m_canvasBytes, GetDeviceId(), MemoryType::kDevice);
        m_pinnedCanvas = GpuBuffer::Allocate(m_canvasBytes, GetDeviceId(), MemoryType::kPinnedHost);
        if (!m_cleanCanvas || !m_cleanCanvas->IsValid() || !m_osdCanvas || !m_osdCanvas->IsValid() || !m_pinnedCanvas ||
            !m_pinnedCanvas->IsValid()) {
            LOG_ERROR("MultiDisplaySink '{}': failed to allocate {}x{} GPU/OSD/pinned tiling canvas ({} bytes)",
                      GetModuleName(),
                      m_canvasWidth,
                      m_canvasHeight,
                      m_canvasBytes);
            m_osdRenderer.Reset();
            m_cleanCanvas.reset();
            m_osdCanvas.reset();
            m_pinnedCanvas.reset();
            return ErrorCode::FAILURE;
        }
        if (!ClearBufferZero(*m_cleanCanvas, GetStream()) || !ClearBufferZero(*m_osdCanvas, GetStream()) ||
            !GetStream().Synchronize()) {
            LOG_ERROR("MultiDisplaySink '{}': failed to clear GPU tiling canvas", GetModuleName());
            m_osdRenderer.Reset();
            m_cleanCanvas.reset();
            m_osdCanvas.reset();
            m_pinnedCanvas.reset();
            return ErrorCode::FAILURE;
        }
        m_routeModelDetections.assign(m_routeCount, std::vector<Detection>());
        m_routeTrackIds.assign(m_routeCount, std::vector<int>());
        m_routeSrcWidth.assign(m_routeCount, 0);
        m_routeSrcHeight.assign(m_routeCount, 0);
        m_routeCascadeAttrs.assign(m_routeCount, std::vector<DetectionAttr>());
        m_routeCascadeTrackIds.assign(m_routeCount, std::vector<int>());
        m_cascadeSrcWidth.assign(m_routeCount, 0);
        m_cascadeSrcHeight.assign(m_routeCount, 0);
        m_viewState.store(PackViewState(0, -1), std::memory_order_relaxed);
        m_hasRenderedLayout = false;
        m_lastRenderedPage = 0;
        m_lastRenderedFocusedRoute = -1;
        LOG_INFO(
            "MultiDisplaySink '{}': initialized GPU tiling + GPU OSD canvas {}x{} "
            "({}x{} grid, tile {}x{}, {} routes, {} page(s))",
            GetModuleName(),
            m_canvasWidth,
            m_canvasHeight,
            m_gridCols,
            m_gridRows,
            m_tileWidth,
            m_tileHeight,
            m_routeCount,
            m_totalPages);
    }
    return ErrorCode::SUCCESS;
}

ErrorCode MultiDisplaySink::OnGpuDeInit() {
    // GpuModuleBase::DeInit() has already synchronized the module stream before
    // invoking OnGpuDeInit(), so all device/pinned buffers are guaranteed idle.
    m_osdRenderer.Reset();
    for (auto& pinned : m_pinnedBuffers) {
        pinned.reset();
    }
    m_cleanCanvas.reset();
    m_osdCanvas.reset();
    m_pinnedCanvas.reset();
    m_routeModelDetections.clear();
    m_routeTrackIds.clear();
    m_routeSrcWidth.clear();
    m_routeSrcHeight.clear();
    m_routeCascadeAttrs.clear();
    m_routeCascadeTrackIds.clear();
    m_cascadeSrcWidth.clear();
    m_cascadeSrcHeight.clear();
    return ErrorCode::SUCCESS;
}

void MultiDisplaySink::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* attrs = inputMessage.BorrowPtr<DetectionAttrBatch>()) {
        ProcessCascadeAttrs(*attrs, stream);
        return;
    }
    const auto* batch = inputMessage.BorrowPtr<DetectionBatch>();
    if (batch == nullptr) {
        if (inputMessage.HasType<DetectBatchResult>()) {
            LOG_WARN(
                "MultiDisplaySink '{}': internal DetectBatchResult is not a public sink input; "
                "got {}",
                GetModuleName(),
                inputMessage.ToString());
            return;
        }
        if (inputMessage.HasType<PoseResult>() || inputMessage.HasType<PoseBatchResult>() ||
            inputMessage.HasType<ClassifyResult>() || inputMessage.HasType<ClassifyBatchResult>()) {
            LOG_WARN("MultiDisplaySink '{}': raw cascade payload is not a public sink input; got {}",
                     GetModuleName(),
                     inputMessage.ToString());
            return;
        }
        LOG_WARN("MultiDisplaySink '{}': expected DetectionBatch, got {}", GetModuleName(), inputMessage.ToString());
        return;
    }

    if (m_compositeSlot) {
        ProcessComposite(*batch, stream);
    } else {
        ProcessPerRoute(*batch, stream);
    }
}

void MultiDisplaySink::ProcessCascadeAttrs(const DetectionAttrBatch& attrs, GpuStream& stream) {
    if (attrs.empty()) {
        return;
    }
    if (m_compositeSlot) {
        ProcessCascadeComposite(attrs, stream);
    } else {
        ProcessCascadePerRoute(attrs, stream);
    }
}

void MultiDisplaySink::ProcessCascadeComposite(const DetectionAttrBatch& attrs, GpuStream& stream) {
    if (!m_cleanCanvas || !m_osdCanvas || !m_pinnedCanvas || !m_osdRenderer.IsInitialized()) {
        LOG_ERROR("MultiDisplaySink '{}': GPU tiling/OSD canvas not initialized", GetModuleName());
        return;
    }
    auto ctx = GetContext();
    const std::size_t routeCount = m_routeCount;
    const std::uint64_t viewState = m_viewState.load(std::memory_order_acquire);
    int currentPage = UnpackPage(viewState);
    if (currentPage < 0 || currentPage >= m_totalPages) {
        currentPage = 0;
    }
    const int rawFocusedRoute = UnpackFocusedRoute(viewState);
    const bool focusMode = (rawFocusedRoute >= 0 && static_cast<std::size_t>(rawFocusedRoute) < routeCount);
    const int effectiveFocusedRoute = focusMode ? rawFocusedRoute : -1;
    const std::size_t pageStart = static_cast<std::size_t>(currentPage) * m_pageSize;
    const std::size_t pageEnd = std::min(routeCount, pageStart + m_pageSize);

    std::vector<std::shared_ptr<GpuBuffer>> inFlightBuffers;
    StreamSyncGuard syncGuard{stream, false};
    const bool layoutChanged = !m_hasRenderedLayout || currentPage != m_lastRenderedPage ||
                               effectiveFocusedRoute != m_lastRenderedFocusedRoute;
    if (layoutChanged) {
        if (!ClearBufferZero(*m_cleanCanvas, stream)) {
            LOG_ERROR("MultiDisplaySink '{}': failed to clear GPU canvas on layout change", GetModuleName());
            return;
        }
        m_hasRenderedLayout = true;
        m_lastRenderedPage = currentPage;
        m_lastRenderedFocusedRoute = effectiveFocusedRoute;
        syncGuard.Activate();
    }

    auto computeLetterboxRect = [](int srcW,
                                   int srcH,
                                   int cellX,
                                   int cellY,
                                   int cellW,
                                   int cellH,
                                   int& dstX,
                                   int& dstY,
                                   int& drawW,
                                   int& drawH) {
        if (srcW <= 0 || srcH <= 0) {
            dstX = cellX;
            dstY = cellY;
            drawW = cellW;
            drawH = cellH;
            return;
        }
        const double scale = std::min(static_cast<double>(cellW) / static_cast<double>(srcW),
                                      static_cast<double>(cellH) / static_cast<double>(srcH));
        drawW = std::max(1, std::min(cellW, static_cast<int>(std::lround(srcW * scale))));
        drawH = std::max(1, std::min(cellH, static_cast<int>(std::lround(srcH * scale))));
        dstX = cellX + (cellW - drawW) / 2;
        dstY = cellY + (cellH - drawH) / 2;
    };

    std::vector<std::uint32_t> processedRoutes;
    for (std::size_t first = 0; first < attrs.size();) {
        std::size_t last = first + 1u;
        while (last < attrs.size() && SameCascadeFrame(attrs[first], attrs[last])) {
            ++last;
        }
        const std::uint32_t routeId = CascadeRouteId(attrs[first]);
        if (routeId >= routeCount) {
            LOG_WARN("MultiDisplaySink '{}': dropping cascade group for unknown route {} ({} routes)",
                     GetModuleName(),
                     routeId,
                     routeCount);
            first = last;
            continue;
        }
        const FrameRef ref = FirstValidCascadeFrameRef(attrs, first, last);
        const int srcW = (ref && ref->width > 0) ? ref->width : attrs[first].transform.srcWidth;
        const int srcH = (ref && ref->height > 0) ? ref->height : attrs[first].transform.srcHeight;
        if (srcW > 0 && srcH > 0) {
            m_cascadeSrcWidth[routeId] = srcW;
            m_cascadeSrcHeight[routeId] = srcH;
            m_routeSrcWidth[routeId] = srcW;
            m_routeSrcHeight[routeId] = srcH;
        }

        std::vector<Detection> primaries;
        std::vector<int> attrTrackIds;
        primaries.reserve(last - first);
        for (std::size_t a = first; a < last; ++a) {
            if (attrs[a].hasPrimary) {
                primaries.push_back(attrs[a].primary);
            }
        }
        const std::vector<int> primaryTrackIds = m_trackers[routeId].Update(primaries);
        attrTrackIds.assign(last - first, -1);
        std::size_t primaryIndex = 0;
        for (std::size_t a = first; a < last; ++a) {
            if (attrs[a].hasPrimary) {
                attrTrackIds[a - first] = primaryIndex < primaryTrackIds.size() ? primaryTrackIds[primaryIndex] : -1;
                ++primaryIndex;
            }
        }
        m_routeModelDetections[routeId].clear();
        m_routeTrackIds[routeId].clear();
        m_routeCascadeAttrs[routeId].assign(attrs.begin() + static_cast<std::ptrdiff_t>(first),
                                            attrs.begin() + static_cast<std::ptrdiff_t>(last));
        m_routeCascadeTrackIds[routeId] = std::move(attrTrackIds);
        for (DetectionAttr& attr : m_routeCascadeAttrs[routeId]) {
            attr.ReleaseImageRef();
        }

        const bool visible = focusMode ? (static_cast<int>(routeId) == effectiveFocusedRoute)
                                       : (routeId >= pageStart && routeId < pageEnd);
        if (!visible) {
            processedRoutes.push_back(routeId);
            first = last;
            continue;
        }
        if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
            }
            if (!m_missingFrameReported[routeId]) {
                m_missingFrameReported[routeId] = true;
                LOG_WARN("MultiDisplaySink '{}': missing or invalid FrameRef for cascade frame {} on route {}",
                         GetModuleName(),
                         attrs[first].frameId,
                         routeId);
            }
            first = last;
            continue;
        }
        GpuFrame frame;
        frame.buffer = ref->buffer;
        frame.readyEvent = ref->readyEvent;
        frame.stamp = ref->stamp;
        frame.frameRef = ref;
        frame.frameId = ref->stamp.key.frameIndex;
        frame.ptsUs = ref->stamp.ptsUs;
        frame.streamId = ref->stamp.key.sourceId;
        frame.width = ref->width;
        frame.height = ref->height;
        frame.pitch = ref->pitch;
        frame.format = ref->format;
        const int width = frame.width;
        const int height = frame.height;
        const std::size_t minRowBytes = static_cast<std::size_t>(width) * 3u;
        const std::size_t pitchBytes = frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
        if (frame.pitch < 0 || pitchBytes < minRowBytes ||
            static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes) {
            LOG_WARN("MultiDisplaySink '{}': invalid geometry for cascade frame {} on route {}",
                     GetModuleName(),
                     frame.frameId,
                     routeId);
            first = last;
            continue;
        }
        const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
        if (frame.buffer->SizeBytes() < rawBytes) {
            LOG_WARN("MultiDisplaySink '{}': buffer too small for cascade frame {} on route {}",
                     GetModuleName(),
                     frame.frameId,
                     routeId);
            first = last;
            continue;
        }
        int cellX = 0;
        int cellY = 0;
        int cellW = m_canvasWidth;
        int cellH = m_canvasHeight;
        if (!focusMode) {
            const std::size_t slot = static_cast<std::size_t>(routeId) - pageStart;
            cellX = static_cast<int>(slot % static_cast<std::size_t>(m_gridCols)) * m_tileWidth;
            cellY = static_cast<int>(slot / static_cast<std::size_t>(m_gridCols)) * m_tileHeight;
            cellW = m_tileWidth;
            cellH = m_tileHeight;
        }
        int dstX = cellX;
        int dstY = cellY;
        int drawW = cellW;
        int drawH = cellH;
        computeLetterboxRect(width, height, cellX, cellY, cellW, cellH, dstX, dstY, drawW, drawH);
        WaitInputReady(frame.readyEvent);
        if (!ResizeBlitBgr24(*frame.buffer,
                             width,
                             height,
                             pitchBytes,
                             *m_cleanCanvas,
                             m_canvasWidth,
                             m_canvasHeight,
                             m_canvasPitch,
                             dstX,
                             dstY,
                             drawW,
                             drawH,
                             stream)) {
            LOG_ERROR("MultiDisplaySink '{}': ResizeBlitBgr24 failed for cascade frame {} on route {}",
                      GetModuleName(),
                      frame.frameId,
                      routeId);
            first = last;
            continue;
        }
        inFlightBuffers.push_back(std::move(frame.buffer));
        syncGuard.Activate();
        processedRoutes.push_back(routeId);
        first = last;
    }

    if (processedRoutes.empty() && !layoutChanged) {
        return;
    }

    std::vector<OsdRect> osdRects;
    std::vector<OsdLine> osdLines;
    std::vector<OsdText> osdTexts;
    std::vector<Detection> visibleDets;
    std::vector<int> visibleTrackIds;
    std::vector<PoseDetection> visiblePoses;
    std::vector<int> visiblePoseTrackIds;
    std::vector<DetectionAttr> visibleAttrs;
    auto appendRoute = [&](std::size_t r, int cellX, int cellY, int cellW, int cellH) {
        int dstX = cellX;
        int dstY = cellY;
        int drawW = cellW;
        int drawH = cellH;
        computeLetterboxRect(
            m_cascadeSrcWidth[r], m_cascadeSrcHeight[r], cellX, cellY, cellW, cellH, dstX, dstY, drawW, drawH);
        AppendCascadeOsd(m_routeCascadeAttrs[r],
                         m_routeCascadeTrackIds[r],
                         m_cascadeSrcWidth[r],
                         m_cascadeSrcHeight[r],
                         dstX,
                         dstY,
                         drawW,
                         drawH,
                         cellY,
                         osdRects,
                         osdLines,
                         osdTexts,
                         visibleDets,
                         visibleTrackIds,
                         visiblePoses,
                         visiblePoseTrackIds,
                         visibleAttrs);
    };
    if (focusMode) {
        const std::size_t r = static_cast<std::size_t>(effectiveFocusedRoute);
        appendRoute(r, 0, 0, m_canvasWidth, m_canvasHeight);
    } else {
        for (std::size_t r = pageStart; r < pageEnd; ++r) {
            const std::size_t slot = r - pageStart;
            const int col = static_cast<int>(slot % static_cast<std::size_t>(m_gridCols));
            const int row = static_cast<int>(slot / static_cast<std::size_t>(m_gridCols));
            appendRoute(r, col * m_tileWidth, row * m_tileHeight, m_tileWidth, m_tileHeight);
        }
    }

    if (!m_osdCanvas->CopyFrom(*m_cleanCanvas, &stream) ||
        !m_osdRenderer.Render(
            *m_osdCanvas, m_canvasWidth, m_canvasHeight, m_canvasPitch, osdRects, osdLines, osdTexts, stream) ||
        !m_osdCanvas->CopyToHost(m_pinnedCanvas->Data(), m_canvasBytes, &stream)) {
        LOG_ERROR("MultiDisplaySink '{}': cascade GPU OSD pass failed", GetModuleName());
        return;
    }
    if (!stream.Synchronize()) {
        LOG_ERROR("MultiDisplaySink '{}': cascade stream synchronization failed", GetModuleName());
        return;
    }
    syncGuard.Dismiss();

    for (std::uint32_t routeId : processedRoutes) {
        m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
        m_totalDisplayedFrames.fetch_add(1, std::memory_order_relaxed);
    }
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, static_cast<std::uint64_t>(processedRoutes.size()));
    }
    DisplayFrame out;
    out.frameId = ++m_compositeFrameId;
    out.width = m_canvasWidth;
    out.height = m_canvasHeight;
    out.rgb.resize(m_canvasBytes);
    std::memcpy(out.rgb.data(), m_pinnedCanvas->Data(), m_canvasBytes);
    out.detections = std::move(visibleDets);
    out.trackIds = std::move(visibleTrackIds);
    out.poses = std::move(visiblePoses);
    out.poseTrackIds = std::move(visiblePoseTrackIds);
    out.detectionAttrs = std::move(visibleAttrs);
    m_compositeSlot->Publish(std::move(out));
}

void MultiDisplaySink::ProcessCascadePerRoute(const DetectionAttrBatch& attrs, GpuStream& stream) {
    struct Pending {
        std::uint32_t routeId = 0;
        std::vector<DetectionAttr> attrs;
        std::shared_ptr<GpuBuffer> device;
        std::shared_ptr<GpuBuffer> pinned;
        std::size_t rawBytes = 0;
        int width = 0;
        int height = 0;
        std::size_t pitchBytes = 0;
    };
    auto ctx = GetContext();
    std::vector<Pending> pending;
    StreamSyncGuard syncGuard{stream, false};
    for (std::size_t first = 0; first < attrs.size();) {
        std::size_t last = first + 1u;
        while (last < attrs.size() && SameCascadeFrame(attrs[first], attrs[last])) {
            ++last;
        }
        const std::uint32_t routeId = CascadeRouteId(attrs[first]);
        if (routeId >= m_slots.size()) {
            LOG_WARN("MultiDisplaySink '{}': dropping cascade group for unknown route {} ({} routes)",
                     GetModuleName(),
                     routeId,
                     m_slots.size());
            first = last;
            continue;
        }
        const FrameRef ref = FirstValidCascadeFrameRef(attrs, first, last);
        if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
            }
            if (!m_missingFrameReported[routeId]) {
                m_missingFrameReported[routeId] = true;
                LOG_WARN("MultiDisplaySink '{}': missing or invalid FrameRef for cascade frame {} on route {}",
                         GetModuleName(),
                         attrs[first].frameId,
                         routeId);
            }
            first = last;
            continue;
        }
        GpuFrame frame;
        frame.buffer = ref->buffer;
        frame.readyEvent = ref->readyEvent;
        frame.stamp = ref->stamp;
        frame.frameRef = ref;
        frame.frameId = ref->stamp.key.frameIndex;
        frame.ptsUs = ref->stamp.ptsUs;
        frame.streamId = ref->stamp.key.sourceId;
        frame.width = ref->width;
        frame.height = ref->height;
        frame.pitch = ref->pitch;
        frame.format = ref->format;
        const int width = frame.width;
        const int height = frame.height;
        const std::size_t minRowBytes = static_cast<std::size_t>(width) * 3u;
        const std::size_t pitchBytes = frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
        if (frame.pitch < 0 || pitchBytes < minRowBytes ||
            static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes) {
            LOG_WARN("MultiDisplaySink '{}': invalid geometry for cascade frame {} on route {}",
                     GetModuleName(),
                     frame.frameId,
                     routeId);
            first = last;
            continue;
        }
        const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
        if (frame.buffer->SizeBytes() < rawBytes) {
            LOG_WARN("MultiDisplaySink '{}': buffer too small for cascade frame {} on route {}",
                     GetModuleName(),
                     frame.frameId,
                     routeId);
            first = last;
            continue;
        }
        auto pinned = GpuBuffer::Allocate(rawBytes, GetDeviceId(), MemoryType::kPinnedHost);
        if (!pinned || !pinned->IsValid()) {
            LOG_ERROR(
                "MultiDisplaySink '{}': failed to allocate pinned host memory on route {}", GetModuleName(), routeId);
            first = last;
            continue;
        }
        WaitInputReady(frame.readyEvent);
        if (!frame.buffer->CopyToHost(pinned->Data(), rawBytes, &stream)) {
            LOG_ERROR("MultiDisplaySink '{}': failed to download cascade frame {} on route {}",
                      GetModuleName(),
                      frame.frameId,
                      routeId);
            first = last;
            continue;
        }
        Pending work;
        work.routeId = routeId;
        work.attrs.assign(attrs.begin() + static_cast<std::ptrdiff_t>(first),
                          attrs.begin() + static_cast<std::ptrdiff_t>(last));
        work.device = std::move(frame.buffer);
        work.pinned = std::move(pinned);
        work.rawBytes = rawBytes;
        work.width = width;
        work.height = height;
        work.pitchBytes = pitchBytes;
        pending.push_back(std::move(work));
        syncGuard.Activate();
        first = last;
    }
    if (pending.empty()) {
        return;
    }
    if (!stream.Synchronize()) {
        LOG_ERROR("MultiDisplaySink '{}': cascade stream synchronization failed", GetModuleName());
        return;
    }
    syncGuard.Dismiss();
    for (Pending& work : pending) {
        PublishCascadeRoute(work.routeId,
                            work.attrs,
                            static_cast<const std::uint8_t*>(work.pinned->Data()),
                            work.rawBytes,
                            work.width,
                            work.height,
                            work.pitchBytes);
    }
}

void MultiDisplaySink::PublishCascadeRoute(std::uint32_t routeId,
                                           const std::vector<DetectionAttr>& attrs,
                                           const std::uint8_t* raw,
                                           std::size_t rawBytes,
                                           int width,
                                           int height,
                                           std::size_t pitchBytes) {
    if (raw == nullptr || width <= 0 || height <= 0) {
        return;
    }
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 3u;
    const std::size_t dibStride = (rowBytes + 3u) & ~static_cast<std::size_t>(3u);
    if (static_cast<std::size_t>(width) > (std::numeric_limits<std::size_t>::max() - 3u) / 3u ||
        pitchBytes < rowBytes || rawBytes < pitchBytes * static_cast<std::size_t>(height) ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / dibStride) {
        LOG_WARN("MultiDisplaySink '{}': invalid downloaded cascade frame bounds", GetModuleName());
        return;
    }
    DisplayFrame out;
    out.width = width;
    out.height = height;
    if (!attrs.empty()) {
        out.frameId = attrs.front().frameId;
    }
    const std::size_t dstBytes = dibStride * static_cast<std::size_t>(height);
    out.rgb.assign(dstBytes, 0);
    for (int y = 0; y < height; ++y) {
        std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * dibStride,
                    raw + static_cast<std::size_t>(y) * pitchBytes,
                    rowBytes);
    }

    std::vector<Detection> primaries;
    for (std::size_t a = 0; a < attrs.size(); ++a) {
        if (attrs[a].hasPrimary) {
            primaries.push_back(attrs[a].primary);
        }
    }
    const std::vector<int> primaryTrackIds = m_trackers[routeId].Update(primaries);
    std::vector<int> attrTrackIds(attrs.size(), -1);
    std::size_t primaryIndex = 0;
    for (std::size_t a = 0; a < attrs.size(); ++a) {
        if (attrs[a].hasPrimary) {
            attrTrackIds[a] = primaryIndex < primaryTrackIds.size() ? primaryTrackIds[primaryIndex] : -1;
            ++primaryIndex;
        }
    }
    std::vector<OsdRect> osdRects;
    std::vector<OsdLine> osdLines;
    std::vector<OsdText> osdTexts;
    char badge[32];
    std::snprintf(badge, sizeof(badge), "CH %02u", routeId);
    OsdText badgeText;
    badgeText.x = 6;
    badgeText.y = 4;
    badgeText.utf8Text = badge;
    badgeText.textColor = OsdColor{255, 255, 255, 255};
    badgeText.bgColor = OsdColor{20, 20, 20, 180};
    badgeText.drawBg = true;
    osdTexts.push_back(std::move(badgeText));
    AppendCascadeOsd(attrs,
                     attrTrackIds,
                     width,
                     height,
                     0,
                     0,
                     width,
                     height,
                     0,
                     osdRects,
                     osdLines,
                     osdTexts,
                     out.detections,
                     out.trackIds,
                     out.poses,
                     out.poseTrackIds,
                     out.detectionAttrs);
    if (m_osdRenderer.IsInitialized() && !out.rgb.empty()) {
        auto wrapped =
            GpuBuffer::WrapExternal(out.rgb.data(), dstBytes, GetDeviceId(), MemoryType::kPinnedHost, [](void*) {});
        if (wrapped) {
            m_osdRenderer.Render(*wrapped, width, height, dibStride, osdRects, osdLines, osdTexts, GetStream());
        }
    }
    m_slots[routeId]->Publish(std::move(out));
    m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
    m_totalDisplayedFrames.fetch_add(1, std::memory_order_relaxed);
    if (auto ctx = GetContext()) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, 1);
    }
}

void MultiDisplaySink::ProcessComposite(const DetectionBatch& batch, GpuStream& stream) {
    if (!m_cleanCanvas || !m_osdCanvas || !m_pinnedCanvas || !m_osdRenderer.IsInitialized()) {
        LOG_ERROR("MultiDisplaySink '{}': GPU tiling/OSD canvas not initialized", GetModuleName());
        return;
    }

    auto ctx = GetContext();
    const std::size_t routeCount = m_routeCount;
    const bool hasRouteIds = batch.routeIds.size() == batch.items.size();

    const std::uint64_t viewState = m_viewState.load(std::memory_order_acquire);
    int currentPage = UnpackPage(viewState);
    if (currentPage < 0 || currentPage >= m_totalPages) {
        currentPage = 0;
    }
    const int rawFocusedRoute = UnpackFocusedRoute(viewState);
    const bool focusMode = (rawFocusedRoute >= 0 && static_cast<std::size_t>(rawFocusedRoute) < routeCount);
    const int effectiveFocusedRoute = focusMode ? rawFocusedRoute : -1;
    const std::size_t pageStart = static_cast<std::size_t>(currentPage) * m_pageSize;
    const std::size_t pageEnd = std::min(routeCount, pageStart + m_pageSize);

    // Keep every blitted frame's deviceBuffer alive until after stream.Synchronize()
    // so NVDEC/source surfaces are never recycled while GPU kernels are reading them.
    std::vector<std::shared_ptr<GpuBuffer>> inFlightBuffers;
    inFlightBuffers.reserve(batch.items.size());
    // Declared after `inFlightBuffers` so it destroys first, guaranteeing stream.Synchronize()
    // runs before any deviceBuffer is released on early return or exception.
    StreamSyncGuard syncGuard{stream, false};

    const bool layoutChanged = !m_hasRenderedLayout || currentPage != m_lastRenderedPage ||
                               effectiveFocusedRoute != m_lastRenderedFocusedRoute;
    if (layoutChanged) {
        if (!ClearBufferZero(*m_cleanCanvas, stream)) {
            LOG_ERROR("MultiDisplaySink '{}': failed to clear GPU canvas on layout change", GetModuleName());
            return;
        }
        m_hasRenderedLayout = true;
        m_lastRenderedPage = currentPage;
        m_lastRenderedFocusedRoute = effectiveFocusedRoute;
        syncGuard.Activate();
    }

    auto computeLetterboxRect = [](int srcW,
                                   int srcH,
                                   int cellX,
                                   int cellY,
                                   int cellW,
                                   int cellH,
                                   int& dstX,
                                   int& dstY,
                                   int& drawW,
                                   int& drawH) {
        if (srcW <= 0 || srcH <= 0) {
            dstX = cellX;
            dstY = cellY;
            drawW = cellW;
            drawH = cellH;
            return;
        }
        const double scale = std::min(static_cast<double>(cellW) / static_cast<double>(srcW),
                                      static_cast<double>(cellH) / static_cast<double>(srcH));
        drawW = std::max(1, std::min(cellW, static_cast<int>(std::lround(srcW * scale))));
        drawH = std::max(1, std::min(cellH, static_cast<int>(std::lround(srcH * scale))));
        dstX = cellX + (cellW - drawW) / 2;
        dstY = cellY + (cellH - drawH) / 2;
    };

    auto updateRouteTracker = [this](std::uint32_t routeId, const FrameDetections& dets) {
        const std::vector<int> trackIds = m_trackers[routeId].Update(dets.detections);
        auto& cachedModelDets = m_routeModelDetections[routeId];
        auto& cachedTrackIds = m_routeTrackIds[routeId];
        m_routeCascadeAttrs[routeId].clear();
        m_routeCascadeTrackIds[routeId].clear();
        cachedModelDets.clear();
        cachedTrackIds.clear();
        cachedModelDets.reserve(dets.detections.size());
        cachedTrackIds.reserve(dets.detections.size());
        for (std::size_t j = 0; j < dets.detections.size(); ++j) {
            const int trackId = j < trackIds.size() ? trackIds[j] : -1;
            if (trackId < 0) {
                continue;
            }
            cachedModelDets.push_back(dets.detections[j]);
            cachedTrackIds.push_back(trackId);
        }
    };

    std::vector<std::uint32_t> processedRoutes;
    processedRoutes.reserve(batch.items.size());
    std::size_t visibleBlittedCount = 0;

    for (std::size_t i = 0; i < batch.items.size(); ++i) {
        std::uint32_t routeId = 0;
        if (hasRouteIds) {
            routeId = batch.routeIds[i];
        } else if (batch.items.size() == routeCount) {
            routeId = static_cast<std::uint32_t>(i);
        }
        if (routeId >= routeCount) {
            LOG_WARN("MultiDisplaySink '{}': dropping item for unknown route {} ({} routes)",
                     GetModuleName(),
                     routeId,
                     routeCount);
            continue;
        }

        const bool isVisible = focusMode ? (static_cast<int>(routeId) == effectiveFocusedRoute)
                                         : (routeId >= pageStart && routeId < pageEnd);

        if (!isVisible) {
            // Invisible route: zero ResizeBlitBgr24. Record source dimensions from
            // FrameRef (if present) and keep tracker + model-space detection cache
            // up to date without copying pixels.
            if (batch.items[i].frameRef && batch.items[i].frameRef->width > 0 && batch.items[i].frameRef->height > 0) {
                m_routeSrcWidth[routeId] = batch.items[i].frameRef->width;
                m_routeSrcHeight[routeId] = batch.items[i].frameRef->height;
            }
            updateRouteTracker(routeId, batch.items[i]);
            processedRoutes.push_back(routeId);
            continue;
        }

        const FrameRef& ref = batch.items[i].frameRef;
        if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
            }
            if (!m_missingFrameReported[routeId]) {
                m_missingFrameReported[routeId] = true;
                LOG_WARN("MultiDisplaySink '{}': missing or invalid FrameRef for frame {} on route {}",
                         GetModuleName(),
                         batch.items[i].frameId,
                         routeId);
            }
            continue;
        }
        GpuFrame frame;
        frame.buffer = ref->buffer;
        frame.readyEvent = ref->readyEvent;
        frame.stamp = ref->stamp;
        frame.frameRef = ref;
        frame.frameId = ref->stamp.key.frameIndex;
        frame.ptsUs = ref->stamp.ptsUs;
        frame.streamId = ref->stamp.key.sourceId;
        frame.width = ref->width;
        frame.height = ref->height;
        frame.pitch = ref->pitch;
        frame.format = ref->format;
        if (frame.pitch < 0) {
            LOG_WARN("MultiDisplaySink '{}': negative pitch={} for frame {} on route {}",
                     GetModuleName(),
                     frame.pitch,
                     frame.frameId,
                     routeId);
            continue;
        }

        const int width = frame.width;
        const int height = frame.height;
        const std::size_t minRowBytes = static_cast<std::size_t>(width) * 3u;
        const std::size_t pitchBytes = frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
        if (pitchBytes < minRowBytes ||
            static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes) {
            LOG_WARN("MultiDisplaySink '{}': invalid geometry {}x{} pitch={} for frame {} on route {}",
                     GetModuleName(),
                     width,
                     height,
                     frame.pitch,
                     frame.frameId,
                     routeId);
            continue;
        }
        const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
        if (frame.buffer->SizeBytes() < rawBytes) {
            LOG_WARN("MultiDisplaySink '{}': buffer size {} smaller than required {} for frame {} on route {}",
                     GetModuleName(),
                     frame.buffer->SizeBytes(),
                     rawBytes,
                     frame.frameId,
                     routeId);
            continue;
        }

        m_routeSrcWidth[routeId] = width;
        m_routeSrcHeight[routeId] = height;

        WaitInputReady(frame.readyEvent);

        int cellX = 0;
        int cellY = 0;
        int cellW = m_canvasWidth;
        int cellH = m_canvasHeight;
        if (!focusMode) {
            const std::size_t slot = static_cast<std::size_t>(routeId) - pageStart;
            const int col = static_cast<int>(slot) % m_gridCols;
            const int row = static_cast<int>(slot) / m_gridCols;
            cellX = col * m_tileWidth;
            cellY = row * m_tileHeight;
            cellW = m_tileWidth;
            cellH = m_tileHeight;
        }
        int dstX = cellX;
        int dstY = cellY;
        int drawW = cellW;
        int drawH = cellH;
        computeLetterboxRect(width, height, cellX, cellY, cellW, cellH, dstX, dstY, drawW, drawH);

        if (!ResizeBlitBgr24(*frame.buffer,
                             width,
                             height,
                             pitchBytes,
                             *m_cleanCanvas,
                             m_canvasWidth,
                             m_canvasHeight,
                             m_canvasPitch,
                             dstX,
                             dstY,
                             drawW,
                             drawH,
                             stream)) {
            LOG_ERROR("MultiDisplaySink '{}': ResizeBlitBgr24 failed for frame {} on route {}",
                      GetModuleName(),
                      frame.frameId,
                      routeId);
            continue;
        }

        inFlightBuffers.push_back(std::move(frame.buffer));
        syncGuard.Activate();
        ++visibleBlittedCount;

        updateRouteTracker(routeId, batch.items[i]);
        processedRoutes.push_back(routeId);
    }

    if (processedRoutes.empty() && !layoutChanged) {
        return;
    }

    // If no visible route updated and the layout did not change, skip the GPU
    // OSD pass and 6.2 MB D2H copy while still accounting for all processed routes.
    if (visibleBlittedCount == 0 && !layoutChanged) {
        for (std::uint32_t routeId : processedRoutes) {
            m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
            m_totalDisplayedFrames.fetch_add(1, std::memory_order_relaxed);
        }
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal,
                                               static_cast<std::uint64_t>(processedRoutes.size()));
        }
        return;
    }

    // Build GPU OSD command lists for the currently visible layout (either the
    // single focused route or the current page's [pageStart, pageEnd) grid).
    std::vector<OsdRect> osdRects;
    std::vector<OsdLine> osdLines;
    std::vector<OsdText> osdTexts;
    std::vector<Detection> visibleDets;
    std::vector<int> visibleTrackIds;
    std::vector<PoseDetection> visiblePoses;
    std::vector<int> visiblePoseTrackIds;
    std::vector<DetectionAttr> visibleAttrs;

    auto appendMappedRouteDetections = [&](std::size_t r, int cellX, int cellY, int cellW, int cellH) {
        const auto& modelDets = m_routeModelDetections[r];
        const auto& trackIds = m_routeTrackIds[r];
        int dstX = cellX;
        int dstY = cellY;
        int drawW = cellW;
        int drawH = cellH;
        computeLetterboxRect(
            m_routeSrcWidth[r], m_routeSrcHeight[r], cellX, cellY, cellW, cellH, dstX, dstY, drawW, drawH);
        if (!m_routeCascadeAttrs[r].empty()) {
            AppendCascadeOsd(m_routeCascadeAttrs[r],
                             m_routeCascadeTrackIds[r],
                             m_cascadeSrcWidth[r],
                             m_cascadeSrcHeight[r],
                             dstX,
                             dstY,
                             drawW,
                             drawH,
                             cellY,
                             osdRects,
                             osdLines,
                             osdTexts,
                             visibleDets,
                             visibleTrackIds,
                             visiblePoses,
                             visiblePoseTrackIds,
                             visibleAttrs);
            return;
        }
        if (modelDets.empty()) {
            return;
        }
        const double scaleX = static_cast<double>(drawW) / static_cast<double>(m_modelWidth);
        const double scaleY = static_cast<double>(drawH) / static_cast<double>(m_modelHeight);

        for (std::size_t j = 0; j < modelDets.size(); ++j) {
            Detection mapped = modelDets[j];
            mapped.box.x1 = static_cast<float>(dstX + mapped.box.x1 * scaleX);
            mapped.box.y1 = static_cast<float>(dstY + mapped.box.y1 * scaleY);
            mapped.box.x2 = static_cast<float>(dstX + mapped.box.x2 * scaleX);
            mapped.box.y2 = static_cast<float>(dstY + mapped.box.y2 * scaleY);

            const int trackId = j < trackIds.size() ? trackIds[j] : -1;
            const std::size_t prevTextCount = osdTexts.size();
            AppendDetectionOsd(mapped, trackId, osdRects, osdTexts);
            if (osdTexts.size() > prevTextCount && osdTexts.back().y < cellY) {
                osdTexts.back().y = cellY;
            }
            visibleDets.push_back(mapped);
            visibleTrackIds.push_back(trackId);
        }
    };

    if (focusMode) {
        const std::size_t r = static_cast<std::size_t>(effectiveFocusedRoute);
        char badge[48];
        std::snprintf(badge, sizeof(badge), "CH %02d [FOCUS]", effectiveFocusedRoute);
        OsdText badgeText;
        badgeText.x = 6;
        badgeText.y = 4;
        badgeText.utf8Text = badge;
        badgeText.textColor = OsdColor{255, 255, 255, 255};
        badgeText.bgColor = OsdColor{20, 20, 20, 180};
        badgeText.drawBg = true;
        osdTexts.push_back(std::move(badgeText));

        appendMappedRouteDetections(r, 0, 0, m_canvasWidth, m_canvasHeight);
    } else {
        const OsdColor gridColor{64, 64, 64, 220};
        osdLines.reserve(static_cast<std::size_t>(std::max(0, m_gridCols - 1) + std::max(0, m_gridRows - 1)));
        for (int c = 1; c < m_gridCols; ++c) {
            OsdLine line;
            line.x1 = c * m_tileWidth;
            line.y1 = 0;
            line.x2 = c * m_tileWidth;
            line.y2 = m_canvasHeight - 1;
            line.thickness = 1;
            line.color = gridColor;
            osdLines.push_back(line);
        }
        for (int r = 1; r < m_gridRows; ++r) {
            OsdLine line;
            line.x1 = 0;
            line.y1 = r * m_tileHeight;
            line.x2 = m_canvasWidth - 1;
            line.y2 = r * m_tileHeight;
            line.thickness = 1;
            line.color = gridColor;
            osdLines.push_back(line);
        }

        for (std::size_t r = pageStart; r < pageEnd; ++r) {
            const std::size_t slot = r - pageStart;
            const int col = static_cast<int>(slot) % m_gridCols;
            const int row = static_cast<int>(slot) / m_gridCols;
            const int cellX = col * m_tileWidth;
            const int cellY = row * m_tileHeight;

            char badge[32];
            std::snprintf(badge, sizeof(badge), "CH %02zu", r);
            OsdText badgeText;
            badgeText.x = cellX + 6;
            badgeText.y = cellY + 4;
            badgeText.utf8Text = badge;
            badgeText.textColor = OsdColor{255, 255, 255, 255};
            badgeText.bgColor = OsdColor{20, 20, 20, 180};
            badgeText.drawBg = true;
            osdTexts.push_back(std::move(badgeText));

            appendMappedRouteDetections(r, cellX, cellY, m_tileWidth, m_tileHeight);
        }
    }

    // Dual-canvas anti-ghosting: copy the clean video canvas into the OSD output
    // canvas, render all OSD primitives on GPU, then perform a single async D2H
    // copy and a single stream synchronization.
    if (!m_osdCanvas->CopyFrom(*m_cleanCanvas, &stream)) {
        LOG_ERROR("MultiDisplaySink '{}': failed to copy clean canvas to OSD canvas", GetModuleName());
        return;
    }
    if (!m_osdRenderer.Render(
            *m_osdCanvas, m_canvasWidth, m_canvasHeight, m_canvasPitch, osdRects, osdLines, osdTexts, stream)) {
        LOG_ERROR("MultiDisplaySink '{}': GpuOsdRenderer::Render failed on composite canvas", GetModuleName());
        return;
    }
    if (!m_osdCanvas->CopyToHost(m_pinnedCanvas->Data(), m_canvasBytes, &stream)) {
        LOG_ERROR("MultiDisplaySink '{}': failed to download composite OSD canvas ({} bytes)",
                  GetModuleName(),
                  m_canvasBytes);
        return;
    }
    const bool synced = stream.Synchronize();
    syncGuard.Dismiss();
    if (!synced) {
        LOG_ERROR("MultiDisplaySink '{}': stream synchronization failed for composite canvas", GetModuleName());
        return;
    }

    for (std::uint32_t routeId : processedRoutes) {
        m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
        m_totalDisplayedFrames.fetch_add(1, std::memory_order_relaxed);
    }

    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, static_cast<std::uint64_t>(processedRoutes.size()));
    }

    DisplayFrame out;
    out.frameId = ++m_compositeFrameId;
    out.width = m_canvasWidth;
    out.height = m_canvasHeight;
    out.rgb.resize(m_canvasBytes);
    std::memcpy(out.rgb.data(), m_pinnedCanvas->Data(), m_canvasBytes);
    out.detections = std::move(visibleDets);
    out.trackIds = std::move(visibleTrackIds);
    out.poses = std::move(visiblePoses);
    out.poseTrackIds = std::move(visiblePoseTrackIds);
    out.detectionAttrs = std::move(visibleAttrs);

    m_compositeSlot->Publish(std::move(out));
}

void MultiDisplaySink::ProcessPerRoute(const DetectionBatch& batch, GpuStream& stream) {
    auto ctx = GetContext();

    // `routeIds` is parallel to `items`; a single-route producer leaves it empty.
    const bool hasRouteIds = batch.routeIds.size() == batch.items.size();

    // Phase 1: resolve routes, take frames, and enqueue every download on the
    // module stream into pinned host memory. Keeping `deviceBuffer` alive until
    // after Synchronize() prevents the source surface from being recycled while
    // the async D2H DMA is still reading it.
    struct PendingRoute {
        std::uint32_t routeId = 0;
        const FrameDetections* detections = nullptr;
        std::shared_ptr<GpuBuffer> deviceBuffer;
        std::shared_ptr<GpuBuffer> pinnedBuffer;
        std::size_t rawBytes = 0;
        int width = 0;
        int height = 0;
        std::size_t pitchBytes = 0;
    };
    std::vector<PendingRoute> pending;
    pending.reserve(batch.items.size());
    // Declared after `pending` so it destroys first, guaranteeing stream.Synchronize()
    // runs before any `work.deviceBuffer` or `work.pinnedBuffer` is released on early
    // return or exception.
    StreamSyncGuard syncGuard{stream, false};
    std::vector<bool> routeUsedInBatch(m_slots.size(), false);

    for (std::size_t i = 0; i < batch.items.size(); ++i) {
        std::uint32_t routeId = 0;
        if (hasRouteIds) {
            routeId = batch.routeIds[i];
        } else if (batch.items.size() == m_slots.size()) {
            routeId = static_cast<std::uint32_t>(i);
        }
        if (routeId >= m_slots.size()) {
            LOG_WARN("MultiDisplaySink '{}': dropping item for unknown route {} ({} routes)",
                     GetModuleName(),
                     routeId,
                     m_slots.size());
            continue;
        }

        const FrameRef& ref = batch.items[i].frameRef;
        if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
            }
            if (!m_missingFrameReported[routeId]) {
                m_missingFrameReported[routeId] = true;
                LOG_WARN("MultiDisplaySink '{}': missing or invalid FrameRef for frame {} on route {}",
                         GetModuleName(),
                         batch.items[i].frameId,
                         routeId);
            }
            continue;
        }
        GpuFrame frame;
        frame.buffer = ref->buffer;
        frame.readyEvent = ref->readyEvent;
        frame.stamp = ref->stamp;
        frame.frameRef = ref;
        frame.frameId = ref->stamp.key.frameIndex;
        frame.ptsUs = ref->stamp.ptsUs;
        frame.streamId = ref->stamp.key.sourceId;
        frame.width = ref->width;
        frame.height = ref->height;
        frame.pitch = ref->pitch;
        frame.format = ref->format;
        if (frame.pitch < 0) {
            LOG_WARN("MultiDisplaySink '{}': negative pitch={} for frame {} on route {}",
                     GetModuleName(),
                     frame.pitch,
                     frame.frameId,
                     routeId);
            continue;
        }

        const int width = frame.width;
        const int height = frame.height;
        const std::size_t minRowBytes = static_cast<std::size_t>(width) * 3u;
        const std::size_t pitchBytes = frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
        if (pitchBytes < minRowBytes ||
            static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes) {
            LOG_WARN("MultiDisplaySink '{}': invalid geometry {}x{} pitch={} for frame {} on route {}",
                     GetModuleName(),
                     width,
                     height,
                     frame.pitch,
                     frame.frameId,
                     routeId);
            continue;
        }
        const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
        if (frame.buffer->SizeBytes() < rawBytes) {
            LOG_WARN("MultiDisplaySink '{}': buffer size {} smaller than required {} for frame {} on route {}",
                     GetModuleName(),
                     frame.buffer->SizeBytes(),
                     rawBytes,
                     frame.frameId,
                     routeId);
            continue;
        }

        std::shared_ptr<GpuBuffer> pinned;
        if (!routeUsedInBatch[routeId]) {
            auto& slotPinned = m_pinnedBuffers[routeId];
            if (!slotPinned || slotPinned->SizeBytes() < rawBytes) {
                slotPinned = GpuBuffer::Allocate(rawBytes, GetDeviceId(), MemoryType::kPinnedHost);
            }
            pinned = slotPinned;
            routeUsedInBatch[routeId] = true;
        } else {
            pinned = GpuBuffer::Allocate(rawBytes, GetDeviceId(), MemoryType::kPinnedHost);
        }
        if (!pinned || !pinned->IsValid()) {
            LOG_ERROR("MultiDisplaySink '{}': failed to allocate {} bytes of pinned host memory on route {}",
                      GetModuleName(),
                      rawBytes,
                      routeId);
            continue;
        }

        WaitInputReady(frame.readyEvent);

        if (!frame.buffer->CopyToHost(pinned->Data(), rawBytes, &stream)) {
            LOG_ERROR("MultiDisplaySink '{}': failed to download frame {} on route {}",
                      GetModuleName(),
                      frame.frameId,
                      routeId);
            continue;
        }

        PendingRoute work;
        work.routeId = routeId;
        work.detections = &batch.items[i];
        work.deviceBuffer = std::move(frame.buffer);
        work.pinnedBuffer = std::move(pinned);
        work.rawBytes = rawBytes;
        work.width = width;
        work.height = height;
        work.pitchBytes = pitchBytes;
        pending.push_back(std::move(work));
        syncGuard.Activate();
    }

    if (pending.empty()) {
        return;
    }
    const bool synced = stream.Synchronize();
    syncGuard.Dismiss();
    if (!synced) {
        LOG_ERROR(
            "MultiDisplaySink '{}': stream synchronization failed for {} routes", GetModuleName(), pending.size());
        return;
    }

    // Phase 2: strip pitch, track, map boxes, publish.
    for (PendingRoute& work : pending) {
        PublishRoute(work.routeId,
                     *work.detections,
                     static_cast<const std::uint8_t*>(work.pinnedBuffer->Data()),
                     work.rawBytes,
                     work.width,
                     work.height,
                     work.pitchBytes);
    }
}

void MultiDisplaySink::PublishRoute(std::uint32_t routeId,
                                    const FrameDetections& detections,
                                    const std::uint8_t* raw,
                                    std::size_t rawBytes,
                                    int width,
                                    int height,
                                    std::size_t pitchBytes) {
    if (raw == nullptr || width <= 0 || height <= 0) {
        return;
    }
    if (static_cast<std::size_t>(width) > (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
        LOG_WARN("MultiDisplaySink '{}': width {} overflows DIB stride", GetModuleName(), width);
        return;
    }
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 3u;
    const std::size_t dibStride = (rowBytes + 3u) & ~static_cast<std::size_t>(3u);
    if (pitchBytes < rowBytes ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / dibStride ||
        rawBytes < pitchBytes * static_cast<std::size_t>(height)) {
        LOG_WARN("MultiDisplaySink '{}': invalid downloaded frame bounds {}x{} pitch={} rawBytes={}",
                 GetModuleName(),
                 width,
                 height,
                 pitchBytes,
                 rawBytes);
        return;
    }

    DisplayFrame out;
    out.frameId = detections.frameId;
    out.width = width;
    out.height = height;
    const std::size_t dstBytes = dibStride * static_cast<std::size_t>(height);
    out.rgb.assign(dstBytes, 0);
    if (pitchBytes == dibStride && dibStride == rowBytes) {
        std::memcpy(out.rgb.data(), raw, dstBytes);
    } else {
        for (int y = 0; y < height; ++y) {
            std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * dibStride,
                        raw + static_cast<std::size_t>(y) * pitchBytes,
                        rowBytes);
        }
    }

    const std::vector<int> trackIds = m_trackers[routeId].Update(detections.detections);

    const double scaleX = static_cast<double>(width) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(height) / static_cast<double>(m_modelHeight);
    out.detections.reserve(detections.detections.size());
    out.trackIds.reserve(detections.detections.size());

    std::vector<OsdRect> osdRects;
    std::vector<OsdLine> osdLines;
    std::vector<OsdText> osdTexts;
    osdRects.reserve(detections.detections.size());
    osdTexts.reserve(detections.detections.size() + 1u);

    char badge[32];
    std::snprintf(badge, sizeof(badge), "CH %02u", routeId);
    OsdText badgeText;
    badgeText.x = 6;
    badgeText.y = 4;
    badgeText.utf8Text = badge;
    badgeText.textColor = OsdColor{255, 255, 255, 255};
    badgeText.bgColor = OsdColor{20, 20, 20, 180};
    badgeText.drawBg = true;
    osdTexts.push_back(std::move(badgeText));

    for (std::size_t i = 0; i < detections.detections.size(); ++i) {
        const int trackId = i < trackIds.size() ? trackIds[i] : -1;
        if (trackId < 0) {
            continue;
        }
        Detection detection = detections.detections[i];
        detection.box.x1 = static_cast<float>(detection.box.x1 * scaleX);
        detection.box.y1 = static_cast<float>(detection.box.y1 * scaleY);
        detection.box.x2 = static_cast<float>(detection.box.x2 * scaleX);
        detection.box.y2 = static_cast<float>(detection.box.y2 * scaleY);
        AppendDetectionOsd(detection, trackId, osdRects, osdTexts);
        out.detections.push_back(detection);
        out.trackIds.push_back(trackId);
    }

    if (m_osdRenderer.IsInitialized() && !out.rgb.empty()) {
        auto wrapped =
            GpuBuffer::WrapExternal(out.rgb.data(), dstBytes, GetDeviceId(), MemoryType::kPinnedHost, [](void*) {});
        if (wrapped) {
            m_osdRenderer.Render(*wrapped, width, height, dibStride, osdRects, osdLines, osdTexts, GetStream());
        }
    }

    m_slots[routeId]->Publish(std::move(out));
    m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
    m_totalDisplayedFrames.fetch_add(1, std::memory_order_relaxed);

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, 1);
    }
}

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

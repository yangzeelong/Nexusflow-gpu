#include "MultiDisplaySink.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/core/GpuImageOps.hpp>

#include <algorithm>
#include <cmath>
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

}  // namespace

MultiDisplaySink::MultiDisplaySink(std::string name,
                                   std::vector<std::shared_ptr<FrameSlot>> slots,
                                   std::vector<std::shared_ptr<FrameCache>> caches,
                                   int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_slots(std::move(slots)),
      m_caches(std::move(caches)),
      m_pinnedBuffers(m_caches.size()),
      m_trackers(m_caches.size()),
      m_missingFrameReported(m_caches.size(), false),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal"),
      m_metricCacheMissTotal(GetModuleName() + ".cacheMissTotal") {
    InitCounters(m_caches.size());
}

MultiDisplaySink::MultiDisplaySink(std::string name,
                                   std::shared_ptr<FrameSlot> compositeSlot,
                                   std::vector<std::shared_ptr<FrameCache>> caches,
                                   int gridCols,
                                   int gridRows,
                                   int tileWidth,
                                   int tileHeight,
                                   int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_compositeSlot(std::move(compositeSlot)),
      m_caches(std::move(caches)),
      m_trackers(m_caches.size()),
      m_missingFrameReported(m_caches.size(), false),
      m_gridCols(gridCols),
      m_gridRows(gridRows),
      m_tileWidth(tileWidth),
      m_tileHeight(tileHeight),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal"),
      m_metricCacheMissTotal(GetModuleName() + ".cacheMissTotal") {
    InitCounters(m_caches.size());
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

ErrorCode MultiDisplaySink::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }
    m_modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    m_modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);
    if (m_modelWidth <= 0 || m_modelHeight <= 0) {
        LOG_ERROR("MultiDisplaySink '{}': invalid model size {}x{}",
                  GetModuleName(), m_modelWidth, m_modelHeight);
        return ErrorCode::FAILURE;
    }

    if (m_compositeSlot) {
        m_gridCols = config.GetValueOrDefault<int>("gridCols", m_gridCols);
        m_gridRows = config.GetValueOrDefault<int>("gridRows", m_gridRows);
        m_tileWidth = config.GetValueOrDefault<int>("tileWidth", m_tileWidth);
        m_tileHeight = config.GetValueOrDefault<int>("tileHeight", m_tileHeight);

        if (m_caches.empty()) {
            LOG_ERROR("MultiDisplaySink '{}': no FrameCache configured", GetModuleName());
            return ErrorCode::FAILURE;
        }
        if (m_gridCols <= 0 || m_gridRows <= 0 || m_tileWidth <= 0 || m_tileHeight <= 0) {
            LOG_ERROR("MultiDisplaySink '{}': invalid tiling grid {}x{} tile {}x{}",
                      GetModuleName(), m_gridCols, m_gridRows, m_tileWidth, m_tileHeight);
            return ErrorCode::FAILURE;
        }
        const std::size_t gridCells =
            static_cast<std::size_t>(m_gridCols) * static_cast<std::size_t>(m_gridRows);
        if (gridCells < m_caches.size()) {
            LOG_ERROR("MultiDisplaySink '{}': grid {}x{} ({} cells) smaller than {} routes",
                      GetModuleName(), m_gridCols, m_gridRows, gridCells, m_caches.size());
            return ErrorCode::FAILURE;
        }
        if (m_tileWidth > std::numeric_limits<int>::max() / m_gridCols ||
            m_tileHeight > std::numeric_limits<int>::max() / m_gridRows) {
            LOG_ERROR("MultiDisplaySink '{}': canvas dimensions overflow int", GetModuleName());
            return ErrorCode::FAILURE;
        }
        m_canvasWidth = m_gridCols * m_tileWidth;
        m_canvasHeight = m_gridRows * m_tileHeight;
        if (static_cast<std::size_t>(m_canvasWidth) >
            (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
            LOG_ERROR("MultiDisplaySink '{}': canvas pitch overflow", GetModuleName());
            return ErrorCode::FAILURE;
        }
        // Win32 24bpp BI_RGB DIB scanlines must be 4-byte aligned.
        m_canvasPitch = ((static_cast<std::size_t>(m_canvasWidth) * 3u) + 3u) &
                        ~static_cast<std::size_t>(3u);
        if (static_cast<std::size_t>(m_canvasHeight) >
            std::numeric_limits<std::size_t>::max() / m_canvasPitch) {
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
    if (m_caches.size() != m_slots.size()) {
        LOG_ERROR("MultiDisplaySink '{}': {} FrameSlots but {} FrameCaches",
                  GetModuleName(), m_slots.size(), m_caches.size());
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

    if (m_compositeSlot) {
        m_gpuCanvas = GpuBuffer::Allocate(m_canvasBytes, GetDeviceId(), MemoryType::kDevice);
        m_pinnedCanvas = GpuBuffer::Allocate(m_canvasBytes, GetDeviceId(), MemoryType::kPinnedHost);
        if (!m_gpuCanvas || !m_gpuCanvas->IsValid() || !m_pinnedCanvas || !m_pinnedCanvas->IsValid()) {
            LOG_ERROR("MultiDisplaySink '{}': failed to allocate {}x{} GPU/pinned tiling canvas ({} bytes)",
                      GetModuleName(), m_canvasWidth, m_canvasHeight, m_canvasBytes);
            m_gpuCanvas.reset();
            m_pinnedCanvas.reset();
            return ErrorCode::FAILURE;
        }
        if (!ClearBufferZero(*m_gpuCanvas, GetStream()) || !GetStream().Synchronize()) {
            LOG_ERROR("MultiDisplaySink '{}': failed to clear GPU tiling canvas", GetModuleName());
            m_gpuCanvas.reset();
            m_pinnedCanvas.reset();
            return ErrorCode::FAILURE;
        }
        m_routeDetections.assign(m_caches.size(), std::vector<Detection>());
        m_routeTrackIds.assign(m_caches.size(), std::vector<int>());
        LOG_INFO("MultiDisplaySink '{}': initialized GPU tiling canvas {}x{} ({}x{} grid, tile {}x{})",
                 GetModuleName(), m_canvasWidth, m_canvasHeight,
                 m_gridCols, m_gridRows, m_tileWidth, m_tileHeight);
    }
    return ErrorCode::SUCCESS;
}

ErrorCode MultiDisplaySink::OnGpuDeInit() {
    // GpuModuleBase::DeInit() has already synchronized the module stream before
    // invoking OnGpuDeInit(), so all device/pinned buffers are guaranteed idle.
    for (auto& pinned : m_pinnedBuffers) {
        pinned.reset();
    }
    m_gpuCanvas.reset();
    m_pinnedCanvas.reset();
    m_routeDetections.clear();
    m_routeTrackIds.clear();
    return ErrorCode::SUCCESS;
}

void MultiDisplaySink::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    const auto* batch = inputMessage.BorrowPtr<DetectionBatch>();
    if (batch == nullptr) {
        LOG_WARN("MultiDisplaySink '{}': expected DetectionBatch, got {}",
                 GetModuleName(), inputMessage.ToString());
        return;
    }

    if (m_compositeSlot) {
        ProcessComposite(*batch, stream);
    } else {
        ProcessPerRoute(*batch, stream);
    }
}

void MultiDisplaySink::ProcessComposite(const DetectionBatch& batch, GpuStream& stream) {
    if (!m_gpuCanvas || !m_pinnedCanvas) {
        LOG_ERROR("MultiDisplaySink '{}': GPU tiling canvas not initialized", GetModuleName());
        return;
    }

    auto ctx = GetContext();
    const std::size_t routeCount = m_caches.size();
    const bool hasRouteIds = batch.routeIds.size() == batch.items.size();

    // Keep every blitted frame's deviceBuffer alive until after stream.Synchronize()
    // so NVDEC/source surfaces are never recycled while GPU kernels are reading them.
    struct BlitItem {
        std::uint32_t routeId = 0;
        const FrameDetections* detections = nullptr;
        std::shared_ptr<GpuBuffer> deviceBuffer;
        int dstX = 0;
        int dstY = 0;
        int drawW = 0;
        int drawH = 0;
    };
    std::vector<BlitItem> blitted;
    blitted.reserve(batch.items.size());
    // Declared after `blitted` so it destroys first, guaranteeing stream.Synchronize()
    // runs before any `item.deviceBuffer` is released on early return or exception.
    StreamSyncGuard syncGuard{stream, false};

    for (std::size_t i = 0; i < batch.items.size(); ++i) {
        std::uint32_t routeId = 0;
        if (hasRouteIds) {
            routeId = batch.routeIds[i];
        } else if (batch.items.size() == routeCount) {
            routeId = static_cast<std::uint32_t>(i);
        }
        if (routeId >= routeCount) {
            LOG_WARN("MultiDisplaySink '{}': dropping item for unknown route {} ({} routes)",
                     GetModuleName(), routeId, routeCount);
            continue;
        }

        GpuFrame frame;
        if (!m_caches[routeId]->Take(batch.items[i].frameId, frame)) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
            }
            if (!m_missingFrameReported[routeId]) {
                m_missingFrameReported[routeId] = true;
                LOG_WARN("MultiDisplaySink '{}': frame {} is not in route {}'s cache; check that the "
                         "batch stage preserves per-route frame ids",
                         GetModuleName(), batch.items[i].frameId, routeId);
            }
            continue;
        }
        if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
            LOG_WARN("MultiDisplaySink '{}': invalid frame {} on route {}",
                     GetModuleName(), batch.items[i].frameId, routeId);
            continue;
        }
        if (frame.pitch < 0) {
            LOG_WARN("MultiDisplaySink '{}': negative pitch={} for frame {} on route {}",
                     GetModuleName(), frame.pitch, frame.frameId, routeId);
            continue;
        }

        const int width = frame.width;
        const int height = frame.height;
        const std::size_t minRowBytes = static_cast<std::size_t>(width) * 3u;
        const std::size_t pitchBytes =
            frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
        if (pitchBytes < minRowBytes ||
            static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes) {
            LOG_WARN("MultiDisplaySink '{}': invalid geometry {}x{} pitch={} for frame {} on route {}",
                     GetModuleName(), width, height, frame.pitch, frame.frameId, routeId);
            continue;
        }
        const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
        if (frame.buffer->SizeBytes() < rawBytes) {
            LOG_WARN("MultiDisplaySink '{}': buffer size {} smaller than required {} for frame {} on route {}",
                     GetModuleName(), frame.buffer->SizeBytes(), rawBytes, frame.frameId, routeId);
            continue;
        }

        WaitInputReady(frame.readyEvent);

        const int col = static_cast<int>(routeId) % m_gridCols;
        const int row = static_cast<int>(routeId) / m_gridCols;
        const int cellX = col * m_tileWidth;
        const int cellY = row * m_tileHeight;

        const double scale = std::min(static_cast<double>(m_tileWidth) / static_cast<double>(width),
                                      static_cast<double>(m_tileHeight) / static_cast<double>(height));
        const int drawW =
            std::max(1, std::min(m_tileWidth, static_cast<int>(std::lround(width * scale))));
        const int drawH =
            std::max(1, std::min(m_tileHeight, static_cast<int>(std::lround(height * scale))));
        const int dstX = cellX + (m_tileWidth - drawW) / 2;
        const int dstY = cellY + (m_tileHeight - drawH) / 2;

        if (!ResizeBlitBgr24(*frame.buffer,
                             width,
                             height,
                             pitchBytes,
                             *m_gpuCanvas,
                             m_canvasWidth,
                             m_canvasHeight,
                             m_canvasPitch,
                             dstX,
                             dstY,
                             drawW,
                             drawH,
                             stream)) {
            LOG_ERROR("MultiDisplaySink '{}': ResizeBlitBgr24 failed for frame {} on route {}",
                      GetModuleName(), frame.frameId, routeId);
            continue;
        }

        BlitItem item;
        item.routeId = routeId;
        item.detections = &batch.items[i];
        item.deviceBuffer = std::move(frame.buffer);
        item.dstX = dstX;
        item.dstY = dstY;
        item.drawW = drawW;
        item.drawH = drawH;
        blitted.push_back(std::move(item));
        syncGuard.Activate();
    }

    if (blitted.empty()) {
        return;
    }

    // Single async D2H transfer + single stream synchronization for the entire grid.
    if (!m_gpuCanvas->CopyToHost(m_pinnedCanvas->Data(), m_canvasBytes, &stream)) {
        LOG_ERROR("MultiDisplaySink '{}': failed to download composite canvas ({} bytes)",
                  GetModuleName(), m_canvasBytes);
        return;
    }
    const bool synced = stream.Synchronize();
    syncGuard.Dismiss();
    if (!synced) {
        LOG_ERROR("MultiDisplaySink '{}': stream synchronization failed for composite canvas",
                  GetModuleName());
        return;
    }

    // Update trackers and cached canvas-space detection overlays for updated routes.
    for (const BlitItem& item : blitted) {
        const std::uint32_t routeId = item.routeId;
        const FrameDetections& dets = *item.detections;
        const std::vector<int> trackIds = m_trackers[routeId].Update(dets.detections);

        const double scaleX = static_cast<double>(item.drawW) / static_cast<double>(m_modelWidth);
        const double scaleY = static_cast<double>(item.drawH) / static_cast<double>(m_modelHeight);

        auto& cachedDets = m_routeDetections[routeId];
        auto& cachedTrackIds = m_routeTrackIds[routeId];
        cachedDets.clear();
        cachedTrackIds.clear();
        cachedDets.reserve(dets.detections.size());
        cachedTrackIds.reserve(dets.detections.size());
        for (std::size_t j = 0; j < dets.detections.size(); ++j) {
            const int trackId = j < trackIds.size() ? trackIds[j] : -1;
            if (trackId < 0) {
                continue;
            }
            Detection detection = dets.detections[j];
            detection.box.x1 = static_cast<float>(item.dstX + detection.box.x1 * scaleX);
            detection.box.y1 = static_cast<float>(item.dstY + detection.box.y1 * scaleY);
            detection.box.x2 = static_cast<float>(item.dstX + detection.box.x2 * scaleX);
            detection.box.y2 = static_cast<float>(item.dstY + detection.box.y2 * scaleY);
            cachedDets.push_back(detection);
            cachedTrackIds.push_back(trackId);
        }

        m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
        m_totalDisplayedFrames.fetch_add(1, std::memory_order_relaxed);
    }

    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal,
                                           static_cast<std::uint64_t>(blitted.size()));
    }

    DisplayFrame out;
    out.frameId = ++m_compositeFrameId;
    out.width = m_canvasWidth;
    out.height = m_canvasHeight;
    out.rgb.resize(m_canvasBytes);
    std::memcpy(out.rgb.data(), m_pinnedCanvas->Data(), m_canvasBytes);

    std::size_t totalBoxes = 0;
    for (std::size_t r = 0; r < routeCount; ++r) {
        totalBoxes += m_routeDetections[r].size();
    }
    out.detections.reserve(totalBoxes);
    out.trackIds.reserve(totalBoxes);
    for (std::size_t r = 0; r < routeCount; ++r) {
        out.detections.insert(out.detections.end(),
                              m_routeDetections[r].begin(),
                              m_routeDetections[r].end());
        out.trackIds.insert(out.trackIds.end(),
                            m_routeTrackIds[r].begin(),
                            m_routeTrackIds[r].end());
    }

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
                     GetModuleName(), routeId, m_slots.size());
            continue;
        }

        GpuFrame frame;
        if (!m_caches[routeId]->Take(batch.items[i].frameId, frame)) {
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
            }
            if (!m_missingFrameReported[routeId]) {
                m_missingFrameReported[routeId] = true;
                LOG_WARN("MultiDisplaySink '{}': frame {} is not in route {}'s cache; check that the "
                         "batch stage preserves per-route frame ids",
                         GetModuleName(), batch.items[i].frameId, routeId);
            }
            continue;
        }
        if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
            LOG_WARN("MultiDisplaySink '{}': invalid frame {} on route {}",
                     GetModuleName(), batch.items[i].frameId, routeId);
            continue;
        }
        if (frame.pitch < 0) {
            LOG_WARN("MultiDisplaySink '{}': negative pitch={} for frame {} on route {}",
                     GetModuleName(), frame.pitch, frame.frameId, routeId);
            continue;
        }

        const int width = frame.width;
        const int height = frame.height;
        const std::size_t minRowBytes = static_cast<std::size_t>(width) * 3u;
        const std::size_t pitchBytes =
            frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
        if (pitchBytes < minRowBytes ||
            static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes) {
            LOG_WARN("MultiDisplaySink '{}': invalid geometry {}x{} pitch={} for frame {} on route {}",
                     GetModuleName(), width, height, frame.pitch, frame.frameId, routeId);
            continue;
        }
        const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
        if (frame.buffer->SizeBytes() < rawBytes) {
            LOG_WARN("MultiDisplaySink '{}': buffer size {} smaller than required {} for frame {} on route {}",
                     GetModuleName(), frame.buffer->SizeBytes(), rawBytes, frame.frameId, routeId);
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
                      GetModuleName(), rawBytes, routeId);
            continue;
        }

        WaitInputReady(frame.readyEvent);

        if (!frame.buffer->CopyToHost(pinned->Data(), rawBytes, &stream)) {
            LOG_ERROR("MultiDisplaySink '{}': failed to download frame {} on route {}",
                      GetModuleName(), frame.frameId, routeId);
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
        LOG_ERROR("MultiDisplaySink '{}': stream synchronization failed for {} routes",
                  GetModuleName(), pending.size());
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
                 GetModuleName(), width, height, pitchBytes, rawBytes);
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
        out.detections.push_back(detection);
        out.trackIds.push_back(trackId);
    }

    m_slots[routeId]->Publish(std::move(out));
    m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
    m_totalDisplayedFrames.fetch_add(1, std::memory_order_relaxed);

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, 1);
    }
}

} // namespace demo
} // namespace gpu
} // namespace nexusflow

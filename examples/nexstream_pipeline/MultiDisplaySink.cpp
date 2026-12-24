#include "MultiDisplaySink.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <cstring>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

MultiDisplaySink::MultiDisplaySink(std::string name,
                                   std::vector<std::shared_ptr<FrameSlot>> slots,
                                   std::vector<std::shared_ptr<FrameCache>> caches,
                                   int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_slots(std::move(slots)),
      m_caches(std::move(caches)),
      m_trackers(m_slots.size()),
      m_missingFrameReported(m_slots.size(), false),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal") {}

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

void MultiDisplaySink::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    const auto* batch = inputMessage.BorrowPtr<DetectionBatch>();
    if (batch == nullptr) {
        LOG_WARN("MultiDisplaySink '{}': expected DetectionBatch, got {}",
                 GetModuleName(), inputMessage.ToString());
        return;
    }

    // `routeIds` is parallel to `items`; a single-route producer leaves it empty.
    const bool hasRouteIds = batch->routeIds.size() == batch->items.size();
    for (std::size_t i = 0; i < batch->items.size(); ++i) {
        std::uint32_t routeId = 0;
        if (hasRouteIds) {
            routeId = batch->routeIds[i];
        } else if (batch->items.size() == m_slots.size()) {
            // A multi-route batch carries exactly one item per route, ordered by
            // route index (GpuBatcherModule contract), so item i belongs to
            // route i. A single-route batch has one item and one slot, which
            // resolves to route 0 as well.
            routeId = static_cast<std::uint32_t>(i);
        }
        if (routeId >= m_slots.size()) {
            LOG_WARN("MultiDisplaySink '{}': dropping item for unknown route {} ({} routes)",
                     GetModuleName(), routeId, m_slots.size());
            continue;
        }
        PublishRoute(routeId, batch->items[i], stream);
    }
}

void MultiDisplaySink::PublishRoute(std::uint32_t routeId,
                                    const FrameDetections& detections,
                                    GpuStream& stream) {
    GpuFrame frame;
    if (!m_caches[routeId]->Take(detections.frameId, frame)) {
        // The frame was already evicted (slow branch) or has not been parked yet.
        // Report the first miss per route: a persistent miss means the batch
        // stage did not preserve this route's frame ids, and the window would
        // stay black without any other symptom.
        if (!m_missingFrameReported[routeId]) {
            m_missingFrameReported[routeId] = true;
            LOG_WARN("MultiDisplaySink '{}': frame {} is not in route {}'s cache; check that the "
                     "batch stage preserves per-route frame ids",
                     GetModuleName(), detections.frameId, routeId);
        }
        return;
    }
    if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
        LOG_WARN("MultiDisplaySink '{}': invalid frame {} on route {}",
                 GetModuleName(), detections.frameId, routeId);
        return;
    }

    WaitInputReady(frame.readyEvent);

    const int width = frame.width;
    const int height = frame.height;
    const int pitch = frame.pitch > 0 ? frame.pitch : width * 3;
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 3u;
    const std::size_t rawBytes = static_cast<std::size_t>(pitch) * static_cast<std::size_t>(height);

    std::vector<std::uint8_t> raw(rawBytes, 0);
    if (!frame.buffer->CopyToHost(raw.data(), rawBytes, &stream)) {
        LOG_ERROR("MultiDisplaySink '{}': failed to download frame {} on route {}",
                  GetModuleName(), frame.frameId, routeId);
        return;
    }
    if (!stream.Synchronize()) {
        LOG_ERROR("MultiDisplaySink '{}': stream synchronization failed for frame {} on route {}",
                  GetModuleName(), frame.frameId, routeId);
        return;
    }

    DisplayFrame out;
    out.frameId = frame.frameId;
    out.width = width;
    out.height = height;
    out.rgb.resize(rowBytes * static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        std::memcpy(out.rgb.data() + static_cast<std::size_t>(y) * rowBytes,
                    raw.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(pitch),
                    rowBytes);
    }
    // Track in the model space the boxes were produced in: it is identical for
    // every frame, so IoU association stays consistent. The tracker is per
    // route, so ids never jump between windows.
    const std::vector<int> trackIds = m_trackers[routeId].Update(detections.detections);

    // Detections are in the preprocessed model space (e.g. 640x640); map them
    // back onto the source frame before the window draws them. Detections that
    // got no track (low score, nothing to associate with) are dropped so that
    // `detections` and `trackIds` stay index-aligned.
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

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, 1);
    }
}

} // namespace demo
} // namespace gpu
} // namespace nexusflow

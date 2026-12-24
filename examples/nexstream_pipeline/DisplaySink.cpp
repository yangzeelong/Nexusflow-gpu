#include "DisplaySink.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <cstring>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

DisplaySink::DisplaySink(std::string name,
                         std::shared_ptr<FrameSlot> slot,
                         std::shared_ptr<FrameCache> cache,
                         int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_slot(std::move(slot)),
      m_cache(std::move(cache)),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal") {}

ErrorCode DisplaySink::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }
    m_modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    m_modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);
    if (m_modelWidth <= 0 || m_modelHeight <= 0) {
        LOG_ERROR("DisplaySink '{}': invalid model size {}x{}",
                  GetModuleName(), m_modelWidth, m_modelHeight);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

void DisplaySink::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    const auto* detections = inputMessage.BorrowPtr<FrameDetections>();
    if (detections == nullptr) {
        LOG_WARN("DisplaySink '{}': expected FrameDetections, got {}",
                 GetModuleName(), inputMessage.ToString());
        return;
    }

    GpuFrame frame;
    if (!m_cache->Take(detections->frameId, frame)) {
        // The frame was already evicted (slow branch) or has not been parked yet.
        return;
    }
    if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
        LOG_WARN("DisplaySink '{}': invalid frame {} from cache", GetModuleName(), detections->frameId);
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
        LOG_ERROR("DisplaySink '{}': failed to download frame {}", GetModuleName(), frame.frameId);
        return;
    }
    if (!stream.Synchronize()) {
        LOG_ERROR("DisplaySink '{}': stream synchronization failed for frame {}",
                  GetModuleName(), frame.frameId);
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
    // every frame, so IoU association stays consistent.
    const std::vector<int> trackIds = m_tracker.Update(detections->detections);

    // Detections are in the preprocessed model space (e.g. 640x640); map them
    // back onto the source frame before the window draws them. Detections that
    // got no track (low score, nothing to associate with) are dropped so that
    // `detections` and `trackIds` stay index-aligned.
    const double scaleX = static_cast<double>(width) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(height) / static_cast<double>(m_modelHeight);
    out.detections.reserve(detections->detections.size());
    out.trackIds.reserve(detections->detections.size());
    for (std::size_t i = 0; i < detections->detections.size(); ++i) {
        const int trackId = i < trackIds.size() ? trackIds[i] : -1;
        if (trackId < 0) {
            continue;
        }
        Detection detection = detections->detections[i];
        detection.box.x1 = static_cast<float>(detection.box.x1 * scaleX);
        detection.box.y1 = static_cast<float>(detection.box.y1 * scaleY);
        detection.box.x2 = static_cast<float>(detection.box.x2 * scaleX);
        detection.box.y2 = static_cast<float>(detection.box.y2 * scaleY);
        out.detections.push_back(detection);
        out.trackIds.push_back(trackId);
    }

    m_slot->Publish(std::move(out));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, 1);
    }
}

} // namespace demo
} // namespace gpu
} // namespace nexusflow

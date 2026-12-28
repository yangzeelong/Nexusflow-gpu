#include "DisplaySink.hpp"
#include <nexusflow_gpu/core/GpuImageOps.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>

#include "OsdStyle.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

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

ByteTracker::Params PoseTrackerParams() {
    ByteTracker::Params params;
    params.highThreshold = 0.25f;
    params.lowThreshold = 0.1f;
    return params;
}

bool SameCascadeFrame(const DetectionAttr& a, const DetectionAttr& b) {
    if (a.frameId != b.frameId || a.cameraId != b.cameraId || a.streamId != b.streamId || a.stamp != b.stamp) {
        return false;
    }
    return !a.frameRef || !b.frameRef || a.frameRef.get() == b.frameRef.get();
}

FrameRef FirstValidCascadeRef(const DetectionAttrBatch& attrs) {
    for (std::size_t i = 0; i < attrs.size(); ++i) {
        if (attrs[i].frameRef && attrs[i].frameRef->IsValid()) {
            return attrs[i].frameRef;
        }
    }
    return attrs.empty() ? FrameRef() : attrs.front().frameRef;
}

}  // namespace

DisplaySink::DisplaySink(std::string name, std::shared_ptr<FrameSlot> slot, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_slot(std::move(slot)),
      m_metricDisplayedTotal(GetModuleName() + ".displayedTotal"),
      m_poseTracker(PoseTrackerParams()) {}

ErrorCode DisplaySink::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }
    m_modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    m_modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);
    if (m_modelWidth <= 0 || m_modelHeight <= 0) {
        LOG_ERROR("DisplaySink '{}': invalid model size {}x{}", GetModuleName(), m_modelWidth, m_modelHeight);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode DisplaySink::OnGpuInit() {
    if (!m_osdRenderer.Init(GetDeviceId(), OsdGlyphAtlas::CreateBuiltinAscii(), GetStream())) {
        LOG_ERROR("DisplaySink '{}': failed to initialize GpuOsdRenderer", GetModuleName());
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode DisplaySink::OnGpuDeInit() {
    m_osdRenderer.Reset();
    m_workCanvas.reset();
    m_pinnedFrame.reset();
    return ErrorCode::SUCCESS;
}

void DisplaySink::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (inputMessage.HasType<FrameDetections>()) {
        ProcessDetections(inputMessage.Borrow<FrameDetections>(), stream);
        return;
    }
    if (inputMessage.HasType<FramePoses>()) {
        ProcessPoses(inputMessage.Borrow<FramePoses>(), stream);
        return;
    }
    if (const auto* attrs = inputMessage.BorrowPtr<DetectionAttrBatch>()) {
        ProcessCascadeAttrs(*attrs, stream);
        return;
    }
    if (inputMessage.HasType<DetectBatchResult>()) {
        LOG_WARN(
            "DisplaySink '{}': internal DetectBatchResult is not a public sink input; "
            "connect the final DetectionAttrBatch (got {})",
            GetModuleName(),
            inputMessage.ToString());
        return;
    }
    if (inputMessage.HasType<PoseResult>() || inputMessage.HasType<PoseBatchResult>() ||
        inputMessage.HasType<ClassifyResult>() || inputMessage.HasType<ClassifyBatchResult>()) {
        LOG_WARN(
            "DisplaySink '{}': raw cascade payload is not a public sink input; "
            "connect the final DetectionAttrBatch (got {})",
            GetModuleName(),
            inputMessage.ToString());
        return;
    }
    LOG_WARN("DisplaySink '{}': expected FrameDetections, FramePoses or DetectionAttrBatch, got {}",
             GetModuleName(),
             inputMessage.ToString());
}

bool DisplaySink::ResolveFrame(const FrameRef& ref, GpuFrame& outFrame) {
    if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0 || ref->pitch < 0) {
        LOG_WARN("DisplaySink '{}': missing or invalid FrameRef", GetModuleName());
        return false;
    }
    outFrame.buffer = ref->buffer;
    outFrame.readyEvent = ref->readyEvent;
    outFrame.stamp = ref->stamp;
    outFrame.frameRef = ref;
    outFrame.frameId = ref->stamp.key.frameIndex;
    outFrame.ptsUs = ref->stamp.ptsUs;
    outFrame.streamId = ref->stamp.key.sourceId;
    outFrame.width = ref->width;
    outFrame.height = ref->height;
    outFrame.pitch = ref->pitch;
    outFrame.format = ref->format;
    return true;
}

bool DisplaySink::RenderAndDownload(const GpuFrame& frame,
                                    const std::vector<OsdRect>& rects,
                                    const std::vector<OsdLine>& lines,
                                    const std::vector<OsdText>& texts,
                                    GpuStream& stream,
                                    DisplayFrame& out) {
    const int width = frame.width;
    const int height = frame.height;
    if (static_cast<std::size_t>(width) > (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
        LOG_WARN("DisplaySink '{}': width {} overflows DIB stride for frame {}", GetModuleName(), width, frame.frameId);
        return false;
    }
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 3u;
    const std::size_t dibStride = (rowBytes + 3u) & ~static_cast<std::size_t>(3u);
    const std::size_t pitchBytes = frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : rowBytes;
    if (pitchBytes < rowBytes ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / pitchBytes ||
        static_cast<std::size_t>(height) > std::numeric_limits<std::size_t>::max() / dibStride) {
        LOG_WARN("DisplaySink '{}': invalid geometry {}x{} pitch={} for frame {}",
                 GetModuleName(),
                 width,
                 height,
                 frame.pitch,
                 frame.frameId);
        return false;
    }
    const std::size_t rawBytes = pitchBytes * static_cast<std::size_t>(height);
    const std::size_t dstBytes = dibStride * static_cast<std::size_t>(height);
    if (frame.buffer->SizeBytes() < rawBytes) {
        LOG_WARN("DisplaySink '{}': buffer size {} smaller than required {} for frame {}",
                 GetModuleName(),
                 frame.buffer->SizeBytes(),
                 rawBytes,
                 frame.frameId);
        return false;
    }

    const bool needWorkRealloc = (!m_workCanvas || m_workCanvas->SizeBytes() < dstBytes);
    const bool needPinnedRealloc = (!m_pinnedFrame || m_pinnedFrame->SizeBytes() < dstBytes);
    if ((needWorkRealloc && m_workCanvas) || (needPinnedRealloc && m_pinnedFrame)) {
        if (!stream.Synchronize()) {
            LOG_ERROR("DisplaySink '{}': stream synchronize failed before canvas reallocation", GetModuleName());
            return false;
        }
    }
    if (needWorkRealloc) {
        m_workCanvas = GpuBuffer::Allocate(dstBytes, GetDeviceId(), MemoryType::kDevice);
    }
    if (needPinnedRealloc) {
        m_pinnedFrame = GpuBuffer::Allocate(dstBytes, GetDeviceId(), MemoryType::kPinnedHost);
    }
    if (!m_workCanvas || !m_workCanvas->IsValid() || !m_pinnedFrame || !m_pinnedFrame->IsValid()) {
        LOG_ERROR("DisplaySink '{}': failed to allocate {} bytes work/pinned canvas", GetModuleName(), dstBytes);
        return false;
    }

    RequireInputReady(frame.readyEvent);

    // Guarantee stream synchronization before caller releases `frame.buffer`
    // even if OSD rendering or host download exits early.
    StreamSyncGuard syncGuard{stream, false};

    // Copy original raw frame into our private work canvas so we never mutate
    // the shared FrameCache buffer (essential in `--output-mode both`).
    if (pitchBytes == dibStride && frame.buffer->SizeBytes() == dstBytes) {
        if (!m_workCanvas->CopyFrom(*frame.buffer, &stream)) {
            LOG_ERROR("DisplaySink '{}': CopyFrom failed for frame {}", GetModuleName(), frame.frameId);
            return false;
        }
    } else {
        if (!ResizeBlitBgr24(*frame.buffer,
                             width,
                             height,
                             pitchBytes,
                             *m_workCanvas,
                             width,
                             height,
                             dibStride,
                             0,
                             0,
                             width,
                             height,
                             stream)) {
            LOG_ERROR("DisplaySink '{}': ResizeBlitBgr24 copy failed for frame {}", GetModuleName(), frame.frameId);
            return false;
        }
    }
    syncGuard.Activate();

    if (!m_osdRenderer.Render(*m_workCanvas, width, height, dibStride, rects, lines, texts, stream)) {
        LOG_ERROR("DisplaySink '{}': GpuOsdRenderer::Render failed for frame {}", GetModuleName(), frame.frameId);
        return false;
    }

    if (!m_workCanvas->CopyToHost(m_pinnedFrame->Data(), dstBytes, &stream)) {
        LOG_ERROR("DisplaySink '{}': failed to download rendered frame {}", GetModuleName(), frame.frameId);
        return false;
    }
    const bool synced = stream.Synchronize();
    syncGuard.Dismiss();
    if (!synced) {
        LOG_ERROR("DisplaySink '{}': stream synchronization failed for frame {}", GetModuleName(), frame.frameId);
        return false;
    }

    out.frameId = frame.frameId;
    out.width = width;
    out.height = height;
    out.rgb.resize(dstBytes);
    std::memcpy(out.rgb.data(), m_pinnedFrame->Data(), dstBytes);
    return true;
}

void DisplaySink::ProcessDetections(const FrameDetections& detections, GpuStream& stream) {
    GpuFrame frame;
    if (!ResolveFrame(detections.frameRef, frame)) {
        return;
    }

    const std::vector<int> trackIds = m_tracker.Update(detections.detections);
    const double scaleX = static_cast<double>(frame.width) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(frame.height) / static_cast<double>(m_modelHeight);

    DisplayFrame out;
    out.detections.reserve(detections.detections.size());
    out.trackIds.reserve(detections.detections.size());

    std::vector<OsdRect> rects;
    std::vector<OsdLine> lines;
    std::vector<OsdText> texts;
    rects.reserve(detections.detections.size());
    texts.reserve(detections.detections.size());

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
        AppendDetectionOsd(detection, trackId, rects, texts);
        out.detections.push_back(detection);
        out.trackIds.push_back(trackId);
    }

    if (!RenderAndDownload(frame, rects, lines, texts, stream, out)) {
        return;
    }
    PublishFrame(std::move(out));
}

void DisplaySink::ProcessPoses(const FramePoses& poses, GpuStream& stream) {
    GpuFrame frame;
    if (!ResolveFrame(poses.frameRef, frame)) {
        return;
    }

    std::vector<Detection> boxes;
    boxes.reserve(poses.poses.size());
    for (const PoseDetection& pose : poses.poses) {
        Detection detection;
        detection.box = pose.box;
        detection.classId = 0;
        detection.score = pose.score;
        boxes.push_back(detection);
    }
    const std::vector<int> trackIds = m_poseTracker.Update(boxes);

    const double scaleX = static_cast<double>(frame.width) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(frame.height) / static_cast<double>(m_modelHeight);

    DisplayFrame out;
    out.poses.reserve(poses.poses.size());
    out.poseTrackIds.reserve(poses.poses.size());

    std::vector<OsdRect> rects;
    std::vector<OsdLine> lines;
    std::vector<OsdText> texts;
    rects.reserve(poses.poses.size() * 18u);
    lines.reserve(poses.poses.size() * 16u);
    texts.reserve(poses.poses.size());

    for (std::size_t i = 0; i < poses.poses.size(); ++i) {
        const int trackId = i < trackIds.size() ? trackIds[i] : -1;
        if (trackId < 0) {
            continue;
        }
        PoseDetection pose = poses.poses[i];
        pose.box.x1 = static_cast<float>(pose.box.x1 * scaleX);
        pose.box.y1 = static_cast<float>(pose.box.y1 * scaleY);
        pose.box.x2 = static_cast<float>(pose.box.x2 * scaleX);
        pose.box.y2 = static_cast<float>(pose.box.y2 * scaleY);
        for (Keypoint& keypoint : pose.keypoints) {
            keypoint.x = static_cast<float>(keypoint.x * scaleX);
            keypoint.y = static_cast<float>(keypoint.y * scaleY);
        }
        AppendPoseOsd(pose, trackId, rects, lines, texts);
        out.poses.push_back(std::move(pose));
        out.poseTrackIds.push_back(trackId);
    }

    if (!RenderAndDownload(frame, rects, lines, texts, stream, out)) {
        return;
    }
    PublishFrame(std::move(out));
}

void DisplaySink::ProcessCascadeAttrs(const DetectionAttrBatch& attrs, GpuStream& stream) {
    std::size_t start = 0;
    while (start < attrs.size()) {
        std::size_t end = start + 1u;
        while (end < attrs.size() && SameCascadeFrame(attrs[start], attrs[end])) {
            ++end;
        }

        std::vector<DetectionAttr> group(attrs.begin() + static_cast<std::ptrdiff_t>(start),
                                         attrs.begin() + static_cast<std::ptrdiff_t>(end));
        const FrameRef ref = FirstValidCascadeRef(group);
        GpuFrame frame;
        if (!ResolveFrame(ref, frame)) {
            // Keep the legacy missing-frame behavior (warning + drop), but make
            // the cascade-specific cause actionable instead of silently losing
            // a whole batch.
            LOG_WARN("DisplaySink '{}': dropping final DetectionAttrBatch frame {} with missing or invalid FrameRef",
                     GetModuleName(),
                     group.front().frameId);
            start = end;
            continue;
        }

        std::vector<Detection> primaries;
        primaries.reserve(group.size());
        for (std::size_t i = 0; i < group.size(); ++i) {
            if (group[i].hasPrimary) {
                primaries.push_back(group[i].primary);
            }
        }
        const std::vector<int> primaryIds = m_tracker.Update(primaries);

        DisplayFrame out;
        out.detections = primaries;
        out.trackIds = primaryIds;
        // Keep every final cascade record on the UI hand-off.  The image
        // reference itself is cleared so a display frame never extends the GPU
        // lifetime of the source frame; all model/result fields stay intact.
        out.detectionAttrs = group;
        for (std::size_t i = 0; i < out.detectionAttrs.size(); ++i) {
            out.detectionAttrs[i].ReleaseImageRef();
        }

        std::vector<OsdRect> rects;
        std::vector<OsdLine> lines;
        std::vector<OsdText> texts;
        std::size_t primaryIndex = 0;
        for (std::size_t i = 0; i < group.size(); ++i) {
            const DetectionAttr& attr = group[i];
            if (!attr.hasPrimary) {
                continue;
            }
            const int tid = primaryIndex < primaryIds.size() ? primaryIds[primaryIndex] : -1;
            ++primaryIndex;
            // Geometry is final source-frame geometry. Do not scale by
            // frame.width / m_modelWidth here.
            AppendDetectionOsd(attr.primary, tid, rects, texts);

            if (!attr.hasSecondary) {
                continue;
            }
            if (attr.kind == DetectionAttrKind::kClassification) {
                char label[80];
                std::snprintf(label,
                              sizeof(label),
                              "%s %.2f",
                              CocoClassName(attr.classId),
                              std::isfinite(attr.score) ? attr.score : 0.0f);
                OsdText txt;
                txt.x = static_cast<int>(attr.primary.box.x1);
                txt.y = static_cast<int>(attr.primary.box.y1) - 36;
                if (txt.y < 0)
                    txt.y = 0;
                txt.utf8Text = label;
                txt.textColor = OsdColor{255, 255, 255, 255};
                txt.bgColor = OsdColor{255, 128, 64, 180};
                txt.drawBg = true;
                texts.push_back(std::move(txt));
            } else if (attr.kind == DetectionAttrKind::kPose) {
                std::vector<Detection> boxes;
                boxes.reserve(attr.poses.size());
                for (std::size_t p = 0; p < attr.poses.size(); ++p) {
                    Detection box;
                    box.box = attr.poses[p].box;
                    box.classId = 0;
                    box.score = attr.poses[p].score;
                    boxes.push_back(box);
                }
                const std::vector<int> poseIds = m_poseTracker.Update(boxes);
                for (std::size_t p = 0; p < attr.poses.size(); ++p) {
                    const int poseTid = p < poseIds.size() ? poseIds[p] : -1;
                    AppendPoseOsd(attr.poses[p], poseTid, rects, lines, texts);
                    out.poses.push_back(attr.poses[p]);
                    out.poseTrackIds.push_back(poseTid);
                }
            } else if (attr.kind == DetectionAttrKind::kSubDetection) {
                for (std::size_t s = 0; s < attr.subDetections.size(); ++s) {
                    AppendDetectionOsd(attr.subDetections[s], -1, rects, texts);
                    out.detections.push_back(attr.subDetections[s]);
                    out.trackIds.push_back(-1);
                }
            }
        }

        if (!RenderAndDownload(frame, rects, lines, texts, stream, out)) {
            start = end;
            continue;
        }
        // Payload identity is authoritative for a cascade frame.
        out.frameId = group.front().frameId;
        PublishFrame(std::move(out));
        start = end;
    }
}

void DisplaySink::PublishFrame(DisplayFrame frame) {
    m_slot->Publish(std::move(frame));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDisplayedTotal, 1);
    }
}

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

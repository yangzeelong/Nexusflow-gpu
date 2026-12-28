#include "StructuredOutputSink.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <utility>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace nexusflow {
namespace gpu {
namespace demo {

namespace {

void AppendJsonFormatted(std::string& out, const char* fmt, ...) {
    char stackBuf[256];
    va_list args;
    va_start(args, fmt);
    va_list argsCopy;
    va_copy(argsCopy, args);
    const int needed = std::vsnprintf(stackBuf, sizeof(stackBuf), fmt, args);
    va_end(args);
    if (needed <= 0) {
        va_end(argsCopy);
        return;
    }
    if (static_cast<std::size_t>(needed) < sizeof(stackBuf)) {
        va_end(argsCopy);
        out.append(stackBuf, static_cast<std::size_t>(needed));
        return;
    }
    std::vector<char> dynBuf(static_cast<std::size_t>(needed) + 1u);
    std::vsnprintf(dynBuf.data(), dynBuf.size(), fmt, argsCopy);
    va_end(argsCopy);
    out.append(dynBuf.data(), static_cast<std::size_t>(needed));
}

void AppendJsonString(std::string& out, const std::string& value) {
    out.push_back('"');
    for (std::size_t i = 0; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (c < 0x20u) {
                    AppendJsonFormatted(out, "\\u%04x", static_cast<unsigned int>(c));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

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

bool StructuredOutputSink::ParseHostPort(const std::string& endpoint, std::string& host, std::uint16_t& port) {
    const std::size_t colon = endpoint.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= endpoint.size()) {
        return false;
    }
    std::string rawHost = endpoint.substr(0, colon);
    const std::string portStr = endpoint.substr(colon + 1);

    if (rawHost.front() == '[' || rawHost.back() == ']') {
        if (rawHost.size() < 2 || rawHost.front() != '[' || rawHost.back() != ']') {
            return false;
        }
        rawHost = rawHost.substr(1, rawHost.size() - 2);
        if (rawHost.empty() || rawHost.find('[') != std::string::npos || rawHost.find(']') != std::string::npos) {
            return false;
        }
    } else {
        if (rawHost.empty() || rawHost.find(':') != std::string::npos) {
            return false;
        }
    }

    for (char ch : rawHost) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            return false;
        }
    }

    if (portStr.empty() || portStr.size() > 5u) {
        return false;
    }
    unsigned long portNum = 0;
    for (char ch : portStr) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        portNum = portNum * 10ul + static_cast<unsigned long>(ch - '0');
    }
    if (portNum == 0ul || portNum > 65535ul) {
        return false;
    }

    host = std::move(rawHost);
    port = static_cast<std::uint16_t>(portNum);
    return true;
}

StructuredOutputSink::StructuredOutputSink(std::string name, std::size_t routeCount, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_routeCount(routeCount),
      m_trackers(routeCount),
      m_missingFrameReported(routeCount, false),
      m_metricEmittedTotal(GetModuleName() + ".emittedTotal"),
      m_metricCacheMissTotal(GetModuleName() + ".cacheMissTotal") {
    m_routeFrameCounts.reserve(routeCount);
    for (std::size_t i = 0; i < routeCount; ++i) {
        m_routeFrameCounts.emplace_back(new std::atomic<std::uint64_t>(0));
    }
}

StructuredOutputSink::~StructuredOutputSink() {
    if (m_jsonlFile.is_open()) {
        m_jsonlFile.flush();
        m_jsonlFile.close();
    }
    CloseUdpSocket();
}

ErrorCode StructuredOutputSink::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }
    m_modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    m_modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);
    m_metaJsonlPath = config.GetValueOrDefault<std::string>("metaJsonlPath", m_metaJsonlPath);
    m_metaUdpEndpoint = config.GetValueOrDefault<std::string>("metaUdpEndpoint", m_metaUdpEndpoint);

    if (m_routeCount == 0) {
        LOG_ERROR("StructuredOutputSink '{}': routeCount must be >= 1", GetModuleName());
        return ErrorCode::FAILURE;
    }
    if (m_modelWidth <= 0 || m_modelHeight <= 0) {
        LOG_ERROR("StructuredOutputSink '{}': invalid model size {}x{}", GetModuleName(), m_modelWidth, m_modelHeight);
        return ErrorCode::FAILURE;
    }
    if (!m_metaUdpEndpoint.empty()) {
        std::string host;
        std::uint16_t port = 0;
        if (!ParseHostPort(m_metaUdpEndpoint, host, port)) {
            LOG_ERROR("StructuredOutputSink '{}': invalid metaUdpEndpoint '{}' (expected host:port)",
                      GetModuleName(),
                      m_metaUdpEndpoint);
            return ErrorCode::FAILURE;
        }
    }
    return ErrorCode::SUCCESS;
}

void StructuredOutputSink::SetCallback(ResultCallback cb) {
    std::lock_guard<std::mutex> lock(m_callbackMutex);
    m_callback = std::move(cb);
}

std::vector<std::uint64_t> StructuredOutputSink::GetRouteFrameCounts() const {
    std::vector<std::uint64_t> counts;
    counts.reserve(m_routeFrameCounts.size());
    for (const auto& counter : m_routeFrameCounts) {
        counts.push_back(counter ? counter->load(std::memory_order_relaxed) : 0u);
    }
    return counts;
}

std::uint64_t StructuredOutputSink::GetTotalEmittedFrames() const {
    return m_totalEmittedFrames.load(std::memory_order_relaxed);
}

std::size_t StructuredOutputSink::GetLastDetectionCount() const {
    return m_lastDetectionCount.load(std::memory_order_relaxed);
}

ErrorCode StructuredOutputSink::OnGpuInit() {
    for (auto& counter : m_routeFrameCounts) {
        if (counter) {
            counter->store(0, std::memory_order_relaxed);
        }
    }
    m_totalEmittedFrames.store(0, std::memory_order_relaxed);
    m_lastDetectionCount.store(0, std::memory_order_relaxed);
    m_udpSendErrors = 0;

    if (!m_metaJsonlPath.empty()) {
        m_jsonlFile.open(m_metaJsonlPath.c_str(), std::ios::out | std::ios::trunc);
        if (!m_jsonlFile.is_open()) {
            LOG_ERROR("StructuredOutputSink '{}': failed to open metaJsonlPath '{}'", GetModuleName(), m_metaJsonlPath);
            return ErrorCode::FAILURE;
        }
        LOG_INFO("StructuredOutputSink '{}': writing JSONL metadata to '{}'", GetModuleName(), m_metaJsonlPath);
    }

    if (!m_metaUdpEndpoint.empty()) {
        if (!OpenUdpSocket()) {
            if (m_jsonlFile.is_open()) {
                m_jsonlFile.close();
            }
            return ErrorCode::FAILURE;
        }
        LOG_INFO("StructuredOutputSink '{}': streaming UDP metadata to '{}'", GetModuleName(), m_metaUdpEndpoint);
    }

    return ErrorCode::SUCCESS;
}

ErrorCode StructuredOutputSink::OnGpuDeInit() {
    if (m_jsonlFile.is_open()) {
        m_jsonlFile.flush();
        m_jsonlFile.close();
    }
    CloseUdpSocket();
    return ErrorCode::SUCCESS;
}

void StructuredOutputSink::ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) {
    if (const auto* batch = inputMessage.BorrowPtr<DetectionBatch>()) {
        const std::size_t routeCount = m_routeCount;
        const bool hasRouteIds = batch->routeIds.size() == batch->items.size();
        std::size_t batchDetCount = 0;
        for (std::size_t i = 0; i < batch->items.size(); ++i) {
            std::uint32_t routeId = 0;
            if (hasRouteIds) {
                routeId = batch->routeIds[i];
            } else if (batch->items.size() == routeCount) {
                routeId = static_cast<std::uint32_t>(i);
            } else {
                routeId = batch->items[i].streamId;
            }
            if (routeId >= routeCount) {
                LOG_WARN("StructuredOutputSink '{}': dropping item for unknown route {} ({} routes)",
                         GetModuleName(),
                         routeId,
                         routeCount);
                continue;
            }
            batchDetCount += batch->items[i].detections.size();
            EmitRouteDetections(routeId, batch->items[i]);
        }
        m_lastDetectionCount.store(batchDetCount, std::memory_order_relaxed);
        return;
    }

    if (const auto* single = inputMessage.BorrowPtr<FrameDetections>()) {
        const std::uint32_t routeId = single->streamId < m_routeCount ? single->streamId : 0u;
        m_lastDetectionCount.store(single->detections.size(), std::memory_order_relaxed);
        EmitRouteDetections(routeId, *single);
        return;
    }

    if (const auto* attrs = inputMessage.BorrowPtr<DetectionAttrBatch>()) {
        ProcessCascadeAttrs(*attrs);
        return;
    }
    if (inputMessage.HasType<DetectBatchResult>()) {
        LOG_WARN(
            "StructuredOutputSink '{}': internal DetectBatchResult is not a public sink input; "
            "connect the final DetectionAttrBatch (got {})",
            GetModuleName(),
            inputMessage.ToString());
        return;
    }
    if (inputMessage.HasType<PoseResult>() || inputMessage.HasType<PoseBatchResult>() ||
        inputMessage.HasType<ClassifyResult>() || inputMessage.HasType<ClassifyBatchResult>()) {
        LOG_WARN(
            "StructuredOutputSink '{}': raw cascade payload is not a public sink input; "
            "connect the final DetectionAttrBatch (got {})",
            GetModuleName(),
            inputMessage.ToString());
        return;
    }
    LOG_WARN("StructuredOutputSink '{}': expected DetectionBatch, FrameDetections or DetectionAttrBatch, got {}",
             GetModuleName(),
             inputMessage.ToString());
}

void StructuredOutputSink::ProcessCascadeAttrs(const DetectionAttrBatch& attrs) {
    std::size_t primaryCount = 0;
    std::size_t start = 0;
    while (start < attrs.size()) {
        std::size_t end = start + 1u;
        while (end < attrs.size() && SameCascadeFrame(attrs[start], attrs[end])) {
            ++end;
        }
        std::vector<DetectionAttr> group(attrs.begin() + static_cast<std::ptrdiff_t>(start),
                                         attrs.begin() + static_cast<std::ptrdiff_t>(end));
        const std::uint32_t routeId = group.front().streamId != 0 ? group.front().streamId : group.front().cameraId;
        for (std::size_t i = 0; i < group.size(); ++i) {
            if (group[i].hasPrimary) {
                ++primaryCount;
            }
        }
        if (routeId >= m_routeCount) {
            LOG_WARN(
                "StructuredOutputSink '{}': dropping final DetectionAttrBatch frame {} "
                "for unknown route {} ({} routes)",
                GetModuleName(),
                group.front().frameId,
                routeId,
                m_routeCount);
            start = end;
            continue;
        }
        EmitCascadeGroup(routeId, group);
        start = end;
    }
    m_lastDetectionCount.store(primaryCount, std::memory_order_relaxed);
}

void StructuredOutputSink::EmitCascadeGroup(std::uint32_t routeId, const std::vector<DetectionAttr>& attrs) {
    auto ctx = GetContext();
    FrameRef ref = FirstValidCascadeRef(attrs);
    if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0) {
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
        }
        LOG_WARN(
            "StructuredOutputSink '{}': dropping final DetectionAttrBatch frame {} with "
            "missing or invalid FrameRef on route {}",
            GetModuleName(),
            attrs.front().frameId,
            routeId);
        return;
    }

    ResultCallback cb;
    {
        std::lock_guard<std::mutex> lock(m_callbackMutex);
        cb = m_callback;
    }

    std::vector<Detection> primaries;
    primaries.reserve(attrs.size());
    for (std::size_t i = 0; i < attrs.size(); ++i) {
        if (attrs[i].hasPrimary) {
            primaries.push_back(attrs[i].primary);
        }
    }
    const std::vector<int> trackIds = m_trackers[routeId].Update(primaries);

    RouteFrameResult result;
    result.routeId = routeId;
    result.streamId = attrs.front().streamId;
    result.cameraId = attrs.front().cameraId;
    result.frameId = attrs.front().frameId;
    result.ptsUs = attrs.front().stamp.ptsUs;
    result.cascade = true;
    result.rawFrame.width = ref->width;
    result.rawFrame.height = ref->height;
    result.rawFrame.stamp = attrs.front().stamp;
    result.rawFrame.frameId = attrs.front().frameId;
    result.rawFrame.ptsUs = attrs.front().stamp.ptsUs;
    result.rawFrame.streamId = attrs.front().streamId;
    if (cb) {
        result.rawFrame.buffer = ref->buffer;
        result.rawFrame.readyEvent = ref->readyEvent;
        result.rawFrame.pitch = ref->pitch;
        result.rawFrame.format = ref->format;
        result.rawFrame.frameRef = ref;
    }
    ref.reset();

    result.detections = primaries;
    result.trackIds = trackIds;
    // Every primary detection is retained, including trackId -1. No
    // frameWidth/modelWidth scaling is applied: attrs are already final source
    // coordinates.
    result.detectionAttrs = attrs;

    if (cb) {
        cb(result);
        result.rawFrame.buffer.reset();
        result.rawFrame.readyEvent.reset();
        result.rawFrame.ReleaseImageRef();
        for (std::size_t i = 0; i < result.detectionAttrs.size(); ++i) {
            result.detectionAttrs[i].ReleaseImageRef();
        }
    }

    const bool needJson = m_jsonlFile.is_open() || (m_udpSocket != -1);
    if (needJson) {
        const std::string line = FormatJsonLine(result);
        if (m_jsonlFile.is_open()) {
            m_jsonlFile << line << '\n';
        }
        if (m_udpSocket != -1) {
            SendUdpLine(line);
        }
    }

    m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
    m_totalEmittedFrames.fetch_add(1, std::memory_order_relaxed);
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricEmittedTotal, 1);
    }
}

void StructuredOutputSink::EmitRouteDetections(std::uint32_t routeId, const FrameDetections& dets) {
    auto ctx = GetContext();
    FrameRef ref = dets.frameRef;
    if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0) {
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricCacheMissTotal, 1);
        }
        if (!m_missingFrameReported[routeId]) {
            m_missingFrameReported[routeId] = true;
            LOG_WARN("StructuredOutputSink '{}': missing FrameRef for frame {} on route {}",
                     GetModuleName(),
                     dets.frameId,
                     routeId);
        }
        return;
    }

    const int srcWidth = ref->width;
    const int srcHeight = ref->height;
    const FrameStamp stamp = ref->stamp;

    ResultCallback cb;
    {
        std::lock_guard<std::mutex> lock(m_callbackMutex);
        cb = m_callback;
    }

    const std::vector<int> trackIds = m_trackers[routeId].Update(dets.detections);

    const double scaleX = static_cast<double>(srcWidth) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(srcHeight) / static_cast<double>(m_modelHeight);

    RouteFrameResult result;
    result.routeId = routeId;
    result.frameId = stamp.key.frameIndex;
    result.ptsUs = stamp.ptsUs;
    result.rawFrame.width = srcWidth;
    result.rawFrame.height = srcHeight;
    result.rawFrame.stamp = stamp;
    result.rawFrame.frameId = stamp.key.frameIndex;
    result.rawFrame.ptsUs = stamp.ptsUs;
    result.rawFrame.streamId = stamp.key.sourceId;
    if (cb) {
        result.rawFrame.buffer = ref->buffer;
        result.rawFrame.readyEvent = ref->readyEvent;
        result.rawFrame.pitch = ref->pitch;
        result.rawFrame.format = ref->format;
        result.rawFrame.frameRef = ref;
    }
    // Non-visual exit: drop our local FrameRef immediately when no pixel
    // callback needs it so NVDEC surfaces return to the decoder pool early.
    ref.reset();

    result.detections.reserve(dets.detections.size());
    result.trackIds.reserve(dets.detections.size());
    for (std::size_t i = 0; i < dets.detections.size(); ++i) {
        const int trackId = i < trackIds.size() ? trackIds[i] : -1;
        if (trackId < 0) {
            continue;
        }
        Detection d = dets.detections[i];
        d.box.x1 = static_cast<float>(d.box.x1 * scaleX);
        d.box.y1 = static_cast<float>(d.box.y1 * scaleY);
        d.box.x2 = static_cast<float>(d.box.x2 * scaleX);
        d.box.y2 = static_cast<float>(d.box.y2 * scaleY);
        result.detections.push_back(d);
        result.trackIds.push_back(trackId);
    }

    if (cb) {
        cb(result);
        // Release GPU buffer reference right after callback returns.
        result.rawFrame.buffer.reset();
        result.rawFrame.readyEvent.reset();
        result.rawFrame.ReleaseImageRef();
    }

    const bool needJson = m_jsonlFile.is_open() || (m_udpSocket != -1);
    if (needJson) {
        const std::string line = FormatJsonLine(result);
        if (m_jsonlFile.is_open()) {
            m_jsonlFile << line << '\n';
        }
        if (m_udpSocket != -1) {
            SendUdpLine(line);
        }
    }

    m_routeFrameCounts[routeId]->fetch_add(1, std::memory_order_relaxed);
    m_totalEmittedFrames.fetch_add(1, std::memory_order_relaxed);
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricEmittedTotal, 1);
    }
}

std::string StructuredOutputSink::FormatJsonLine(const RouteFrameResult& result) const {
    auto finiteOrZero = [](float v) -> double { return std::isfinite(v) ? static_cast<double>(v) : 0.0; };

    std::string out;
    out.reserve(160u + result.detections.size() * 64u);
    AppendJsonFormatted(out,
                        "{\"route\":%u,\"frame\":%llu,\"ptsUs\":%lld,\"w\":%d,\"h\":%d,\"dets\":[",
                        result.routeId,
                        static_cast<unsigned long long>(result.frameId),
                        static_cast<long long>(result.ptsUs),
                        result.rawFrame.width,
                        result.rawFrame.height);
    for (std::size_t i = 0; i < result.detections.size(); ++i) {
        const Detection& d = result.detections[i];
        const int tid = i < result.trackIds.size() ? result.trackIds[i] : -1;
        AppendJsonFormatted(out,
                            "%s{\"cls\":%d,\"tid\":%d,\"score\":%.3f,\"box\":[%.1f,%.1f,%.1f,%.1f]}",
                            i > 0 ? "," : "",
                            d.classId,
                            tid,
                            finiteOrZero(d.score),
                            finiteOrZero(d.box.x1),
                            finiteOrZero(d.box.y1),
                            finiteOrZero(d.box.x2),
                            finiteOrZero(d.box.y2));
    }
    if (!result.cascade) {
        out += "]}";
        return out;
    }
    AppendJsonFormatted(out,
                        "],\"cascade\":true,\"stream\":%u,\"camera\":%u,\"frameId\":%llu,"
                        "\"attrs\":[",
                        result.streamId,
                        result.cameraId,
                        static_cast<unsigned long long>(result.frameId));
    auto appendDetection = [&](const Detection& d) {
        AppendJsonFormatted(out,
                            "{\"cls\":%d,\"score\":%.3f,"
                            "\"box\":[%.1f,%.1f,%.1f,%.1f]}",
                            d.classId,
                            finiteOrZero(d.score),
                            finiteOrZero(d.box.x1),
                            finiteOrZero(d.box.y1),
                            finiteOrZero(d.box.x2),
                            finiteOrZero(d.box.y2));
    };
    for (std::size_t i = 0; i < result.detectionAttrs.size(); ++i) {
        const DetectionAttr& a = result.detectionAttrs[i];
        AppendJsonFormatted(out,
                            "%s{\"frame\":%llu,\"camera\":%u,\"stream\":%u,"
                            "\"hasPrimary\":%s,\"primaryIndex\":%u,"
                            "\"hasSecondary\":%s,\"kind\":%d,\"classId\":%d,"
                            "\"score\":%.3f,\"transform\":{\"srcW\":%d,\"srcH\":%d,"
                            "\"dstW\":%d,\"dstH\":%d,\"sx\":%.6f,\"sy\":%.6f,"
                            "\"ox\":%.3f,\"oy\":%.3f},\"primaryVersion\":",
                            i > 0 ? "," : "",
                            static_cast<unsigned long long>(a.frameId),
                            a.cameraId,
                            a.streamId,
                            a.hasPrimary ? "true" : "false",
                            a.detectionIndex,
                            a.hasSecondary ? "true" : "false",
                            static_cast<int>(a.kind),
                            a.classId,
                            finiteOrZero(a.score),
                            a.transform.srcWidth,
                            a.transform.srcHeight,
                            a.transform.dstWidth,
                            a.transform.dstHeight,
                            finiteOrZero(a.transform.scaleX),
                            finiteOrZero(a.transform.scaleY),
                            finiteOrZero(a.transform.offsetX),
                            finiteOrZero(a.transform.offsetY));
        AppendJsonString(out, a.primaryModelVersion);
        out += ",\"secondaryVersion\":";
        AppendJsonString(out, a.secondaryModelVersion);
        if (a.hasPrimary) {
            out += ",\"primary\":";
            appendDetection(a.primary);
        }
        out += ",\"classScores\":[";
        for (std::size_t k = 0; k < a.classScores.size(); ++k) {
            AppendJsonFormatted(out, "%s%.6f", k > 0 ? "," : "", finiteOrZero(a.classScores[k]));
        }
        out += "],\"poses\":[";
        for (std::size_t p = 0; p < a.poses.size(); ++p) {
            const PoseDetection& pose = a.poses[p];
            if (p > 0)
                out.push_back(',');
            AppendJsonFormatted(out,
                                "{\"score\":%.3f,\"box\":[%.1f,%.1f,%.1f,%.1f],"
                                "\"keypoints\":[",
                                finiteOrZero(pose.score),
                                finiteOrZero(pose.box.x1),
                                finiteOrZero(pose.box.y1),
                                finiteOrZero(pose.box.x2),
                                finiteOrZero(pose.box.y2));
            for (std::size_t q = 0; q < pose.keypoints.size(); ++q) {
                AppendJsonFormatted(out,
                                    "%s[%.1f,%.1f,%.3f]",
                                    q > 0 ? "," : "",
                                    finiteOrZero(pose.keypoints[q].x),
                                    finiteOrZero(pose.keypoints[q].y),
                                    finiteOrZero(pose.keypoints[q].score));
            }
            out += "]}";
        }
        out += "],\"subDets\":[";
        for (std::size_t s = 0; s < a.subDetections.size(); ++s) {
            if (s > 0)
                out.push_back(',');
            appendDetection(a.subDetections[s]);
        }
        out += "]";
        out += "}";
    }
    out += "]}";
    return out;
}

bool StructuredOutputSink::OpenUdpSocket() {
    CloseUdpSocket();
    std::string host;
    std::uint16_t portNum = 0;
    if (!ParseHostPort(m_metaUdpEndpoint, host, portNum)) {
        LOG_ERROR("StructuredOutputSink '{}': invalid UDP endpoint '{}'", GetModuleName(), m_metaUdpEndpoint);
        return false;
    }
    const std::string port = std::to_string(portNum);

#ifdef _WIN32
    WSADATA wsaData = {};
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        LOG_ERROR("StructuredOutputSink '{}': WSAStartup failed", GetModuleName());
        return false;
    }
    m_wsaInitialized = true;
#endif

    struct addrinfo hints = {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_DGRAM;
    hints.ai_protocol = IPPROTO_UDP;

    struct addrinfo* res = nullptr;
    const int gaiErr = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (gaiErr != 0 || res == nullptr) {
        LOG_ERROR(
            "StructuredOutputSink '{}': getaddrinfo('{}', '{}') failed (err={})", GetModuleName(), host, port, gaiErr);
        CloseUdpSocket();
        return false;
    }

    bool opened = false;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
#ifdef _WIN32
        SOCKET sock = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (sock == INVALID_SOCKET) {
            continue;
        }
        u_long nonBlocking = 1;
        ioctlsocket(sock, FIONBIO, &nonBlocking);
        m_udpSocket = static_cast<std::intptr_t>(sock);
#else
        int sock = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (sock < 0) {
            continue;
        }
        m_udpSocket = static_cast<std::intptr_t>(sock);
#endif
        m_udpTargetAddr.resize(static_cast<std::size_t>(p->ai_addrlen));
        std::memcpy(m_udpTargetAddr.data(), p->ai_addr, static_cast<std::size_t>(p->ai_addrlen));
        opened = true;
        break;
    }
    freeaddrinfo(res);

    if (!opened) {
        LOG_ERROR("StructuredOutputSink '{}': failed to open UDP socket for '{}'", GetModuleName(), m_metaUdpEndpoint);
        CloseUdpSocket();
        return false;
    }
    return true;
}

void StructuredOutputSink::CloseUdpSocket() {
    if (m_udpSocket != -1) {
#ifdef _WIN32
        closesocket(static_cast<SOCKET>(m_udpSocket));
#else
        close(static_cast<int>(m_udpSocket));
#endif
        m_udpSocket = -1;
    }
    m_udpTargetAddr.clear();
#ifdef _WIN32
    if (m_wsaInitialized) {
        WSACleanup();
        m_wsaInitialized = false;
    }
#endif
}

void StructuredOutputSink::SendUdpLine(const std::string& jsonLine) {
    if (m_udpSocket == -1 || m_udpTargetAddr.empty()) {
        return;
    }
    const auto* addr = reinterpret_cast<const struct sockaddr*>(m_udpTargetAddr.data());
    const int addrLen = static_cast<int>(m_udpTargetAddr.size());
#ifdef _WIN32
    const int sent =
        sendto(static_cast<SOCKET>(m_udpSocket), jsonLine.data(), static_cast<int>(jsonLine.size()), 0, addr, addrLen);
    const bool failed = (sent == SOCKET_ERROR);
#else
    const ssize_t sent = sendto(static_cast<int>(m_udpSocket),
                                jsonLine.data(),
                                jsonLine.size(),
                                MSG_DONTWAIT,
                                addr,
                                static_cast<socklen_t>(addrLen));
    const bool failed = (sent < 0);
#endif
    if (failed) {
        ++m_udpSendErrors;
        if (m_udpSendErrors == 1u || (m_udpSendErrors % 1000u) == 0u) {
            LOG_WARN("StructuredOutputSink '{}': UDP sendto '{}' failed (total errors={})",
                     GetModuleName(),
                     m_metaUdpEndpoint,
                     m_udpSendErrors);
        }
    }
}

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

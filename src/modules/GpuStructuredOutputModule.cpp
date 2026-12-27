#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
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

} // namespace

bool GpuStructuredOutputModule::ParseHostPort(const std::string& endpoint,
                                              std::string& host,
                                              std::uint16_t& port) {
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
        if (rawHost.empty() || rawHost.find('[') != std::string::npos ||
            rawHost.find(']') != std::string::npos) {
            return false;
        }
    } else {
        if (rawHost.empty() || rawHost.find(':') != std::string::npos) {
            return false;
        }
    }

    for (std::size_t i = 0; i < rawHost.size(); ++i) {
        const char ch = rawHost[i];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            return false;
        }
    }

    if (portStr.empty() || portStr.size() > 5u) {
        return false;
    }
    unsigned long portNum = 0;
    for (std::size_t i = 0; i < portStr.size(); ++i) {
        const char ch = portStr[i];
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

GpuStructuredOutputModule::GpuStructuredOutputModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricEmittedTotal(GetModuleName() + ".emittedTotal"),
      m_metricMissingFrameRefTotal(GetModuleName() + ".missingFrameRefTotal"),
      m_metricStaleRouteEpochDroppedTotal(GetModuleName() + ".staleRouteEpochDroppedTotal"),
      m_metricImplicitRouteEpochAdvanceTotal(GetModuleName() + ".implicitRouteEpochAdvanceTotal") {
    ResetRouteState();
}

GpuStructuredOutputModule::~GpuStructuredOutputModule() {
    if (m_jsonlFile.is_open()) {
        m_jsonlFile.flush();
        m_jsonlFile.close();
    }
    CloseUdpSocket();
}

ModuleSchema GpuStructuredOutputModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "GpuStructuredOutputModule";
    schema.description = "Zero-FrameCache structured detection/tracking sink with FrameRef early release, dynamic route hotplug, callback, JSONL and UDP output.";
    schema.params = {
        {"routeCount", ParamType::kInt, "1", "Initial static route count (>= 0; 0 for dynamic-only mode).", false},
        {"modelWidth", ParamType::kInt, "640", "Model input width used to scale boxes to source resolution (> 0).", false},
        {"modelHeight", ParamType::kInt, "640", "Model input height used to scale boxes to source resolution (> 0).", false},
        {"metaJsonlPath", ParamType::kString, "", "Optional output file path for per-frame JSONL metadata.", false},
        {"metaUdpEndpoint", ParamType::kString, "", "Optional UDP endpoint in host:port or [ipv6]:port format.", false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"enableGpuTiming", ParamType::kBool, "false", "Enable per-call GPU timing metrics.", false},
    };
    return schema;
}

void GpuStructuredOutputModule::ResetRouteState() {
    m_activeRoutes.clear();
    m_epochTracker.Reset();
    m_dynamicMode = (m_routeCount == 0);
    {
        std::lock_guard<std::mutex> lock(m_countsMutex);
        m_routeFrameCounts.clear();
        for (std::size_t i = 0; i < m_routeCount; ++i) {
            const std::uint32_t routeId = static_cast<std::uint32_t>(i);
            m_activeRoutes.emplace(routeId, RouteState());
            m_epochTracker.OnRouteAdded(routeId, 0u);
            m_routeFrameCounts.emplace(routeId, 0u);
        }
    }
}

ErrorCode GpuStructuredOutputModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    const int routeCount = config.GetValueOrDefault<int>("routeCount", static_cast<int>(m_routeCount));
    const int modelWidth = config.GetValueOrDefault<int>("modelWidth", m_modelWidth);
    const int modelHeight = config.GetValueOrDefault<int>("modelHeight", m_modelHeight);
    const std::string jsonlPath = config.GetValueOrDefault<std::string>("metaJsonlPath", m_metaJsonlPath);
    const std::string udpEndpoint = config.GetValueOrDefault<std::string>("metaUdpEndpoint", m_metaUdpEndpoint);

    if (routeCount < 0) {
        LOG_ERROR("GpuStructuredOutputModule '{}': invalid routeCount {} (must be >= 0)",
                  GetModuleName(), routeCount);
        return ErrorCode::FAILURE;
    }
    if (modelWidth <= 0 || modelHeight <= 0) {
        LOG_ERROR("GpuStructuredOutputModule '{}': invalid model size {}x{}",
                  GetModuleName(), modelWidth, modelHeight);
        return ErrorCode::FAILURE;
    }
    if (!udpEndpoint.empty()) {
        std::string host;
        std::uint16_t port = 0;
        if (!ParseHostPort(udpEndpoint, host, port)) {
            LOG_ERROR("GpuStructuredOutputModule '{}': invalid metaUdpEndpoint '{}'",
                      GetModuleName(), udpEndpoint);
            return ErrorCode::FAILURE;
        }
    }

    m_routeCount = static_cast<std::size_t>(routeCount);
    ResetRouteState();
    m_modelWidth = modelWidth;
    m_modelHeight = modelHeight;
    m_metaJsonlPath = jsonlPath;
    m_metaUdpEndpoint = udpEndpoint;
    return ErrorCode::SUCCESS;
}

void GpuStructuredOutputModule::SetCallback(ResultCallback cb) {
    std::lock_guard<std::mutex> lock(m_callbackMutex);
    m_callback = std::move(cb);
}

void GpuStructuredOutputModule::SetControlCallback(ControlCallback cb) {
    std::lock_guard<std::mutex> lock(m_callbackMutex);
    m_controlCallback = std::move(cb);
}

std::size_t GpuStructuredOutputModule::ActiveRouteCount() const {
    std::lock_guard<std::mutex> lock(m_countsMutex);
    return m_routeFrameCounts.size();
}

std::vector<std::uint64_t> GpuStructuredOutputModule::GetRouteFrameCounts() const {
    std::lock_guard<std::mutex> lock(m_countsMutex);
    std::vector<std::uint64_t> counts(m_routeCount, 0u);
    for (std::size_t i = 0; i < m_routeCount; ++i) {
        const auto it = m_routeFrameCounts.find(static_cast<std::uint32_t>(i));
        if (it != m_routeFrameCounts.end()) {
            counts[i] = it->second;
        }
    }
    return counts;
}

std::uint64_t GpuStructuredOutputModule::GetRouteFrameCount(std::uint32_t routeId) const {
    std::lock_guard<std::mutex> lock(m_countsMutex);
    const auto it = m_routeFrameCounts.find(routeId);
    return it != m_routeFrameCounts.end() ? it->second : 0u;
}

std::uint64_t GpuStructuredOutputModule::GetTotalEmittedFrames() const {
    return m_totalEmittedFrames.load(std::memory_order_relaxed);
}

std::size_t GpuStructuredOutputModule::GetLastDetectionCount() const {
    return m_lastDetectionCount.load(std::memory_order_relaxed);
}

ErrorCode GpuStructuredOutputModule::OnGpuInit() {
    ResetRouteState();
    m_totalEmittedFrames.store(0, std::memory_order_relaxed);
    m_lastDetectionCount.store(0, std::memory_order_relaxed);
    m_udpSendErrors = 0;

    if (!m_metaJsonlPath.empty()) {
        m_jsonlFile.open(m_metaJsonlPath.c_str(), std::ios::out | std::ios::trunc);
        if (!m_jsonlFile.is_open()) {
            LOG_ERROR("GpuStructuredOutputModule '{}': failed to open metaJsonlPath '{}'",
                      GetModuleName(), m_metaJsonlPath);
            return ErrorCode::FAILURE;
        }
    }
    if (!m_metaUdpEndpoint.empty()) {
        if (!OpenUdpSocket()) {
            if (m_jsonlFile.is_open()) {
                m_jsonlFile.close();
            }
            return ErrorCode::FAILURE;
        }
    }
    return ErrorCode::SUCCESS;
}

ErrorCode GpuStructuredOutputModule::OnGpuDeInit() {
    if (m_jsonlFile.is_open()) {
        m_jsonlFile.flush();
        m_jsonlFile.close();
    }
    CloseUdpSocket();
    m_activeRoutes.clear();
    m_epochTracker.Reset();
    {
        std::lock_guard<std::mutex> lock(m_countsMutex);
        m_routeFrameCounts.clear();
    }
    return ErrorCode::SUCCESS;
}

void GpuStructuredOutputModule::HandleRouteControl(const GpuRouteControlSignal& ctrl) {
    m_dynamicMode = true;
    auto ctx = GetContext();

    if (ctrl.kind == GpuRouteControlKind::kRouteAdded) {
        if (m_epochTracker.OnRouteAdded(ctrl.routeId, ctrl.routeEpoch)) {
            m_activeRoutes[ctrl.routeId] = RouteState();
            std::lock_guard<std::mutex> lock(m_countsMutex);
            m_routeFrameCounts[ctrl.routeId] = 0u;
        } else if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
        }
    } else if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
        if (m_epochTracker.OnRouteRemoved(ctrl.routeId, ctrl.routeEpoch)) {
            m_activeRoutes.erase(ctrl.routeId);
            std::lock_guard<std::mutex> lock(m_countsMutex);
            m_routeFrameCounts.erase(ctrl.routeId);
        }
    }

    ControlCallback ctrlCb;
    {
        std::lock_guard<std::mutex> lock(m_callbackMutex);
        ctrlCb = m_controlCallback;
    }
    if (ctrlCb) {
        ctrlCb(ctrl);
    }
}

void GpuStructuredOutputModule::ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        HandleRouteControl(*ctrl);
        return;
    }

    if (const auto* batch = inputMessage.BorrowPtr<DetectionBatch>()) {
        const bool hasRouteIds = batch->routeIds.size() == batch->items.size();
        std::size_t batchDetCount = 0;
        for (std::size_t i = 0; i < batch->items.size(); ++i) {
            std::uint32_t routeId = 0;
            if (hasRouteIds) {
                routeId = batch->routeIds[i];
            } else if (!m_dynamicMode && batch->items.size() == m_routeCount) {
                routeId = static_cast<std::uint32_t>(i);
            } else {
                routeId = batch->items[i].streamId;
            }
            batchDetCount += batch->items[i].detections.size();
            EmitRouteDetections(routeId, batch->items[i]);
        }
        m_lastDetectionCount.store(batchDetCount, std::memory_order_relaxed);
        return;
    }

    if (const auto* single = inputMessage.BorrowPtr<FrameDetections>()) {
        const std::uint32_t routeId =
            (single->streamId != 0 || single->stamp.key.sourceId == 0)
                ? single->streamId
                : single->stamp.key.sourceId;
        m_lastDetectionCount.store(single->detections.size(), std::memory_order_relaxed);
        EmitRouteDetections(routeId, *single);
        return;
    }

    LOG_WARN("GpuStructuredOutputModule '{}': expected DetectionBatch or FrameDetections, got {}",
             GetModuleName(), inputMessage.ToString());
}

void GpuStructuredOutputModule::EmitRouteDetections(std::uint32_t routeId,
                                                    const FrameDetections& dets) {
    auto ctx = GetContext();
    FrameRef ref = dets.frameRef;

    std::uint64_t routeEpoch = dets.stamp.key.routeEpoch;
    if (routeEpoch == 0 && ref) {
        routeEpoch = ref->stamp.key.routeEpoch;
    }

    // Drop stale-epoch frames immediately and release FrameRef without recreating state.
    if (m_epochTracker.IsClosedOrStale(routeId, routeEpoch)) {
        ref.reset();
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
        }
        return;
    }

    if (!m_dynamicMode && routeEpoch == 0 && m_activeRoutes.find(routeId) == m_activeRoutes.end()) {
        ref.reset();
        LOG_WARN("GpuStructuredOutputModule '{}': dropping item for unknown route {} ({} routes)",
                 GetModuleName(), routeId, m_routeCount);
        return;
    }

    std::uint64_t prevEpoch = 0;
    const RouteEpochVerdict verdict = m_epochTracker.EvaluateFrame(routeId, routeEpoch, &prevEpoch);
    if (verdict == RouteEpochVerdict::kDropStale) {
        ref.reset();
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, 1);
        }
        return;
    }
    if (verdict == RouteEpochVerdict::kImplicitAdvance) {
        LOG_WARN("GpuStructuredOutputModule '{}': implicit routeEpoch advance for route {} ({} -> {})",
                 GetModuleName(), routeId, prevEpoch, routeEpoch);
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricImplicitRouteEpochAdvanceTotal, 1);
        }
        m_activeRoutes[routeId] = RouteState();
        std::lock_guard<std::mutex> lock(m_countsMutex);
        m_routeFrameCounts[routeId] = 0u;
    }

    auto routeIt = m_activeRoutes.find(routeId);
    if (routeIt == m_activeRoutes.end()) {
        routeIt = m_activeRoutes.emplace(routeId, RouteState()).first;
        std::lock_guard<std::mutex> lock(m_countsMutex);
        m_routeFrameCounts.emplace(routeId, 0u);
    }
    RouteState& routeState = routeIt->second;

    if (!ref || !ref->IsValid() || ref->width <= 0 || ref->height <= 0) {
        ref.reset();
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricMissingFrameRefTotal, 1);
        }
        if (!routeState.missingFrameReported) {
            routeState.missingFrameReported = true;
            LOG_WARN("GpuStructuredOutputModule '{}': missing or invalid FrameRef for frame {} on route {}",
                     GetModuleName(), dets.frameId, routeId);
        }
        return;
    }

    ResultCallback cb;
    {
        std::lock_guard<std::mutex> lock(m_callbackMutex);
        cb = m_callback;
    }

    if (cb) {
        if (ref->readyEvent) {
            RequireInputReady(ref->readyEvent);
            if (!ref->readyEvent->Synchronize()) {
                throw std::runtime_error("GpuStructuredOutputModule '" + GetModuleName() +
                                         "' failed to synchronize input readyEvent before CPU callback");
            }
        } else if (ref->buffer && ref->buffer->Type() == MemoryType::kDevice) {
            throw std::runtime_error("GpuStructuredOutputModule '" + GetModuleName() +
                                     "' requires readyEvent on device FrameRef before invoking CPU callback (ADR-001)");
        }
    }

    const int srcWidth = ref->width;
    const int srcHeight = ref->height;
    FrameStamp stamp = ref->stamp;
    if (stamp.key.routeEpoch == 0 && dets.stamp.key.routeEpoch != 0) {
        stamp.key.routeEpoch = dets.stamp.key.routeEpoch;
    }

    const std::vector<int> trackIds = routeState.tracker.Update(dets.detections);

    const double scaleX = static_cast<double>(srcWidth) / static_cast<double>(m_modelWidth);
    const double scaleY = static_cast<double>(srcHeight) / static_cast<double>(m_modelHeight);

    StructuredFrameResult result;
    result.routeId = routeId;
    result.stamp = stamp;
    result.frameWidth = srcWidth;
    result.frameHeight = srcHeight;
    if (cb) {
        result.frameRef = ref;
    }
    // Non-visual exit: drop our local FrameRef immediately when no callback needs it.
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
        result.ReleaseImageRef();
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

    {
        std::lock_guard<std::mutex> lock(m_countsMutex);
        m_routeFrameCounts[routeId] += 1u;
    }
    m_totalEmittedFrames.fetch_add(1, std::memory_order_relaxed);
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricEmittedTotal, 1);
    }
}

std::string GpuStructuredOutputModule::FormatJsonLine(const StructuredFrameResult& result) const {
    auto finiteOrZero = [](float v) -> double {
        return std::isfinite(v) ? static_cast<double>(v) : 0.0;
    };

    std::string out;
    out.reserve(180u + result.detections.size() * 64u);
    AppendJsonFormatted(out,
                        "{\"route\":%u,\"routeEpoch\":%llu,\"epoch\":%llu,\"frame\":%llu,\"ptsUs\":%lld,\"w\":%d,\"h\":%d,\"dets\":[",
                        result.routeId,
                        static_cast<unsigned long long>(result.stamp.key.routeEpoch),
                        static_cast<unsigned long long>(result.stamp.key.epoch),
                        static_cast<unsigned long long>(result.stamp.key.frameIndex),
                        static_cast<long long>(result.stamp.ptsUs),
                        result.frameWidth,
                        result.frameHeight);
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
    out += "]}";
    return out;
}

bool GpuStructuredOutputModule::OpenUdpSocket() {
    CloseUdpSocket();
    std::string host;
    std::uint16_t portNum = 0;
    if (!ParseHostPort(m_metaUdpEndpoint, host, portNum)) {
        return false;
    }
    const std::string port = std::to_string(portNum);

#ifdef _WIN32
    WSADATA wsaData = {};
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        return false;
    }
    m_wsaInitialized = true;
#endif

    struct addrinfo hints = {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_DGRAM;
    hints.ai_protocol = IPPROTO_UDP;

    struct addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || res == nullptr) {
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
        CloseUdpSocket();
        return false;
    }
    return true;
}

void GpuStructuredOutputModule::CloseUdpSocket() {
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

void GpuStructuredOutputModule::SendUdpLine(const std::string& jsonLine) {
    if (m_udpSocket == -1 || m_udpTargetAddr.empty()) {
        return;
    }
    const auto* addr = reinterpret_cast<const struct sockaddr*>(m_udpTargetAddr.data());
    const int addrLen = static_cast<int>(m_udpTargetAddr.size());
#ifdef _WIN32
    const int sent = sendto(static_cast<SOCKET>(m_udpSocket),
                            jsonLine.data(),
                            static_cast<int>(jsonLine.size()),
                            0,
                            addr,
                            addrLen);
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
    }
}

} // namespace gpu
} // namespace nexusflow

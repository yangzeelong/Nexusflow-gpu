#ifndef NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP

#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/framework/GpuModuleBase.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Formal structured output sink (v0.4.0).
///
/// Consumes `FrameResultBatch` (read-only via `BorrowPtr`) and in-band
/// `GpuRouteControlSignal`, reads original frame geometry and optional lossless
/// GPU frame buffers strictly via `FrameResult::frameRef` (zero FrameCache,
/// zero embedded tracker, zero model-to-source rescaling), emits lossless
/// `FrameResult` (including `AttrInfo::feature` and `frameRef`) to an optional
/// C++ `ResultCallback`, formats `schemaVersion: 2` JSONL/UDP output (omitting
/// `AttrInfo::feature` and enforcing the 60 KB UDP datagram limit), and
/// releases `FrameRef` immediately on non-visual exits.
///
/// Dynamic route hotplug (Scheme B):
/// - Uses `unordered_map` for active route state separated from persistent
///   `closedEpochs` tombstones (`RouteEpochTracker`).
/// - On `kRouteRemoved(r, E)`: cleans route state/counts and persists tombstone.
/// - Drops late `<= closedEpoch` frames immediately without retaining `FrameRef`.
class GpuStructuredOutputModule : public GpuModuleBase {
public:
    using ResultCallback = std::function<void(const FrameResult&)>;
    using ControlCallback = std::function<void(const GpuRouteControlSignal&)>;

    explicit GpuStructuredOutputModule(std::string name, int defaultDeviceId = 0);
    ~GpuStructuredOutputModule() override;

    ErrorCode Configure(const Config& config) override;

    static ModuleSchema GetSchema();

    /// Maximum JSONL line size permitted for a single UDP datagram (60 KiB).
    static std::size_t MaxUdpPayloadBytes() { return 60u * 1024u; }

    /// Strictly parses `host:port` or `[ipv6]:port`.
    static bool ParseHostPort(const std::string& endpoint, std::string& host, std::uint16_t& port);

    /// Formats a FrameResult into a single-line schemaVersion=2 JSON object.
    static std::string FormatJsonLine(const FrameResult& result);

    void SetCallback(ResultCallback cb);
    void SetControlCallback(ControlCallback cb);

    std::size_t RouteCount() const { return m_routeCount; }
    std::size_t ActiveRouteCount() const;
    std::vector<std::uint64_t> GetRouteFrameCounts() const;
    std::uint64_t GetRouteFrameCount(std::uint32_t routeId) const;
    std::uint64_t GetTotalEmittedFrames() const;
    std::size_t GetLastObjectCount() const;
    std::size_t GetLastDetectionCount() const { return GetLastObjectCount(); }
    std::uint64_t GetUdpOversizedDroppedCount() const;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    struct RouteState {
        bool missingFrameReported = false;
    };

    void ResetRouteState();
    void HandleRouteControl(const GpuRouteControlSignal& ctrl);
    void EmitFrameResult(const FrameResult& frame);
    bool OpenUdpSocket();
    void CloseUdpSocket();
    void SendUdpLine(const std::string& jsonLine);

    std::size_t m_routeCount = 1;
    bool m_dynamicMode = false;
    std::unordered_map<std::uint32_t, RouteState> m_activeRoutes;
    RouteEpochTracker m_epochTracker;

    std::string m_metaJsonlPath;
    std::string m_metaUdpEndpoint;

    std::ofstream m_jsonlFile;

    std::intptr_t m_udpSocket = -1;
    bool m_wsaInitialized = false;
    std::vector<std::uint8_t> m_udpTargetAddr;
    std::uint64_t m_udpSendErrors = 0;
    std::atomic<std::uint64_t> m_udpOversizedDropped{0};

    mutable std::mutex m_callbackMutex;
    ResultCallback m_callback;
    ControlCallback m_controlCallback;

    mutable std::mutex m_countsMutex;
    std::unordered_map<std::uint32_t, std::uint64_t> m_routeFrameCounts;
    std::atomic<std::uint64_t> m_totalEmittedFrames{0};
    std::atomic<std::size_t> m_lastObjectCount{0};

    std::string m_metricEmittedTotal;
    std::string m_metricMissingFrameRefTotal;
    std::string m_metricStaleRouteEpochDroppedTotal;
    std::string m_metricImplicitRouteEpochAdvanceTotal;
    std::string m_metricUnknownMessagesTotal;
    std::string m_metricUdpOversizedDroppedTotal;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP

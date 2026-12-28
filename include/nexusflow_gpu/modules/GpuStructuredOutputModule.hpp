#ifndef NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP

#include <nexusflow_gpu/modules/ByteTrackModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/ops/CascadeTypes.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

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

/// Lossless raw GPU frame metadata/handle + source-space structured results.
///
/// Legacy DetectionBatch/FrameDetections inputs populate detections/trackIds.
/// A final DetectionAttrBatch populates detectionAttrs and sets cascade=true;
/// in that mode detections contains every primary detection without scaling or
/// ByteTrack filtering (trackIds may contain -1), and detectionAttrs is the
/// authoritative lossless representation of primary and ROI secondary results.
struct StructuredFrameResult {
    std::uint32_t routeId = 0;
    std::uint32_t streamId = 0;
    std::uint32_t cameraId = 0;
    std::uint64_t frameId = 0;
    FrameStamp stamp;
    int frameWidth = 0;
    int frameHeight = 0;
    /// Populated only while invoking the C++ callback when a FrameRef is present;
    /// immediately released on non-visual JSONL/UDP exits to return NVDEC surfaces early.
    FrameRef frameRef;
    std::vector<Detection> detections;
    std::vector<int> trackIds;
    std::vector<DetectionAttr> detectionAttrs;
    bool cascade = false;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Formal M1/v0.2.0 structured output sink (ADR-001 / ADR-002).
///
/// Consumes `DetectionBatch`, `FrameDetections`, final `DetectionAttrBatch`, and in-band
/// `GpuRouteControlSignal`, reads original frame geometry and optional lossless
/// pixels strictly via `FrameRef` (zero FrameCache), runs per-route
/// `ByteTracker` in model space, maps boxes to source coordinates, emits
/// `StructuredFrameResult` to an optional C++ callback / JSONL file / UDP
/// endpoint, and releases `FrameRef` immediately on non-visual exits.
///
/// Dynamic route hotplug (v0.2.0):
/// - Uses `unordered_map` for active route state separated from persistent
///   `closedEpochs` tombstones (`RouteEpochTracker`).
/// - On `kRouteRemoved(r, E)`: cleans tracker & counts and persists tombstone.
/// - Drops late `<= closedEpoch` frames immediately and releases their `FrameRef`.
/// - Raw/internal cascade results (DetectBatchResult, PoseResult/PoseBatchResult,
///   ClassifyResult/ClassifyBatchResult) are rejected with an explicit warning;
///   only final DetectionAttrBatch is a public cascade sink input.
/// - A sink instance belongs to exactly one pipeline. Same-type pipelines need
///   separate instances or an explicit business tag outside framework metadata.
class GpuStructuredOutputModule : public GpuModuleBase {
public:
    using ResultCallback = std::function<void(const StructuredFrameResult&)>;
    using ControlCallback = std::function<void(const GpuRouteControlSignal&)>;

    explicit GpuStructuredOutputModule(std::string name, int defaultDeviceId = 0);
    ~GpuStructuredOutputModule() override;

    ErrorCode Configure(const Config& config) override;

    static ModuleSchema GetSchema();

    /// Strictly parses `host:port` or `[ipv6]:port`.
    static bool ParseHostPort(const std::string& endpoint,
                              std::string& host,
                              std::uint16_t& port);

    void SetCallback(ResultCallback cb);
    void SetControlCallback(ControlCallback cb);

    std::size_t RouteCount() const { return m_routeCount; }
    std::size_t ActiveRouteCount() const;
    std::vector<std::uint64_t> GetRouteFrameCounts() const;
    std::uint64_t GetRouteFrameCount(std::uint32_t routeId) const;
    std::uint64_t GetTotalEmittedFrames() const;
    std::size_t GetLastDetectionCount() const;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    struct RouteState {
        ByteTracker tracker;
        bool missingFrameReported = false;
    };

    void ResetRouteState();
    void HandleRouteControl(const GpuRouteControlSignal& ctrl);
    void EmitRouteDetections(std::uint32_t routeId, const FrameDetections& dets);
    void ProcessCascadeAttrs(const DetectionAttrBatch& attrs);
    void EmitCascadeFrame(const std::vector<DetectionAttr>& attrs);
    std::string FormatJsonLine(const StructuredFrameResult& result) const;
    bool OpenUdpSocket();
    void CloseUdpSocket();
    void SendUdpLine(const std::string& jsonLine);

    std::size_t m_routeCount = 1;
    bool m_dynamicMode = false;
    std::unordered_map<std::uint32_t, RouteState> m_activeRoutes;
    RouteEpochTracker m_epochTracker;

    int m_modelWidth = 640;
    int m_modelHeight = 640;
    std::string m_metaJsonlPath;
    std::string m_metaUdpEndpoint;

    std::ofstream m_jsonlFile;

    std::intptr_t m_udpSocket = -1;
    bool m_wsaInitialized = false;
    std::vector<std::uint8_t> m_udpTargetAddr;
    std::uint64_t m_udpSendErrors = 0;

    mutable std::mutex m_callbackMutex;
    ResultCallback m_callback;
    ControlCallback m_controlCallback;

    mutable std::mutex m_countsMutex;
    std::unordered_map<std::uint32_t, std::uint64_t> m_routeFrameCounts;
    std::atomic<std::uint64_t> m_totalEmittedFrames{0};
    std::atomic<std::size_t> m_lastDetectionCount{0};

    std::string m_metricEmittedTotal;
    std::string m_metricMissingFrameRefTotal;
    std::string m_metricStaleRouteEpochDroppedTotal;
    std::string m_metricImplicitRouteEpochAdvanceTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP

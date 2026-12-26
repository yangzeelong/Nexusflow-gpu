#ifndef NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP

#include <nexusflow_gpu/modules/ByteTrackModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Lossless raw GPU frame metadata/handle + source-space structured detections & track IDs.
struct StructuredFrameResult {
    std::uint32_t routeId = 0;
    FrameStamp stamp;
    int frameWidth = 0;
    int frameHeight = 0;
    /// Populated only while invoking the C++ callback when a FrameRef is present;
    /// immediately released on non-visual JSONL/UDP exits to return NVDEC surfaces early.
    FrameRef frameRef;
    std::vector<Detection> detections;
    std::vector<int> trackIds;

    void ReleaseImageRef() { frameRef.reset(); }
};

/// Formal M1 structured output sink (ADR-001).
///
/// Consumes `DetectionBatch` or `FrameDetections`, reads original frame geometry
/// and optional lossless pixels strictly via `FrameRef` (zero FrameCache),
/// runs per-route `ByteTracker` in model space, maps boxes to source coordinates,
/// emits `StructuredFrameResult` to an optional C++ callback / JSONL file / UDP
/// endpoint, and releases `FrameRef` immediately on non-visual exits.
class GpuStructuredOutputModule : public GpuModuleBase {
public:
    using ResultCallback = std::function<void(const StructuredFrameResult&)>;

    explicit GpuStructuredOutputModule(std::string name, int defaultDeviceId = 0);
    ~GpuStructuredOutputModule() override;

    ErrorCode Configure(const Config& config) override;

    static ModuleSchema GetSchema();

    /// Strictly parses `host:port` or `[ipv6]:port`.
    static bool ParseHostPort(const std::string& endpoint,
                              std::string& host,
                              std::uint16_t& port);

    void SetCallback(ResultCallback cb);

    std::size_t RouteCount() const { return m_routeCount; }
    std::vector<std::uint64_t> GetRouteFrameCounts() const;
    std::uint64_t GetTotalEmittedFrames() const;
    std::size_t GetLastDetectionCount() const;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void ResizeRouteState(std::size_t routeCount);
    void EmitRouteDetections(std::uint32_t routeId, const FrameDetections& dets);
    std::string FormatJsonLine(const StructuredFrameResult& result) const;
    bool OpenUdpSocket();
    void CloseUdpSocket();
    void SendUdpLine(const std::string& jsonLine);

    std::size_t m_routeCount = 1;
    std::vector<ByteTracker> m_trackers;
    std::vector<bool> m_missingFrameReported;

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

    std::vector<std::unique_ptr<std::atomic<std::uint64_t>>> m_routeFrameCounts;
    std::atomic<std::uint64_t> m_totalEmittedFrames{0};
    std::atomic<std::size_t> m_lastDetectionCount{0};

    std::string m_metricEmittedTotal;
    std::string m_metricMissingFrameRefTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_STRUCTURED_OUTPUT_MODULE_HPP

#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_STRUCTURED_OUTPUT_SINK_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_STRUCTURED_OUTPUT_SINK_HPP

#include "ByteTracker.hpp"

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/ops/CascadeTypes.hpp>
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
namespace demo {

/// Lossless raw GPU frame handle + source-space structured results.
///
/// Legacy DetectionBatch/FrameDetections inputs fill detections/trackIds.
/// A final DetectionAttrBatch sets cascade=true and fills detectionAttrs with
/// the complete lossless primary/secondary data; detections then holds every
/// primary detection in final source coordinates (including trackId -1).
///
/// The underlying pixel buffer in @ref rawFrame is never modified or downloaded
/// by @ref StructuredOutputSink.
struct RouteFrameResult {
    std::uint32_t routeId = 0;
    std::uint32_t streamId = 0;
    std::uint32_t cameraId = 0;
    std::uint64_t frameId = 0;
    std::int64_t ptsUs = 0;
    GpuFrame rawFrame;
    std::vector<Detection> detections;
    std::vector<int> trackIds;
    std::vector<DetectionAttr> detectionAttrs;
    bool cascade = false;
};

/// Mode 2.2 sink: pairs `DetectionBatch`, `FrameDetections` or final
/// `DetectionAttrBatch` with the original
/// lossless `GpuFrame` (via zero-copy FrameCache lookup), runs per-route
/// ByteTrack in model space, maps coordinates to original frame size, and emits
/// `RouteFrameResult` to a C++ callback and optional JSONL file / UDP endpoint.
class StructuredOutputSink : public GpuModuleBase {
public:
    using ResultCallback = std::function<void(const RouteFrameResult&)>;

    StructuredOutputSink(std::string name,
                         std::size_t routeCount,
                         int defaultDeviceId = 0);

    ~StructuredOutputSink() override;

    ErrorCode Configure(const Config& config) override;

    /// Strictly parses a `host:port` or `[ipv6]:port` UDP endpoint.
    /// Rejects empty hosts, unbracketed colons (bare IPv6), non-digit port
    /// characters (leading spaces, '+', '-'), and ports outside [1, 65535].
    static bool ParseHostPort(const std::string& endpoint,
                              std::string& host,
                              std::uint16_t& port);

    /// Registers an optional zero-copy C++ callback invoked on the sink worker
    /// thread for each emitted route frame.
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
    void EmitRouteDetections(std::uint32_t routeId, const FrameDetections& dets);
    void ProcessCascadeAttrs(const DetectionAttrBatch& attrs);
    void EmitCascadeGroup(std::uint32_t routeId, const std::vector<DetectionAttr>& attrs);
    std::string FormatJsonLine(const RouteFrameResult& result) const;
    bool OpenUdpSocket();
    void CloseUdpSocket();
    void SendUdpLine(const std::string& jsonLine);

    std::size_t m_routeCount = 0;
    std::vector<ByteTracker> m_trackers;
    std::vector<bool> m_missingFrameReported;

    int m_modelWidth = 640;
    int m_modelHeight = 640;
    std::string m_metaJsonlPath;
    std::string m_metaUdpEndpoint;

    std::ofstream m_jsonlFile;

    // Cross-platform UDP socket state (opaque integer handle + target address bytes).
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
    std::string m_metricCacheMissTotal;
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_STRUCTURED_OUTPUT_SINK_HPP

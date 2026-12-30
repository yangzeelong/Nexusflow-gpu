#ifndef NEXUSFLOW_GPU_MODULES_BYTE_TRACK_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_BYTE_TRACK_MODULE_HPP

#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"
#include "processing/ByteTracker.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Module.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace nexusflow {
namespace gpu {

/// Formal NexusFlow module wrapping per-route ByteTracker instances.
///
/// Consumes `FrameResultBatch` (read-only via `BorrowPtr`) and in-band
/// `GpuRouteControlSignal`, shallow-copies surviving `FrameResult` metadata
/// (`FrameRef` zero VRAM copy), tracks top-level objects (`parentIndex == -1`)
/// into `ObjectInfo::trackId` (leaving child objects untouched), and broadcasts
/// a new `FrameResultBatch` (single logical output per `Process()`, ADR-0004).
class ByteTrackModule : public Module {
public:
    explicit ByteTrackModule(std::string name);
    ~ByteTrackModule() override = default;

    ErrorCode Configure(const Config& config) override;
    ErrorCode Init() override;
    ErrorCode DeInit() override;
    void Process(Message& inputMessage) override;

    static ModuleSchema GetSchema();

    std::size_t ActiveRouteCount() const { return m_activeRoutes.size(); }

private:
    void HandleRouteControl(const GpuRouteControlSignal& ctrl);
    bool EvaluateAndPrepareRoute(std::uint32_t routeId, std::uint64_t routeEpoch);
    FrameResult TrackFrame(std::uint32_t routeId, const FrameResult& frame, std::uint64_t& activeTracksOut);

    ByteTracker::Params m_params;
    std::unordered_map<std::uint32_t, ByteTracker> m_activeRoutes;
    RouteEpochTracker m_epochTracker;
    std::string m_metricTrackedFramesTotal;
    std::string m_metricTrackedObjectsTotal;
    std::string m_metricStaleRouteEpochDroppedTotal;
    std::string m_metricImplicitRouteEpochAdvanceTotal;
    std::string m_metricUnknownMessagesTotal;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_BYTE_TRACK_MODULE_HPP

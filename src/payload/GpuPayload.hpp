#ifndef NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP
#define NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP

#include "core/GpuBuffer.hpp"
#include "core/GpuEvent.hpp"
#include "geometry/GeometryTypes.hpp"
#include "payload/FrameIdentity.hpp"

#include <nexusflow/Message.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

enum class PixelFormat {
    kUnknown = 0,
    kNV12,
    kRGB8,
    kBGR8,
    kRGBA8,
    kBGRA8,
    kRGBPlanarFP32,
};

enum class DataType {
    kUnknown = 0,
    kUInt8,
    kInt8,
    kInt32,
    kFloat16,
    kFloat32,
};

/// Returns byte size of one scalar element for @p dtype (0 for kUnknown).
std::size_t DataTypeSizeBytes(DataType dtype);

/// Immutable read-only original frame record referenced by FrameRef (ADR-001).
/// Replaces side-channel FrameCache for original image retention; non-visual
/// downstream sinks can drop their FrameRef via ReleaseImageRef() while keeping
/// the lightweight value-type FrameStamp.
struct FrameRecord {
    FrameStamp stamp;
    std::shared_ptr<GpuBuffer> buffer;
    std::shared_ptr<GpuEvent> readyEvent;
    int width = 0;
    int height = 0;
    int pitch = 0;
    PixelFormat format = PixelFormat::kUnknown;

    bool IsValid() const { return buffer != nullptr && buffer->IsValid(); }
};

using FrameRef = std::shared_ptr<const FrameRecord>;

/// Video/image frame residing in GPU memory.
///
/// Copying a GpuFrame (or broadcasting a Message holding it) only copies
/// shared_ptr handles (zero device memory copy). Independent device copies
/// are created explicitly via Message::Clone() -> CloneAble<GpuFrame>.
struct GpuFrame {
    std::shared_ptr<GpuBuffer> buffer;
    /// Optional event recorded by the producer stream; consumers should call
    /// stream.WaitEvent(*readyEvent) before reading @ref buffer.
    std::shared_ptr<GpuEvent> readyEvent;

    std::uint64_t frameId = 0;
    std::int64_t ptsUs = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;
    int width = 0;
    int height = 0;
    int pitch = 0;
    PixelFormat format = PixelFormat::kUnknown;

    FrameStamp EffectiveStamp() const { return ResolveFrameStamp(stamp, frameId, streamId, ptsUs); }
    void ReleaseImageRef() { frameRef.reset(); }
    bool IsValid() const { return buffer != nullptr && buffer->IsValid(); }
};

/// Multi-dimensional tensor residing in GPU memory.
struct GpuTensor {
    std::shared_ptr<GpuBuffer> buffer;
    std::shared_ptr<GpuEvent> readyEvent;

    std::vector<std::int64_t> shape;
    DataType dtype = DataType::kFloat32;
    std::string name;
    std::uint64_t frameId = 0;
    std::uint32_t streamId = 0;
    FrameStamp stamp;
    FrameRef frameRef;

    FrameStamp EffectiveStamp() const { return ResolveFrameStamp(stamp, frameId, streamId, 0); }
    void ReleaseImageRef() { frameRef.reset(); }
    std::size_t ElementCount() const;
    std::size_t ExpectedBytes() const;
    bool IsValid() const { return buffer != nullptr && buffer->IsValid(); }
};

/// Kind of in-band dynamic route lifecycle control signal (v0.2.0).
enum class GpuRouteControlKind {
    kRouteAdded = 0,
    kRouteRemoved = 1,
};

/// Explicit in-band route hotplug control message carried along the static DAG
/// (ADR-002 / v0.2.0). Guarantees single-route causal order:
///   kRouteAdded(E) < all frames of E < kRouteRemoved(E) < kRouteAdded(E').
struct GpuRouteControlSignal {
    GpuRouteControlKind kind = GpuRouteControlKind::kRouteAdded;
    std::uint32_t routeId = 0;
    std::uint64_t routeEpoch = 0;
    std::uint64_t controlSeq = 0;

    bool operator==(const GpuRouteControlSignal& other) const {
        return kind == other.kind && routeId == other.routeId && routeEpoch == other.routeEpoch &&
               controlSeq == other.controlSeq;
    }
    bool operator!=(const GpuRouteControlSignal& other) const { return !(*this == other); }
};

}  // namespace gpu

// --- Explicit deep-clone specializations for nexusflow::Message::Clone() ---

template <>
struct CloneAble<gpu::GpuFrame> {
    static gpu::GpuFrame Clone(const gpu::GpuFrame& src);
};

template <>
struct CloneAble<gpu::GpuTensor> {
    static gpu::GpuTensor Clone(const gpu::GpuTensor& src);
};

template <>
struct CloneAble<gpu::GpuRouteControlSignal> {
    static gpu::GpuRouteControlSignal Clone(const gpu::GpuRouteControlSignal& src);
};

}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PAYLOAD_GPU_PAYLOAD_HPP

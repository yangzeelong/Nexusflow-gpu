#ifndef NEXUSFLOW_GPU_PAYLOAD_FRAME_IDENTITY_HPP
#define NEXUSFLOW_GPU_PAYLOAD_FRAME_IDENTITY_HPP

#include <cstdint>

namespace nexusflow {
namespace gpu {

/// Lightweight, dependency-free frame identity key (ADR-001).
/// Uniquely identifies a decoded frame across stream reconnects/loops (`epoch`)
/// and skip/drop gaps (`frameIndex` is never renumbered).
struct FrameKey {
    std::uint32_t sourceId = 0;
    std::uint64_t epoch = 0;
    std::uint64_t frameIndex = 0;

    bool operator==(const FrameKey& other) const {
        return sourceId == other.sourceId && epoch == other.epoch && frameIndex == other.frameIndex;
    }
    bool operator!=(const FrameKey& other) const {
        return !(*this == other);
    }
};

/// Value-type frame identity + timing metadata carried across all downstream
/// GPU payloads without modifying core nexusflow::MessageMeta.
struct FrameStamp {
    FrameKey key;
    std::int64_t ptsUs = 0;
    std::int32_t timeBaseNum = 1;
    std::int32_t timeBaseDen = 1000000;

    bool operator==(const FrameStamp& other) const {
        return key == other.key && ptsUs == other.ptsUs &&
               timeBaseNum == other.timeBaseNum && timeBaseDen == other.timeBaseDen;
    }
    bool operator!=(const FrameStamp& other) const {
        return !(*this == other);
    }
};

/// Resolves a FrameStamp from an explicit stamp plus legacy frameId/streamId/ptsUs
/// fields so callers setting either form preserve accurate identity during Wave1->Wave2.
inline FrameStamp ResolveFrameStamp(const FrameStamp& stamp,
                                    std::uint64_t legacyFrameId,
                                    std::uint32_t legacyStreamId,
                                    std::int64_t legacyPtsUs = 0) {
    FrameStamp out = stamp;
    if (out.key.frameIndex == 0 && legacyFrameId != 0) {
        out.key.frameIndex = legacyFrameId;
    }
    if (out.key.sourceId == 0 && legacyStreamId != 0) {
        out.key.sourceId = legacyStreamId;
    }
    if (out.ptsUs == 0 && legacyPtsUs != 0) {
        out.ptsUs = legacyPtsUs;
    }
    return out;
}

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_PAYLOAD_FRAME_IDENTITY_HPP

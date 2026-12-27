#ifndef NEXUSFLOW_GPU_PAYLOAD_FRAME_IDENTITY_HPP
#define NEXUSFLOW_GPU_PAYLOAD_FRAME_IDENTITY_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace nexusflow {
namespace gpu {

/// Lightweight, dependency-free frame identity key (ADR-001 / v0.2.0).
/// Uniquely identifies a decoded frame across stream reconnects/loops (`epoch`),
/// skip/drop gaps (`frameIndex` is never renumbered), and dynamic route hotplug
/// generations (`routeEpoch`, strictly appended at the end for aggregate init
/// compatibility).
///
/// Note: Appending `routeEpoch` increases `sizeof(FrameKey)` (v0.x ABI change).
struct FrameKey {
    std::uint32_t sourceId = 0;      // Route ID (may be reused after removal)
    std::uint64_t epoch = 0;         // NexStream single-instance reconnect/loop streamEpoch
    std::uint64_t frameIndex = 0;    // NexStream single-instance decoded frameIndex
    std::uint64_t routeEpoch = 0;    // Appended at end: monotonic never-reset route hotplug epoch (1, 2, 3...)

    bool operator==(const FrameKey& other) const {
        return sourceId == other.sourceId && epoch == other.epoch &&
               frameIndex == other.frameIndex && routeEpoch == other.routeEpoch;
    }
    bool operator!=(const FrameKey& other) const {
        return !(*this == other);
    }
};

/// Hash functor for FrameKey covering all four identity fields including routeEpoch.
struct FrameKeyHash {
    std::size_t operator()(const FrameKey& key) const noexcept {
        std::size_t h = std::hash<std::uint32_t>{}(key.sourceId);
        auto mix = [&h](std::uint64_t v) {
            const std::size_t hv = std::hash<std::uint64_t>{}(v);
            h ^= hv + static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) + (h << 6) + (h >> 2);
        };
        mix(key.epoch);
        mix(key.frameIndex);
        mix(key.routeEpoch);
        return h;
    }
};

/// Formats FrameKey for logging and diagnostics, including routeEpoch.
inline std::string ToString(const FrameKey& key) {
    std::ostringstream oss;
    oss << "FrameKey{sourceId=" << key.sourceId
        << ", epoch=" << key.epoch
        << ", frameIndex=" << key.frameIndex
        << ", routeEpoch=" << key.routeEpoch << "}";
    return oss.str();
}

inline std::ostream& operator<<(std::ostream& os, const FrameKey& key) {
    return os << ToString(key);
}

/// Snapshot of a single route's epoch & tombstone state.
/// Explicitly distinguishes "never closed" (`hasClosedEpoch == false`) from
/// "closed at epoch 0" (`hasClosedEpoch == true && closedEpoch == 0`).
struct RouteEpochState {
    bool isActive = false;
    std::uint64_t activeEpoch = 0;
    bool hasClosedEpoch = false;
    std::uint64_t closedEpoch = 0;

    bool IsStale(std::uint64_t routeEpoch) const {
        return hasClosedEpoch && routeEpoch <= closedEpoch;
    }
};

/// Classification of an incoming frame's routeEpoch against active and tombstone tables.
enum class RouteEpochVerdict {
    kAccept = 0,          // Matches active epoch (or static routeEpoch==0 never closed)
    kDropStale = 1,       // Matches tombstone (<= closedEpoch) or older than activeEpoch
    kImplicitAdvance = 2, // Unexpectedly higher epoch without prior kRouteAdded; reset & advance
};

/// Separates active route epoch state (`activeRoutes`) from persistent tombstone
/// records (`closedEpochs`). Tombstones are NEVER evicted when a route slot is
/// removed and persist until `Reset()` (`DeInit()`), preventing late stale-epoch
/// frames from resurrecting removed routes.
class RouteEpochTracker {
public:
    void Reset() {
        m_activeEpochs.clear();
        m_closedEpochs.clear();
    }

    bool HasClosedEpoch(std::uint32_t routeId, std::uint64_t* outClosedEpoch = nullptr) const {
        const auto it = m_closedEpochs.find(routeId);
        if (it == m_closedEpochs.end()) {
            return false;
        }
        if (outClosedEpoch) {
            *outClosedEpoch = it->second;
        }
        return true;
    }

    bool IsActive(std::uint32_t routeId, std::uint64_t* outActiveEpoch = nullptr) const {
        const auto it = m_activeEpochs.find(routeId);
        if (it == m_activeEpochs.end()) {
            return false;
        }
        if (outActiveEpoch) {
            *outActiveEpoch = it->second;
        }
        return true;
    }

    RouteEpochState GetState(std::uint32_t routeId) const {
        RouteEpochState state;
        const auto actIt = m_activeEpochs.find(routeId);
        if (actIt != m_activeEpochs.end()) {
            state.isActive = true;
            state.activeEpoch = actIt->second;
        }
        const auto closedIt = m_closedEpochs.find(routeId);
        if (closedIt != m_closedEpochs.end()) {
            state.hasClosedEpoch = true;
            state.closedEpoch = closedIt->second;
        }
        return state;
    }

    /// Returns true iff @p routeId has a tombstone and @p routeEpoch <= closedEpoch.
    /// Never treats static `routeEpoch == 0` as stale if the route was never closed.
    bool IsClosedOrStale(std::uint32_t routeId, std::uint64_t routeEpoch) const {
        const auto it = m_closedEpochs.find(routeId);
        return it != m_closedEpochs.end() && routeEpoch <= it->second;
    }

    /// Registers or advances an active route on `kRouteAdded(routeId, routeEpoch)`.
    /// Returns false if the signal is stale (<= closedEpoch or < current activeEpoch).
    bool OnRouteAdded(std::uint32_t routeId, std::uint64_t routeEpoch) {
        if (IsClosedOrStale(routeId, routeEpoch)) {
            return false;
        }
        const auto it = m_activeEpochs.find(routeId);
        if (it != m_activeEpochs.end() && routeEpoch < it->second) {
            return false;
        }
        m_activeEpochs[routeId] = routeEpoch;
        return true;
    }

    /// Records tombstone `closedEpochs[routeId] = max(closedEpochs[routeId], routeEpoch)`
    /// and removes the active route iff it exists with `activeEpoch <= routeEpoch`.
    /// Returns true iff an active route was actually removed (caller must purge state).
    bool OnRouteRemoved(std::uint32_t routeId, std::uint64_t routeEpoch) {
        auto closedIt = m_closedEpochs.find(routeId);
        if (closedIt == m_closedEpochs.end()) {
            m_closedEpochs.emplace(routeId, routeEpoch);
        } else if (routeEpoch > closedIt->second) {
            closedIt->second = routeEpoch;
        }

        const auto actIt = m_activeEpochs.find(routeId);
        if (actIt != m_activeEpochs.end() && routeEpoch >= actIt->second) {
            m_activeEpochs.erase(actIt);
            return true;
        }
        return false;
    }

    /// Evaluates an incoming frame's `(routeId, routeEpoch)` against the persistent
    /// tombstone table and active route table:
    /// - If `hasClosedEpoch && routeEpoch <= closedEpoch` -> `kDropStale` (never recreates state).
    /// - If active and `routeEpoch < activeEpoch` -> `kDropStale`.
    /// - If active and `routeEpoch == activeEpoch` -> `kAccept`.
    /// - If active and `routeEpoch > activeEpoch` -> advances `activeEpoch` and returns `kImplicitAdvance`.
    /// - If not active and `routeEpoch > 0` -> registers `activeEpoch = routeEpoch` and returns `kImplicitAdvance`.
    /// - If not active and `routeEpoch == 0` -> registers static `activeEpoch = 0` and returns `kAccept`.
    RouteEpochVerdict EvaluateFrame(std::uint32_t routeId,
                                    std::uint64_t routeEpoch,
                                    std::uint64_t* outPrevEpoch = nullptr) {
        if (IsClosedOrStale(routeId, routeEpoch)) {
            return RouteEpochVerdict::kDropStale;
        }
        const auto actIt = m_activeEpochs.find(routeId);
        if (actIt != m_activeEpochs.end()) {
            if (routeEpoch < actIt->second) {
                return RouteEpochVerdict::kDropStale;
            }
            if (routeEpoch > actIt->second) {
                if (outPrevEpoch) {
                    *outPrevEpoch = actIt->second;
                }
                actIt->second = routeEpoch;
                return RouteEpochVerdict::kImplicitAdvance;
            }
            return RouteEpochVerdict::kAccept;
        }
        if (routeEpoch > 0) {
            if (outPrevEpoch) {
                *outPrevEpoch = 0;
            }
            m_activeEpochs.emplace(routeId, routeEpoch);
            return RouteEpochVerdict::kImplicitAdvance;
        }
        m_activeEpochs.emplace(routeId, 0u);
        return RouteEpochVerdict::kAccept;
    }

    std::size_t ActiveCount() const { return m_activeEpochs.size(); }
    std::size_t TombstoneCount() const { return m_closedEpochs.size(); }

private:
    std::unordered_map<std::uint32_t, std::uint64_t> m_activeEpochs;
    std::unordered_map<std::uint32_t, std::uint64_t> m_closedEpochs;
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

namespace std {
template <>
struct hash<nexusflow::gpu::FrameKey> {
    std::size_t operator()(const nexusflow::gpu::FrameKey& key) const noexcept {
        return nexusflow::gpu::FrameKeyHash{}(key);
    }
};
} // namespace std

#endif // NEXUSFLOW_GPU_PAYLOAD_FRAME_IDENTITY_HPP

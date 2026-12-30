#ifndef NEXUSFLOW_GPU_PIPELINE_SOURCE_MULTI_STREAM_SOURCE_CONFIG_HPP
#define NEXUSFLOW_GPU_PIPELINE_SOURCE_MULTI_STREAM_SOURCE_CONFIG_HPP

#include <nexusflow/Config.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Per-route configuration passed to AddRoute() / ReloadRoute() or declared in YAML.
struct StreamRouteConfig {
    std::string uri;
    int outputWidth = 0;
    int outputHeight = 0;
    /// For live network URIs (`rtsp://`, `rtmp://`, `srt://`, etc.), NexStream
    /// enforces `liveDropOldFrames = true` so cross-thread `VideoReader::Close()`
    /// safely unblocks `ReadFrame()`. For local files, setting `false` enables
    /// lossless synchronous decoding (no 2-frame drop-oldest queue), `Seek(0)`
    /// looping, and optional PTS wall-clock pacing.
    bool liveDropOldFrames = true;
    bool loopFile = true;
    /// When true in offline file mode (`!liveDropOldFrames`), paces frame delivery
    /// to wall-clock time based on frame PTS so local files play smoothly at native
    /// FPS rather than decoding as fast as possible. Ignored when `liveDropOldFrames`
    /// is true.
    bool paceByPts = true;
    int skipInterval = 1;
    std::size_t maxPendingFrames = 4;
    /// 0 means use MultiStreamSourceModule's configured perRouteStagingCapacity (default 4).
    std::size_t perRouteStagingCapacity = 0;
    /// -1 means inherit MultiStreamSourceModule's deviceId.
    int deviceId = -1;
};

/// Single initial route declared in MultiStreamSourceModule YAML configuration.
struct InitialRouteSpec {
    std::uint32_t routeId = 0;
    StreamRouteConfig config;
};

/// Returns true if @p uri uses a live network streaming scheme (`rtsp://`, `rtmp://`, etc.).
bool IsLiveNetworkUri(const std::string& uri);

/// Validates field ranges of a single StreamRouteConfig.
bool ValidateStreamRouteConfig(const StreamRouteConfig& cfg);

/// Immutable configuration snapshot for MultiStreamSourceModule.
/// Supports two clean YAML `uri` forms:
///   1. Uniform expansion: `uri: "path/or/rtsp"` (+ optional `routeCount: N`)
///   2. Explicit dict/map: `uri: { 0: "a.mp4", 2: { uri: "b.mp4", skipInterval: 2 } }`
struct MultiStreamSourceConfig {
    std::size_t perRouteStagingCapacity = 4;
    int dispatchWaitMs = 5;
    int staggerMs = 0;
    std::vector<InitialRouteSpec> initialRoutes;

    /// Parses and validates @p config into @p out.
    /// Does not modify @p out on failure.
    static bool Parse(const Config& config, MultiStreamSourceConfig& out, std::string* error = nullptr);
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_SOURCE_MULTI_STREAM_SOURCE_CONFIG_HPP

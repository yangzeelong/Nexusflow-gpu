#include "pipeline/source/MultiStreamSourceConfig.hpp"

#include "pipeline/framework/ConfigReader.hpp"

#include <nexusflow/common/Optional.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <unordered_set>
#include <utility>

#include <bbcore/stdx/Result.hpp>

namespace nexusflow {
namespace gpu {

namespace {

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool ParseStrictUint32Key(const std::string& text, std::uint32_t& out) {
    if (text.empty()) {
        return false;
    }
    std::uint64_t val = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (ch < '0' || ch > '9') {
            return false;
        }
        val = val * 10u + static_cast<std::uint64_t>(ch - '0');
        if (val > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            return false;
        }
    }
    out = static_cast<std::uint32_t>(val);
    return true;
}

struct SharedRouteDefaults {
    int outputWidth = 0;
    int outputHeight = 0;
    int skipInterval = 1;
    std::size_t maxPendingFrames = 4;
    std::size_t perRouteStagingCapacity = 0;
    nexusflow::Optional<bool> liveDropOldFrames;
    nexusflow::Optional<bool> loopFile;
    nexusflow::Optional<bool> paceByPts;
};

StreamRouteConfig MakeRouteConfig(const std::string& uri, const SharedRouteDefaults& defaults) {
    StreamRouteConfig cfg;
    cfg.uri = uri;
    cfg.outputWidth = defaults.outputWidth;
    cfg.outputHeight = defaults.outputHeight;
    cfg.skipInterval = defaults.skipInterval;
    cfg.maxPendingFrames = defaults.maxPendingFrames;
    cfg.perRouteStagingCapacity = defaults.perRouteStagingCapacity;

    const bool isLive = IsLiveNetworkUri(uri);
    cfg.liveDropOldFrames = defaults.liveDropOldFrames.orElse(isLive);
    cfg.loopFile = defaults.loopFile.orElse(!isLive);
    cfg.paceByPts = defaults.paceByPts.orElse(!isLive);
    return cfg;
}

bool ReadOptionalBool(const ConfigReader& reader,
                      const std::string& key,
                      nexusflow::Optional<bool>& out,
                      std::string* error) {
    out.reset();
    if (!reader.HasKey(key)) {
        return true;
    }
    bool value = false;
    if (!reader.ReadBool(key, false, &value, error)) {
        return false;
    }
    out = value;
    return true;
}

bool IsKnownRouteField(const std::string& key) {
    return key == "uri" || key == "outputWidth" || key == "outputHeight" || key == "skipInterval" ||
           key == "maxPendingFrames" || key == "perRouteStagingCapacity" || key == "deviceId" ||
           key == "liveDropOldFrames" || key == "loopFile" || key == "paceByPts";
}

bbcore::Result<StreamRouteConfig, std::string>
ParseRouteEntryMap(const std::map<std::string, Any>& entryMap, const SharedRouteDefaults& defaults) {
    using ParseResult = bbcore::Result<StreamRouteConfig, std::string>;

    Config subCfg;
    for (const auto& kv : entryMap) {
        if (!IsKnownRouteField(kv.first)) {
            return ParseResult::Err("unknown route field '" + kv.first + "'");
        }
        subCfg.Add(kv.first, kv.second);
    }

    const ConfigReader sub(subCfg);
    std::string uriStr;
    std::string readErr;
    if (!sub.HasKey("uri") || !sub.ReadString("uri", std::string(), &uriStr, &readErr) || uriStr.empty()) {
        return ParseResult::Err(readErr.empty() ? "route entry requires non-empty string field 'uri'" : readErr);
    }

    StreamRouteConfig cfg = MakeRouteConfig(uriStr, defaults);
    if (!sub.ReadInt("outputWidth", cfg.outputWidth, &cfg.outputWidth, &readErr) ||
        !sub.ReadInt("outputHeight", cfg.outputHeight, &cfg.outputHeight, &readErr) ||
        !sub.ReadInt("skipInterval", cfg.skipInterval, &cfg.skipInterval, &readErr) ||
        !sub.ReadSize("maxPendingFrames", cfg.maxPendingFrames, &cfg.maxPendingFrames, &readErr) ||
        !sub.ReadSize("perRouteStagingCapacity", cfg.perRouteStagingCapacity, &cfg.perRouteStagingCapacity, &readErr) ||
        !sub.ReadInt("deviceId", cfg.deviceId, &cfg.deviceId, &readErr) ||
        !sub.ReadBool("liveDropOldFrames", cfg.liveDropOldFrames, &cfg.liveDropOldFrames, &readErr) ||
        !sub.ReadBool("loopFile", cfg.loopFile, &cfg.loopFile, &readErr) ||
        !sub.ReadBool("paceByPts", cfg.paceByPts, &cfg.paceByPts, &readErr)) {
        return ParseResult::Err(readErr);
    }
    if (cfg.deviceId < -1) {
        return ParseResult::Err("route 'deviceId' must be >= -1");
    }
    if (!ValidateStreamRouteConfig(cfg)) {
        return ParseResult::Err("route config has out-of-range fields");
    }
    return ParseResult::Ok(std::move(cfg));
}

}  // namespace

bool IsLiveNetworkUri(const std::string& uri) {
    return uri.rfind("rtsp://", 0) == 0 || uri.rfind("rtsps://", 0) == 0 || uri.rfind("rtmp://", 0) == 0 ||
           uri.rfind("rtmps://", 0) == 0 || uri.rfind("srt://", 0) == 0 || uri.rfind("udp://", 0) == 0 ||
           uri.rfind("rtp://", 0) == 0 || uri.rfind("http://", 0) == 0 || uri.rfind("https://", 0) == 0;
}

bool ValidateStreamRouteConfig(const StreamRouteConfig& cfg) {
    if (cfg.uri.empty()) {
        return false;
    }
    if (cfg.outputWidth < 0 || cfg.outputHeight < 0) {
        return false;
    }
    if (cfg.skipInterval < 1 || cfg.maxPendingFrames < 1) {
        return false;
    }
    return true;
}

bool MultiStreamSourceConfig::Parse(const Config& config, MultiStreamSourceConfig& out, std::string* error) {
    MultiStreamSourceConfig parsed;
    const ConfigReader reader(config);

    SharedRouteDefaults defaults;
    std::string readErr;
    if (!reader.ReadSize(
            "perRouteStagingCapacity", parsed.perRouteStagingCapacity, &parsed.perRouteStagingCapacity, &readErr) ||
        !reader.ReadInt("dispatchWaitMs", parsed.dispatchWaitMs, &parsed.dispatchWaitMs, &readErr) ||
        !reader.ReadInt("staggerMs", parsed.staggerMs, &parsed.staggerMs, &readErr) ||
        !reader.ReadInt("outputWidth", defaults.outputWidth, &defaults.outputWidth, &readErr) ||
        !reader.ReadInt("outputHeight", defaults.outputHeight, &defaults.outputHeight, &readErr) ||
        !reader.ReadInt("skipInterval", defaults.skipInterval, &defaults.skipInterval, &readErr) ||
        !reader.ReadSize("maxPendingFrames", defaults.maxPendingFrames, &defaults.maxPendingFrames, &readErr) ||
        !ReadOptionalBool(reader, "liveDropOldFrames", defaults.liveDropOldFrames, &readErr) ||
        !ReadOptionalBool(reader, "loopFile", defaults.loopFile, &readErr) ||
        !ReadOptionalBool(reader, "paceByPts", defaults.paceByPts, &readErr)) {
        SetError(error, readErr);
        return false;
    }

    if (parsed.perRouteStagingCapacity < 1 || parsed.dispatchWaitMs < 1 || parsed.staggerMs < 0) {
        SetError(error, "requires perRouteStagingCapacity >= 1, dispatchWaitMs >= 1, staggerMs >= 0");
        return false;
    }
    if (defaults.outputWidth < 0 || defaults.outputHeight < 0 || defaults.skipInterval < 1 ||
        defaults.maxPendingFrames < 1) {
        SetError(error, "requires outputWidth >= 0, outputHeight >= 0, skipInterval >= 1, maxPendingFrames >= 1");
        return false;
    }
    defaults.perRouteStagingCapacity = parsed.perRouteStagingCapacity;

    const bool hasRouteCount = reader.HasKey("routeCount");
    int routeCount = 1;
    if (hasRouteCount) {
        if (!reader.ReadInt("routeCount", 1, &routeCount, &readErr)) {
            SetError(error, readErr);
            return false;
        }
        if (routeCount < 1) {
            SetError(error, "Config key 'routeCount': must be >= 1");
            return false;
        }
    }

    const auto& cfgMap = config.GetConfigMap();
    const auto uriIt = cfgMap.find("uri");
    if (uriIt != cfgMap.end()) {
        const Any& uriVal = uriIt->second;
        if (const std::string* singleUri = uriVal.get<std::string>()) {
            if (singleUri->empty()) {
                SetError(error, "Config key 'uri': must not be empty");
                return false;
            }
            parsed.initialRoutes.reserve(static_cast<std::size_t>(routeCount));
            for (int r = 0; r < routeCount; ++r) {
                InitialRouteSpec spec;
                spec.routeId = static_cast<std::uint32_t>(r);
                spec.config = MakeRouteConfig(*singleUri, defaults);
                parsed.initialRoutes.push_back(std::move(spec));
            }
        } else if (const auto* routeMap = uriVal.get<std::map<std::string, Any>>()) {
            if (hasRouteCount) {
                SetError(error, "Config key 'routeCount': cannot be combined with explicit 'uri' map");
                return false;
            }
            if (routeMap->empty()) {
                SetError(error, "Config key 'uri': map must not be empty");
                return false;
            }
            parsed.initialRoutes.reserve(routeMap->size());
            std::unordered_set<std::uint32_t> seenIds;
            for (const auto& kv : *routeMap) {
                std::uint32_t rid = 0;
                if (!ParseStrictUint32Key(kv.first, rid)) {
                    SetError(error, "Config key 'uri." + kv.first + "': map key must be a non-negative uint32");
                    return false;
                }
                if (!seenIds.insert(rid).second) {
                    SetError(error, "Config key 'uri': duplicate routeId " + std::to_string(rid));
                    return false;
                }
                InitialRouteSpec spec;
                spec.routeId = rid;
                if (const std::string* uriStr = kv.second.get<std::string>()) {
                    if (uriStr->empty()) {
                        SetError(error, "Config key 'uri." + kv.first + "': URI string must not be empty");
                        return false;
                    }
                    spec.config = MakeRouteConfig(*uriStr, defaults);
                } else if (const auto* subMap = kv.second.get<std::map<std::string, Any>>()) {
                    const auto entryRes = ParseRouteEntryMap(*subMap, defaults);
                    if (entryRes.isErr()) {
                        SetError(error, "Config key 'uri." + kv.first + "': " + entryRes.error());
                        return false;
                    }
                    spec.config = entryRes.value();
                } else {
                    SetError(error, "Config key 'uri." + kv.first + "': expected URI string or route override map");
                    return false;
                }
                parsed.initialRoutes.push_back(std::move(spec));
            }
            std::sort(parsed.initialRoutes.begin(),
                      parsed.initialRoutes.end(),
                      [](const InitialRouteSpec& a, const InitialRouteSpec& b) { return a.routeId < b.routeId; });
        } else {
            SetError(error, "Config key 'uri': expected string or routeId->URI/config map");
            return false;
        }
    } else if (hasRouteCount) {
        SetError(error, "Config key 'routeCount': requires string 'uri'");
        return false;
    }

    out = std::move(parsed);
    return true;
}

}  // namespace gpu
}  // namespace nexusflow

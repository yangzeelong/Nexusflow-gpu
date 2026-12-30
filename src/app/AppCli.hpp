#ifndef NEXUSFLOW_GPU_APP_APP_CLI_HPP
#define NEXUSFLOW_GPU_APP_APP_CLI_HPP

#include <nexusflow/Logging.hpp>

#include <string>

namespace nexusflow {
namespace gpu {

/// Parsed CLI options for the single-process config-driven GPU runtime.
struct AppCliOptions {
    std::string configPath;
    std::string logLevel = "info";
    /// Duration to run in seconds. 0.0 means run until SIGINT/SIGTERM.
    double durationSec = 0.0;
    bool help = false;
};

/// Parses a log level string ("trace"|"debug"|"info"|"warn"|"error"|"critical"|"off",
/// case-insensitive ASCII). Returns false on unsupported values.
bool ParseAppLogLevel(const std::string& text,
                      nexusflow::log::Level* outLevel = nullptr,
                      std::string* canonicalOut = nullptr);

/// Parses CLI arguments for nexusflow_gpu_app.
/// Returns true on success (including --help/-h). On failure, returns false and
/// populates @p errorOut when non-null.
bool ParseAppCli(int argc, const char* const* argv, AppCliOptions& outOptions, std::string* errorOut = nullptr);

/// Overload accepting mutable argv (standard main signature).
bool ParseAppCli(int argc, char** argv, AppCliOptions& outOptions, std::string* errorOut = nullptr);

/// Formats the CLI usage/help message.
std::string FormatAppUsage(const char* argv0);

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_APP_APP_CLI_HPP

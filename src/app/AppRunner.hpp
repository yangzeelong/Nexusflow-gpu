#ifndef NEXUSFLOW_GPU_APP_APP_RUNNER_HPP
#define NEXUSFLOW_GPU_APP_APP_RUNNER_HPP

#include "app/AppCli.hpp"

#include <atomic>
#include <string>

namespace nexusflow {
namespace gpu {

/// Runs a single-process YAML-configured NexusFlow-GPU pipeline.
/// Registers built-in GPU modules, applies the requested log level, builds/starts
/// the pipeline from options.configPath, runs for options.durationSec (or until
/// SIGINT/SIGTERM / optional external stopFlag when durationSec == 0), then cleanly
/// stops and de-initializes the pipeline.
///
/// Returns 0 on clean execution and non-zero on validation, load, or runtime errors.
int RunGpuApp(const AppCliOptions& options,
              std::string* errorOut = nullptr,
              const std::atomic<bool>* externalStopFlag = nullptr);

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_APP_APP_RUNNER_HPP

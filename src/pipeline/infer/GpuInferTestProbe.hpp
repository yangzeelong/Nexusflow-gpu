#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_GPU_INFER_TEST_PROBE_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_GPU_INFER_TEST_PROBE_HPP

#include "core/GpuEvent.hpp"
#include "pipeline/infer/GpuInferModule.hpp"

#include <cstddef>
#include <memory>

namespace nexusflow {
namespace gpu {

/// Internal test-only friend probe for GpuInferModule.
/// Keeps production headers free of test hooks while allowing deterministic
/// inspection of runtime/runner counts and completion events in unit tests.
class GpuInferTestProbe {
public:
    struct RuntimeCounts {
        std::size_t activeRuntimes = 0;
        std::size_t retiringRuntimes = 0;
        std::size_t activeRunners = 0;
        std::size_t retiringRunners = 0;
    };

    static RuntimeCounts GetRuntimeCounts(const GpuInferModule& module);
    static std::shared_ptr<GpuEvent> GetActiveCompletionEvent(const GpuInferModule& module, std::size_t runnerIndex);
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_GPU_INFER_TEST_PROBE_HPP

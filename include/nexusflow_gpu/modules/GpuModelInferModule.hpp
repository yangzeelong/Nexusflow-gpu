#ifndef NEXUSFLOW_GPU_MODULES_GPU_MODEL_INFER_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_MODEL_INFER_MODULE_HPP

#include <nexusflow/Config.hpp>
#include <nexusflow/ErrorCode.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/inference/ModelEngine.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace nexusflow {
namespace gpu {

/// One-worker fusion module: accepts GpuFrame input, accumulates frames in an
/// internal FrameBatcher, preprocesses, submits to N independent InferContexts,
/// polls completions, decodes with PostprocessOp and emits one batch result
/// payload per invocation (ADR-0004).
///
/// Output payload depends on postprocessKind:
///   detection    -> DetectBatchResult
///   pose         -> PoseBatchResult
///   classification -> ClassifyBatchResult
///
/// Lifecycle note (Option B): NexusFlow owns Stop() and the module has no stop
/// callback. Stop stops intake and joins the worker; it does NOT wait for GPU
/// work and it does not discard/count module-retained frames. If the worker is
/// inside a Block backpressure wait, Stop waits at most the remaining
/// blockWaitTimeoutMs of that wait. GPU in-flight waits and buffer release
/// happen only in DeInit(); a failed or timed-out instance stays terminal
/// across Stop/Start and requires DeInit()+Init() to rebuild.
class GpuModelInferModule : public nexusflow::Module {
public:
    enum class ReloadStatus {
        kOk = 0,
        kBusy,
        kLoadFailed,
        kTimeout,
        kInvalidState,
        kError
    };

    /// Test-only snapshot; production code must not depend on it.
    struct TestGroupCounts {
        std::size_t activeGroups = 0;
        std::size_t drainingGroups = 0;
        std::size_t activeContexts = 0;
        std::size_t drainingContexts = 0;
    };

    explicit GpuModelInferModule(std::string name = "GpuModelInferModule");
    ~GpuModelInferModule() override;

    ErrorCode Configure(const nexusflow::Config& config) override;
    ErrorCode Init() override;
    ErrorCode DeInit() override;
    void Process(nexusflow::Message& inputMessage) override;
    bool GetNextIdleDeadline(
        std::chrono::steady_clock::time_point& outDeadline) const override;
    void OnIdleTimeout() override;

    /// Load and validate a new ModelEngine + N InferContexts outside the module
    /// lock, then switch the active group at the worker's next invocation. All
    /// frames accepted before the switch stay with the old group, whose
    /// partial batches are force-flushed immediately; new frames use the new
    /// group without waiting for the old group to drain. At most one old group
    /// may be draining; another reload returns kBusy until it is released.
    ///
    /// kLoadFailed/kBusy/kTimeout leave the old group running and lose no
    /// accepted frame. Call from a non-worker thread while the pipeline runs.
    ReloadStatus ReloadModel(const ModelEngineConfig& modelConfig,
                             std::string* errorMessage = nullptr);

    /// True when a hard error or Block timeout put the module into its terminal
    /// state. Terminal state persists until DeInit()+Init().
    bool IsFailed(std::string* errorMessage = nullptr) const;

    std::string GetActiveModelVersion() const;

    /// Test-only observability; all accessors are synchronized copies.
    TestGroupCounts GetTestGroupCounts() const;
    std::shared_ptr<GpuEvent> GetTestActiveCompletionEvent(
        std::size_t slotIndex) const;

private:
    struct Impl;
    void BroadcastCompleted(nexusflow::Message&& message);
    std::unique_ptr<Impl> m_impl;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_MODEL_INFER_MODULE_HPP

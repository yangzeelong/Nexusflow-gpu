#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_GPU_INFER_MODULE_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_GPU_INFER_MODULE_HPP

#include "inference/ModelEngine.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/ErrorCode.hpp>
#include <nexusflow/Module.hpp>

#include <chrono>
#include <memory>
#include <string>

namespace nexusflow {
namespace gpu {

class GpuInferTestProbe;

/// Unified reusable GPU inference module (v0.4.0).
///
/// Single worker thread, zero added threads, zero added queues, ADR-0004 single
/// logical output per Process() invocation:
/// - cropFromObjects=false: accepts GpuFrame (full-frame inference with zero-copy
///   FrameRef auto-creation) and FrameResultBatch (full-frame model chaining).
/// - cropFromObjects=true: extracts filtered CropRects from upstream FrameResultBatch
///   objects (0-crop fast path skips GPU), slices across maxBatchSize, and writes
///   child ObjectInfo (with parentIndex) and AttrInfo back onto shallow-copied
///   FrameResults (zero VRAM copy).
/// - Handles GpuRouteControlSignal under Scheme B (PurgeRoute + immediate forward
///   + downstream RouteEpochTracker tombstone drop).
class GpuInferModule : public nexusflow::Module {
public:
    enum class ReloadStatus {
        kOk = 0,
        kBusy,
        kLoadFailed,
        kTimeout,
        kInvalidState,
        kError,
    };

    explicit GpuInferModule(std::string name = "GpuInferModule");
    ~GpuInferModule() override;

    static ModuleSchema GetSchema();

    ErrorCode Configure(const nexusflow::Config& config) override;
    ErrorCode Init() override;
    ErrorCode DeInit() override;
    void Process(nexusflow::Message& inputMessage) override;
    bool GetNextIdleDeadline(std::chrono::steady_clock::time_point& outDeadline) const override;
    void OnIdleTimeout() override;

    /// Live model reload: builds the new ModelRuntime completely outside module
    /// locks, hands off to the worker via RAII SwitchTransaction, force-flushes
    /// buffered frames on the retiring runtime, and releases the retiring runtime
    /// outside locks once all its work finishes.
    ReloadStatus ReloadModel(const ModelEngineConfig& modelConfig, std::string* errorMessage = nullptr);

    bool IsFailed(std::string* errorMessage = nullptr) const;
    std::string GetActiveModelVersion() const;

private:
    friend class GpuInferTestProbe;

    struct Impl;
    void BroadcastOutput(nexusflow::Message&& message);

    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_GPU_INFER_MODULE_HPP

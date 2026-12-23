#ifndef NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Aggregates incoming GpuFrame or GpuTensor messages into a single GpuBatch
/// message, honouring NexusFlow's single-output-per-Process contract (ADR-0004).
///
/// Config keys:
/// - `maxBatchSize` (int, default 4, must be >= 1; alias: `batchSize`)
/// - `deviceId` (int, default 0)
/// - `enableGpuTiming` (bool, default false)
///
/// Supported input payload types:
/// - `GpuFrame`: waits on `readyEvent`, buffers until `maxBatchSize`, then emits one `GpuBatch`.
/// - `GpuTensor`: waits on `readyEvent`, buffers until `maxBatchSize`, then emits one `GpuBatch`.
/// - `GpuFlushSignal`: immediately emits any buffered frames/tensors as a partial `GpuBatch`.
///
/// A partial (not yet full) batch is only emitted in response to `GpuFlushSignal`;
/// the module never flushes on its own. When the module is stopped/de-initialized,
/// any frames/tensors still buffered are discarded: a warning is logged and the
/// dropped count is reported as `<moduleName>.droppedItemsTotal`.
class GpuBatcherModule : public GpuModuleBase {
public:
    explicit GpuBatcherModule(std::string name, std::size_t maxBatchSize = 4, int defaultDeviceId = 0);
    ~GpuBatcherModule() override = default;

    ErrorCode Configure(const Config& config) override;

    std::size_t GetMaxBatchSize() const { return m_maxBatchSize; }

protected:
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void EmitPendingBatch();

    std::size_t m_maxBatchSize = 4;
    std::uint64_t m_nextBatchId = 0;

    std::vector<GpuFrame> m_pendingFrames;
    std::vector<GpuTensor> m_pendingTensors;

    std::string m_metricBatchesTotal;
    std::string m_metricItemsTotal;
    std::string m_metricDroppedItemsTotal;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_BATCHER_MODULE_HPP

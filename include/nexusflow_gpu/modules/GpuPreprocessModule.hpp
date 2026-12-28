#ifndef NEXUSFLOW_GPU_MODULES_GPU_PREPROCESS_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_PREPROCESS_MODULE_HPP

#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/ops/PreprocessOp.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <memory>
#include <string>

namespace nexusflow {
namespace gpu {

/// Converts an incoming GpuFrame (RGB8 / BGR8 / RGBA8 / BGRA8) into a normalized
/// FP32 NCHW GpuTensor `[1, 3, targetHeight, targetWidth]` suitable for model input.
///
/// On CUDA builds, device-resident frames are converted by a CUDA kernel on the
/// module stream; host/mock builds fall back to the CPU path.
///
/// Config keys:
/// - `targetWidth` (int, default 640)
/// - `targetHeight` (int, default 640)
/// - `swapRB` (bool, default false): false outputs RGB plane order, true outputs
///   BGR plane order (R/B swapped relative to the canonical RGB output)
/// - `scale` (double, default 1.0/255.0): multiplicative scale applied before mean/std
/// - `meanR`, `meanG`, `meanB` (double, default 0.0)
/// - `stdR`, `stdG`, `stdB` (double, default 1.0)
/// - `outputName` (string, default "input")
/// - `deviceId` (int, default 0)
class GpuPreprocessModule : public GpuModuleBase {
public:
    explicit GpuPreprocessModule(std::string name, int defaultDeviceId = 0);
    ~GpuPreprocessModule() override = default;

    ErrorCode Configure(const Config& config) override;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    /// The split module delegates conversion to the shared operator; only the
    /// memory pool and module readiness bookkeeping remain here.
    PreprocessOp m_preprocess;

    std::unique_ptr<GpuMemoryPool> m_outputPool;
    std::string m_metricPreprocessedTotal;
    std::string m_metricPreprocessMs;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_GPU_PREPROCESS_MODULE_HPP

#ifndef NEXUSFLOW_GPU_MODULES_GPU_POSTPROCESS_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_POSTPROCESS_MODULE_HPP

#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Decodes detection output tensors with confidence thresholding and
/// class-aware Greedy NMS.
///
/// On CUDA builds, device-resident tensors are decoded by a CUDA kernel on the
/// module stream, and NMS runs either on the GPU or on the host according to
/// `nmsBackend`; host/mock builds always use the CPU decode and NMS path.
///
/// Supported decode formats (`format` config key):
/// - `"xyxy6"` (default): `[R, 6]` or `[B, R, 6]` rows of `(x1, y1, x2, y2, score, classId)`
/// - `"yolov8"`: `[B, 4 + numClasses, numAnchors]` (e.g. `[1, 84, 8400]`),
///   where channels 0..3 are `(cx, cy, w, h)` and channels 4.. are class scores.
///
/// Supported inputs:
/// - `GpuTensor` -> emits `FrameDetections` (requires batch dim == 1)
/// - `GpuBatch`  -> emits `DetectionBatch` (validates output `shape[0]` == item count)
///
/// Config keys:
/// - `format` (string, default "xyxy6")
/// - `scoreThreshold` (float, default 0.25)
/// - `nmsIouThreshold` (float, default 0.45)
/// - `maxDetections` (int, default 100)
/// - `nmsBackend` (string, default "cpu"): "cpu" or "gpu".
///   "gpu" runs NMS on the module stream for device-resident tensors (falls
///   back to CPU when CUDA/device buffers are unavailable); "cpu" always runs
///   NMS on the host.
/// - `deviceId` (int, default 0)
class GpuPostprocessModule : public GpuModuleBase {
public:
    explicit GpuPostprocessModule(std::string name, int defaultDeviceId = 0);
    ~GpuPostprocessModule() override = default;

    ErrorCode Configure(const Config& config) override;

    /// Utility exposed for unit testing and custom decoders.
    static float ComputeIoU(const BoundingBox& a, const BoundingBox& b);

    /// Applies score filtering, class-aware Greedy NMS, and top-K truncation.
    static std::vector<Detection> ApplyNms(const std::vector<Detection>& raw,
                                           float scoreThreshold,
                                           float iouThreshold,
                                           std::size_t maxDetections);

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    std::vector<FrameDetections> DecodeXyxy6Tensor(const GpuTensor& tensor,
                                                   GpuStream& stream,
                                                   const std::vector<FrameStamp>& stamps) const;
    std::vector<FrameDetections> DecodeYoloV8Tensor(const GpuTensor& tensor,
                                                    GpuStream& stream,
                                                    const std::vector<FrameStamp>& stamps) const;
    std::shared_ptr<GpuBuffer> AcquirePinnedHost(std::size_t bytes) const;
    bool ShouldUseGpuNms() const;

    std::string m_format = "xyxy6";
    float m_scoreThreshold = 0.25f;
    float m_nmsIouThreshold = 0.45f;
    std::size_t m_maxDetections = 100;
    std::string m_nmsBackend = "cpu";

    std::unique_ptr<GpuMemoryPool> m_scratchPool;

    std::string m_metricItemsTotal;
    std::string m_metricDetectionsTotal;
    std::string m_metricPostprocessMs;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_MODULES_GPU_POSTPROCESS_MODULE_HPP

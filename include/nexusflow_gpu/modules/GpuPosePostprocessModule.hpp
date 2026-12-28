#ifndef NEXUSFLOW_GPU_MODULES_GPU_POSE_POSTPROCESS_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_GPU_POSE_POSTPROCESS_MODULE_HPP

#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/ops/PostprocessOp.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <memory>
#include <string>

namespace nexusflow {
namespace gpu {

/// Decodes YOLOv8-pose output tensors into `FramePoses`.
///
/// Expected tensor layout (`[B, C, A]` or `[C, A]`, e.g. `[1, 56, 8400]`):
/// - channels 0..3: `(cx, cy, w, h)` of the person box
/// - channel 4: person score
/// - channels 5..: `(x, y, score)` triplets for each keypoint, so
///   `C = 5 + 3 * numKeypoints` (17 COCO body keypoints -> C == 56).
///
/// Suppression reuses `GpuPostprocessModule::ApplyNms` (single "person" class),
/// so the decoded poses follow exactly the same score filtering, greedy NMS and
/// top-K truncation semantics as the detection path.
///
/// Only the CPU decode path is implemented: device tensors are copied to the
/// host (D2H on the module stream) before decoding. Single-route `GpuTensor`
/// input only; emits one `FramePoses` per input message.
///
/// Config keys:
/// - `scoreThreshold` (float, default 0.25)
/// - `nmsIouThreshold` (float, default 0.45)
/// - `maxDetections` (int, default 100)
/// - `deviceId` (int, default 0)
class GpuPosePostprocessModule : public GpuModuleBase {
public:
    explicit GpuPosePostprocessModule(std::string name, int defaultDeviceId = 0);
    ~GpuPosePostprocessModule() override = default;

    ErrorCode Configure(const Config& config) override;

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    PostprocessOp m_postprocess;
    std::unique_ptr<GpuMemoryPool> m_scratchPool;

    std::string m_metricPoseItemsTotal;
    std::string m_metricPosesTotal;
    std::string m_metricPostprocessMs;
    std::string m_metricUnsupportedBatchTotal;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_GPU_POSE_POSTPROCESS_MODULE_HPP

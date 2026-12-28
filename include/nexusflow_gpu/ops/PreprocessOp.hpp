#ifndef NEXUSFLOW_GPU_OPS_PREPROCESS_OP_HPP
#define NEXUSFLOW_GPU_OPS_PREPROCESS_OP_HPP

#include <nexusflow/ErrorCode.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>
#include <nexusflow_gpu/types/CoordTransform.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Configuration shared by single-frame, batch-direct and ROI preprocessing.
struct PreprocessConfig {
    int targetWidth = 640;
    int targetHeight = 640;
    /// false keeps RGB plane order; true swaps R/B relative to the canonical
    /// RGB output (before normalization).
    bool swapRB = false;
    float scale = 1.0f / 255.0f;
    std::array<float, 3> mean{{0.0f, 0.0f, 0.0f}};
    std::array<float, 3> std{{1.0f, 1.0f, 1.0f}};
    std::string outputName = "input";
};

/// Output of PreprocessOp. The tensor buffer is acquired from the supplied
/// pool and owned by the caller:
/// - RunSingle: shape [1, 3, targetHeight, targetWidth]
/// - RunBatchDirect: shape [B, 3, targetHeight, targetWidth]
/// - RunRoiBatch: shape [R, 3, targetHeight, targetWidth]
/// transforms is parallel to the input frames for RunBatchDirect and parallel
/// to the crops for RunRoiBatch.
struct PreprocessOutput {
    GpuTensor tensor;
    std::vector<CoordTransform> transforms;
};

/// A source-pixel, half-open ROI rectangle in one frame of a RunRoiBatch call.
/// Callers clip and convert detection coordinates to a valid non-empty
/// rectangle before invoking the operator.
struct RoiCrop {
    std::size_t frameIndex = 0;
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

/// Stateless-on-GPU preprocessing operator shared by the split preprocessing
/// module and the v0.3 fusion module.
///
/// Supported modes:
/// - RunSingle(): one frame -> [1, 3, H, W] tensor.
/// - RunBatchDirect(): N frames -> one packed [N, 3, H, W] tensor. On CUDA
///   builds each frame is written directly into its packed slice on the caller
///   stream with no intermediate per-frame tensor or device copy.
/// - RunRoiBatch(): R source-pixel crops -> one packed [R, 3, H, W] tensor,
///   with transforms parallel to the crops. A crop's transform describes the
///   mapping from ROI input space back to the complete source frame.
///
/// Missing input readiness waits are enqueued on the caller's stream before use.
/// The operator never records a completion event; the caller does so after all
/// work has been enqueued. On CUDA builds, the device-frame path is fully
/// asynchronous; the host fallback (mock builds, or host-resident frames)
/// performs the host-side conversion and synchronizes only for that CPU path.
/// RunRoiBatch with zero crops returns an empty output immediately without
/// touching the pool, stream, frames or their readiness events.
class PreprocessOp {
public:
    explicit PreprocessOp(PreprocessConfig config = PreprocessConfig());

    /// Validates and stores @p config. Returns ErrorCode::FAILURE for an invalid
    /// target size or a zero std value.
    ErrorCode Configure(const PreprocessConfig& config);
    const PreprocessConfig& GetConfig() const { return m_config; }

    PreprocessOutput RunSingle(const GpuFrame& frame,
                               GpuMemoryPool& outputPool,
                               GpuStream& stream) const;

    PreprocessOutput RunBatchDirect(const std::vector<GpuFrame>& frames,
                                    GpuMemoryPool& outputPool,
                                    GpuStream& stream) const;

    /// Crops @p crops from @p frames and resizes each to the configured target
    /// size with the same nearest-sample, channel-swap and normalization
    /// semantics as RunBatchDirect. Every crop must reference a valid frame and
    /// fit completely inside it. Returns an empty output when @p crops is empty.
    PreprocessOutput RunRoiBatch(const std::vector<GpuFrame>& frames,
                                 const std::vector<RoiCrop>& crops,
                                 GpuMemoryPool& outputPool,
                                 GpuStream& stream) const;

private:
    PreprocessConfig m_config;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_OPS_PREPROCESS_OP_HPP

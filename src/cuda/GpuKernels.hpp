#ifndef NEXUSFLOW_GPU_CUDA_GPU_KERNELS_HPP
#define NEXUSFLOW_GPU_CUDA_GPU_KERNELS_HPP

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace nexusflow {
namespace gpu {
namespace cuda {

/// Launches the uint8 RGB/BGR/RGBA/BGRA -> normalized FP32 NCHW conversion.
/// Resize mapping and normalization match the CPU fallback in GpuPreprocessModule.
cudaError_t LaunchPreprocess(const std::uint8_t* src,
                             int srcWidth,
                             int srcHeight,
                             std::size_t srcPitchBytes,
                             int srcChannels,
                             bool swapChannels,
                             float* dst,
                             int dstWidth,
                             int dstHeight,
                             float scale,
                             const float mean[3],
                             const float invStd[3],
                             cudaStream_t stream);

/// Decodes [N, 6] rows of (x1, y1, x2, y2, score, classId), filtering by
/// scoreThreshold. Compacted 6-float rows are written to @p dstCandidates and
/// the candidate count to @p dstCount. @p dstCandidates must hold at least
/// numRows * 6 floats.
cudaError_t LaunchDecodeXyxy6(const float* src,
                              std::size_t numRows,
                              float scoreThreshold,
                              float* dstCandidates,
                              unsigned int* dstCount,
                              cudaStream_t stream);

/// Decodes YOLOv8 FP32 output ([B, C, A] or [C, A], C = 4 + numClasses) into
/// per-batch compacted 6-float candidate rows (x1, y1, x2, y2, score, classId).
/// @p dstCandidates must hold at least batchSize * numAnchors * 6 floats and
/// @p dstCounts at least batchSize unsigned ints (one counter per batch item).
cudaError_t LaunchDecodeYoloV8(const float* src,
                               std::size_t batchSize,
                               std::size_t channels,
                               std::size_t numAnchors,
                               float scoreThreshold,
                               float* dstCandidates,
                               unsigned int* dstCounts,
                               cudaStream_t stream);

/// Returns the workspace bytes required by LaunchNms() for the given batch,
/// per-batch candidate capacity, and output limit.
std::size_t NmsWorkspaceBytes(std::size_t batchSize,
                              std::size_t maxCandidatesPerBatch,
                              std::size_t maxDetections);

/// Runs class-aware greedy NMS over per-batch compacted candidate rows.
///
/// @p candidates is a device array of 6-float rows (x1, y1, x2, y2, score,
/// classId); batch @c b starts at @c b * candidateStrideFloats.
/// @p candidateCounts is a device array of @p batchSize candidate counts.
/// @p maxCandidatesPerBatch is the per-batch capacity used for workspace
/// strides (candidateStrideFloats should normally equal 6 * that value).
/// @p kept receives @p batchSize * maxDetections * 6 floats, sorted by
/// descending score (ties broken by original candidate order).
/// @p keptCounts receives @p batchSize unsigned ints.
/// @p workspace must point to at least NmsWorkspaceBytes() device bytes.
cudaError_t LaunchNms(const float* candidates,
                      const unsigned int* candidateCounts,
                      std::size_t candidateStrideFloats,
                      std::size_t batchSize,
                      std::size_t maxCandidatesPerBatch,
                      float scoreThreshold,
                      float iouThreshold,
                      std::size_t maxDetections,
                      float* kept,
                      unsigned int* keptCounts,
                      void* workspace,
                      std::size_t workspaceBytes,
                      cudaStream_t stream);

/// Resizes a packed BGR24 source image with bilinear interpolation and writes
/// it into `[dstX, dstX + dstTileWidth) x [dstY, dstY + dstTileHeight)` of
/// @p dstCanvas asynchronously on @p stream.
cudaError_t LaunchResizeBlitBgr24(const std::uint8_t* src,
                                  int srcWidth,
                                  int srcHeight,
                                  std::size_t srcPitchBytes,
                                  std::uint8_t* dstCanvas,
                                  int dstCanvasWidth,
                                  int dstCanvasHeight,
                                  std::size_t dstPitchBytes,
                                  int dstX,
                                  int dstY,
                                  int dstTileWidth,
                                  int dstTileHeight,
                                  cudaStream_t stream);

} // namespace cuda
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_CUDA_GPU_KERNELS_HPP

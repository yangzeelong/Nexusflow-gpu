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

/// Launches the same preprocessing kernel over the half-open source-pixel ROI
/// [roiX, roiX + roiWidth) x [roiY, roiY + roiHeight). @p srcWidth/@p srcHeight
/// and @p srcPitchBytes still describe the complete source frame. The ROI must
/// be non-empty and contained in that frame.
cudaError_t LaunchPreprocessRoi(const std::uint8_t* src,
                                int srcWidth,
                                int srcHeight,
                                std::size_t srcPitchBytes,
                                int srcChannels,
                                bool swapChannels,
                                float* dst,
                                int dstWidth,
                                int dstHeight,
                                int roiX,
                                int roiY,
                                int roiWidth,
                                int roiHeight,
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

/// Device-side POD command for @ref LaunchDrawOsdRects.
struct OsdRectCmd {
    int x;
    int y;
    int width;
    int height;
    int thickness;
    std::uint8_t b;
    std::uint8_t g;
    std::uint8_t r;
    std::uint8_t a;
    std::uint8_t filled;
    std::uint8_t pad[3];
};

/// Device-side POD command for @ref LaunchDrawOsdLines.
struct OsdLineCmd {
    int x1;
    int y1;
    int x2;
    int y2;
    int thickness;
    std::uint8_t b;
    std::uint8_t g;
    std::uint8_t r;
    std::uint8_t a;
};

/// Device-side POD command for @ref LaunchDrawOsdGlyphs.
struct OsdGlyphCmd {
    int dstX;
    int dstY;
    int atlasX;
    int atlasY;
    int width;
    int height;
    std::uint8_t b;
    std::uint8_t g;
    std::uint8_t r;
    std::uint8_t a;
};

/// Draws @p numRects filled or hollow rectangles onto a BGR24 device canvas.
cudaError_t LaunchDrawOsdRects(std::uint8_t* canvas,
                               int canvasWidth,
                               int canvasHeight,
                               std::size_t canvasPitchBytes,
                               const OsdRectCmd* rects,
                               std::size_t numRects,
                               cudaStream_t stream);

/// Draws @p numLines line segments onto a BGR24 device canvas.
cudaError_t LaunchDrawOsdLines(std::uint8_t* canvas,
                               int canvasWidth,
                               int canvasHeight,
                               std::size_t canvasPitchBytes,
                               const OsdLineCmd* lines,
                               std::size_t numLines,
                               cudaStream_t stream);

/// Draws @p numGlyphs alpha-blended glyphs from a single-channel 8-bit @p atlas
/// onto a BGR24 device canvas.
cudaError_t LaunchDrawOsdGlyphs(std::uint8_t* canvas,
                                int canvasWidth,
                                int canvasHeight,
                                std::size_t canvasPitchBytes,
                                const std::uint8_t* atlas,
                                int atlasWidth,
                                int atlasHeight,
                                const OsdGlyphCmd* glyphs,
                                std::size_t numGlyphs,
                                cudaStream_t stream);

} // namespace cuda
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_CUDA_GPU_KERNELS_HPP

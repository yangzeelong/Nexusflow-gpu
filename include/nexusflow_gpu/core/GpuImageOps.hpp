#ifndef NEXUSFLOW_GPU_CORE_GPU_IMAGE_OPS_HPP
#define NEXUSFLOW_GPU_CORE_GPU_IMAGE_OPS_HPP

#include <cstddef>

namespace nexusflow {
namespace gpu {

class GpuBuffer;
class GpuStream;

/// Resizes a packed BGR24 image @p src using bilinear interpolation and blits
/// it into the rectangle `[dstX, dstX + dstTileWidth) x [dstY, dstY + dstTileHeight)`
/// of @p dstCanvas.
///
/// When CUDA is enabled and both buffers reside in device memory on the stream's
/// device, executes asynchronously on @p stream without host synchronization.
/// Otherwise falls back to a semantically identical CPU bilinear implementation.
bool ResizeBlitBgr24(const GpuBuffer& src,
                     int srcWidth,
                     int srcHeight,
                     std::size_t srcPitch,
                     GpuBuffer& dstCanvas,
                     int dstCanvasWidth,
                     int dstCanvasHeight,
                     std::size_t dstPitch,
                     int dstX,
                     int dstY,
                     int dstTileWidth,
                     int dstTileHeight,
                     GpuStream& stream);

/// Zero-fills @p buf asynchronously on @p stream (CUDA `cudaMemsetAsync` for
/// device/managed memory, or host memset fallback).
bool ClearBufferZero(GpuBuffer& buf, GpuStream& stream);

/// Zero-fills the rectangle `[dstX, dstX + dstWidth) x [dstY, dstY + dstHeight)`
/// of a packed BGR24 canvas asynchronously on @p stream (`cudaMemset2DAsync` on
/// CUDA device/managed memory, or host row-wise memset fallback).
bool ClearRectZeroBgr24(GpuBuffer& dstCanvas,
                        int dstCanvasWidth,
                        int dstCanvasHeight,
                        std::size_t dstPitch,
                        int dstX,
                        int dstY,
                        int dstWidth,
                        int dstHeight,
                        GpuStream& stream);

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_CORE_GPU_IMAGE_OPS_HPP

#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuImageOps.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if NF_GPU_HAS_CUDA
#include "../cuda/GpuKernels.hpp"

#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

inline std::uint8_t ClampRoundToByte(float value) {
    int rounded = static_cast<int>(value + 0.5f);
    if (rounded < 0) {
        rounded = 0;
    } else if (rounded > 255) {
        rounded = 255;
    }
    return static_cast<std::uint8_t>(rounded);
}

void ResizeBlitBgr24Cpu(const std::uint8_t* src,
                        int srcWidth,
                        int srcHeight,
                        std::size_t srcPitch,
                        std::uint8_t* dstCanvas,
                        std::size_t dstPitch,
                        int dstX,
                        int dstY,
                        int dstTileWidth,
                        int dstTileHeight) {
    const float scaleX = static_cast<float>(srcWidth) / static_cast<float>(dstTileWidth);
    const float scaleY = static_cast<float>(srcHeight) / static_cast<float>(dstTileHeight);
    const float maxSrcX = static_cast<float>(srcWidth - 1);
    const float maxSrcY = static_cast<float>(srcHeight - 1);

    for (int ty = 0; ty < dstTileHeight; ++ty) {
        const float fy = (static_cast<float>(ty) + 0.5f) * scaleY - 0.5f;
        const float clampedY = std::min(std::max(fy, 0.0f), maxSrcY);
        const int y0 = static_cast<int>(std::floor(clampedY));
        const int y1 = (y0 + 1 < srcHeight) ? (y0 + 1) : y0;
        const float wy = clampedY - static_cast<float>(y0);
        const float invWy = 1.0f - wy;

        const std::uint8_t* row0 = src + static_cast<std::size_t>(y0) * srcPitch;
        const std::uint8_t* row1 = src + static_cast<std::size_t>(y1) * srcPitch;
        std::uint8_t* dstRow = dstCanvas + static_cast<std::size_t>(dstY + ty) * dstPitch;

        for (int tx = 0; tx < dstTileWidth; ++tx) {
            const float fx = (static_cast<float>(tx) + 0.5f) * scaleX - 0.5f;
            const float clampedX = std::min(std::max(fx, 0.0f), maxSrcX);
            const int x0 = static_cast<int>(std::floor(clampedX));
            const int x1 = (x0 + 1 < srcWidth) ? (x0 + 1) : x0;
            const float wx = clampedX - static_cast<float>(x0);
            const float invWx = 1.0f - wx;

            const float w00 = invWx * invWy;
            const float w10 = wx * invWy;
            const float w01 = invWx * wy;
            const float w11 = wx * wy;

            const std::uint8_t* p00 = row0 + static_cast<std::size_t>(x0) * 3u;
            const std::uint8_t* p10 = row0 + static_cast<std::size_t>(x1) * 3u;
            const std::uint8_t* p01 = row1 + static_cast<std::size_t>(x0) * 3u;
            const std::uint8_t* p11 = row1 + static_cast<std::size_t>(x1) * 3u;

            std::uint8_t* dstPx = dstRow + static_cast<std::size_t>(dstX + tx) * 3u;
            for (int c = 0; c < 3; ++c) {
                const float val = w00 * static_cast<float>(p00[c]) + w10 * static_cast<float>(p10[c]) +
                                  w01 * static_cast<float>(p01[c]) + w11 * static_cast<float>(p11[c]);
                dstPx[c] = ClampRoundToByte(val);
            }
        }
    }
}

}  // namespace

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
                     GpuStream& stream) {
    if (!src.IsValid() || !dstCanvas.IsValid() || !stream.IsValid()) {
        return false;
    }
    if (srcWidth <= 0 || srcHeight <= 0 || dstCanvasWidth <= 0 || dstCanvasHeight <= 0 || dstTileWidth <= 0 ||
        dstTileHeight <= 0) {
        return false;
    }
    if (dstX < 0 || dstY < 0 || dstTileWidth > dstCanvasWidth - dstX || dstTileHeight > dstCanvasHeight - dstY) {
        return false;
    }

    const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    if (static_cast<std::size_t>(srcWidth) > maxSize / 3u || static_cast<std::size_t>(dstCanvasWidth) > maxSize / 3u) {
        return false;
    }
    const std::size_t srcMinRowBytes = static_cast<std::size_t>(srcWidth) * 3u;
    const std::size_t dstMinRowBytes = static_cast<std::size_t>(dstCanvasWidth) * 3u;
    if (srcPitch < srcMinRowBytes || dstPitch < dstMinRowBytes) {
        return false;
    }
    if (static_cast<std::size_t>(srcHeight) > maxSize / srcPitch ||
        static_cast<std::size_t>(dstCanvasHeight) > maxSize / dstPitch) {
        return false;
    }
    const std::size_t requiredSrcBytes = srcPitch * static_cast<std::size_t>(srcHeight);
    const std::size_t requiredDstBytes = dstPitch * static_cast<std::size_t>(dstCanvasHeight);
    if (src.SizeBytes() < requiredSrcBytes || dstCanvas.SizeBytes() < requiredDstBytes) {
        return false;
    }

#if NF_GPU_HAS_CUDA
    if (src.Type() == MemoryType::kDevice && dstCanvas.Type() == MemoryType::kDevice &&
        src.DeviceId() == dstCanvas.DeviceId() && src.DeviceId() == stream.DeviceId()) {
        ScopedDeviceGuard guard(stream.DeviceId());
        if (!guard.IsValid()) {
            return false;
        }
        const cudaError_t err = cuda::LaunchResizeBlitBgr24(static_cast<const std::uint8_t*>(src.Data()),
                                                            srcWidth,
                                                            srcHeight,
                                                            srcPitch,
                                                            static_cast<std::uint8_t*>(dstCanvas.Data()),
                                                            dstCanvasWidth,
                                                            dstCanvasHeight,
                                                            dstPitch,
                                                            dstX,
                                                            dstY,
                                                            dstTileWidth,
                                                            dstTileHeight,
                                                            static_cast<cudaStream_t>(stream.NativeHandle()));
        if (err != cudaSuccess) {
            LOG_ERROR("ResizeBlitBgr24 CUDA kernel launch failed: {}", cudaGetErrorString(err));
            return false;
        }
        return true;
    }
#endif

    std::vector<std::uint8_t> hostSrc(requiredSrcBytes);
    std::vector<std::uint8_t> hostDst(requiredDstBytes);
    if (!src.CopyToHost(hostSrc.data(), requiredSrcBytes, &stream) ||
        !dstCanvas.CopyToHost(hostDst.data(), requiredDstBytes, &stream) || !stream.Synchronize()) {
        LOG_ERROR("ResizeBlitBgr24 CPU fallback failed to download buffers");
        return false;
    }

    ResizeBlitBgr24Cpu(hostSrc.data(),
                       srcWidth,
                       srcHeight,
                       srcPitch,
                       hostDst.data(),
                       dstPitch,
                       dstX,
                       dstY,
                       dstTileWidth,
                       dstTileHeight);

    if (!dstCanvas.CopyFromHost(hostDst.data(), requiredDstBytes, &stream) || !stream.Synchronize()) {
        LOG_ERROR("ResizeBlitBgr24 CPU fallback failed to upload canvas");
        return false;
    }
    return true;
}

bool ClearBufferZero(GpuBuffer& buf, GpuStream& stream) {
    if (!buf.IsValid() || !stream.IsValid()) {
        return false;
    }
    if (buf.Type() == MemoryType::kDevice && buf.DeviceId() != stream.DeviceId()) {
        return false;
    }

#if NF_GPU_HAS_CUDA
    if (buf.Type() == MemoryType::kDevice || buf.Type() == MemoryType::kManaged) {
        ScopedDeviceGuard guard(buf.DeviceId());
        if (!guard.IsValid()) {
            return false;
        }
        const cudaError_t err =
            cudaMemsetAsync(buf.Data(), 0, buf.SizeBytes(), static_cast<cudaStream_t>(stream.NativeHandle()));
        if (err != cudaSuccess) {
            LOG_ERROR("ClearBufferZero cudaMemsetAsync failed: {}", cudaGetErrorString(err));
            return false;
        }
        return true;
    }
    if (!stream.Synchronize()) {
        return false;
    }
    std::memset(buf.Data(), 0, buf.SizeBytes());
    return true;
#else
    (void)stream;
    std::memset(buf.Data(), 0, buf.SizeBytes());
    return true;
#endif
}

bool ClearRectZeroBgr24(GpuBuffer& dstCanvas,
                        int dstCanvasWidth,
                        int dstCanvasHeight,
                        std::size_t dstPitch,
                        int dstX,
                        int dstY,
                        int dstWidth,
                        int dstHeight,
                        GpuStream& stream) {
    if (!dstCanvas.IsValid() || !stream.IsValid()) {
        return false;
    }
    if (dstCanvasWidth <= 0 || dstCanvasHeight <= 0 || dstWidth <= 0 || dstHeight <= 0) {
        return false;
    }
    if (dstX < 0 || dstY < 0 || dstWidth > dstCanvasWidth - dstX || dstHeight > dstCanvasHeight - dstY) {
        return false;
    }
    const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    if (static_cast<std::size_t>(dstCanvasWidth) > maxSize / 3u) {
        return false;
    }
    const std::size_t minRowBytes = static_cast<std::size_t>(dstCanvasWidth) * 3u;
    if (dstPitch < minRowBytes || static_cast<std::size_t>(dstCanvasHeight) > maxSize / dstPitch) {
        return false;
    }
    const std::size_t requiredBytes = dstPitch * static_cast<std::size_t>(dstCanvasHeight);
    if (dstCanvas.SizeBytes() < requiredBytes) {
        return false;
    }
    if (dstCanvas.Type() == MemoryType::kDevice && dstCanvas.DeviceId() != stream.DeviceId()) {
        return false;
    }

    const std::size_t rectRowBytes = static_cast<std::size_t>(dstWidth) * 3u;
    const std::size_t startOffset = static_cast<std::size_t>(dstY) * dstPitch + static_cast<std::size_t>(dstX) * 3u;

#if NF_GPU_HAS_CUDA
    if (dstCanvas.Type() == MemoryType::kDevice || dstCanvas.Type() == MemoryType::kManaged) {
        ScopedDeviceGuard guard(dstCanvas.DeviceId());
        if (!guard.IsValid()) {
            return false;
        }
        auto* basePtr = static_cast<std::uint8_t*>(dstCanvas.Data()) + startOffset;
        const cudaError_t err = cudaMemset2DAsync(basePtr,
                                                  dstPitch,
                                                  0,
                                                  rectRowBytes,
                                                  static_cast<std::size_t>(dstHeight),
                                                  static_cast<cudaStream_t>(stream.NativeHandle()));
        if (err != cudaSuccess) {
            LOG_ERROR("ClearRectZeroBgr24 cudaMemset2DAsync failed: {}", cudaGetErrorString(err));
            return false;
        }
        return true;
    }
    if (!stream.Synchronize()) {
        return false;
    }
#else
    (void)stream;
#endif

    auto* basePtr = static_cast<std::uint8_t*>(dstCanvas.Data()) + startOffset;
    for (int row = 0; row < dstHeight; ++row) {
        std::memset(basePtr + static_cast<std::size_t>(row) * dstPitch, 0, rectRowBytes);
    }
    return true;
}

}  // namespace gpu
}  // namespace nexusflow

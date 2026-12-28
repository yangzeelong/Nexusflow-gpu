#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/ops/PreprocessOp.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if NF_GPU_HAS_CUDA
#include "../cuda/GpuKernels.hpp"

#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

int ChannelsForFormat(PixelFormat format) {
    switch (format) {
        case PixelFormat::kRGB8:
        case PixelFormat::kBGR8:
            return 3;
        case PixelFormat::kRGBA8:
        case PixelFormat::kBGRA8:
            return 4;
        default:
            return 0;
    }
}

std::size_t CheckedMultiply(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(std::string("PreprocessOp: size overflow while computing ") + what);
    }
    return a * b;
}

struct SourceGeometry {
    std::size_t rowStride = 0;
    int channels = 0;
    std::size_t requiredBytes = 0;
};

SourceGeometry ValidateFrame(const GpuFrame& frame) {
    if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
        throw std::runtime_error("PreprocessOp: received invalid GpuFrame");
    }
    SourceGeometry geometry;
    geometry.channels = ChannelsForFormat(frame.format);
    if (geometry.channels == 0) {
        throw std::runtime_error("PreprocessOp: unsupported pixel format");
    }
    const std::size_t minRowBytes = CheckedMultiply(
        static_cast<std::size_t>(frame.width), static_cast<std::size_t>(geometry.channels), "row width");
    geometry.rowStride = frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
    if (geometry.rowStride < minRowBytes) {
        throw std::runtime_error("PreprocessOp: GpuFrame pitch smaller than row width");
    }
    geometry.requiredBytes =
        CheckedMultiply(geometry.rowStride, static_cast<std::size_t>(frame.height), "source bytes");
    if (frame.buffer->SizeBytes() < geometry.requiredBytes) {
        throw std::runtime_error("PreprocessOp: GpuFrame buffer smaller than geometry");
    }
    return geometry;
}

void WaitFrameReady(const GpuFrame& frame, GpuStream& stream) {
    if (frame.readyEvent && !stream.WaitEvent(*frame.readyEvent)) {
        throw std::runtime_error("PreprocessOp: failed to enqueue input readiness wait");
    }
}

void ConvertFrameHost(const SourceGeometry& geometry,
                      const PreprocessConfig& config,
                      int roiX,
                      int roiY,
                      int roiWidth,
                      int roiHeight,
                      const std::uint8_t* hostSrc,
                      float* dstFrame,
                      std::size_t planeSize,
                      bool swapChannels) {
    for (int dy = 0; dy < config.targetHeight; ++dy) {
        int sy = roiY + (dy * roiHeight) / config.targetHeight;
        if (sy >= roiY + roiHeight) {
            sy = roiY + roiHeight - 1;
        }
        const std::uint8_t* srcRow = hostSrc + static_cast<std::size_t>(sy) * geometry.rowStride;
        for (int dx = 0; dx < config.targetWidth; ++dx) {
            int sx = roiX + (dx * roiWidth) / config.targetWidth;
            if (sx >= roiX + roiWidth) {
                sx = roiX + roiWidth - 1;
            }
            const std::uint8_t* px =
                srcRow + static_cast<std::size_t>(sx) * static_cast<std::size_t>(geometry.channels);
            const float c0 = static_cast<float>(swapChannels ? px[2] : px[0]);
            const float c1 = static_cast<float>(px[1]);
            const float c2 = static_cast<float>(swapChannels ? px[0] : px[2]);
            const std::size_t dstIdx = static_cast<std::size_t>(dy) * static_cast<std::size_t>(config.targetWidth) +
                                       static_cast<std::size_t>(dx);
            dstFrame[0u * planeSize + dstIdx] = (c0 * config.scale - config.mean[0]) / config.std[0];
            dstFrame[1u * planeSize + dstIdx] = (c1 * config.scale - config.mean[1]) / config.std[1];
            dstFrame[2u * planeSize + dstIdx] = (c2 * config.scale - config.mean[2]) / config.std[2];
        }
    }
}

}  // namespace

PreprocessOp::PreprocessOp(PreprocessConfig config) {
    Configure(config);
}

ErrorCode PreprocessOp::Configure(const PreprocessConfig& config) {
    if (config.targetWidth <= 0 || config.targetHeight <= 0 || config.std[0] == 0.0f || config.std[1] == 0.0f ||
        config.std[2] == 0.0f) {
        return ErrorCode::FAILURE;
    }
    m_config = config;
    return ErrorCode::SUCCESS;
}

PreprocessOutput PreprocessOp::RunSingle(const GpuFrame& frame, GpuMemoryPool& outputPool, GpuStream& stream) const {
    const SourceGeometry geometry = ValidateFrame(frame);
    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        throw std::runtime_error("PreprocessOp: failed to bind GPU device " + std::to_string(stream.DeviceId()));
    }
    const std::size_t planeSize = CheckedMultiply(static_cast<std::size_t>(m_config.targetWidth),
                                                  static_cast<std::size_t>(m_config.targetHeight),
                                                  "output plane");
    const std::size_t outFloats = CheckedMultiply(3u, planeSize, "output elements");
    const std::size_t outBytes = CheckedMultiply(outFloats, sizeof(float), "output bytes");

    auto outBuf = outputPool.Acquire(outBytes, MemoryType::kDevice);
    if (!outBuf) {
        throw std::runtime_error("PreprocessOp: failed to acquire output buffer");
    }

    WaitFrameReady(frame, stream);

    const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
    const bool swapChannels = (m_config.swapRB != implicitBgr);

    bool gpuPathCompleted = false;
#if NF_GPU_HAS_CUDA
    if (frame.buffer->Type() == MemoryType::kDevice && outBuf->Type() == MemoryType::kDevice) {
        const float invStd[3] = {1.0f / m_config.std[0], 1.0f / m_config.std[1], 1.0f / m_config.std[2]};
        const cudaError_t err = cuda::LaunchPreprocess(static_cast<const std::uint8_t*>(frame.buffer->Data()),
                                                       frame.width,
                                                       frame.height,
                                                       geometry.rowStride,
                                                       geometry.channels,
                                                       swapChannels,
                                                       static_cast<float*>(outBuf->Data()),
                                                       m_config.targetWidth,
                                                       m_config.targetHeight,
                                                       m_config.scale,
                                                       m_config.mean.data(),
                                                       invStd,
                                                       static_cast<cudaStream_t>(stream.NativeHandle()));
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("PreprocessOp: CUDA preprocess kernel failed: ") +
                                     cudaGetErrorString(err));
        }
        gpuPathCompleted = true;
    }
#endif

    if (!gpuPathCompleted) {
        std::vector<std::uint8_t> hostSrc(geometry.requiredBytes);
        if (!frame.buffer->CopyToHost(hostSrc.data(), geometry.requiredBytes, &stream) || !stream.Synchronize()) {
            throw std::runtime_error("PreprocessOp: failed to read GpuFrame");
        }

        std::vector<float> hostDst(outFloats, 0.0f);
        for (int dy = 0; dy < m_config.targetHeight; ++dy) {
            int sy = (dy * frame.height) / m_config.targetHeight;
            if (sy >= frame.height) {
                sy = frame.height - 1;
            }
            const std::uint8_t* srcRow = hostSrc.data() + static_cast<std::size_t>(sy) * geometry.rowStride;
            for (int dx = 0; dx < m_config.targetWidth; ++dx) {
                int sx = (dx * frame.width) / m_config.targetWidth;
                if (sx >= frame.width) {
                    sx = frame.width - 1;
                }
                const std::uint8_t* px =
                    srcRow + static_cast<std::size_t>(sx) * static_cast<std::size_t>(geometry.channels);
                const float c0 = static_cast<float>(swapChannels ? px[2] : px[0]);
                const float c1 = static_cast<float>(px[1]);
                const float c2 = static_cast<float>(swapChannels ? px[0] : px[2]);
                const std::size_t dstIdx =
                    static_cast<std::size_t>(dy) * static_cast<std::size_t>(m_config.targetWidth) +
                    static_cast<std::size_t>(dx);
                hostDst[0u * planeSize + dstIdx] = (c0 * m_config.scale - m_config.mean[0]) / m_config.std[0];
                hostDst[1u * planeSize + dstIdx] = (c1 * m_config.scale - m_config.mean[1]) / m_config.std[1];
                hostDst[2u * planeSize + dstIdx] = (c2 * m_config.scale - m_config.mean[2]) / m_config.std[2];
            }
        }

        if (!outBuf->CopyFromHost(hostDst.data(), outBytes, &stream) || !stream.Synchronize()) {
            throw std::runtime_error("PreprocessOp: failed to upload output tensor");
        }
    }

    const FrameStamp stamp = frame.EffectiveStamp();
    GpuTensor tensor;
    tensor.name = m_config.outputName;
    tensor.shape = {1, 3, m_config.targetHeight, m_config.targetWidth};
    tensor.dtype = DataType::kFloat32;
    tensor.stamp = stamp;
    tensor.frameRef = frame.frameRef;
    tensor.frameId = stamp.key.frameIndex;
    tensor.streamId = stamp.key.sourceId;
    tensor.buffer = std::move(outBuf);

    PreprocessOutput output;
    output.tensor = std::move(tensor);
    CoordTransform transform;
    transform.srcWidth = frame.width;
    transform.srcHeight = frame.height;
    transform.dstWidth = m_config.targetWidth;
    transform.dstHeight = m_config.targetHeight;
    transform.scaleX = static_cast<float>(frame.width) / static_cast<float>(m_config.targetWidth);
    transform.scaleY = static_cast<float>(frame.height) / static_cast<float>(m_config.targetHeight);
    output.transforms.push_back(transform);
    return output;
}

PreprocessOutput
PreprocessOp::RunBatchDirect(const std::vector<GpuFrame>& frames, GpuMemoryPool& outputPool, GpuStream& stream) const {
    if (frames.empty()) {
        throw std::runtime_error("PreprocessOp: RunBatchDirect requires at least one frame");
    }

    std::vector<SourceGeometry> geometries;
    geometries.reserve(frames.size());
    for (const GpuFrame& frame : frames) {
        geometries.push_back(ValidateFrame(frame));
    }

    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        throw std::runtime_error("PreprocessOp: failed to bind GPU device " + std::to_string(stream.DeviceId()));
    }

    const std::size_t batchSize = frames.size();
    const std::size_t planeSize = CheckedMultiply(static_cast<std::size_t>(m_config.targetWidth),
                                                  static_cast<std::size_t>(m_config.targetHeight),
                                                  "output plane");
    const std::size_t floatsPerFrame = CheckedMultiply(3u, planeSize, "per-frame output elements");
    const std::size_t outFloats = CheckedMultiply(batchSize, floatsPerFrame, "batch output elements");
    const std::size_t outBytes = CheckedMultiply(outFloats, sizeof(float), "batch output bytes");

    auto outBuf = outputPool.Acquire(outBytes, MemoryType::kDevice);
    if (!outBuf) {
        throw std::runtime_error("PreprocessOp: failed to acquire batch output buffer");
    }

    for (const GpuFrame& frame : frames) {
        WaitFrameReady(frame, stream);
    }

    bool allDevice = (outBuf->Type() == MemoryType::kDevice);
    for (const GpuFrame& frame : frames) {
        allDevice = allDevice && (frame.buffer->Type() == MemoryType::kDevice);
    }

    bool gpuPathCompleted = false;
#if NF_GPU_HAS_CUDA
    if (allDevice) {
        const float invStd[3] = {1.0f / m_config.std[0], 1.0f / m_config.std[1], 1.0f / m_config.std[2]};
        auto* dstBase = static_cast<float*>(outBuf->Data());
        for (std::size_t b = 0; b < batchSize; ++b) {
            const GpuFrame& frame = frames[b];
            const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
            const bool swapChannels = (m_config.swapRB != implicitBgr);
            const cudaError_t err = cuda::LaunchPreprocess(static_cast<const std::uint8_t*>(frame.buffer->Data()),
                                                           frame.width,
                                                           frame.height,
                                                           geometries[b].rowStride,
                                                           geometries[b].channels,
                                                           swapChannels,
                                                           dstBase + b * floatsPerFrame,
                                                           m_config.targetWidth,
                                                           m_config.targetHeight,
                                                           m_config.scale,
                                                           m_config.mean.data(),
                                                           invStd,
                                                           static_cast<cudaStream_t>(stream.NativeHandle()));
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("PreprocessOp: CUDA batch preprocess kernel failed: ") +
                                         cudaGetErrorString(err));
            }
        }
        gpuPathCompleted = true;
    }
#else
    (void)allDevice;
#endif

    if (!gpuPathCompleted) {
        // Host fallback: one stream wait for all source copies and one upload for
        // the whole packed batch, then CPU conversion into the packed layout.
        std::vector<std::vector<std::uint8_t>> hostSrcs;
        hostSrcs.reserve(batchSize);
        for (std::size_t b = 0; b < batchSize; ++b) {
            hostSrcs.emplace_back(geometries[b].requiredBytes);
            if (!frames[b].buffer->CopyToHost(hostSrcs.back().data(), geometries[b].requiredBytes, &stream)) {
                throw std::runtime_error("PreprocessOp: failed to read GpuFrame batch source");
            }
        }
        if (!stream.Synchronize()) {
            throw std::runtime_error("PreprocessOp: failed to synchronize host fallback source copies");
        }

        std::vector<float> hostDst(outFloats, 0.0f);
        for (std::size_t b = 0; b < batchSize; ++b) {
            const GpuFrame& frame = frames[b];
            const SourceGeometry& geometry = geometries[b];
            const auto& hostSrc = hostSrcs[b];
            const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
            const bool swapChannels = (m_config.swapRB != implicitBgr);
            float* dstFrame = hostDst.data() + b * floatsPerFrame;

            ConvertFrameHost(
                geometry, m_config, 0, 0, frame.width, frame.height, hostSrc.data(), dstFrame, planeSize, swapChannels);
        }

        if (!outBuf->CopyFromHost(hostDst.data(), outBytes, &stream) || !stream.Synchronize()) {
            throw std::runtime_error("PreprocessOp: failed to upload packed batch output tensor");
        }
    }

    const FrameStamp firstStamp = frames.front().EffectiveStamp();
    GpuTensor tensor;
    tensor.name = m_config.outputName;
    tensor.shape = {static_cast<std::int64_t>(batchSize), 3, m_config.targetHeight, m_config.targetWidth};
    tensor.dtype = DataType::kFloat32;
    tensor.stamp = firstStamp;
    tensor.frameRef = frames.front().frameRef;
    tensor.frameId = firstStamp.key.frameIndex;
    tensor.streamId = firstStamp.key.sourceId;
    tensor.buffer = std::move(outBuf);

    PreprocessOutput output;
    output.tensor = std::move(tensor);
    output.transforms.reserve(batchSize);
    for (std::size_t b = 0; b < batchSize; ++b) {
        const GpuFrame& frame = frames[b];
        CoordTransform transform;
        transform.srcWidth = frame.width;
        transform.srcHeight = frame.height;
        transform.dstWidth = m_config.targetWidth;
        transform.dstHeight = m_config.targetHeight;
        transform.scaleX = static_cast<float>(frame.width) / static_cast<float>(m_config.targetWidth);
        transform.scaleY = static_cast<float>(frame.height) / static_cast<float>(m_config.targetHeight);
        output.transforms.push_back(transform);
    }
    return output;
}

PreprocessOutput PreprocessOp::RunRoiBatch(const std::vector<GpuFrame>& frames,
                                           const std::vector<RoiCrop>& crops,
                                           GpuMemoryPool& outputPool,
                                           GpuStream& stream) const {
    if (crops.empty()) {
        return PreprocessOutput();
    }

    std::vector<SourceGeometry> geometries(frames.size());
    std::vector<bool> validated(frames.size(), false);
    for (std::size_t r = 0; r < crops.size(); ++r) {
        const RoiCrop& crop = crops[r];
        if (crop.frameIndex >= frames.size()) {
            throw std::runtime_error("PreprocessOp: ROI frameIndex out of range");
        }
        const GpuFrame& frame = frames[crop.frameIndex];
        if (!validated[crop.frameIndex]) {
            geometries[crop.frameIndex] = ValidateFrame(frame);
            validated[crop.frameIndex] = true;
        }
        if (crop.x < 0 || crop.y < 0 || crop.width <= 0 || crop.height <= 0) {
            throw std::runtime_error("PreprocessOp: invalid ROI rectangle");
        }
        if (static_cast<long long>(crop.x) + static_cast<long long>(crop.width) > frame.width ||
            static_cast<long long>(crop.y) + static_cast<long long>(crop.height) > frame.height) {
            throw std::runtime_error("PreprocessOp: ROI rectangle exceeds source frame");
        }
    }

    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        throw std::runtime_error("PreprocessOp: failed to bind GPU device " + std::to_string(stream.DeviceId()));
    }

    const std::size_t roiCount = crops.size();
    const std::size_t planeSize = CheckedMultiply(static_cast<std::size_t>(m_config.targetWidth),
                                                  static_cast<std::size_t>(m_config.targetHeight),
                                                  "ROI output plane");
    const std::size_t floatsPerRoi = CheckedMultiply(3u, planeSize, "per-ROI output elements");
    const std::size_t outFloats = CheckedMultiply(roiCount, floatsPerRoi, "ROI batch output elements");
    const std::size_t outBytes = CheckedMultiply(outFloats, sizeof(float), "ROI batch output bytes");

    auto outBuf = outputPool.Acquire(outBytes, MemoryType::kDevice);
    if (!outBuf) {
        throw std::runtime_error("PreprocessOp: failed to acquire ROI batch output buffer");
    }

    for (std::size_t i = 0; i < frames.size(); ++i) {
        if (validated[i]) {
            WaitFrameReady(frames[i], stream);
        }
    }

    bool allDevice = (outBuf->Type() == MemoryType::kDevice);
    for (std::size_t r = 0; r < roiCount; ++r) {
        allDevice = allDevice && (frames[crops[r].frameIndex].buffer->Type() == MemoryType::kDevice);
    }

    bool gpuPathCompleted = false;
#if NF_GPU_HAS_CUDA
    if (allDevice) {
        const float invStd[3] = {1.0f / m_config.std[0], 1.0f / m_config.std[1], 1.0f / m_config.std[2]};
        auto* dstBase = static_cast<float*>(outBuf->Data());
        for (std::size_t r = 0; r < roiCount; ++r) {
            const RoiCrop& crop = crops[r];
            const GpuFrame& frame = frames[crop.frameIndex];
            const SourceGeometry& geometry = geometries[crop.frameIndex];
            const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
            const bool swapChannels = (m_config.swapRB != implicitBgr);
            const cudaError_t err = cuda::LaunchPreprocessRoi(static_cast<const std::uint8_t*>(frame.buffer->Data()),
                                                              frame.width,
                                                              frame.height,
                                                              geometry.rowStride,
                                                              geometry.channels,
                                                              swapChannels,
                                                              dstBase + r * floatsPerRoi,
                                                              m_config.targetWidth,
                                                              m_config.targetHeight,
                                                              crop.x,
                                                              crop.y,
                                                              crop.width,
                                                              crop.height,
                                                              m_config.scale,
                                                              m_config.mean.data(),
                                                              invStd,
                                                              static_cast<cudaStream_t>(stream.NativeHandle()));
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("PreprocessOp: CUDA ROI preprocess kernel failed: ") +
                                         cudaGetErrorString(err));
            }
        }
        gpuPathCompleted = true;
    }
#else
    (void)allDevice;
#endif

    if (!gpuPathCompleted) {
        std::vector<std::vector<std::uint8_t>> hostSrcs(frames.size());
        for (std::size_t i = 0; i < frames.size(); ++i) {
            if (!validated[i]) {
                continue;
            }
            hostSrcs[i].resize(geometries[i].requiredBytes);
            if (!frames[i].buffer->CopyToHost(hostSrcs[i].data(), geometries[i].requiredBytes, &stream)) {
                throw std::runtime_error("PreprocessOp: failed to read GpuFrame ROI batch source");
            }
        }
        if (!stream.Synchronize()) {
            throw std::runtime_error("PreprocessOp: failed to synchronize host fallback ROI source copies");
        }

        std::vector<float> hostDst(outFloats, 0.0f);
        for (std::size_t r = 0; r < roiCount; ++r) {
            const RoiCrop& crop = crops[r];
            const GpuFrame& frame = frames[crop.frameIndex];
            const SourceGeometry& geometry = geometries[crop.frameIndex];
            const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
            const bool swapChannels = (m_config.swapRB != implicitBgr);
            ConvertFrameHost(geometry,
                             m_config,
                             crop.x,
                             crop.y,
                             crop.width,
                             crop.height,
                             hostSrcs[crop.frameIndex].data(),
                             hostDst.data() + r * floatsPerRoi,
                             planeSize,
                             swapChannels);
        }

        if (!outBuf->CopyFromHost(hostDst.data(), outBytes, &stream) || !stream.Synchronize()) {
            throw std::runtime_error("PreprocessOp: failed to upload ROI batch output tensor");
        }
    }

    const GpuFrame& firstFrame = frames[crops.front().frameIndex];
    const FrameStamp firstStamp = firstFrame.EffectiveStamp();
    GpuTensor tensor;
    tensor.name = m_config.outputName;
    tensor.shape = {static_cast<std::int64_t>(roiCount), 3, m_config.targetHeight, m_config.targetWidth};
    tensor.dtype = DataType::kFloat32;
    tensor.stamp = firstStamp;
    tensor.frameRef = firstFrame.frameRef;
    tensor.frameId = firstStamp.key.frameIndex;
    tensor.streamId = firstStamp.key.sourceId;
    tensor.buffer = std::move(outBuf);

    PreprocessOutput output;
    output.tensor = std::move(tensor);
    output.transforms.reserve(roiCount);
    for (std::size_t r = 0; r < roiCount; ++r) {
        const RoiCrop& crop = crops[r];
        const GpuFrame& frame = frames[crop.frameIndex];
        CoordTransform transform;
        transform.srcWidth = frame.width;
        transform.srcHeight = frame.height;
        transform.dstWidth = m_config.targetWidth;
        transform.dstHeight = m_config.targetHeight;
        transform.scaleX = static_cast<float>(crop.width) / static_cast<float>(m_config.targetWidth);
        transform.scaleY = static_cast<float>(crop.height) / static_cast<float>(m_config.targetHeight);
        transform.offsetX = static_cast<float>(crop.x);
        transform.offsetY = static_cast<float>(crop.y);
        output.transforms.push_back(transform);
    }
    return output;
}

}  // namespace gpu
}  // namespace nexusflow

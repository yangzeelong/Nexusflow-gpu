#include "ops/ResizeNormPreprocessor.hpp"

#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "pipeline/framework/ConfigReader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if NF_GPU_HAS_CUDA
#include "cuda/GpuKernels.hpp"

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

bool CheckedMultiplyNoThrow(std::size_t a, std::size_t b, std::size_t* out) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

std::size_t CheckedMultiply(std::size_t a, std::size_t b, const char* what) {
    std::size_t result = 0;
    if (!CheckedMultiplyNoThrow(a, b, &result)) {
        throw std::runtime_error(std::string("ResizeNormPreprocessor: size overflow while computing ") + what);
    }
    return result;
}

struct SourceGeometry {
    std::size_t rowStride = 0;
    int channels = 0;
    std::size_t requiredBytes = 0;
};

bool ValidateFrameGeometry(const GpuFrame& frame, SourceGeometry* outGeometry, std::string* error) {
    if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: received invalid GpuFrame";
        }
        return false;
    }
    if (frame.pitch < 0) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: GpuFrame has negative pitch";
        }
        return false;
    }
    SourceGeometry geometry;
    geometry.channels = ChannelsForFormat(frame.format);
    if (geometry.channels == 0) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: unsupported pixel format";
        }
        return false;
    }
    const std::size_t widthU = static_cast<std::size_t>(frame.width);
    const std::size_t heightU = static_cast<std::size_t>(frame.height);
    const std::size_t channelsU = static_cast<std::size_t>(geometry.channels);
    if (channelsU != 0 && widthU > std::numeric_limits<std::size_t>::max() / channelsU) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: row width overflow";
        }
        return false;
    }
    const std::size_t minRowBytes = widthU * channelsU;
    geometry.rowStride = frame.pitch > 0 ? static_cast<std::size_t>(frame.pitch) : minRowBytes;
    if (geometry.rowStride < minRowBytes) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: GpuFrame pitch smaller than row width";
        }
        return false;
    }
    if (geometry.rowStride != 0 && heightU > std::numeric_limits<std::size_t>::max() / geometry.rowStride) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: source bytes overflow";
        }
        return false;
    }
    geometry.requiredBytes = geometry.rowStride * heightU;
    if (frame.buffer->SizeBytes() < geometry.requiredBytes) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: GpuFrame buffer smaller than geometry";
        }
        return false;
    }
    if (outGeometry != nullptr) {
        *outGeometry = geometry;
    }
    return true;
}

bool ValidateCrop(const CropRect& crop, const GpuFrame& frame, std::string* error) {
    if (crop.x < 0 || crop.y < 0 || crop.width <= 0 || crop.height <= 0) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: invalid crop rectangle";
        }
        return false;
    }
    if (static_cast<long long>(crop.x) + static_cast<long long>(crop.width) > static_cast<long long>(frame.width) ||
        static_cast<long long>(crop.y) + static_cast<long long>(crop.height) > static_cast<long long>(frame.height)) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: crop rectangle exceeds source frame";
        }
        return false;
    }
    return true;
}

CoordTransform MakeTransform(const GpuFrame& frame, const CropRect* crop, int targetWidth, int targetHeight) {
    CoordTransform transform;
    transform.srcWidth = frame.width;
    transform.srcHeight = frame.height;
    transform.dstWidth = targetWidth;
    transform.dstHeight = targetHeight;
    if (crop == nullptr) {
        transform.scaleX = static_cast<float>(frame.width) / static_cast<float>(targetWidth);
        transform.scaleY = static_cast<float>(frame.height) / static_cast<float>(targetHeight);
        transform.offsetX = 0.0f;
        transform.offsetY = 0.0f;
    } else {
        transform.scaleX = static_cast<float>(crop->width) / static_cast<float>(targetWidth);
        transform.scaleY = static_cast<float>(crop->height) / static_cast<float>(targetHeight);
        transform.offsetX = static_cast<float>(crop->x);
        transform.offsetY = static_cast<float>(crop->y);
    }
    return transform;
}

void ConvertFrameHost(const SourceGeometry& geometry,
                      const ResizeNormConfig& config,
                      int cropX,
                      int cropY,
                      int cropWidth,
                      int cropHeight,
                      const std::uint8_t* hostSrc,
                      float* dstFrame,
                      std::size_t planeSize,
                      bool swapChannels) {
    for (int dy = 0; dy < config.targetHeight; ++dy) {
        int sy = cropY + (dy * cropHeight) / config.targetHeight;
        if (sy >= cropY + cropHeight) {
            sy = cropY + cropHeight - 1;
        }
        const std::uint8_t* srcRow = hostSrc + static_cast<std::size_t>(sy) * geometry.rowStride;
        for (int dx = 0; dx < config.targetWidth; ++dx) {
            int sx = cropX + (dx * cropWidth) / config.targetWidth;
            if (sx >= cropX + cropWidth) {
                sx = cropX + cropWidth - 1;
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

ErrorCode ResizeNormPreprocessor::Configure(const Config& config, std::string* error) {
    ConfigReader reader(config);
    ResizeNormConfig candidate;

    if (!reader.ReadInt("targetWidth", 640, &candidate.targetWidth, error)) {
        return ErrorCode::FAILURE;
    }
    if (candidate.targetWidth <= 0) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: targetWidth must be > 0";
        }
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadInt("targetHeight", 640, &candidate.targetHeight, error)) {
        return ErrorCode::FAILURE;
    }
    if (candidate.targetHeight <= 0) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: targetHeight must be > 0";
        }
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadBool("swapRB", false, &candidate.swapRB, error)) {
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadFloat("scale", 1.0f / 255.0f, &candidate.scale, error)) {
        return ErrorCode::FAILURE;
    }
    if (!std::isfinite(candidate.scale)) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: scale must be finite";
        }
        return ErrorCode::FAILURE;
    }

    std::vector<float> meanVec;
    const std::vector<float> defaultMean(3, 0.0f);
    if (!reader.ReadFloatList("mean", defaultMean, &meanVec, error)) {
        return ErrorCode::FAILURE;
    }
    if (meanVec.size() != 3u) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: mean must contain exactly 3 floats";
        }
        return ErrorCode::FAILURE;
    }
    for (std::size_t i = 0; i < 3u; ++i) {
        if (!std::isfinite(meanVec[i])) {
            if (error != nullptr) {
                *error = "ResizeNormPreprocessor: mean values must be finite";
            }
            return ErrorCode::FAILURE;
        }
        candidate.mean[i] = meanVec[i];
    }

    std::vector<float> stdVec;
    const std::vector<float> defaultStd(3, 1.0f);
    if (!reader.ReadFloatList("std", defaultStd, &stdVec, error)) {
        return ErrorCode::FAILURE;
    }
    if (stdVec.size() != 3u) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: std must contain exactly 3 floats";
        }
        return ErrorCode::FAILURE;
    }
    for (std::size_t i = 0; i < 3u; ++i) {
        if (!std::isfinite(stdVec[i]) || stdVec[i] == 0.0f) {
            if (error != nullptr) {
                *error = "ResizeNormPreprocessor: std values must be finite and non-zero";
            }
            return ErrorCode::FAILURE;
        }
        candidate.std[i] = stdVec[i];
    }

    if (!reader.ReadString("outputName", "input", &candidate.outputName, error)) {
        return ErrorCode::FAILURE;
    }
    if (candidate.outputName.empty()) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: outputName must not be empty";
        }
        return ErrorCode::FAILURE;
    }

    m_config = candidate;
    return ErrorCode::SUCCESS;
}

std::vector<SampleTensorDesc> ResizeNormPreprocessor::DescribeSampleOutput() const {
    SampleTensorDesc desc;
    desc.name = m_config.outputName;
    desc.dtype = DataType::kFloat32;
    desc.sampleShape.push_back(3);
    desc.sampleShape.push_back(static_cast<std::int64_t>(m_config.targetHeight));
    desc.sampleShape.push_back(static_cast<std::int64_t>(m_config.targetWidth));
    return std::vector<SampleTensorDesc>(1, desc);
}

ErrorCode ResizeNormPreprocessor::ProcessSampleAsync(const GpuFrame& frame,
                                                     const CropRect* crop,
                                                     std::size_t sampleIndex,
                                                     std::vector<GpuTensor>& batchOutputs,
                                                     CoordTransform& outTransform,
                                                     GpuStream& stream,
                                                     std::string* error) const {
    if (!stream.IsValid()) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: ProcessSampleAsync requires a valid GpuStream";
        }
        return ErrorCode::FAILURE;
    }
    SourceGeometry geometry;
    if (!ValidateFrameGeometry(frame, &geometry, error)) {
        return ErrorCode::FAILURE;
    }
    if (crop != nullptr && !ValidateCrop(*crop, frame, error)) {
        return ErrorCode::FAILURE;
    }
    if (batchOutputs.size() != 1u || !batchOutputs[0].IsValid() || batchOutputs[0].dtype != DataType::kFloat32) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: invalid batchOutputs tensor";
        }
        return ErrorCode::FAILURE;
    }

    std::size_t planeSize = 0;
    std::size_t floatsPerSample = 0;
    std::size_t bytesPerSample = 0;
    std::size_t requiredOffsetBytes = 0;
    if (sampleIndex == std::numeric_limits<std::size_t>::max() ||
        !CheckedMultiplyNoThrow(static_cast<std::size_t>(m_config.targetWidth),
                                static_cast<std::size_t>(m_config.targetHeight),
                                &planeSize) ||
        !CheckedMultiplyNoThrow(3u, planeSize, &floatsPerSample) ||
        !CheckedMultiplyNoThrow(floatsPerSample, sizeof(float), &bytesPerSample) ||
        !CheckedMultiplyNoThrow(sampleIndex + 1u, bytesPerSample, &requiredOffsetBytes)) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: size overflow computing sample offset";
        }
        return ErrorCode::FAILURE;
    }
    if (batchOutputs[0].buffer->SizeBytes() < requiredOffsetBytes) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: output buffer too small for sampleIndex";
        }
        return ErrorCode::FAILURE;
    }

    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: failed to bind GPU device " + std::to_string(stream.DeviceId());
        }
        return ErrorCode::FAILURE;
    }

    const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
    const bool swapChannels = (m_config.swapRB != implicitBgr);
    outTransform = MakeTransform(frame, crop, m_config.targetWidth, m_config.targetHeight);

#if NF_GPU_HAS_CUDA
    if (frame.buffer->Type() == MemoryType::kDevice && batchOutputs[0].buffer->Type() == MemoryType::kDevice) {
        const float invStd[3] = {1.0f / m_config.std[0], 1.0f / m_config.std[1], 1.0f / m_config.std[2]};
        float* dstSample = static_cast<float*>(batchOutputs[0].buffer->Data()) + sampleIndex * floatsPerSample;
        cudaError_t err = cudaSuccess;
        if (crop == nullptr) {
            err = cuda::LaunchPreprocess(static_cast<const std::uint8_t*>(frame.buffer->Data()),
                                         frame.width,
                                         frame.height,
                                         geometry.rowStride,
                                         geometry.channels,
                                         swapChannels,
                                         dstSample,
                                         m_config.targetWidth,
                                         m_config.targetHeight,
                                         m_config.scale,
                                         m_config.mean.data(),
                                         invStd,
                                         static_cast<cudaStream_t>(stream.NativeHandle()));
        } else {
            err = cuda::LaunchPreprocessCrop(static_cast<const std::uint8_t*>(frame.buffer->Data()),
                                             frame.width,
                                             frame.height,
                                             geometry.rowStride,
                                             geometry.channels,
                                             swapChannels,
                                             dstSample,
                                             m_config.targetWidth,
                                             m_config.targetHeight,
                                             crop->x,
                                             crop->y,
                                             crop->width,
                                             crop->height,
                                             m_config.scale,
                                             m_config.mean.data(),
                                             invStd,
                                             static_cast<cudaStream_t>(stream.NativeHandle()));
        }
        if (err != cudaSuccess) {
            if (error != nullptr) {
                *error =
                    std::string("ResizeNormPreprocessor: CUDA preprocess kernel failed: ") + cudaGetErrorString(err);
            }
            return ErrorCode::FAILURE;
        }
        return ErrorCode::SUCCESS;
    }
#endif

    // Single-sample host fallback (used when ProcessSampleAsync is invoked directly).
    std::vector<std::uint8_t> hostSrc(geometry.requiredBytes);
    if (!frame.buffer->CopyToHost(hostSrc.data(), geometry.requiredBytes, &stream) || !stream.Synchronize()) {
        if (error != nullptr) {
            *error = "ResizeNormPreprocessor: failed to read GpuFrame on host fallback";
        }
        return ErrorCode::FAILURE;
    }
    std::vector<float> hostDst(floatsPerSample, 0.0f);
    const int cropX = crop != nullptr ? crop->x : 0;
    const int cropY = crop != nullptr ? crop->y : 0;
    const int cropW = crop != nullptr ? crop->width : frame.width;
    const int cropH = crop != nullptr ? crop->height : frame.height;
    ConvertFrameHost(
        geometry, m_config, cropX, cropY, cropW, cropH, hostSrc.data(), hostDst.data(), planeSize, swapChannels);

    float* dstSample = static_cast<float*>(batchOutputs[0].buffer->Data()) + sampleIndex * floatsPerSample;
#if NF_GPU_HAS_CUDA
    if (batchOutputs[0].buffer->Type() == MemoryType::kDevice) {
        const cudaError_t err = cudaMemcpyAsync(dstSample,
                                                hostDst.data(),
                                                bytesPerSample,
                                                cudaMemcpyHostToDevice,
                                                static_cast<cudaStream_t>(stream.NativeHandle()));
        if (err != cudaSuccess || !stream.Synchronize()) {
            if (error != nullptr) {
                *error = "ResizeNormPreprocessor: failed to upload sample tensor on host fallback";
            }
            return ErrorCode::FAILURE;
        }
        return ErrorCode::SUCCESS;
    }
#endif
    std::memcpy(dstSample, hostDst.data(), bytesPerSample);
    return ErrorCode::SUCCESS;
}

PreprocessBatchOutput ResizeNormPreprocessor::ProcessBatchAsync(const PreprocessInput& input,
                                                                GpuMemoryPool& outputPool,
                                                                GpuStream& stream) const {
    if (input.useCrops) {
        if (input.crops.empty()) {
            return PreprocessBatchOutput();
        }
    } else {
        if (input.frames.empty()) {
            return PreprocessBatchOutput();
        }
    }

    if (!stream.IsValid()) {
        throw std::runtime_error("ResizeNormPreprocessor: ProcessBatchAsync requires a valid GpuStream");
    }

    // Validate all referenced frames and crops before touching pool or stream.
    std::vector<SourceGeometry> geometries(input.frames.size());
    std::vector<bool> referenced(input.frames.size(), false);
    std::string validationError;
    if (input.useCrops) {
        for (std::size_t r = 0; r < input.crops.size(); ++r) {
            const CropRect& crop = input.crops[r];
            if (crop.frameIndex >= input.frames.size()) {
                throw std::runtime_error("ResizeNormPreprocessor: crop frameIndex out of range");
            }
            const GpuFrame& frame = input.frames[crop.frameIndex];
            if (!referenced[crop.frameIndex]) {
                if (!ValidateFrameGeometry(frame, &geometries[crop.frameIndex], &validationError)) {
                    throw std::runtime_error(validationError);
                }
                referenced[crop.frameIndex] = true;
            }
            if (!ValidateCrop(crop, frame, &validationError)) {
                throw std::runtime_error(validationError);
            }
        }
    } else {
        for (std::size_t i = 0; i < input.frames.size(); ++i) {
            if (!ValidateFrameGeometry(input.frames[i], &geometries[i], &validationError)) {
                throw std::runtime_error(validationError);
            }
            referenced[i] = true;
        }
    }

#if NF_GPU_HAS_CUDA
    bool allDevice = true;
    for (std::size_t i = 0; i < input.frames.size(); ++i) {
        if (referenced[i] && input.frames[i].buffer->Type() != MemoryType::kDevice) {
            allDevice = false;
            break;
        }
    }
    if (allDevice) {
        // Fully async CUDA device path: delegate to base template method which
        // deduplicates readyEvent waits, allocates via DescribeSampleOutput(),
        // and calls ProcessSampleAsync() per sample with zero host sync.
        return IPreprocessor::ProcessBatchAsync(input, outputPool, stream);
    }
#endif

    // Single-batch Host/CPU-only fallback: copy each unique referenced frame once,
    // synchronize once, convert all samples into a packed host buffer, and upload once.
    const std::size_t sampleCount = input.useCrops ? input.crops.size() : input.frames.size();
    const std::size_t planeSize = CheckedMultiply(static_cast<std::size_t>(m_config.targetWidth),
                                                  static_cast<std::size_t>(m_config.targetHeight),
                                                  "output plane");
    const std::size_t floatsPerSample = CheckedMultiply(3u, planeSize, "per-sample output elements");
    const std::size_t outFloats = CheckedMultiply(sampleCount, floatsPerSample, "batch output elements");
    const std::size_t outBytes = CheckedMultiply(outFloats, sizeof(float), "batch output bytes");

    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        throw std::runtime_error("ResizeNormPreprocessor: failed to bind GPU device " +
                                 std::to_string(stream.DeviceId()));
    }

    // Deduplicate readyEvent waits; skip nullptr.
    std::vector<const GpuEvent*> waitedEvents;
    for (std::size_t i = 0; i < input.frames.size(); ++i) {
        if (!referenced[i]) {
            continue;
        }
        const GpuEvent* ev = input.frames[i].readyEvent.get();
        if (ev == nullptr) {
            continue;
        }
        if (std::find(waitedEvents.begin(), waitedEvents.end(), ev) != waitedEvents.end()) {
            continue;
        }
        if (!stream.WaitEvent(*ev)) {
            throw std::runtime_error("ResizeNormPreprocessor: failed to enqueue input readiness wait");
        }
        waitedEvents.push_back(ev);
    }

    std::shared_ptr<GpuBuffer> outBuf;
    if (outputPool.DeviceId() == stream.DeviceId()) {
        outBuf = outputPool.Acquire(outBytes, MemoryType::kDevice);
    } else {
        outBuf = GpuBuffer::Allocate(outBytes, stream.DeviceId(), MemoryType::kDevice);
    }
    if (!outBuf) {
        throw std::runtime_error("ResizeNormPreprocessor: failed to acquire batch output buffer");
    }

    std::vector<std::vector<std::uint8_t>> hostSrcs(input.frames.size());
    try {
        for (std::size_t i = 0; i < input.frames.size(); ++i) {
            if (!referenced[i]) {
                continue;
            }
            hostSrcs[i].resize(geometries[i].requiredBytes);
            if (!input.frames[i].buffer->CopyToHost(hostSrcs[i].data(), geometries[i].requiredBytes, &stream)) {
                throw std::runtime_error("ResizeNormPreprocessor: failed to read GpuFrame batch source");
            }
        }
        if (!stream.Synchronize()) {
            throw std::runtime_error("ResizeNormPreprocessor: failed to synchronize host fallback source copies");
        }
    } catch (...) {
        // Ensure any already-enqueued async D2H copies into hostSrcs[0..i-1]
        // complete before stack unwinding frees those host vectors.
        (void)stream.Synchronize();
        throw;
    }

    std::vector<float> hostDst(outFloats, 0.0f);
    PreprocessBatchOutput output;
    output.transforms.reserve(sampleCount);

    for (std::size_t s = 0; s < sampleCount; ++s) {
        const CropRect* cropPtr = input.useCrops ? &input.crops[s] : nullptr;
        const std::size_t frameIdx = input.useCrops ? cropPtr->frameIndex : s;
        const GpuFrame& frame = input.frames[frameIdx];
        const SourceGeometry& geometry = geometries[frameIdx];
        const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
        const bool swapChannels = (m_config.swapRB != implicitBgr);
        const int cropX = cropPtr != nullptr ? cropPtr->x : 0;
        const int cropY = cropPtr != nullptr ? cropPtr->y : 0;
        const int cropW = cropPtr != nullptr ? cropPtr->width : frame.width;
        const int cropH = cropPtr != nullptr ? cropPtr->height : frame.height;
        ConvertFrameHost(geometry,
                         m_config,
                         cropX,
                         cropY,
                         cropW,
                         cropH,
                         hostSrcs[frameIdx].data(),
                         hostDst.data() + s * floatsPerSample,
                         planeSize,
                         swapChannels);
        output.transforms.push_back(MakeTransform(frame, cropPtr, m_config.targetWidth, m_config.targetHeight));
    }

    if (!outBuf->CopyFromHost(hostDst.data(), outBytes, &stream) || !stream.Synchronize()) {
        throw std::runtime_error("ResizeNormPreprocessor: failed to upload packed batch output tensor");
    }

    const GpuFrame& firstFrame = input.useCrops ? input.frames[input.crops.front().frameIndex] : input.frames.front();
    const FrameStamp firstStamp = firstFrame.EffectiveStamp();
    GpuTensor tensor;
    tensor.name = m_config.outputName;
    tensor.shape = {static_cast<std::int64_t>(sampleCount), 3, m_config.targetHeight, m_config.targetWidth};
    tensor.dtype = DataType::kFloat32;
    tensor.stamp = firstStamp;
    tensor.frameRef = firstFrame.frameRef;
    tensor.frameId = firstStamp.key.frameIndex;
    tensor.streamId = firstStamp.key.sourceId;
    tensor.buffer = std::move(outBuf);
    output.tensors.push_back(std::move(tensor));

    return output;
}

}  // namespace gpu
}  // namespace nexusflow

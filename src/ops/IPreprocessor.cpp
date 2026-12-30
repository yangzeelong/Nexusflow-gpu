#include "ops/IPreprocessor.hpp"

#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

std::size_t CheckedMultiply(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(std::string("IPreprocessor: size overflow while computing ") + what);
    }
    return a * b;
}

void ValidateBaseFrame(const GpuFrame& frame) {
    if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
        throw std::runtime_error("IPreprocessor: received invalid GpuFrame");
    }
    if (frame.pitch < 0) {
        throw std::runtime_error("IPreprocessor: GpuFrame has negative pitch");
    }
}

void ValidateCropAgainstFrame(const CropRect& crop, const GpuFrame& frame) {
    if (crop.x < 0 || crop.y < 0 || crop.width <= 0 || crop.height <= 0) {
        throw std::runtime_error("IPreprocessor: invalid crop rectangle");
    }
    if (static_cast<long long>(crop.x) + static_cast<long long>(crop.width) > static_cast<long long>(frame.width) ||
        static_cast<long long>(crop.y) + static_cast<long long>(crop.height) > static_cast<long long>(frame.height)) {
        throw std::runtime_error("IPreprocessor: crop rectangle exceeds source frame bounds");
    }
}

}  // namespace

PreprocessBatchOutput
IPreprocessor::ProcessBatchAsync(const PreprocessInput& input, GpuMemoryPool& outputPool, GpuStream& stream) const {
    // Empty early return without touching pool, stream, frames, or events.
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
        throw std::runtime_error("IPreprocessor: ProcessBatchAsync requires a valid GpuStream");
    }

    const std::size_t sampleCount = input.useCrops ? input.crops.size() : input.frames.size();
    std::vector<bool> referenced(input.frames.size(), false);
    if (input.useCrops) {
        for (std::size_t i = 0; i < input.crops.size(); ++i) {
            const CropRect& crop = input.crops[i];
            if (crop.frameIndex >= input.frames.size()) {
                throw std::runtime_error("IPreprocessor: crop frameIndex out of range");
            }
            const GpuFrame& frame = input.frames[crop.frameIndex];
            if (!referenced[crop.frameIndex]) {
                ValidateBaseFrame(frame);
                referenced[crop.frameIndex] = true;
            }
            ValidateCropAgainstFrame(crop, frame);
        }
    } else {
        for (std::size_t i = 0; i < input.frames.size(); ++i) {
            ValidateBaseFrame(input.frames[i]);
            referenced[i] = true;
        }
    }

    const std::vector<SampleTensorDesc> descs = DescribeSampleOutput();
    if (descs.empty()) {
        throw std::runtime_error("IPreprocessor: DescribeSampleOutput returned empty descriptor list");
    }

    std::vector<std::size_t> tensorBatchBytes;
    tensorBatchBytes.reserve(descs.size());
    for (std::size_t d = 0; d < descs.size(); ++d) {
        const SampleTensorDesc& desc = descs[d];
        const std::size_t elemSize = DataTypeSizeBytes(desc.dtype);
        if (elemSize == 0) {
            throw std::runtime_error("IPreprocessor: output descriptor has unknown DataType");
        }
        std::size_t sampleElements = 1;
        for (std::size_t k = 0; k < desc.sampleShape.size(); ++k) {
            if (desc.sampleShape[k] <= 0) {
                throw std::runtime_error("IPreprocessor: output descriptor sampleShape dimensions must be positive");
            }
            sampleElements =
                CheckedMultiply(sampleElements, static_cast<std::size_t>(desc.sampleShape[k]), "sample elements");
        }
        const std::size_t totalElements = CheckedMultiply(sampleCount, sampleElements, "batch elements");
        const std::size_t totalBytes = CheckedMultiply(totalElements, elemSize, "batch bytes");
        tensorBatchBytes.push_back(totalBytes);
    }

    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        throw std::runtime_error("IPreprocessor: failed to bind GPU device " + std::to_string(stream.DeviceId()));
    }

    // Deduplicate per-frame readyEvent waits on stream; skip nullptr silently.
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
            throw std::runtime_error("IPreprocessor: failed to enqueue input readiness wait");
        }
        waitedEvents.push_back(ev);
    }

    const GpuFrame& firstFrame = input.useCrops ? input.frames[input.crops.front().frameIndex] : input.frames.front();
    const FrameStamp firstStamp = firstFrame.EffectiveStamp();

    PreprocessBatchOutput output;
    output.tensors.reserve(descs.size());
    for (std::size_t d = 0; d < descs.size(); ++d) {
        const SampleTensorDesc& desc = descs[d];
        std::shared_ptr<GpuBuffer> outBuf;
        if (outputPool.DeviceId() == stream.DeviceId()) {
            outBuf = outputPool.Acquire(tensorBatchBytes[d], MemoryType::kDevice);
        } else {
            outBuf = GpuBuffer::Allocate(tensorBatchBytes[d], stream.DeviceId(), MemoryType::kDevice);
        }
        if (!outBuf) {
            throw std::runtime_error("IPreprocessor: failed to acquire output tensor buffer");
        }

        GpuTensor tensor;
        tensor.name = desc.name;
        tensor.dtype = desc.dtype;
        tensor.shape.reserve(1 + desc.sampleShape.size());
        tensor.shape.push_back(static_cast<std::int64_t>(sampleCount));
        tensor.shape.insert(tensor.shape.end(), desc.sampleShape.begin(), desc.sampleShape.end());
        tensor.stamp = firstStamp;
        tensor.frameRef = firstFrame.frameRef;
        tensor.frameId = firstStamp.key.frameIndex;
        tensor.streamId = firstStamp.key.sourceId;
        tensor.buffer = std::move(outBuf);
        output.tensors.push_back(std::move(tensor));
    }

    output.transforms.resize(sampleCount);
    try {
        for (std::size_t s = 0; s < sampleCount; ++s) {
            const CropRect* cropPtr = input.useCrops ? &input.crops[s] : nullptr;
            const GpuFrame& frame = input.useCrops ? input.frames[cropPtr->frameIndex] : input.frames[s];
            std::string sampleError;
            const ErrorCode rc =
                ProcessSampleAsync(frame, cropPtr, s, output.tensors, output.transforms[s], stream, &sampleError);
            if (rc != ErrorCode::SUCCESS) {
                throw std::runtime_error(sampleError.empty() ? "IPreprocessor: ProcessSampleAsync failed"
                                                             : sampleError);
            }
        }
    } catch (...) {
        // Ensure any already-enqueued async GPU kernels writing into output
        // buffers finish before stack unwinding returns them to outputPool.
        (void)stream.Synchronize();
        throw;
    }

    return output;
}

}  // namespace gpu
}  // namespace nexusflow

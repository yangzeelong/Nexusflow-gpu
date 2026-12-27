#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <stdexcept>

namespace nexusflow {
namespace gpu {

std::size_t DataTypeSizeBytes(DataType dtype) {
    switch (dtype) {
        case DataType::kUInt8:
        case DataType::kInt8:
            return 1;
        case DataType::kFloat16:
            return 2;
        case DataType::kInt32:
        case DataType::kFloat32:
            return 4;
        case DataType::kUnknown:
        default:
            return 0;
    }
}

std::size_t GpuTensor::ElementCount() const {
    if (shape.empty()) {
        return 0;
    }
    std::size_t count = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            return 0;
        }
        count *= static_cast<std::size_t>(shape[i]);
    }
    return count;
}

std::size_t GpuTensor::ExpectedBytes() const {
    return ElementCount() * DataTypeSizeBytes(dtype);
}

} // namespace gpu

gpu::GpuFrame CloneAble<gpu::GpuFrame>::Clone(const gpu::GpuFrame& src) {
    gpu::GpuFrame copy;
    copy.frameId = src.frameId;
    copy.ptsUs = src.ptsUs;
    copy.streamId = src.streamId;
    copy.stamp = src.stamp;
    copy.frameRef = src.frameRef;
    copy.width = src.width;
    copy.height = src.height;
    copy.pitch = src.pitch;
    copy.format = src.format;

    if (src.readyEvent && !src.readyEvent->Synchronize()) {
        throw std::runtime_error("CloneAble<GpuFrame>::Clone: failed to synchronize readyEvent");
    }
    if (src.buffer) {
        copy.buffer = src.buffer->Clone();
        if (!copy.buffer) {
            throw std::runtime_error("CloneAble<GpuFrame>::Clone: failed to clone GpuBuffer");
        }
    }
    return copy;
}

gpu::GpuTensor CloneAble<gpu::GpuTensor>::Clone(const gpu::GpuTensor& src) {
    gpu::GpuTensor copy;
    copy.shape = src.shape;
    copy.dtype = src.dtype;
    copy.name = src.name;
    copy.frameId = src.frameId;
    copy.streamId = src.streamId;
    copy.stamp = src.stamp;
    copy.frameRef = src.frameRef;

    if (src.readyEvent && !src.readyEvent->Synchronize()) {
        throw std::runtime_error("CloneAble<GpuTensor>::Clone: failed to synchronize readyEvent");
    }
    if (src.buffer) {
        copy.buffer = src.buffer->Clone();
        if (!copy.buffer) {
            throw std::runtime_error("CloneAble<GpuTensor>::Clone: failed to clone GpuBuffer");
        }
    }
    return copy;
}

gpu::GpuBatch CloneAble<gpu::GpuBatch>::Clone(const gpu::GpuBatch& src) {
    gpu::GpuBatch copy;
    copy.batchId = src.batchId;
    copy.hasRouteIds = src.hasRouteIds;

    if (src.readyEvent && !src.readyEvent->Synchronize()) {
        throw std::runtime_error("CloneAble<GpuBatch>::Clone: failed to synchronize readyEvent");
    }

    copy.items.reserve(src.items.size());
    for (std::size_t i = 0; i < src.items.size(); ++i) {
        gpu::GpuBatchItem itemCopy;
        itemCopy.kind = src.items[i].kind;
        itemCopy.stamp = src.items[i].stamp;
        itemCopy.frameRef = src.items[i].frameRef;
        itemCopy.routeId = src.items[i].routeId;
        if (itemCopy.IsFrame()) {
            itemCopy.frame = CloneAble<gpu::GpuFrame>::Clone(src.items[i].frame);
        } else {
            itemCopy.tensor = CloneAble<gpu::GpuTensor>::Clone(src.items[i].tensor);
        }
        copy.items.push_back(std::move(itemCopy));
    }

    copy.packedOutputs.reserve(src.packedOutputs.size());
    for (std::size_t i = 0; i < src.packedOutputs.size(); ++i) {
        copy.packedOutputs.push_back(CloneAble<gpu::GpuTensor>::Clone(src.packedOutputs[i]));
    }

    return copy;
}

gpu::GpuMultiOutput CloneAble<gpu::GpuMultiOutput>::Clone(const gpu::GpuMultiOutput& src) {
    gpu::GpuMultiOutput copy;
    copy.stamp = src.stamp;
    copy.frameRef = src.frameRef;

    if (src.readyEvent && !src.readyEvent->Synchronize()) {
        throw std::runtime_error("CloneAble<GpuMultiOutput>::Clone: failed to synchronize readyEvent");
    }

    copy.outputs.reserve(src.outputs.size());
    for (std::size_t i = 0; i < src.outputs.size(); ++i) {
        copy.outputs.push_back(CloneAble<gpu::GpuTensor>::Clone(src.outputs[i]));
    }
    return copy;
}

gpu::GpuRouteControlSignal CloneAble<gpu::GpuRouteControlSignal>::Clone(
    const gpu::GpuRouteControlSignal& src) {
    return src;
}

} // namespace nexusflow

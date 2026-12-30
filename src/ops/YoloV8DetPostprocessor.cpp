#include "ops/YoloV8DetPostprocessor.hpp"

#include "core/GpuDevice.hpp"
#include "geometry/BoxOps.hpp"
#include "pipeline/framework/ConfigReader.hpp"

#if NF_GPU_HAS_CUDA
#include "cuda/GpuKernels.hpp"

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

constexpr std::size_t kDetectionRowFloats = 6;

bool CheckedMulSize(std::size_t a, std::size_t b, std::size_t* out) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool SafeClassIdFromFloat(float value, int* outClassId) {
    if (!std::isfinite(value)) {
        return false;
    }
    const double rounded = std::round(static_cast<double>(value));
    if (!std::isfinite(rounded) || rounded < static_cast<double>(std::numeric_limits<int>::min()) ||
        rounded > static_cast<double>(std::numeric_limits<int>::max())) {
        return false;
    }
    *outClassId = static_cast<int>(rounded);
    return true;
}

std::size_t CheckedMultiply(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(std::string("yolov8_det: size overflow while computing ") + what);
    }
    return a * b;
}

void RetainUniqueBuffer(std::vector<std::shared_ptr<GpuBuffer>>& retained, const std::shared_ptr<GpuBuffer>& buffer) {
    if (!buffer) {
        return;
    }
    for (std::size_t i = 0; i < retained.size(); ++i) {
        if (retained[i].get() == buffer.get()) {
            return;
        }
    }
    retained.push_back(buffer);
}

#if NF_GPU_HAS_CUDA
std::shared_ptr<GpuBuffer> AcquireAttachedBuffer(PostprocessStateBase& state,
                                                 GpuMemoryPool& pool,
                                                 int deviceId,
                                                 std::size_t bytes,
                                                 MemoryType type,
                                                 const char* what) {
    if (bytes == 0) {
        throw std::runtime_error(std::string("yolov8_det: zero-sized buffer requested for ") + what);
    }
    std::shared_ptr<GpuBuffer> buffer;
    if (pool.DeviceId() == deviceId) {
        buffer = pool.Acquire(bytes, type);
    } else {
        buffer = GpuBuffer::Allocate(bytes, deviceId, type);
    }
    if (!buffer) {
        throw std::runtime_error(std::string("yolov8_det: failed to acquire buffer for ") + what);
    }
    buffer->AttachCompletionEvent(state.completionEvent);
    RetainUniqueBuffer(state.retainedBuffers, buffer);
    return buffer;
}
#endif

struct YoloV8GpuNmsState : public PostprocessStateBase {
    std::size_t batchSize = 0;
    std::size_t maxDetections = 0;
    std::size_t keptStrideFloats = 0;
    std::string modelName;
    std::string modelVersion;
    std::vector<std::string> classNames;
    std::vector<CoordTransform> transforms;
    std::shared_ptr<GpuBuffer> hostKept;
    std::shared_ptr<GpuBuffer> hostCounts;
};

}  // namespace

ErrorCode YoloV8DetPostprocessor::Configure(const Config& config, std::string* error) {
    ConfigReader reader(config);
    YoloV8DetConfig candidate;

    if (!reader.ReadFloat("scoreThreshold", 0.25f, &candidate.scoreThreshold, error)) {
        return ErrorCode::FAILURE;
    }
    if (!std::isfinite(candidate.scoreThreshold)) {
        if (error != nullptr) {
            *error = "yolov8_det: scoreThreshold must be finite";
        }
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadFloat("nmsIouThreshold", 0.45f, &candidate.nmsIouThreshold, error)) {
        return ErrorCode::FAILURE;
    }
    if (!std::isfinite(candidate.nmsIouThreshold)) {
        if (error != nullptr) {
            *error = "yolov8_det: nmsIouThreshold must be finite";
        }
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadSize("maxDetections", 100u, &candidate.maxDetections, error)) {
        return ErrorCode::FAILURE;
    }
    if (candidate.maxDetections == 0u) {
        if (error != nullptr) {
            *error = "yolov8_det: maxDetections must be > 0";
        }
        return ErrorCode::FAILURE;
    }

    if (!reader.ReadString("nmsBackend", "cpu", &candidate.nmsBackend, error)) {
        return ErrorCode::FAILURE;
    }
    if (candidate.nmsBackend != "cpu" && candidate.nmsBackend != "gpu") {
        if (error != nullptr) {
            *error = "yolov8_det: unsupported nmsBackend '" + candidate.nmsBackend + "' (expected 'cpu' or 'gpu')";
        }
        return ErrorCode::FAILURE;
    }

    const std::vector<std::string> defaultClassNames;
    if (!reader.ReadStringList("classNames", defaultClassNames, &candidate.classNames, error)) {
        return ErrorCode::FAILURE;
    }

    m_config = std::move(candidate);
    return ErrorCode::SUCCESS;
}

PostprocessAsyncHandle YoloV8DetPostprocessor::ProcessBatchAsync(const PostprocessRequest& request,
                                                                 GpuStream& stream,
                                                                 GpuMemoryPool& scratchPool) const {
    if (m_config.nmsBackend != "gpu") {
        return IPostprocessor::ProcessBatchAsync(request, stream, scratchPool);
    }

#if !NF_GPU_HAS_CUDA
    (void)request;
    (void)stream;
    (void)scratchPool;
    throw std::runtime_error("yolov8_det: nmsBackend 'gpu' requires a CUDA build");
#else
    if (!stream.IsValid() || stream.NativeHandle() == nullptr) {
        throw std::runtime_error("yolov8_det: GPU NMS path requires a valid CUDA stream");
    }
    if (request.sampleCount == 0) {
        throw std::runtime_error("yolov8_det: sampleCount must be > 0");
    }
    if (request.outputs.size() != 1u) {
        throw std::runtime_error("yolov8_det: expected exactly one output tensor");
    }
    if (!request.transforms.empty() && request.transforms.size() != request.sampleCount) {
        throw std::runtime_error("yolov8_det: transforms size must be empty or equal to sampleCount");
    }

    const GpuTensor& tensor = request.outputs[0];
    if (tensor.dtype != DataType::kFloat32) {
        throw std::runtime_error("yolov8_det: output tensor must be FP32");
    }

    std::size_t batchSize = 0;
    std::size_t channels = 0;
    std::size_t numAnchors = 0;
    if (tensor.shape.size() == 3u) {
        if (tensor.shape[0] <= 0 || tensor.shape[1] < 5 || tensor.shape[2] < 0) {
            throw std::runtime_error("yolov8_det: 3D tensor requires [B > 0, C >= 5, A >= 0]");
        }
        batchSize = static_cast<std::size_t>(tensor.shape[0]);
        channels = static_cast<std::size_t>(tensor.shape[1]);
        numAnchors = static_cast<std::size_t>(tensor.shape[2]);
        if (batchSize != request.sampleCount) {
            throw std::runtime_error("yolov8_det: tensor batch dimension must match sampleCount");
        }
    } else if (tensor.shape.size() == 2u) {
        if (request.sampleCount != 1u) {
            throw std::runtime_error("yolov8_det: 2D tensor [C, A] requires sampleCount == 1");
        }
        if (tensor.shape[0] < 5 || tensor.shape[1] < 0) {
            throw std::runtime_error("yolov8_det: 2D tensor requires [C >= 5, A >= 0]");
        }
        batchSize = 1u;
        channels = static_cast<std::size_t>(tensor.shape[0]);
        numAnchors = static_cast<std::size_t>(tensor.shape[1]);
    } else {
        throw std::runtime_error("yolov8_det: tensor must be 2D [C, A] or 3D [B, C, A]");
    }

    const std::size_t perBatchFloats = CheckedMultiply(channels, numAnchors, "per-batch floats");
    const std::size_t totalFloats = CheckedMultiply(batchSize, perBatchFloats, "total floats");
    const std::size_t totalBytes = CheckedMultiply(totalFloats, sizeof(float), "total bytes");

    if (totalBytes > 0) {
        if (!tensor.buffer || !tensor.buffer->IsValid() || tensor.buffer->SizeBytes() < totalBytes) {
            throw std::runtime_error("yolov8_det: output tensor buffer is missing or smaller than shape");
        }
        if (tensor.buffer->Type() != MemoryType::kDevice) {
            throw std::runtime_error("yolov8_det: nmsBackend 'gpu' requires device-resident output tensors");
        }
    }

    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        throw std::runtime_error("yolov8_det: failed to bind GPU device " + std::to_string(stream.DeviceId()));
    }

    std::shared_ptr<YoloV8GpuNmsState> state(new YoloV8GpuNmsState());
    state->batchSize = batchSize;
    state->maxDetections = m_config.maxDetections;
    state->modelName = request.modelName;
    state->modelVersion = request.modelVersion;
    state->classNames = m_config.classNames;
    if (request.transforms.empty()) {
        state->transforms.assign(batchSize, CoordTransform());
    } else {
        state->transforms = request.transforms;
    }

    state->completionEvent = GpuEvent::Create(stream.DeviceId());
    if (!state->completionEvent) {
        throw std::runtime_error("yolov8_det: failed to create completion event");
    }

    if (tensor.buffer) {
        tensor.buffer->AttachCompletionEvent(state->completionEvent);
        RetainUniqueBuffer(state->retainedBuffers, tensor.buffer);
    }

    try {
        if (tensor.readyEvent && !stream.WaitEvent(*tensor.readyEvent)) {
            throw std::runtime_error("yolov8_det: failed to enqueue wait for readyEvent");
        }

        if (numAnchors > 0) {
            cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
            const std::size_t countBytes = CheckedMultiply(batchSize, sizeof(unsigned int), "candidate count bytes");
            const std::size_t candidateRowFloats =
                CheckedMultiply(numAnchors, kDetectionRowFloats, "candidate row floats");
            const std::size_t candidateFloats = CheckedMultiply(batchSize, candidateRowFloats, "candidate floats");
            const std::size_t candidateBytes = CheckedMultiply(candidateFloats, sizeof(float), "candidate bytes");
            const std::size_t keptStrideFloats =
                CheckedMultiply(m_config.maxDetections, kDetectionRowFloats, "NMS kept stride");
            const std::size_t keptFloats = CheckedMultiply(batchSize, keptStrideFloats, "NMS kept floats");
            const std::size_t keptBytes = CheckedMultiply(keptFloats, sizeof(float), "NMS kept bytes");
            const std::size_t workspaceBytes = cuda::NmsWorkspaceBytes(batchSize, numAnchors, m_config.maxDetections);

            std::shared_ptr<GpuBuffer> counts = AcquireAttachedBuffer(
                *state, scratchPool, stream.DeviceId(), countBytes, MemoryType::kDevice, "candidate counts");
            std::shared_ptr<GpuBuffer> candidates = AcquireAttachedBuffer(
                *state, scratchPool, stream.DeviceId(), candidateBytes, MemoryType::kDevice, "candidates");
            std::shared_ptr<GpuBuffer> keptCounts = AcquireAttachedBuffer(
                *state, scratchPool, stream.DeviceId(), countBytes, MemoryType::kDevice, "kept counts");
            std::shared_ptr<GpuBuffer> kept = AcquireAttachedBuffer(
                *state, scratchPool, stream.DeviceId(), keptBytes, MemoryType::kDevice, "kept detections");
            std::shared_ptr<GpuBuffer> workspace = AcquireAttachedBuffer(
                *state, scratchPool, stream.DeviceId(), workspaceBytes, MemoryType::kDevice, "NMS workspace");
            std::shared_ptr<GpuBuffer> hostCounts = AcquireAttachedBuffer(
                *state, scratchPool, stream.DeviceId(), countBytes, MemoryType::kPinnedHost, "host kept counts");
            std::shared_ptr<GpuBuffer> hostKept = AcquireAttachedBuffer(
                *state, scratchPool, stream.DeviceId(), keptBytes, MemoryType::kPinnedHost, "host kept detections");

            state->keptStrideFloats = keptStrideFloats;
            state->hostCounts = hostCounts;
            state->hostKept = hostKept;

            cudaError_t err = cudaMemsetAsync(counts->Data(), 0, countBytes, rawStream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("yolov8_det: CUDA count clear failed: ") +
                                         cudaGetErrorString(err));
            }
            err = cuda::LaunchDecodeYoloV8(static_cast<const float*>(tensor.buffer->Data()),
                                           batchSize,
                                           channels,
                                           numAnchors,
                                           m_config.scoreThreshold,
                                           static_cast<float*>(candidates->Data()),
                                           static_cast<unsigned int*>(counts->Data()),
                                           rawStream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("yolov8_det: CUDA decode failed: ") + cudaGetErrorString(err));
            }
            err = cuda::LaunchNms(static_cast<const float*>(candidates->Data()),
                                  static_cast<const unsigned int*>(counts->Data()),
                                  candidateRowFloats,
                                  batchSize,
                                  numAnchors,
                                  m_config.scoreThreshold,
                                  m_config.nmsIouThreshold,
                                  m_config.maxDetections,
                                  static_cast<float*>(kept->Data()),
                                  static_cast<unsigned int*>(keptCounts->Data()),
                                  workspace->Data(),
                                  workspaceBytes,
                                  rawStream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("yolov8_det: CUDA NMS failed: ") + cudaGetErrorString(err));
            }
            err =
                cudaMemcpyAsync(hostCounts->Data(), keptCounts->Data(), countBytes, cudaMemcpyDeviceToHost, rawStream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("yolov8_det: CUDA kept-count copy failed: ") +
                                         cudaGetErrorString(err));
            }
            err = cudaMemcpyAsync(hostKept->Data(), kept->Data(), keptBytes, cudaMemcpyDeviceToHost, rawStream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("yolov8_det: CUDA kept copy failed: ") + cudaGetErrorString(err));
            }
        }

        if (!state->completionEvent->Record(stream)) {
            throw std::runtime_error("yolov8_det: failed to record completion event");
        }
    } catch (...) {
        (void)stream.Synchronize();
        state->DetachCompletionEvents();
        state->retainedBuffers.clear();
        state->hostCounts.reset();
        state->hostKept.reset();
        throw;
    }

    return PostprocessAsyncHandle(state);
#endif
}

bool YoloV8DetPostprocessor::TryGetResult(const PostprocessAsyncHandle& handle,
                                          PostprocessBatchResult& outResult) const {
    if (!handle.IsValid()) {
        throw std::runtime_error("yolov8_det: TryGetResult called with invalid handle");
    }
    const std::shared_ptr<PostprocessStateBase> baseState = handle.State();
    auto* gpuState = dynamic_cast<YoloV8GpuNmsState*>(baseState.get());
    if (gpuState == nullptr) {
        return IPostprocessor::TryGetResult(handle, outResult);
    }

    if (gpuState->completed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(gpuState->mutex);
        if (gpuState->failed) {
            throw std::runtime_error(gpuState->failureMessage);
        }
        outResult = gpuState->cachedResult;
        return true;
    }
    if (!gpuState->completionEvent) {
        throw std::runtime_error("yolov8_det: postprocess handle has no completion event");
    }

    const GpuEventStatus status = gpuState->completionEvent->QueryStatus();
    if (status == GpuEventStatus::kPending) {
        return false;
    }
    if (status == GpuEventStatus::kError) {
        throw std::runtime_error("yolov8_det: completion event reported a GPU error");
    }
    if (status != GpuEventStatus::kReady) {
        throw std::runtime_error("yolov8_det: completion event returned an unknown status");
    }

    std::lock_guard<std::mutex> lock(gpuState->mutex);
    if (gpuState->completed.load(std::memory_order_acquire)) {
        if (gpuState->failed) {
            throw std::runtime_error(gpuState->failureMessage);
        }
        outResult = gpuState->cachedResult;
        return true;
    }

    PostprocessBatchResult decoded(gpuState->batchSize);
    if (gpuState->hostKept && gpuState->hostCounts) {
        const float* kept = static_cast<const float*>(gpuState->hostKept->Data());
        const unsigned int* counts = static_cast<const unsigned int*>(gpuState->hostCounts->Data());
        for (std::size_t b = 0; b < gpuState->batchSize; ++b) {
            const std::size_t keptCount =
                std::min<std::size_t>(static_cast<std::size_t>(counts[b]), gpuState->maxDetections);
            const float* base = kept + b * gpuState->keptStrideFloats;
            const CoordTransform& transform = gpuState->transforms[b];
            decoded[b].objects.reserve(keptCount);
            for (std::size_t r = 0; r < keptCount; ++r) {
                const float* row = base + r * kDetectionRowFloats;
                int classId = -1;
                if (!std::isfinite(row[4]) || !SafeClassIdFromFloat(row[5], &classId)) {
                    continue;
                }
                ObjectInfo obj;
                obj.box.x1 = row[0];
                obj.box.y1 = row[1];
                obj.box.x2 = row[2];
                obj.box.y2 = row[3];
                transform.MapBoxToSource(obj.box.x1, obj.box.y1, obj.box.x2, obj.box.y2);
                obj.score = row[4];
                obj.classId = classId;
                if (obj.classId >= 0 && static_cast<std::size_t>(obj.classId) < gpuState->classNames.size()) {
                    obj.label = gpuState->classNames[static_cast<std::size_t>(obj.classId)];
                }
                obj.modelName = gpuState->modelName;
                obj.modelVersion = gpuState->modelVersion;
                decoded[b].objects.push_back(std::move(obj));
            }
        }
    }

    gpuState->cachedResult = decoded;
    gpuState->completed.store(true, std::memory_order_release);
    gpuState->DetachCompletionEvents();
    gpuState->retainedBuffers.clear();
    gpuState->hostKept.reset();
    gpuState->hostCounts.reset();
    outResult = std::move(decoded);
    return true;
}

ErrorCode YoloV8DetPostprocessor::DecodeSampleOnHost(std::size_t /*sampleIndex*/,
                                                     const std::vector<HostTensorSlice>& sampleSlices,
                                                     const CoordTransform& transform,
                                                     PostprocessSample& outSample,
                                                     std::string* error) const {
    if (sampleSlices.size() != 1u) {
        if (error != nullptr) {
            *error = "yolov8_det: expected exactly one output tensor";
        }
        return ErrorCode::FAILURE;
    }
    const HostTensorSlice& slice = sampleSlices[0];
    if (slice.dtype != DataType::kFloat32) {
        if (error != nullptr) {
            *error = "yolov8_det: output tensor must be FP32";
        }
        return ErrorCode::FAILURE;
    }

    std::size_t channels = 0;
    std::size_t numAnchors = 0;
    if (slice.shape.size() == 3u) {
        if (slice.shape[0] != 1 || slice.shape[1] < 5 || slice.shape[2] < 0) {
            if (error != nullptr) {
                *error = "yolov8_det: invalid 3D slice shape (expected [1, C >= 5, A >= 0])";
            }
            return ErrorCode::FAILURE;
        }
        channels = static_cast<std::size_t>(slice.shape[1]);
        numAnchors = static_cast<std::size_t>(slice.shape[2]);
    } else if (slice.shape.size() == 2u) {
        if (slice.shape[0] < 5 || slice.shape[1] < 0) {
            if (error != nullptr) {
                *error = "yolov8_det: invalid 2D slice shape (expected [C >= 5, A >= 0])";
            }
            return ErrorCode::FAILURE;
        }
        channels = static_cast<std::size_t>(slice.shape[0]);
        numAnchors = static_cast<std::size_t>(slice.shape[1]);
    } else {
        if (error != nullptr) {
            *error = "yolov8_det: tensor must be 2D [C, A] or 3D [B, C, A]";
        }
        return ErrorCode::FAILURE;
    }

    outSample.objects.clear();
    outSample.attrs.clear();
    if (numAnchors == 0u || slice.sizeBytes == 0u) {
        return ErrorCode::SUCCESS;
    }

    std::size_t elementCount = 0;
    std::size_t requiredBytes = 0;
    if (!CheckedMulSize(channels, numAnchors, &elementCount) ||
        !CheckedMulSize(elementCount, sizeof(float), &requiredBytes)) {
        if (error != nullptr) {
            *error = "yolov8_det: size overflow computing required slice bytes";
        }
        return ErrorCode::FAILURE;
    }
    if (slice.data == nullptr || slice.sizeBytes < requiredBytes) {
        if (error != nullptr) {
            *error = "yolov8_det: host slice is missing or smaller than expected";
        }
        return ErrorCode::FAILURE;
    }

    const float* base = static_cast<const float*>(slice.data);
    const float* cxRow = base;
    const float* cyRow = base + numAnchors;
    const float* wRow = base + 2u * numAnchors;
    const float* hRow = base + 3u * numAnchors;

    std::vector<BoundingBox> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    boxes.reserve(numAnchors);
    scores.reserve(numAnchors);
    classIds.reserve(numAnchors);

    for (std::size_t a = 0; a < numAnchors; ++a) {
        float bestScore = -std::numeric_limits<float>::infinity();
        int bestClass = -1;
        for (std::size_t c = 4u; c < channels; ++c) {
            const float score = base[c * numAnchors + a];
            if (!std::isfinite(score)) {
                continue;
            }
            if (bestClass < 0 || score > bestScore) {
                bestScore = score;
                bestClass = static_cast<int>(c - 4u);
            }
        }
        if (bestClass < 0 || !std::isfinite(bestScore) || bestScore < m_config.scoreThreshold) {
            continue;
        }
        const float halfW = 0.5f * wRow[a];
        const float halfH = 0.5f * hRow[a];
        BoundingBox box;
        box.x1 = cxRow[a] - halfW;
        box.y1 = cyRow[a] - halfH;
        box.x2 = cxRow[a] + halfW;
        box.y2 = cyRow[a] + halfH;
        boxes.push_back(box);
        scores.push_back(bestScore);
        classIds.push_back(bestClass);
    }

    const std::vector<std::size_t> kept =
        BoxOps::ApplyNmsIndices(boxes, scores, m_config.nmsIouThreshold, m_config.maxDetections, &classIds);
    outSample.objects.reserve(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
        const std::size_t idx = kept[i];
        ObjectInfo obj;
        obj.box = boxes[idx];
        transform.MapBoxToSource(obj.box.x1, obj.box.y1, obj.box.x2, obj.box.y2);
        obj.score = scores[idx];
        obj.classId = classIds[idx];
        if (obj.classId >= 0 && static_cast<std::size_t>(obj.classId) < m_config.classNames.size()) {
            obj.label = m_config.classNames[static_cast<std::size_t>(obj.classId)];
        }
        outSample.objects.push_back(std::move(obj));
    }
    return ErrorCode::SUCCESS;
}

}  // namespace gpu
}  // namespace nexusflow

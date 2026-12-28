#include <nexusflow_gpu/ops/PostprocessOp.hpp>

#include <nexusflow_gpu/core/GpuBuffer.hpp>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#include "../cuda/GpuKernels.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

struct PostprocessJob::State {
    enum class DecodePath {
        kDetectionHost = 0,
        kDetectionCandidates,
        kDetectionKept,
        kPoseHost,
        kClassificationHost,
    };

    PostprocessConfig config;
    GpuTensor tensor;
    std::vector<PostprocessItem> items;
    bool hasRouteIds = false;
    std::size_t itemCount = 0;

    std::shared_ptr<GpuEvent> completionEvent;
    std::vector<std::shared_ptr<GpuBuffer>> retainedBuffers;
    std::shared_ptr<GpuBuffer> hostData;
    std::shared_ptr<GpuBuffer> hostCounts;

    DecodePath path = DecodePath::kDetectionHost;
    std::size_t batchSize = 0;
    std::size_t rowsPerBatch = 0;
    std::size_t channels = 0;
    std::size_t numKeypoints = 0;
    std::size_t perBatchFloats = 0;
    std::size_t classes = 0;
    std::size_t keptStrideFloats = 0;
    std::size_t hostDataFloats = 0;

    std::atomic<bool> completed{false};
    mutable std::mutex mutex;
    PostprocessOutput cachedOutput;
};

namespace {

constexpr std::size_t kDetectionRowFloats = 6;

std::size_t CheckedMultiply(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(std::string("PostprocessOp: size overflow while computing ") + what);
    }
    return a * b;
}

bool IsValidKind(PostprocessKind kind) {
    switch (kind) {
        case PostprocessKind::kDetection:
        case PostprocessKind::kPose:
        case PostprocessKind::kClassification:
            return true;
        default:
            return false;
    }
}

bool IsValidConfig(const PostprocessConfig& config) {
    if (!IsValidKind(config.kind)) {
        return false;
    }
    switch (config.kind) {
        case PostprocessKind::kDetection:
            if (config.format != "xyxy6" && config.format != "yolov8") {
                return false;
            }
            if (config.nmsBackend != "cpu" && config.nmsBackend != "gpu") {
                return false;
            }
            if (!std::isfinite(config.scoreThreshold) || !std::isfinite(config.nmsIouThreshold) ||
                config.maxDetections == 0) {
                return false;
            }
            return true;
        case PostprocessKind::kPose:
            // Pose uses thresholds and maxDetections, but never detection
            // format or NMS backend. Keep finite-threshold safety without
            // rejecting legacy finite configurations outside [0, 1].
            return std::isfinite(config.scoreThreshold) &&
                   std::isfinite(config.nmsIouThreshold) &&
                   config.maxDetections > 0;
        case PostprocessKind::kClassification:
            // Classification has no tuning fields; ignore all detection/pose
            // settings so legacy configurations stay accepted.
            return true;
        default:
            return false;
    }
}

#if NF_GPU_HAS_CUDA
class ScopedDeviceGuard {
public:
    explicit ScopedDeviceGuard(int deviceId) : m_previous(0), m_switched(false) {
        cudaError_t err = cudaGetDevice(&m_previous);
        if (err != cudaSuccess) {
            return;
        }
        if (m_previous == deviceId) {
            return;
        }
        err = cudaSetDevice(deviceId);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("PostprocessOp: cudaSetDevice failed: ") +
                                     cudaGetErrorString(err));
        }
        m_switched = true;
    }

    ~ScopedDeviceGuard() {
        if (m_switched) {
            cudaSetDevice(m_previous);
        }
    }

    ScopedDeviceGuard(const ScopedDeviceGuard&) = delete;
    ScopedDeviceGuard& operator=(const ScopedDeviceGuard&) = delete;

private:
    int m_previous;
    bool m_switched;
};

std::runtime_error CudaStageError(const char* stage, cudaError_t err) {
    return std::runtime_error(std::string("PostprocessOp: CUDA ") + stage + " failed: " +
                              cudaGetErrorString(err));
}
#endif

std::shared_ptr<GpuBuffer> AcquireBuffer(GpuMemoryPool& pool,
                                         int deviceId,
                                         std::size_t bytes,
                                         MemoryType type,
                                         const char* what) {
    if (bytes == 0) {
        throw std::runtime_error(std::string("PostprocessOp: zero-sized buffer requested for ") + what);
    }
    std::shared_ptr<GpuBuffer> buffer;
    if (pool.DeviceId() == deviceId) {
        buffer = pool.Acquire(bytes, type);
    } else {
        buffer = GpuBuffer::Allocate(bytes, deviceId, type);
    }
    if (!buffer) {
        throw std::runtime_error(std::string("PostprocessOp: failed to acquire buffer for ") + what);
    }
    return buffer;
}

std::shared_ptr<GpuBuffer> AcquireJobBuffer(PostprocessJob::State& state,
                                            GpuMemoryPool& pool,
                                            int deviceId,
                                            std::size_t bytes,
                                            MemoryType type,
                                            const char* what) {
    std::shared_ptr<GpuBuffer> buffer = AcquireBuffer(pool, deviceId, bytes, type, what);
    if (!state.completionEvent) {
        throw std::runtime_error("PostprocessOp: completion event is not initialized");
    }
    // Attach before any work can use the buffer. If Submit later throws, the
    // buffer's pool deleter can still keep the memory out of the free list until
    // the recorded (or synchronized) completion event has finished.
    buffer->AttachCompletionEvent(state.completionEvent);
    return buffer;
}

Detection DetectionFromRow(const float* row) {
    Detection detection;
    detection.box.x1 = row[0];
    detection.box.y1 = row[1];
    detection.box.x2 = row[2];
    detection.box.y2 = row[3];
    detection.score = row[4];
    detection.classId = static_cast<int>(std::lround(row[5]));
    return detection;
}

bool SameBox(const BoundingBox& a, const BoundingBox& b) {
    return a.x1 == b.x1 && a.y1 == b.y1 && a.x2 == b.x2 && a.y2 == b.y2;
}

template <typename Result>
void FillIdentity(Result& result, const PostprocessItem& item, bool hasRouteIds) {
    result.frameId = item.stamp.key.frameIndex;
    result.streamId = hasRouteIds ? item.routeId : item.stamp.key.sourceId;
    result.stamp = item.stamp;
    result.frameRef = item.frameRef;
}

std::size_t ResolveXyxy6Rows(const GpuTensor& tensor) {
    const std::vector<std::int64_t>& shape = tensor.shape;
    if (shape.size() == 2 && shape[1] == 6 && shape[0] > 0) {
        return static_cast<std::size_t>(shape[0]);
    }
    if (shape.size() == 1 && shape[0] > 0 && shape[0] % 6 == 0) {
        return static_cast<std::size_t>(shape[0] / 6);
    }
    return tensor.buffer->SizeBytes() / sizeof(float) / kDetectionRowFloats;
}

void EnqueueInputToHost(PostprocessJob::State& state,
                        GpuStream& stream,
                        GpuMemoryPool& pool,
                        std::size_t totalBytes) {
    state.hostData = AcquireJobBuffer(state, pool, stream.DeviceId(), totalBytes,
                                      MemoryType::kPinnedHost, "postprocess host input");
    state.hostDataFloats = totalBytes / sizeof(float);
    if (!state.tensor.buffer->CopyToHost(state.hostData->Data(), totalBytes, &stream)) {
        throw std::runtime_error("PostprocessOp: failed to enqueue device-to-host input copy");
    }
}

void DecodeYoloV8HostRows(const float* base,
                          std::size_t channels,
                          std::size_t numAnchors,
                          float scoreThreshold,
                          std::vector<Detection>& raw) {
    raw.clear();
    raw.reserve(numAnchors);
    const float* cxRow = base;
    const float* cyRow = base + numAnchors;
    const float* wRow = base + 2 * numAnchors;
    const float* hRow = base + 3 * numAnchors;
    for (std::size_t a = 0; a < numAnchors; ++a) {
        float bestScore = -1.0f;
        int bestClass = -1;
        for (std::size_t c = 4; c < channels; ++c) {
            const float score = base[c * numAnchors + a];
            if (score > bestScore) {
                bestScore = score;
                bestClass = static_cast<int>(c - 4);
            }
        }
        if (bestScore < scoreThreshold) {
            continue;
        }
        const float halfW = 0.5f * wRow[a];
        const float halfH = 0.5f * hRow[a];
        Detection detection;
        detection.box.x1 = cxRow[a] - halfW;
        detection.box.y1 = cyRow[a] - halfH;
        detection.box.x2 = cxRow[a] + halfW;
        detection.box.y2 = cyRow[a] + halfH;
        detection.score = bestScore;
        detection.classId = bestClass;
        raw.push_back(detection);
    }
}

#if NF_GPU_HAS_CUDA
void PrepareXyxy6Gpu(PostprocessJob::State& state,
                     GpuStream& stream,
                     GpuMemoryPool& pool,
                     std::size_t batchSize,
                     std::size_t rows,
                     std::size_t perBatchFloats,
                     std::size_t totalBytes);
void PrepareYoloGpu(PostprocessJob::State& state,
                    GpuStream& stream,
                    GpuMemoryPool& pool,
                    std::size_t batchSize,
                    std::size_t channels,
                    std::size_t numAnchors,
                    std::size_t perBatchFloats,
                    std::size_t totalBytes);
#endif

void PrepareDetection(PostprocessJob::State& state, GpuStream& stream, GpuMemoryPool& pool) {
    const GpuTensor& tensor = state.tensor;
    const PostprocessConfig& config = state.config;
    const std::vector<std::int64_t>& shape = tensor.shape;
    const std::size_t itemCount = state.itemCount;

    if (config.format == "xyxy6") {
        std::size_t batchSize = 0;
        std::size_t rows = 0;
        if (shape.size() == 3) {
            if (shape[0] <= 0 || shape[1] < 0 || shape[2] != 6) {
                throw std::runtime_error("PostprocessOp: xyxy6 tensor must have shape [B, rows, 6]");
            }
            batchSize = static_cast<std::size_t>(shape[0]);
            rows = static_cast<std::size_t>(shape[1]);
            if (batchSize != itemCount) {
                throw std::runtime_error("PostprocessOp: xyxy6 batch size must match items count");
            }
        } else {
            if (shape.size() > 2) {
                throw std::runtime_error("PostprocessOp: xyxy6 tensor must be 2D or 3D");
            }
            if (itemCount != 1) {
                throw std::runtime_error("PostprocessOp: xyxy6 packed 2D input requires exactly one item");
            }
            batchSize = 1;
            rows = ResolveXyxy6Rows(tensor);
        }

        state.batchSize = batchSize;
        state.rowsPerBatch = rows;
        if (rows == 0) {
            state.perBatchFloats = 0;
            state.path = PostprocessJob::State::DecodePath::kDetectionHost;
            state.hostData.reset();
            state.hostCounts.reset();
            return;
        }

        const std::size_t perBatchFloats =
            CheckedMultiply(rows, kDetectionRowFloats, "xyxy6 per-batch floats");
        const std::size_t totalFloats = CheckedMultiply(batchSize, perBatchFloats, "xyxy6 total floats");
        const std::size_t totalBytes = CheckedMultiply(totalFloats, sizeof(float), "xyxy6 total bytes");
        if (tensor.buffer->SizeBytes() < totalBytes) {
            throw std::runtime_error("PostprocessOp: xyxy6 tensor buffer is smaller than its shape requires");
        }
        state.perBatchFloats = perBatchFloats;

#if NF_GPU_HAS_CUDA
        if (tensor.buffer->Type() == MemoryType::kDevice) {
            PrepareXyxy6Gpu(state, stream, pool, batchSize, rows, perBatchFloats, totalBytes);
            return;
        }
#endif
        state.path = PostprocessJob::State::DecodePath::kDetectionHost;
        EnqueueInputToHost(state, stream, pool, totalBytes);
        return;
    }

    // yolov8
    std::size_t batchSize = 0;
    std::size_t channels = 0;
    std::size_t numAnchors = 0;
    if (shape.size() == 3) {
        batchSize = shape[0] > 0 ? static_cast<std::size_t>(shape[0]) : 0;
        channels = shape[1] > 0 ? static_cast<std::size_t>(shape[1]) : 0;
        numAnchors = shape[2] > 0 ? static_cast<std::size_t>(shape[2]) : 0;
    } else if (shape.size() == 2) {
        batchSize = 1;
        channels = shape[0] > 0 ? static_cast<std::size_t>(shape[0]) : 0;
        numAnchors = shape[1] > 0 ? static_cast<std::size_t>(shape[1]) : 0;
    } else {
        throw std::runtime_error("PostprocessOp: yolov8 tensor must be 2D [C, A] or 3D [B, C, A]");
    }
    if (batchSize == 0 || channels < 5 || numAnchors == 0) {
        throw std::runtime_error("PostprocessOp: yolov8 tensor requires B > 0, C >= 5 and A > 0");
    }
    if (batchSize != itemCount) {
        throw std::runtime_error("PostprocessOp: yolov8 batch size must match items count");
    }

    const std::size_t perBatchFloats =
        CheckedMultiply(channels, numAnchors, "yolov8 per-batch floats");
    const std::size_t totalFloats = CheckedMultiply(batchSize, perBatchFloats, "yolov8 total floats");
    const std::size_t totalBytes = CheckedMultiply(totalFloats, sizeof(float), "yolov8 total bytes");
    if (tensor.buffer->SizeBytes() < totalBytes) {
        throw std::runtime_error("PostprocessOp: yolov8 tensor buffer is smaller than its shape requires");
    }
    state.batchSize = batchSize;
    state.channels = channels;
    state.rowsPerBatch = numAnchors;
    state.perBatchFloats = perBatchFloats;

#if NF_GPU_HAS_CUDA
    if (tensor.buffer->Type() == MemoryType::kDevice) {
        PrepareYoloGpu(state, stream, pool, batchSize, channels, numAnchors, perBatchFloats, totalBytes);
        return;
    }
#endif
    state.path = PostprocessJob::State::DecodePath::kDetectionHost;
    EnqueueInputToHost(state, stream, pool, totalBytes);
}

void PreparePose(PostprocessJob::State& state, GpuStream& stream, GpuMemoryPool& pool) {
    const GpuTensor& tensor = state.tensor;
    const std::vector<std::int64_t>& shape = tensor.shape;
    std::size_t batchSize = 0;
    std::size_t channels = 0;
    std::size_t numAnchors = 0;
    if (shape.size() == 3) {
        if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) {
            throw std::runtime_error("PostprocessOp: pose tensor must have shape [B, C, A] with positive dims");
        }
        batchSize = static_cast<std::size_t>(shape[0]);
        channels = static_cast<std::size_t>(shape[1]);
        numAnchors = static_cast<std::size_t>(shape[2]);
        if (batchSize != state.itemCount) {
            throw std::runtime_error("PostprocessOp: pose batch size must match items count");
        }
    } else if (shape.size() == 2) {
        if (state.itemCount != 1) {
            throw std::runtime_error("PostprocessOp: pose 2D input requires exactly one item");
        }
        if (shape[0] <= 0 || shape[1] <= 0) {
            throw std::runtime_error("PostprocessOp: pose tensor must have shape [C, A] with positive dims");
        }
        batchSize = 1;
        channels = static_cast<std::size_t>(shape[0]);
        numAnchors = static_cast<std::size_t>(shape[1]);
    } else {
        throw std::runtime_error("PostprocessOp: pose tensor must be 2D [C, A] or 3D [B, C, A]");
    }
    if (channels < 8 || numAnchors == 0 || ((channels - 5) % 3) != 0) {
        throw std::runtime_error("PostprocessOp: invalid yolov8-pose dimensions (channels must be 5 + 3 * numKeypoints)");
    }

    const std::size_t perBatchFloats =
        CheckedMultiply(channels, numAnchors, "pose per-batch floats");
    const std::size_t totalFloats = CheckedMultiply(batchSize, perBatchFloats, "pose total floats");
    const std::size_t totalBytes = CheckedMultiply(totalFloats, sizeof(float), "pose total bytes");
    if (tensor.buffer->SizeBytes() < totalBytes) {
        throw std::runtime_error("PostprocessOp: pose tensor buffer is smaller than its shape requires");
    }

    state.batchSize = batchSize;
    state.channels = channels;
    state.rowsPerBatch = numAnchors;
    state.numKeypoints = (channels - 5) / 3;
    state.perBatchFloats = perBatchFloats;
    state.path = PostprocessJob::State::DecodePath::kPoseHost;
    EnqueueInputToHost(state, stream, pool, totalBytes);
}

void PrepareClassification(PostprocessJob::State& state, GpuStream& stream, GpuMemoryPool& pool) {
    const GpuTensor& tensor = state.tensor;
    const std::vector<std::int64_t>& shape = tensor.shape;
    std::size_t batchSize = 0;
    std::size_t classes = 0;
    if (shape.size() == 2) {
        if (shape[0] <= 0 || shape[1] <= 0) {
            throw std::runtime_error("PostprocessOp: classification tensor must have shape [B, C] with positive dims");
        }
        batchSize = static_cast<std::size_t>(shape[0]);
        classes = static_cast<std::size_t>(shape[1]);
    } else if (shape.size() == 3) {
        if (shape[0] <= 0) {
            throw std::runtime_error("PostprocessOp: classification batch dimension must be positive");
        }
        batchSize = static_cast<std::size_t>(shape[0]);
        if (shape[2] == 1 && shape[1] > 0) {
            classes = static_cast<std::size_t>(shape[1]);
        } else if (shape[1] == 1 && shape[2] > 0) {
            classes = static_cast<std::size_t>(shape[2]);
        } else {
            throw std::runtime_error("PostprocessOp: classification 3D input must have shape [B, C, 1] or [B, 1, C]");
        }
    } else {
        throw std::runtime_error("PostprocessOp: classification tensor must be 2D [B, C] or 3D [B, C, 1]/[B, 1, C]");
    }
    if (classes < 1) {
        throw std::runtime_error("PostprocessOp: classification requires at least one class");
    }
    if (batchSize != state.itemCount) {
        throw std::runtime_error("PostprocessOp: classification batch size must match items count");
    }
    const std::size_t totalFloats = CheckedMultiply(batchSize, classes, "classification total floats");
    const std::size_t totalBytes = CheckedMultiply(totalFloats, sizeof(float), "classification total bytes");
    if (tensor.buffer->SizeBytes() < totalBytes) {
        throw std::runtime_error("PostprocessOp: classification tensor buffer is smaller than its shape requires");
    }

    state.batchSize = batchSize;
    state.channels = classes;
    state.classes = classes;
    state.perBatchFloats = classes;
    state.rowsPerBatch = classes;
    state.path = PostprocessJob::State::DecodePath::kClassificationHost;
    EnqueueInputToHost(state, stream, pool, totalBytes);
}

void DecodeDetections(const PostprocessJob::State& state, PostprocessOutput& output) {
    output.kind = PostprocessKind::kDetection;
    output.detections.clear();
    output.detections.reserve(state.batchSize);

    const float* host = state.hostData
                            ? static_cast<const float*>(state.hostData->Data())
                            : nullptr;
    const unsigned int* counts = state.hostCounts
                                     ? static_cast<const unsigned int*>(state.hostCounts->Data())
                                     : nullptr;
    const PostprocessConfig& config = state.config;
    const float scoreThreshold = config.scoreThreshold;
    const float iouThreshold = config.nmsIouThreshold;
    const std::size_t maxDetections = config.maxDetections;

    for (std::size_t b = 0; b < state.batchSize; ++b) {
        DetectResult result;
        FillIdentity(result, state.items[b], state.hasRouteIds);

        if (state.rowsPerBatch > 0) {
            if (state.path == PostprocessJob::State::DecodePath::kDetectionHost) {
                if (!host) {
                    throw std::runtime_error("PostprocessOp: missing host decode buffer");
                }
                const float* base = host + b * state.perBatchFloats;
                std::vector<Detection> raw;
                if (config.format == "yolov8") {
                    DecodeYoloV8HostRows(base, state.channels, state.rowsPerBatch, scoreThreshold, raw);
                } else {
                    raw.reserve(state.rowsPerBatch);
                    for (std::size_t r = 0; r < state.rowsPerBatch; ++r) {
                        raw.push_back(DetectionFromRow(base + r * kDetectionRowFloats));
                    }
                }
                result.detections = PostprocessOp::ApplyNms(raw, scoreThreshold, iouThreshold, maxDetections);
            } else if (state.path == PostprocessJob::State::DecodePath::kDetectionCandidates) {
                if (!host || !counts) {
                    throw std::runtime_error("PostprocessOp: missing host candidate buffer");
                }
                const std::size_t rawCount =
                    std::min<std::size_t>(static_cast<std::size_t>(counts[b]), state.rowsPerBatch);
                // Candidate buffers are compacted 6-float rows, independent of
                // the source channel count (e.g. yolov8 C=5 with A anchors).
                const std::size_t candidateStrideFloats = state.rowsPerBatch * kDetectionRowFloats;
                const float* base = host + b * candidateStrideFloats;
                std::vector<Detection> raw;
                raw.reserve(rawCount);
                for (std::size_t r = 0; r < rawCount; ++r) {
                    raw.push_back(DetectionFromRow(base + r * kDetectionRowFloats));
                }
                result.detections = PostprocessOp::ApplyNms(raw, scoreThreshold, iouThreshold, maxDetections);
            } else if (state.path == PostprocessJob::State::DecodePath::kDetectionKept) {
                if (!host || !counts) {
                    throw std::runtime_error("PostprocessOp: missing host kept-detection buffer");
                }
                const std::size_t keptCount =
                    std::min<std::size_t>(static_cast<std::size_t>(counts[b]), maxDetections);
                const float* base = host + b * state.keptStrideFloats;
                result.detections.reserve(keptCount);
                for (std::size_t r = 0; r < keptCount; ++r) {
                    result.detections.push_back(DetectionFromRow(base + r * kDetectionRowFloats));
                }
            } else {
                throw std::runtime_error("PostprocessOp: invalid detection decode path");
            }
        }
        output.detections.push_back(std::move(result));
    }
}

void DecodePoses(const PostprocessJob::State& state, PostprocessOutput& output) {
    output.kind = PostprocessKind::kPose;
    output.poses.clear();
    output.poses.reserve(state.batchSize);
    if (!state.hostData) {
        if (state.batchSize == 0) {
            return;
        }
        throw std::runtime_error("PostprocessOp: missing host pose buffer");
    }
    const float* host = static_cast<const float*>(state.hostData->Data());
    const float scoreThreshold = state.config.scoreThreshold;
    const float iouThreshold = state.config.nmsIouThreshold;
    const std::size_t maxDetections = state.config.maxDetections;
    const std::size_t A = state.rowsPerBatch;
    const std::size_t K = state.numKeypoints;

    struct RawPose {
        Detection detection;
        std::vector<Keypoint> keypoints;
    };

    for (std::size_t b = 0; b < state.batchSize; ++b) {
        PoseResult result;
        FillIdentity(result, state.items[b], state.hasRouteIds);

        const float* base = host + b * state.perBatchFloats;
        const float* cxRow = base;
        const float* cyRow = base + A;
        const float* wRow = base + 2 * A;
        const float* hRow = base + 3 * A;
        const float* scoreRow = base + 4 * A;

        std::vector<RawPose> rawPoses;
        rawPoses.reserve(A);
        for (std::size_t a = 0; a < A; ++a) {
            const float score = scoreRow[a];
            if (score < scoreThreshold) {
                continue;
            }
            const float halfW = 0.5f * wRow[a];
            const float halfH = 0.5f * hRow[a];
            RawPose raw;
            raw.detection.box.x1 = cxRow[a] - halfW;
            raw.detection.box.y1 = cyRow[a] - halfH;
            raw.detection.box.x2 = cxRow[a] + halfW;
            raw.detection.box.y2 = cyRow[a] + halfH;
            raw.detection.score = score;
            raw.detection.classId = 0;
            raw.keypoints.resize(K);
            for (std::size_t k = 0; k < K; ++k) {
                const float* kbase = base + (5 + 3 * k) * A;
                raw.keypoints[k].x = kbase[a];
                raw.keypoints[k].y = kbase[A + a];
                raw.keypoints[k].score = kbase[2 * A + a];
            }
            rawPoses.push_back(std::move(raw));
        }

        std::vector<Detection> rawDetections;
        rawDetections.reserve(rawPoses.size());
        for (std::size_t i = 0; i < rawPoses.size(); ++i) {
            rawDetections.push_back(rawPoses[i].detection);
        }
        const std::vector<Detection> kept =
            PostprocessOp::ApplyNms(rawDetections, scoreThreshold, iouThreshold, maxDetections);
        std::vector<bool> consumed(rawPoses.size(), false);
        result.poses.reserve(kept.size());
        for (std::size_t i = 0; i < kept.size(); ++i) {
            for (std::size_t r = 0; r < rawPoses.size(); ++r) {
                if (consumed[r]) {
                    continue;
                }
                if (rawPoses[r].detection.score != kept[i].score ||
                    !SameBox(rawPoses[r].detection.box, kept[i].box)) {
                    continue;
                }
                consumed[r] = true;
                PoseDetection pose;
                pose.box = kept[i].box;
                pose.score = kept[i].score;
                pose.keypoints = std::move(rawPoses[r].keypoints);
                result.poses.push_back(std::move(pose));
                break;
            }
        }
        output.poses.push_back(std::move(result));
    }
}

void DecodeClassifications(const PostprocessJob::State& state, PostprocessOutput& output) {
    output.kind = PostprocessKind::kClassification;
    output.classifications.clear();
    output.classifications.reserve(state.batchSize);
    if (!state.hostData) {
        if (state.batchSize == 0) {
            return;
        }
        throw std::runtime_error("PostprocessOp: missing host classification buffer");
    }
    const float* host = static_cast<const float*>(state.hostData->Data());
    for (std::size_t b = 0; b < state.batchSize; ++b) {
        ClassifyResult result;
        FillIdentity(result, state.items[b], state.hasRouteIds);
        const float* row = host + b * state.perBatchFloats;
        result.scores.assign(row, row + state.classes);
        int bestClass = 0;
        float bestScore = row[0];
        for (std::size_t c = 1; c < state.classes; ++c) {
            if (row[c] > bestScore) {
                bestScore = row[c];
                bestClass = static_cast<int>(c);
            }
        }
        result.classId = bestClass;
        result.score = bestScore;
        output.classifications.push_back(std::move(result));
    }
}

void DecodeCompletedJob(const PostprocessJob::State& state, PostprocessOutput& output) {
    PostprocessOutput fresh;
    switch (state.config.kind) {
        case PostprocessKind::kDetection:
            DecodeDetections(state, fresh);
            break;
        case PostprocessKind::kPose:
            DecodePoses(state, fresh);
            break;
        case PostprocessKind::kClassification:
            DecodeClassifications(state, fresh);
            break;
        default:
            throw std::runtime_error("PostprocessOp: job has an unsupported kind");
    }
    output = std::move(fresh);
}

// Detach an observed-complete job event from the caller's input buffer so a
// long-lived buffer reused for every inference does not accumulate one event
// per inference. Jobs abandoned before completion never reach this path and
// keep their event attached until the input buffer is released, so retention
// is bounded by unreaped jobs. GpuBuffer::RemoveCompletionEvent refuses to
// remove pending or errored events.
void ReleaseCompletedInputEvent(const PostprocessJob::State& state) {
    if (state.tensor.buffer && state.completionEvent) {
        (void)state.tensor.buffer->RemoveCompletionEvent(state.completionEvent);
    }
}

#if NF_GPU_HAS_CUDA
void PrepareXyxy6Gpu(PostprocessJob::State& state,
                     GpuStream& stream,
                     GpuMemoryPool& pool,
                     std::size_t batchSize,
                     std::size_t rows,
                     std::size_t perBatchFloats,
                     std::size_t totalBytes) {
    if (!stream.IsValid() || stream.NativeHandle() == nullptr) {
        throw std::runtime_error("PostprocessOp: xyxy6 CUDA path requires a valid CUDA stream");
    }
    ScopedDeviceGuard guard(stream.DeviceId());
    cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
    const std::size_t countBytes =
        CheckedMultiply(batchSize, sizeof(unsigned int), "xyxy6 candidate count bytes");

    std::shared_ptr<GpuBuffer> countBuffer =
        AcquireJobBuffer(state, pool, stream.DeviceId(), countBytes, MemoryType::kDevice,
                         "xyxy6 candidate counts");
    std::shared_ptr<GpuBuffer> candidateBuffer =
        AcquireJobBuffer(state, pool, stream.DeviceId(), totalBytes, MemoryType::kDevice,
                         "xyxy6 candidates");
    std::shared_ptr<GpuBuffer> hostCounts =
        AcquireJobBuffer(state, pool, stream.DeviceId(), countBytes, MemoryType::kPinnedHost,
                         "xyxy6 host counts");
    state.retainedBuffers.push_back(countBuffer);
    state.retainedBuffers.push_back(candidateBuffer);
    state.hostCounts = hostCounts;

    cudaError_t err = cudaMemsetAsync(countBuffer->Data(), 0, countBytes, rawStream);
    if (err != cudaSuccess) {
        throw CudaStageError("xyxy6 count clear", err);
    }
    const float* src = static_cast<const float*>(state.tensor.buffer->Data());
    const bool useGpuNms = state.config.nmsBackend == "gpu";
    for (std::size_t b = 0; b < batchSize; ++b) {
        err = cuda::LaunchDecodeXyxy6(src + b * perBatchFloats,
                                      rows,
                                      state.config.scoreThreshold,
                                      static_cast<float*>(candidateBuffer->Data()) + b * perBatchFloats,
                                      static_cast<unsigned int*>(countBuffer->Data()) + b,
                                      rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("xyxy6 decode", err);
        }
    }

    if (useGpuNms) {
        const std::size_t keptStrideFloats =
            CheckedMultiply(state.config.maxDetections, kDetectionRowFloats, "xyxy6 NMS kept stride");
        const std::size_t keptFloats = CheckedMultiply(batchSize, keptStrideFloats, "xyxy6 NMS kept elements");
        const std::size_t keptBytes = CheckedMultiply(keptFloats, sizeof(float), "xyxy6 NMS kept bytes");
        const std::size_t workspaceBytes =
            cuda::NmsWorkspaceBytes(batchSize, rows, state.config.maxDetections);
        std::shared_ptr<GpuBuffer> keptCounts =
            AcquireJobBuffer(state, pool, stream.DeviceId(), countBytes, MemoryType::kDevice,
                             "xyxy6 NMS kept counts");
        std::shared_ptr<GpuBuffer> kept =
            AcquireJobBuffer(state, pool, stream.DeviceId(), keptBytes, MemoryType::kDevice,
                             "xyxy6 NMS kept detections");
        std::shared_ptr<GpuBuffer> workspace =
            AcquireJobBuffer(state, pool, stream.DeviceId(), workspaceBytes, MemoryType::kDevice,
                             "xyxy6 NMS workspace");
        std::shared_ptr<GpuBuffer> hostKept =
            AcquireJobBuffer(state, pool, stream.DeviceId(), keptBytes, MemoryType::kPinnedHost,
                             "xyxy6 host kept detections");
        state.retainedBuffers.push_back(keptCounts);
        state.retainedBuffers.push_back(kept);
        state.retainedBuffers.push_back(workspace);
        state.hostData = hostKept;
        state.hostDataFloats = keptFloats;
        state.keptStrideFloats = keptStrideFloats;
        state.path = PostprocessJob::State::DecodePath::kDetectionKept;

        err = cuda::LaunchNms(static_cast<const float*>(candidateBuffer->Data()),
                              static_cast<const unsigned int*>(countBuffer->Data()),
                              perBatchFloats,
                              batchSize,
                              rows,
                              state.config.scoreThreshold,
                              state.config.nmsIouThreshold,
                              state.config.maxDetections,
                              static_cast<float*>(kept->Data()),
                              static_cast<unsigned int*>(keptCounts->Data()),
                              workspace->Data(),
                              workspaceBytes,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("xyxy6 NMS", err);
        }
        err = cudaMemcpyAsync(hostCounts->Data(),
                              keptCounts->Data(),
                              countBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("xyxy6 kept-count copy", err);
        }
        err = cudaMemcpyAsync(hostKept->Data(),
                              kept->Data(),
                              keptBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("xyxy6 kept copy", err);
        }
    } else {
        std::shared_ptr<GpuBuffer> hostCandidates =
            AcquireJobBuffer(state, pool, stream.DeviceId(), totalBytes, MemoryType::kPinnedHost,
                             "xyxy6 host candidates");
        state.hostData = hostCandidates;
        state.hostDataFloats = totalBytes / sizeof(float);
        state.path = PostprocessJob::State::DecodePath::kDetectionCandidates;

        err = cudaMemcpyAsync(hostCounts->Data(),
                              countBuffer->Data(),
                              countBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("xyxy6 count copy", err);
        }
        err = cudaMemcpyAsync(hostCandidates->Data(),
                              candidateBuffer->Data(),
                              totalBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("xyxy6 candidate copy", err);
        }
    }
}

void PrepareYoloGpu(PostprocessJob::State& state,
                    GpuStream& stream,
                    GpuMemoryPool& pool,
                    std::size_t batchSize,
                    std::size_t channels,
                    std::size_t numAnchors,
                    std::size_t perBatchFloats,
                    std::size_t totalBytes) {
    if (!stream.IsValid() || stream.NativeHandle() == nullptr) {
        throw std::runtime_error("PostprocessOp: yolov8 CUDA path requires a valid CUDA stream");
    }
    ScopedDeviceGuard guard(stream.DeviceId());
    cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
    const std::size_t countBytes =
        CheckedMultiply(batchSize, sizeof(unsigned int), "yolov8 candidate count bytes");
    const std::size_t candidateRowFloats = CheckedMultiply(numAnchors, kDetectionRowFloats,
                                                           "yolov8 candidate row floats");
    const std::size_t candidateFloats = CheckedMultiply(batchSize, candidateRowFloats,
                                                        "yolov8 candidate floats");
    const std::size_t candidateBytes = CheckedMultiply(candidateFloats, sizeof(float),
                                                       "yolov8 candidate bytes");

    std::shared_ptr<GpuBuffer> counts =
        AcquireJobBuffer(state, pool, stream.DeviceId(), countBytes, MemoryType::kDevice,
                         "yolov8 candidate counts");
    std::shared_ptr<GpuBuffer> candidates =
        AcquireJobBuffer(state, pool, stream.DeviceId(), candidateBytes, MemoryType::kDevice,
                         "yolov8 candidates");
    std::shared_ptr<GpuBuffer> hostCounts =
        AcquireJobBuffer(state, pool, stream.DeviceId(), countBytes, MemoryType::kPinnedHost,
                         "yolov8 host counts");
    state.retainedBuffers.push_back(counts);
    state.retainedBuffers.push_back(candidates);
    state.hostCounts = hostCounts;

    cudaError_t err = cudaMemsetAsync(counts->Data(), 0, countBytes, rawStream);
    if (err != cudaSuccess) {
        throw CudaStageError("yolov8 count clear", err);
    }
    err = cuda::LaunchDecodeYoloV8(static_cast<const float*>(state.tensor.buffer->Data()),
                                   batchSize,
                                   channels,
                                   numAnchors,
                                   state.config.scoreThreshold,
                                   static_cast<float*>(candidates->Data()),
                                   static_cast<unsigned int*>(counts->Data()),
                                   rawStream);
    if (err != cudaSuccess) {
        throw CudaStageError("yolov8 decode", err);
    }

    if (state.config.nmsBackend == "gpu") {
        const std::size_t keptStrideFloats =
            CheckedMultiply(state.config.maxDetections, kDetectionRowFloats, "yolov8 NMS kept stride");
        const std::size_t keptFloats = CheckedMultiply(batchSize, keptStrideFloats, "yolov8 NMS kept elements");
        const std::size_t keptBytes = CheckedMultiply(keptFloats, sizeof(float), "yolov8 NMS kept bytes");
        const std::size_t workspaceBytes =
            cuda::NmsWorkspaceBytes(batchSize, numAnchors, state.config.maxDetections);
        std::shared_ptr<GpuBuffer> keptCounts =
            AcquireJobBuffer(state, pool, stream.DeviceId(), countBytes, MemoryType::kDevice,
                             "yolov8 NMS kept counts");
        std::shared_ptr<GpuBuffer> kept =
            AcquireJobBuffer(state, pool, stream.DeviceId(), keptBytes, MemoryType::kDevice,
                             "yolov8 NMS kept detections");
        std::shared_ptr<GpuBuffer> workspace =
            AcquireJobBuffer(state, pool, stream.DeviceId(), workspaceBytes, MemoryType::kDevice,
                             "yolov8 NMS workspace");
        std::shared_ptr<GpuBuffer> hostKept =
            AcquireJobBuffer(state, pool, stream.DeviceId(), keptBytes, MemoryType::kPinnedHost,
                             "yolov8 host kept detections");
        state.retainedBuffers.push_back(keptCounts);
        state.retainedBuffers.push_back(kept);
        state.retainedBuffers.push_back(workspace);
        state.hostData = hostKept;
        state.hostDataFloats = keptFloats;
        state.keptStrideFloats = keptStrideFloats;
        state.path = PostprocessJob::State::DecodePath::kDetectionKept;

        err = cuda::LaunchNms(static_cast<const float*>(candidates->Data()),
                              static_cast<const unsigned int*>(counts->Data()),
                              candidateRowFloats,
                              batchSize,
                              numAnchors,
                              state.config.scoreThreshold,
                              state.config.nmsIouThreshold,
                              state.config.maxDetections,
                              static_cast<float*>(kept->Data()),
                              static_cast<unsigned int*>(keptCounts->Data()),
                              workspace->Data(),
                              workspaceBytes,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("yolov8 NMS", err);
        }
        err = cudaMemcpyAsync(hostCounts->Data(),
                              keptCounts->Data(),
                              countBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("yolov8 kept-count copy", err);
        }
        err = cudaMemcpyAsync(hostKept->Data(),
                              kept->Data(),
                              keptBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("yolov8 kept copy", err);
        }
    } else {
        std::shared_ptr<GpuBuffer> hostCandidates =
            AcquireJobBuffer(state, pool, stream.DeviceId(), candidateBytes, MemoryType::kPinnedHost,
                             "yolov8 host candidates");
        state.hostData = hostCandidates;
        state.hostDataFloats = candidateFloats;
        state.path = PostprocessJob::State::DecodePath::kDetectionCandidates;

        err = cudaMemcpyAsync(hostCounts->Data(),
                              counts->Data(),
                              countBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("yolov8 count copy", err);
        }
        err = cudaMemcpyAsync(hostCandidates->Data(),
                              candidates->Data(),
                              candidateBytes,
                              cudaMemcpyDeviceToHost,
                              rawStream);
        if (err != cudaSuccess) {
            throw CudaStageError("yolov8 candidate copy", err);
        }
    }
}
#endif // NF_GPU_HAS_CUDA

} // namespace

PostprocessInput PostprocessInput::FromTensor(const GpuTensor& tensor) {
    PostprocessInput input;
    input.tensor = tensor;
    PostprocessItem item;
    item.stamp = tensor.EffectiveStamp();
    item.frameRef = tensor.frameRef;
    item.routeId = 0;
    input.items.push_back(item);
    input.hasRouteIds = false;
    return input;
}

PostprocessOp::PostprocessOp(PostprocessConfig config) : m_config() {
    (void)Configure(config);
}

ErrorCode PostprocessOp::Configure(const PostprocessConfig& config) {
    if (!IsValidConfig(config)) {
        return ErrorCode::FAILURE;
    }
    m_config = config;
    return ErrorCode::SUCCESS;
}

float PostprocessOp::ComputeIoU(const BoundingBox& a, const BoundingBox& b) {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    const float uni = areaA + areaB - inter;
    if (uni <= 0.0f) {
        return 0.0f;
    }
    return inter / uni;
}

std::vector<Detection> PostprocessOp::ApplyNms(const std::vector<Detection>& raw,
                                               float scoreThreshold,
                                               float iouThreshold,
                                               std::size_t maxDetections) {
    if (maxDetections == 0) {
        return std::vector<Detection>();
    }
    std::vector<Detection> candidates;
    candidates.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i].score >= scoreThreshold) {
            candidates.push_back(raw[i]);
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Detection& lhs, const Detection& rhs) {
                         return lhs.score > rhs.score;
                     });
    std::vector<Detection> kept;
    kept.reserve(std::min(candidates.size(), maxDetections));
    std::vector<bool> suppressed(candidates.size(), false);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        kept.push_back(candidates[i]);
        if (kept.size() >= maxDetections) {
            break;
        }
        for (std::size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j] || candidates[j].classId != candidates[i].classId) {
                continue;
            }
            if (ComputeIoU(candidates[i].box, candidates[j].box) > iouThreshold) {
                suppressed[j] = true;
            }
        }
    }
    return kept;
}

std::shared_ptr<PostprocessJob> PostprocessOp::Submit(const PostprocessInput& input,
                                                      GpuStream& stream,
                                                      GpuMemoryPool& scratchPool) {
    if (!stream.IsValid()) {
        throw std::runtime_error("PostprocessOp: Submit requires a valid stream");
    }
    if (!input.tensor.IsValid()) {
        throw std::runtime_error("PostprocessOp: Submit requires a valid input tensor");
    }
    if (input.tensor.dtype != DataType::kFloat32) {
        throw std::runtime_error("PostprocessOp: input tensor must be FP32");
    }
    if (input.items.empty()) {
        throw std::runtime_error("PostprocessOp: Submit requires at least one item");
    }
    if (!IsValidConfig(m_config)) {
        throw std::runtime_error("PostprocessOp: operator configuration is invalid");
    }

    std::shared_ptr<PostprocessJob::State> state(new PostprocessJob::State());
    state->config = m_config;
    state->tensor = input.tensor;
    state->items = input.items;
    state->hasRouteIds = input.hasRouteIds;
    state->itemCount = input.items.size();

    state->completionEvent = GpuEvent::Create(stream.DeviceId());
    if (!state->completionEvent) {
        throw std::runtime_error("PostprocessOp: failed to create completion event");
    }
    // The input buffer may be released by the caller as soon as Submit returns
    // (or throws). Cover it with the same completion event as the scratch and
    // pinned-host buffers acquired below.
    input.tensor.buffer->AttachCompletionEvent(state->completionEvent);

    try {
        if (input.tensor.readyEvent) {
            if (!stream.WaitEvent(*input.tensor.readyEvent)) {
                throw std::runtime_error("PostprocessOp: failed to enqueue wait for input ready event");
            }
        }

        switch (state->config.kind) {
            case PostprocessKind::kDetection:
                PrepareDetection(*state, stream, scratchPool);
                break;
            case PostprocessKind::kPose:
                PreparePose(*state, stream, scratchPool);
                break;
            case PostprocessKind::kClassification:
                PrepareClassification(*state, stream, scratchPool);
                break;
            default:
                throw std::runtime_error("PostprocessOp: unsupported postprocess kind");
        }

        if (!state->completionEvent->Record(stream)) {
            throw std::runtime_error("PostprocessOp: failed to record completion event");
        }
    } catch (...) {
        // Work may already have been enqueued when a later buffer acquisition,
        // kernel launch, copy, or the final Record fails. Record an event after
        // everything enqueued so far; if even that fails, drain the stream
        // before state destruction releases the attached buffers. On success
        // this path is never taken, so Submit stays fully non-blocking.
        if (!state->completionEvent->Record(stream)) {
            (void)stream.Synchronize();
        }
        throw;
    }
    return std::shared_ptr<PostprocessJob>(new PostprocessJob(std::move(state)));
}

bool PostprocessOp::TryComplete(const PostprocessJob& job, PostprocessOutput& output) {
    const std::shared_ptr<PostprocessJob::State> state = job.m_state;
    if (!state) {
        throw std::runtime_error("PostprocessOp: postprocess job has no state");
    }
    if (state->completed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(state->mutex);
        output = state->cachedOutput;
        ReleaseCompletedInputEvent(*state);
        return true;
    }
    if (!state->completionEvent) {
        throw std::runtime_error("PostprocessOp: postprocess job has no completion event");
    }
    const GpuEventStatus status = state->completionEvent->QueryStatus();
    if (status == GpuEventStatus::kPending) {
        return false;
    }
    if (status == GpuEventStatus::kError) {
        throw std::runtime_error("PostprocessOp: completion event reported a GPU error");
    }
    if (status != GpuEventStatus::kReady) {
        throw std::runtime_error("PostprocessOp: completion event returned an unknown status");
    }

    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->completed.load(std::memory_order_acquire)) {
        output = state->cachedOutput;
        ReleaseCompletedInputEvent(*state);
        return true;
    }
    PostprocessOutput decoded;
    DecodeCompletedJob(*state, decoded);
    state->cachedOutput = decoded;
    state->completed.store(true, std::memory_order_release);
    output = std::move(decoded);
    ReleaseCompletedInputEvent(*state);
    return true;
}

PostprocessOutput PostprocessOp::WaitAndComplete(const PostprocessJob& job) {
    PostprocessOutput output;
    while (!TryComplete(job, output)) {
        std::this_thread::yield();
    }
    return output;
}

PostprocessJob::PostprocessJob(std::shared_ptr<State> state) : m_state(std::move(state)) {}

PostprocessJob::~PostprocessJob() {}

PostprocessKind PostprocessJob::Kind() const {
    return m_state ? m_state->config.kind : PostprocessKind::kDetection;
}

std::size_t PostprocessJob::ItemCount() const {
    return m_state ? m_state->itemCount : 0;
}

bool PostprocessJob::IsCompleted() const {
    return m_state && m_state->completed.load(std::memory_order_acquire);
}

GpuEventStatus PostprocessJob::Status() const {
    if (!m_state) {
        return GpuEventStatus::kError;
    }
    if (m_state->completed.load(std::memory_order_acquire)) {
        return GpuEventStatus::kReady;
    }
    if (!m_state->completionEvent) {
        return GpuEventStatus::kError;
    }
    return m_state->completionEvent->QueryStatus();
}

std::shared_ptr<GpuEvent> PostprocessJob::ReadyEvent() const {
    return m_state ? m_state->completionEvent : std::shared_ptr<GpuEvent>();
}

} // namespace gpu
} // namespace nexusflow

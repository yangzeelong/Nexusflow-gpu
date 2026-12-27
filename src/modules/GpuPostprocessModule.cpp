#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#include "../cuda/GpuKernels.hpp"
#endif

namespace nexusflow {
namespace gpu {

namespace {

std::size_t ResolveXyxy6Rows(const GpuTensor& tensor) {
    if (tensor.shape.size() == 2 && tensor.shape[1] == 6 && tensor.shape[0] > 0) {
        return static_cast<std::size_t>(tensor.shape[0]);
    }
    if (tensor.shape.size() == 1 && tensor.shape[0] > 0 && (tensor.shape[0] % 6) == 0) {
        return static_cast<std::size_t>(tensor.shape[0] / 6);
    }
    const std::size_t totalFloats = tensor.buffer->SizeBytes() / sizeof(float);
    return totalFloats / 6u;
}

Detection DetectionFromRow(const float* row) {
    Detection det;
    det.box.x1 = row[0];
    det.box.y1 = row[1];
    det.box.x2 = row[2];
    det.box.y2 = row[3];
    det.score = row[4];
    det.classId = static_cast<int>(std::lround(row[5]));
    return det;
}

#if NF_GPU_HAS_CUDA
cudaError_t SynchronizeAndGetError(GpuStream& stream, cudaError_t err) {
    const bool synced = stream.Synchronize();
    if (err == cudaSuccess && !synced) {
        err = cudaGetLastError();
        if (err == cudaSuccess) {
            err = cudaErrorUnknown;
        }
    }
    return err;
}
#endif

} // namespace

GpuPostprocessModule::GpuPostprocessModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricItemsTotal(GetModuleName() + ".postprocessItemsTotal"),
      m_metricDetectionsTotal(GetModuleName() + ".detectionsTotal"),
      m_metricPostprocessMs(GetModuleName() + ".postprocessMs") {}

ErrorCode GpuPostprocessModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    m_format = config.GetValueOrDefault<std::string>("format", m_format);
    m_scoreThreshold = config.GetValueOrDefault<float>("scoreThreshold", m_scoreThreshold);
    m_nmsIouThreshold = config.GetValueOrDefault<float>("nmsIouThreshold", m_nmsIouThreshold);
    m_nmsBackend = config.GetValueOrDefault<std::string>("nmsBackend", m_nmsBackend);
    int maxDet = config.GetValueOrDefault<int>("maxDetections", static_cast<int>(m_maxDetections));
    if (maxDet <= 0 || m_nmsIouThreshold < 0.0f || m_nmsIouThreshold > 1.0f ||
        (m_format != "xyxy6" && m_format != "yolov8") ||
        (m_nmsBackend != "cpu" && m_nmsBackend != "gpu")) {
        LOG_ERROR("GpuPostprocessModule '{}': invalid config (format='{}', nmsIou={}, maxDetections={}, nmsBackend='{}')",
                  GetModuleName(), m_format, m_nmsIouThreshold, maxDet, m_nmsBackend);
        return ErrorCode::FAILURE;
    }
    m_maxDetections = static_cast<std::size_t>(maxDet);
    return ErrorCode::SUCCESS;
}

bool GpuPostprocessModule::ShouldUseGpuNms() const {
#if NF_GPU_HAS_CUDA
    return m_nmsBackend == "gpu";
#else
    return false;
#endif
}

ErrorCode GpuPostprocessModule::OnGpuInit() {
    m_scratchPool.reset(new GpuMemoryPool(GetDeviceId()));
    return ErrorCode::SUCCESS;
}

ErrorCode GpuPostprocessModule::OnGpuDeInit() {
    m_scratchPool.reset();
    return ErrorCode::SUCCESS;
}

float GpuPostprocessModule::ComputeIoU(const BoundingBox& a, const BoundingBox& b) {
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

std::vector<Detection> GpuPostprocessModule::ApplyNms(const std::vector<Detection>& raw,
                                                      float scoreThreshold,
                                                      float iouThreshold,
                                                      std::size_t maxDetections) {
    std::vector<Detection> candidates;
    candidates.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i].score >= scoreThreshold) {
            candidates.push_back(raw[i]);
        }
    }

    std::stable_sort(candidates.begin(), candidates.end(), [](const Detection& lhs, const Detection& rhs) {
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

std::shared_ptr<GpuBuffer> GpuPostprocessModule::AcquirePinnedHost(std::size_t bytes) const {
    if (bytes == 0) {
        return nullptr;
    }
    if (m_scratchPool) {
        auto buf = m_scratchPool->Acquire(bytes, MemoryType::kPinnedHost);
        if (buf) {
            return buf;
        }
    }
    return GpuBuffer::Allocate(bytes, GetDeviceId(), MemoryType::kPinnedHost);
}

std::vector<FrameDetections> GpuPostprocessModule::DecodeXyxy6Tensor(
    const GpuTensor& tensor,
    GpuStream& stream,
    const std::vector<FrameStamp>& stamps) const {
    if (!tensor.IsValid() || tensor.dtype != DataType::kFloat32) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' expects valid FP32 GpuTensor");
    }
    if (stamps.empty()) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' received empty FrameStamp list");
    }

    std::size_t batchSize = 1;
    std::size_t numRowsPerBatch = 0;

    if (tensor.shape.size() == 3) {
        if (tensor.shape[0] <= 0 || tensor.shape[1] < 0 || tensor.shape[2] != 6) {
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' invalid 3D xyxy6 tensor shape (expected [B, R, 6])");
        }
        batchSize = static_cast<std::size_t>(tensor.shape[0]);
        numRowsPerBatch = static_cast<std::size_t>(tensor.shape[1]);
        if (batchSize != stamps.size()) {
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' xyxy6 shape[0] (" + std::to_string(batchSize) +
                                     ") does not match input item count (" + std::to_string(stamps.size()) + ")");
        }
    } else {
        if (stamps.size() > 1) {
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' xyxy6 packed batch with B=" + std::to_string(stamps.size()) +
                                     " > 1 requires 3D [B, R, 6] tensor shape");
        }
        batchSize = 1;
        numRowsPerBatch = ResolveXyxy6Rows(tensor);
    }

    std::vector<FrameDetections> results;
    results.reserve(batchSize);

    if (numRowsPerBatch == 0) {
        for (std::size_t b = 0; b < batchSize; ++b) {
            FrameDetections fd;
            fd.stamp = stamps[b];
            fd.frameId = stamps[b].key.frameIndex;
            fd.streamId = stamps[b].key.sourceId;
            results.push_back(std::move(fd));
        }
        return results;
    }

    const std::size_t kMaxFloats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (numRowsPerBatch > kMaxFloats / 6u) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' xyxy6 row count overflow");
    }
    const std::size_t perBatchFloats = numRowsPerBatch * 6u;
    if (batchSize > kMaxFloats / perBatchFloats) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' xyxy6 batch shape overflow");
    }
    const std::size_t perBatchBytes = perBatchFloats * sizeof(float);
    const std::size_t totalBytes = batchSize * perBatchBytes;
    if (tensor.buffer->SizeBytes() < totalBytes) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' buffer smaller than xyxy6 shape");
    }

#if NF_GPU_HAS_CUDA
    if (tensor.buffer->Type() == MemoryType::kDevice && m_scratchPool) {
        const bool useGpuNms = ShouldUseGpuNms();
        cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());

        auto countBuf = m_scratchPool->Acquire(sizeof(unsigned int), MemoryType::kDevice);
        auto candidateBuf = m_scratchPool->Acquire(perBatchBytes, MemoryType::kDevice);
        auto pinnedCountBuf = AcquirePinnedHost(sizeof(unsigned int));
        if (!countBuf || !candidateBuf || !pinnedCountBuf ||
            countBuf->Type() != MemoryType::kDevice || candidateBuf->Type() != MemoryType::kDevice) {
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' failed to acquire CUDA decode scratch buffers");
        }

        const std::size_t keptRows = m_maxDetections;
        const std::size_t keptBytes = keptRows * 6u * sizeof(float);
        std::shared_ptr<GpuBuffer> keptCountBuf;
        std::shared_ptr<GpuBuffer> keptBuf;
        std::shared_ptr<GpuBuffer> workspaceBuf;
        std::shared_ptr<GpuBuffer> pinnedDataBuf;
        std::size_t workspaceBytes = 0;

        if (useGpuNms) {
            workspaceBytes = cuda::NmsWorkspaceBytes(1, numRowsPerBatch, m_maxDetections);
            keptCountBuf = m_scratchPool->Acquire(sizeof(unsigned int), MemoryType::kDevice);
            keptBuf = m_scratchPool->Acquire(keptBytes, MemoryType::kDevice);
            workspaceBuf = m_scratchPool->Acquire(workspaceBytes, MemoryType::kDevice);
            pinnedDataBuf = AcquirePinnedHost(keptBytes);
            if (!keptCountBuf || !keptBuf || !workspaceBuf || !pinnedDataBuf ||
                keptCountBuf->Type() != MemoryType::kDevice || keptBuf->Type() != MemoryType::kDevice ||
                workspaceBuf->Type() != MemoryType::kDevice) {
                stream.Synchronize();
                throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                         "' failed to acquire CUDA NMS scratch buffers");
            }
        } else {
            pinnedDataBuf = AcquirePinnedHost(perBatchBytes);
            if (!pinnedDataBuf) {
                throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                         "' failed to acquire pinned host decode buffer");
            }
        }

        for (std::size_t b = 0; b < batchSize; ++b) {
            const float* srcSlice = static_cast<const float*>(tensor.buffer->Data()) + b * perBatchFloats;
            cudaError_t err = cudaMemsetAsync(countBuf->Data(), 0, sizeof(unsigned int), rawStream);
            if (err == cudaSuccess) {
                err = cuda::LaunchDecodeXyxy6(srcSlice,
                                              numRowsPerBatch,
                                              m_scoreThreshold,
                                              static_cast<float*>(candidateBuf->Data()),
                                              static_cast<unsigned int*>(countBuf->Data()),
                                              rawStream);
            }

            if (useGpuNms) {
                if (err == cudaSuccess) {
                    err = cuda::LaunchNms(static_cast<const float*>(candidateBuf->Data()),
                                          static_cast<const unsigned int*>(countBuf->Data()),
                                          perBatchFloats,
                                          1,
                                          numRowsPerBatch,
                                          m_scoreThreshold,
                                          m_nmsIouThreshold,
                                          m_maxDetections,
                                          static_cast<float*>(keptBuf->Data()),
                                          static_cast<unsigned int*>(keptCountBuf->Data()),
                                          workspaceBuf->Data(),
                                          workspaceBytes,
                                          rawStream);
                }
                if (err == cudaSuccess) {
                    err = cudaMemcpyAsync(pinnedCountBuf->Data(),
                                          keptCountBuf->Data(),
                                          sizeof(unsigned int),
                                          cudaMemcpyDeviceToHost,
                                          rawStream);
                }
                if (err == cudaSuccess) {
                    err = cudaMemcpyAsync(pinnedDataBuf->Data(),
                                          keptBuf->Data(),
                                          keptBytes,
                                          cudaMemcpyDeviceToHost,
                                          rawStream);
                }
                err = SynchronizeAndGetError(stream, err);
                if (err != cudaSuccess) {
                    throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                             "' CUDA xyxy6 decode/NMS failed: " + cudaGetErrorString(err));
                }

                const unsigned int hostCount = *static_cast<const unsigned int*>(pinnedCountBuf->Data());
                const float* hostKept = static_cast<const float*>(pinnedDataBuf->Data());
                const std::size_t count = std::min<std::size_t>(static_cast<std::size_t>(hostCount), keptRows);

                FrameDetections fd;
                fd.stamp = stamps[b];
                fd.frameId = stamps[b].key.frameIndex;
                fd.streamId = stamps[b].key.sourceId;
                fd.detections.reserve(count);
                for (std::size_t r = 0; r < count; ++r) {
                    fd.detections.push_back(DetectionFromRow(hostKept + r * 6u));
                }
                results.push_back(std::move(fd));
            } else {
                if (err == cudaSuccess) {
                    err = cudaMemcpyAsync(pinnedCountBuf->Data(),
                                          countBuf->Data(),
                                          sizeof(unsigned int),
                                          cudaMemcpyDeviceToHost,
                                          rawStream);
                }
                if (err == cudaSuccess) {
                    err = cudaMemcpyAsync(pinnedDataBuf->Data(),
                                          candidateBuf->Data(),
                                          perBatchBytes,
                                          cudaMemcpyDeviceToHost,
                                          rawStream);
                }
                err = SynchronizeAndGetError(stream, err);
                if (err != cudaSuccess) {
                    throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                             "' CUDA xyxy6 decode failed: " + cudaGetErrorString(err));
                }

                const unsigned int hostCount = *static_cast<const unsigned int*>(pinnedCountBuf->Data());
                const float* hostCandidates = static_cast<const float*>(pinnedDataBuf->Data());
                const std::size_t count =
                    std::min<std::size_t>(static_cast<std::size_t>(hostCount), numRowsPerBatch);
                std::vector<Detection> raw;
                raw.reserve(count);
                for (std::size_t r = 0; r < count; ++r) {
                    raw.push_back(DetectionFromRow(hostCandidates + r * 6u));
                }

                FrameDetections fd;
                fd.stamp = stamps[b];
                fd.frameId = stamps[b].key.frameIndex;
                fd.streamId = stamps[b].key.sourceId;
                fd.detections = ApplyNms(raw, m_scoreThreshold, m_nmsIouThreshold, m_maxDetections);
                results.push_back(std::move(fd));
            }
        }
        return results;
    }
#endif

    auto pinnedHost = AcquirePinnedHost(totalBytes);
    if (!pinnedHost) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                 "' failed to acquire pinned host buffer for xyxy6 D2H");
    }
    if (!tensor.buffer->CopyToHost(pinnedHost->Data(), totalBytes, &stream) || !stream.Synchronize()) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' failed to copy tensor to host");
    }

    const float* host = static_cast<const float*>(pinnedHost->Data());
    for (std::size_t b = 0; b < batchSize; ++b) {
        const float* base = host + b * perBatchFloats;
        std::vector<Detection> raw;
        raw.reserve(numRowsPerBatch);
        for (std::size_t r = 0; r < numRowsPerBatch; ++r) {
            raw.push_back(DetectionFromRow(base + r * 6u));
        }

        FrameDetections fd;
        fd.stamp = stamps[b];
        fd.frameId = stamps[b].key.frameIndex;
        fd.streamId = stamps[b].key.sourceId;
        fd.detections = ApplyNms(raw, m_scoreThreshold, m_nmsIouThreshold, m_maxDetections);
        results.push_back(std::move(fd));
    }

    return results;
}

std::vector<FrameDetections> GpuPostprocessModule::DecodeYoloV8Tensor(
    const GpuTensor& tensor,
    GpuStream& stream,
    const std::vector<FrameStamp>& stamps) const {
    if (!tensor.IsValid() || tensor.dtype != DataType::kFloat32) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' expects valid FP32 GpuTensor");
    }
    if (stamps.empty()) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' received empty FrameStamp list");
    }

    std::int64_t rawBatch = 1;
    std::int64_t rawChannels = 0;
    std::int64_t rawAnchors = 0;

    if (tensor.shape.size() == 3) {
        rawBatch = tensor.shape[0];
        rawChannels = tensor.shape[1];
        rawAnchors = tensor.shape[2];
    } else if (tensor.shape.size() == 2) {
        rawChannels = tensor.shape[0];
        rawAnchors = tensor.shape[1];
    } else {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                 "' yolov8 format requires 2D [C, A] or 3D [B, C, A] tensor shape");
    }

    if (rawBatch <= 0 || rawChannels < 5 || rawAnchors <= 0) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' invalid yolov8 tensor dimensions");
    }

    const std::size_t batchSize = static_cast<std::size_t>(rawBatch);
    if (batchSize != stamps.size()) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                 "' yolov8 shape[0] (" + std::to_string(batchSize) +
                                 ") does not match input item count (" + std::to_string(stamps.size()) + ")");
    }
    const std::size_t channels = static_cast<std::size_t>(rawChannels);
    const std::size_t numAnchors = static_cast<std::size_t>(rawAnchors);

    const std::size_t kMaxFloats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (channels > kMaxFloats / numAnchors) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' yolov8 tensor shape overflow");
    }
    const std::size_t perBatchFloats = channels * numAnchors;
    if (batchSize > kMaxFloats / perBatchFloats) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' yolov8 batch tensor shape overflow");
    }
    const std::size_t totalFloats = batchSize * perBatchFloats;
    if (tensor.buffer->SizeBytes() < totalFloats * sizeof(float)) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' buffer smaller than yolov8 shape");
    }

#if NF_GPU_HAS_CUDA
    if (tensor.buffer->Type() == MemoryType::kDevice && m_scratchPool) {
        const bool useGpuNms = ShouldUseGpuNms();
        const std::size_t countsBytes = batchSize * sizeof(unsigned int);
        const std::size_t candidatesBytes = batchSize * numAnchors * 6u * sizeof(float);
        auto countsBuf = m_scratchPool->Acquire(countsBytes, MemoryType::kDevice);
        auto candidatesBuf = m_scratchPool->Acquire(candidatesBytes, MemoryType::kDevice);
        auto pinnedCountsBuf = AcquirePinnedHost(countsBytes);
        if (!countsBuf || !candidatesBuf || !pinnedCountsBuf ||
            countsBuf->Type() != MemoryType::kDevice || candidatesBuf->Type() != MemoryType::kDevice) {
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' failed to acquire CUDA decode scratch buffers");
        }

        cudaStream_t rawStream = static_cast<cudaStream_t>(stream.NativeHandle());
        cudaError_t err = cudaMemsetAsync(countsBuf->Data(), 0, countsBytes, rawStream);
        if (err == cudaSuccess) {
            err = cuda::LaunchDecodeYoloV8(static_cast<const float*>(tensor.buffer->Data()),
                                           batchSize,
                                           channels,
                                           numAnchors,
                                           m_scoreThreshold,
                                           static_cast<float*>(candidatesBuf->Data()),
                                           static_cast<unsigned int*>(countsBuf->Data()),
                                           rawStream);
        }

        if (useGpuNms) {
            const std::size_t keptStrideFloats = m_maxDetections * 6u;
            const std::size_t keptBytes = batchSize * keptStrideFloats * sizeof(float);
            const std::size_t workspaceBytes = cuda::NmsWorkspaceBytes(batchSize, numAnchors, m_maxDetections);
            auto keptCountsBuf = m_scratchPool->Acquire(countsBytes, MemoryType::kDevice);
            auto keptBuf = m_scratchPool->Acquire(keptBytes, MemoryType::kDevice);
            auto workspaceBuf = m_scratchPool->Acquire(workspaceBytes, MemoryType::kDevice);
            auto pinnedKeptBuf = AcquirePinnedHost(keptBytes);
            if (!keptCountsBuf || !keptBuf || !workspaceBuf || !pinnedKeptBuf ||
                keptCountsBuf->Type() != MemoryType::kDevice || keptBuf->Type() != MemoryType::kDevice ||
                workspaceBuf->Type() != MemoryType::kDevice) {
                stream.Synchronize();
                throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                         "' failed to acquire CUDA NMS scratch buffers");
            }
            if (err == cudaSuccess) {
                err = cuda::LaunchNms(static_cast<const float*>(candidatesBuf->Data()),
                                      static_cast<const unsigned int*>(countsBuf->Data()),
                                      numAnchors * 6u,
                                      batchSize,
                                      numAnchors,
                                      m_scoreThreshold,
                                      m_nmsIouThreshold,
                                      m_maxDetections,
                                      static_cast<float*>(keptBuf->Data()),
                                      static_cast<unsigned int*>(keptCountsBuf->Data()),
                                      workspaceBuf->Data(),
                                      workspaceBytes,
                                      rawStream);
            }

            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(pinnedCountsBuf->Data(),
                                      keptCountsBuf->Data(),
                                      countsBytes,
                                      cudaMemcpyDeviceToHost,
                                      rawStream);
            }
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(pinnedKeptBuf->Data(),
                                      keptBuf->Data(),
                                      keptBytes,
                                      cudaMemcpyDeviceToHost,
                                      rawStream);
            }
            err = SynchronizeAndGetError(stream, err);
            if (err != cudaSuccess) {
                throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                         "' CUDA yolov8 decode/NMS failed: " + cudaGetErrorString(err));
            }

            const unsigned int* hostKeptCounts = static_cast<const unsigned int*>(pinnedCountsBuf->Data());
            const float* hostKept = static_cast<const float*>(pinnedKeptBuf->Data());
            std::vector<FrameDetections> results;
            results.reserve(batchSize);
            for (std::size_t b = 0; b < batchSize; ++b) {
                const std::size_t count =
                    std::min<std::size_t>(static_cast<std::size_t>(hostKeptCounts[b]), m_maxDetections);
                FrameDetections fd;
                fd.stamp = stamps[b];
                fd.frameId = stamps[b].key.frameIndex;
                fd.streamId = stamps[b].key.sourceId;
                fd.detections.reserve(count);
                const float* base = hostKept + b * keptStrideFloats;
                for (std::size_t r = 0; r < count; ++r) {
                    fd.detections.push_back(DetectionFromRow(base + r * 6u));
                }
                results.push_back(std::move(fd));
            }
            return results;
        }

        auto pinnedCandidatesBuf = AcquirePinnedHost(candidatesBytes);
        if (!pinnedCandidatesBuf) {
            stream.Synchronize();
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' failed to acquire pinned host candidates buffer");
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(pinnedCountsBuf->Data(),
                                  countsBuf->Data(),
                                  countsBytes,
                                  cudaMemcpyDeviceToHost,
                                  rawStream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(pinnedCandidatesBuf->Data(),
                                  candidatesBuf->Data(),
                                  candidatesBytes,
                                  cudaMemcpyDeviceToHost,
                                  rawStream);
        }
        err = SynchronizeAndGetError(stream, err);
        if (err != cudaSuccess) {
            throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                     "' CUDA yolov8 decode failed: " + cudaGetErrorString(err));
        }

        const unsigned int* hostCounts = static_cast<const unsigned int*>(pinnedCountsBuf->Data());
        const float* hostCandidates = static_cast<const float*>(pinnedCandidatesBuf->Data());
        std::vector<FrameDetections> results;
        results.reserve(batchSize);
        for (std::size_t b = 0; b < batchSize; ++b) {
            const std::size_t count = std::min<std::size_t>(
                static_cast<std::size_t>(hostCounts[b]), numAnchors);
            const float* base = hostCandidates + b * numAnchors * 6u;
            std::vector<Detection> raw;
            raw.reserve(count);
            for (std::size_t r = 0; r < count; ++r) {
                raw.push_back(DetectionFromRow(base + r * 6u));
            }
            FrameDetections fd;
            fd.stamp = stamps[b];
            fd.frameId = stamps[b].key.frameIndex;
            fd.streamId = stamps[b].key.sourceId;
            fd.detections = ApplyNms(raw, m_scoreThreshold, m_nmsIouThreshold, m_maxDetections);
            results.push_back(std::move(fd));
        }
        return results;
    }
#endif

    const std::size_t totalBytes = totalFloats * sizeof(float);
    auto pinnedHost = AcquirePinnedHost(totalBytes);
    if (!pinnedHost) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                 "' failed to acquire pinned host buffer for yolov8 D2H");
    }
    if (!tensor.buffer->CopyToHost(pinnedHost->Data(), totalBytes, &stream) || !stream.Synchronize()) {
        throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() + "' failed to copy yolov8 tensor");
    }

    const float* host = static_cast<const float*>(pinnedHost->Data());
    std::vector<FrameDetections> results;
    results.reserve(batchSize);

    for (std::size_t b = 0; b < batchSize; ++b) {
        const float* base = host + b * perBatchFloats;
        const float* cxRow = base + 0u * numAnchors;
        const float* cyRow = base + 1u * numAnchors;
        const float* wRow = base + 2u * numAnchors;
        const float* hRow = base + 3u * numAnchors;

        std::vector<Detection> raw;
        for (std::size_t a = 0; a < numAnchors; ++a) {
            float bestScore = -1.0f;
            int bestClass = -1;
            for (std::size_t c = 4; c < channels; ++c) {
                float score = base[c * numAnchors + a];
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = static_cast<int>(c - 4);
                }
            }
            if (bestScore < m_scoreThreshold) {
                continue;
            }
            const float cx = cxRow[a];
            const float cy = cyRow[a];
            const float halfW = 0.5f * wRow[a];
            const float halfH = 0.5f * hRow[a];

            Detection det;
            det.box.x1 = cx - halfW;
            det.box.y1 = cy - halfH;
            det.box.x2 = cx + halfW;
            det.box.y2 = cy + halfH;
            det.score = bestScore;
            det.classId = bestClass;
            raw.push_back(det);
        }

        FrameDetections fd;
        fd.stamp = stamps[b];
        fd.frameId = stamps[b].key.frameIndex;
        fd.streamId = stamps[b].key.sourceId;
        fd.detections = ApplyNms(raw, m_scoreThreshold, m_nmsIouThreshold, m_maxDetections);
        results.push_back(std::move(fd));
    }

    return results;
}

void GpuPostprocessModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        Broadcast(MakeMessage(*ctrl, GetModuleName()));
        return;
    }

    auto ctx = GetContext();
    auto t0 = std::chrono::steady_clock::now();

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        RequireInputReady(tensor.readyEvent);

        const std::vector<FrameStamp> singleStamp(1, tensor.EffectiveStamp());
        std::vector<FrameDetections> decoded = (m_format == "yolov8")
                                                   ? DecodeYoloV8Tensor(tensor, stream, singleStamp)
                                                   : DecodeXyxy6Tensor(tensor, stream, singleStamp);
        if (!decoded.empty()) {
            decoded[0].frameRef = tensor.frameRef;
        }
        const std::uint64_t detCount =
            decoded.empty() ? 0u : static_cast<std::uint64_t>(decoded[0].detections.size());
        Broadcast(MakeMessage(std::move(decoded[0]), GetModuleName()));

        if (ctx) {
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricDetectionsTotal, detCount);
            ctx->GetMetrics().AddSample(m_metricPostprocessMs, ms, 1);
        }
        return;
    }

    if (inputMessage.HasType<GpuBatch>()) {
        const auto& batch = inputMessage.Borrow<GpuBatch>();
        RequireInputReady(batch.readyEvent);

        DetectionBatch outBatch;
        outBatch.batchId = batch.batchId;
        outBatch.items.reserve(batch.items.size());
        if (batch.hasRouteIds) {
            outBatch.routeIds.reserve(batch.items.size());
        }

        std::uint64_t totalDetCount = 0;

        if (batch.HasPackedOutputs()) {
            if (batch.packedOutputs.size() != 1) {
                throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                         "' expects exactly 1 packed output tensor in GpuBatch, got " +
                                         std::to_string(batch.packedOutputs.size()));
            }
            const auto& packed = batch.packedOutputs[0];
            RequireInputReady(packed.readyEvent);

            std::vector<FrameStamp> stamps;
            stamps.reserve(batch.items.size());
            for (std::size_t i = 0; i < batch.items.size(); ++i) {
                stamps.push_back(batch.items[i].stamp);
            }

            std::vector<FrameDetections> decoded = (m_format == "yolov8")
                                                       ? DecodeYoloV8Tensor(packed, stream, stamps)
                                                       : DecodeXyxy6Tensor(packed, stream, stamps);
            for (std::size_t b = 0; b < decoded.size(); ++b) {
                if (b < batch.items.size()) {
                    decoded[b].frameRef = batch.items[b].frameRef;
                }
                if (batch.hasRouteIds) {
                    decoded[b].streamId = batch.items[b].routeId;
                    outBatch.routeIds.push_back(batch.items[b].routeId);
                }
                totalDetCount += static_cast<std::uint64_t>(decoded[b].detections.size());
                outBatch.items.push_back(std::move(decoded[b]));
            }
        } else {
            for (std::size_t i = 0; i < batch.items.size(); ++i) {
                const auto& item = batch.items[i];
                if (!item.IsTensor()) {
                    throw std::runtime_error("GpuPostprocessModule '" + GetModuleName() +
                                             "' received non-tensor GpuBatchItem at index " + std::to_string(i));
                }
                RequireInputReady(item.tensor.readyEvent);
                const std::vector<FrameStamp> singleStamp(1, item.stamp);
                std::vector<FrameDetections> decoded = (m_format == "yolov8")
                                                           ? DecodeYoloV8Tensor(item.tensor, stream, singleStamp)
                                                           : DecodeXyxy6Tensor(item.tensor, stream, singleStamp);
                FrameDetections dets = std::move(decoded[0]);
                dets.frameRef = item.frameRef;
                if (batch.hasRouteIds) {
                    dets.streamId = item.routeId;
                    outBatch.routeIds.push_back(item.routeId);
                }
                totalDetCount += static_cast<std::uint64_t>(dets.detections.size());
                outBatch.items.push_back(std::move(dets));
            }
        }

        const std::uint64_t itemCount = static_cast<std::uint64_t>(outBatch.items.size());
        Broadcast(MakeMessage(std::move(outBatch), GetModuleName()));

        if (ctx) {
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, itemCount);
            ctx->GetMetrics().IncrementCounter(m_metricDetectionsTotal, totalDetCount);
            ctx->GetMetrics().AddSample(m_metricPostprocessMs, ms, itemCount > 0 ? itemCount : 1);
        }
        return;
    }

    LOG_WARN("GpuPostprocessModule '{}': ignoring unsupported message ({})",
             GetModuleName(), inputMessage.ToString());
}

} // namespace gpu
} // namespace nexusflow

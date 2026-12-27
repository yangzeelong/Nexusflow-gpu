#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>

#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

/// Number of leading channels before the keypoint triplets: 4 box + 1 person score.
constexpr std::size_t kBoxAndScoreChannels = 5;

bool SameBox(const BoundingBox& a, const BoundingBox& b) {
    return a.x1 == b.x1 && a.y1 == b.y1 && a.x2 == b.x2 && a.y2 == b.y2;
}

/// One decoded candidate kept alongside its keypoints so that the NMS result
/// (which only carries Detection values) can be mapped back to the keypoints.
struct RawPose {
    Detection detection;
    std::vector<Keypoint> keypoints;
};

} // namespace

GpuPosePostprocessModule::GpuPosePostprocessModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricPoseItemsTotal(GetModuleName() + ".poseItemsTotal"),
      m_metricPosesTotal(GetModuleName() + ".posesTotal"),
      m_metricPostprocessMs(GetModuleName() + ".posePostprocessMs"),
      m_metricUnsupportedBatchTotal(GetModuleName() + ".unsupportedBatchTotal") {}

ErrorCode GpuPosePostprocessModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    m_scoreThreshold = config.GetValueOrDefault<float>("scoreThreshold", m_scoreThreshold);
    m_nmsIouThreshold = config.GetValueOrDefault<float>("nmsIouThreshold", m_nmsIouThreshold);
    const int maxDet = config.GetValueOrDefault<int>("maxDetections", static_cast<int>(m_maxDetections));
    if (maxDet <= 0 || m_scoreThreshold < 0.0f || m_scoreThreshold > 1.0f ||
        m_nmsIouThreshold < 0.0f || m_nmsIouThreshold > 1.0f) {
        LOG_ERROR("GpuPosePostprocessModule '{}': invalid config (score={}, nmsIou={}, maxDetections={})",
                  GetModuleName(), m_scoreThreshold, m_nmsIouThreshold, maxDet);
        return ErrorCode::FAILURE;
    }
    m_maxDetections = static_cast<std::size_t>(maxDet);
    return ErrorCode::SUCCESS;
}

FramePoses GpuPosePostprocessModule::DecodeTensor(const GpuTensor& tensor,
                                                  GpuStream& stream,
                                                  const FrameStamp& stamp) const {
    FramePoses result;
    result.stamp = stamp;
    result.frameId = stamp.key.frameIndex;
    result.streamId = stamp.key.sourceId;

    if (!tensor.IsValid() || tensor.dtype != DataType::kFloat32) {
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() + "' expects valid FP32 GpuTensor");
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
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                 "' requires 2D [C, A] or 3D [B, C, A] tensor shape");
    }

    if (rawBatch != 1) {
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                 "' supports batch 1 only (single-route pose decoding)");
    }
    if (rawChannels < static_cast<std::int64_t>(kBoxAndScoreChannels + 3) || rawAnchors <= 0) {
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() + "' invalid yolov8-pose dimensions");
    }

    const std::size_t channels = static_cast<std::size_t>(rawChannels);
    const std::size_t numAnchors = static_cast<std::size_t>(rawAnchors);
    if ((channels - kBoxAndScoreChannels) % 3u != 0u) {
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                 "' channel count must be 5 + 3 * numKeypoints");
    }
    const std::size_t numKeypoints = (channels - kBoxAndScoreChannels) / 3u;

    const std::size_t kMaxFloats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (channels > kMaxFloats / numAnchors) {
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() + "' tensor shape overflow");
    }
    const std::size_t totalFloats = channels * numAnchors;
    if (tensor.buffer->SizeBytes() < totalFloats * sizeof(float)) {
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                 "' buffer smaller than yolov8-pose shape");
    }

    // CPU decode path: the head output is channel-major ([C, A]), so every
    // channel is a contiguous row of `numAnchors` values.
    std::vector<float> host(totalFloats, 0.0f);
    if (!tensor.buffer->CopyToHost(host.data(), totalFloats * sizeof(float), &stream) || !stream.Synchronize()) {
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() + "' failed to copy pose tensor");
    }

    const float* cxRow = host.data() + 0u * numAnchors;
    const float* cyRow = host.data() + 1u * numAnchors;
    const float* wRow = host.data() + 2u * numAnchors;
    const float* hRow = host.data() + 3u * numAnchors;
    const float* scoreRow = host.data() + 4u * numAnchors;

    std::vector<RawPose> rawPoses;
    std::vector<Detection> rawDetections;
    for (std::size_t a = 0; a < numAnchors; ++a) {
        const float score = scoreRow[a];
        if (score < m_scoreThreshold) {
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
        // Single "person" class so that NMS suppresses overlapping people.
        raw.detection.classId = 0;

        raw.keypoints.resize(numKeypoints);
        for (std::size_t k = 0; k < numKeypoints; ++k) {
            const std::size_t base = kBoxAndScoreChannels + 3u * k;
            raw.keypoints[k].x = host[base * numAnchors + a];
            raw.keypoints[k].y = host[(base + 1u) * numAnchors + a];
            raw.keypoints[k].score = host[(base + 2u) * numAnchors + a];
        }

        rawDetections.push_back(raw.detection);
        rawPoses.push_back(std::move(raw));
    }

    // Reuse the detection NMS (score filter + greedy IoU suppression + top-K),
    // then map each kept Detection back to its keypoints by exact value match.
    const std::vector<Detection> kept =
        GpuPostprocessModule::ApplyNms(rawDetections, m_scoreThreshold, m_nmsIouThreshold, m_maxDetections);

    std::vector<bool> consumed(rawPoses.size(), false);
    result.poses.reserve(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
        for (std::size_t r = 0; r < rawPoses.size(); ++r) {
            if (consumed[r] || rawPoses[r].detection.score != kept[i].score ||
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

    return result;
}

void GpuPosePostprocessModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        Broadcast(MakeMessage(*ctrl, GetModuleName()));
        return;
    }

    auto ctx = GetContext();
    const auto t0 = std::chrono::steady_clock::now();

    if (inputMessage.HasType<GpuBatch>()) {
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricUnsupportedBatchTotal, 1);
        }
        LOG_ERROR("GpuPosePostprocessModule '{}': GpuBatch input is not supported (single-frame GpuTensor only)",
                  GetModuleName());
        throw std::runtime_error("GpuPosePostprocessModule '" + GetModuleName() +
                                 "' does not support GpuBatch input");
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        RequireInputReady(tensor.readyEvent);
        const FrameStamp stamp = tensor.EffectiveStamp();

        FramePoses poses = DecodeTensor(tensor, stream, stamp);
        poses.frameRef = tensor.frameRef;
        const std::uint64_t poseCount = static_cast<std::uint64_t>(poses.poses.size());
        Broadcast(MakeMessage(std::move(poses), GetModuleName()));

        if (ctx) {
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ctx->GetMetrics().IncrementCounter(m_metricPoseItemsTotal, 1);
            ctx->GetMetrics().IncrementCounter(m_metricPosesTotal, poseCount);
            ctx->GetMetrics().AddSample(m_metricPostprocessMs, ms, 1);
        }
        return;
    }

    LOG_WARN("GpuPosePostprocessModule '{}': ignoring unsupported message ({})",
             GetModuleName(), inputMessage.ToString());
}

} // namespace gpu
} // namespace nexusflow

#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/ops/PostprocessOp.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace nexusflow {
namespace gpu {
namespace {

FrameStamp MakeStamp(std::uint32_t sourceId, std::uint64_t frameIndex, std::int64_t ptsUs = 0) {
    FrameStamp stamp;
    stamp.key.sourceId = sourceId;
    stamp.key.frameIndex = frameIndex;
    stamp.ptsUs = ptsUs;
    return stamp;
}

PostprocessItem MakeItem(const FrameStamp& stamp, const FrameRef& frameRef = FrameRef(), std::uint32_t routeId = 0) {
    PostprocessItem item;
    item.stamp = stamp;
    item.frameRef = frameRef;
    item.routeId = routeId;
    return item;
}

GpuTensor MakeTensor(const std::vector<float>& values,
                     const std::vector<std::int64_t>& shape,
                     MemoryType type = MemoryType::kDevice) {
    GpuTensor tensor;
    tensor.shape = shape;
    tensor.dtype = DataType::kFloat32;
    const std::size_t bytes = values.empty() ? sizeof(float) : values.size() * sizeof(float);
    tensor.buffer = GpuBuffer::Allocate(bytes, 0, type);
    if (tensor.buffer && !values.empty()) {
        EXPECT_TRUE(tensor.buffer->CopyFromHost(values.data(), values.size() * sizeof(float)));
    }
    return tensor;
}

PostprocessInput MakeSingleInput(const GpuTensor& tensor,
                                 std::uint32_t sourceId,
                                 std::uint64_t frameId,
                                 bool hasRouteIds = false,
                                 std::uint32_t routeId = 0,
                                 const FrameRef& frameRef = FrameRef()) {
    PostprocessInput input;
    input.tensor = tensor;
    input.items.push_back(MakeItem(MakeStamp(sourceId, frameId), frameRef, routeId));
    input.hasRouteIds = hasRouteIds;
    return input;
}

BoundingBox MakeBox(float x1, float y1, float x2, float y2) {
    BoundingBox box;
    box.x1 = x1;
    box.y1 = y1;
    box.x2 = x2;
    box.y2 = y2;
    return box;
}

Detection MakeDetection(float x1, float y1, float x2, float y2, float score, int classId) {
    Detection detection;
    detection.box = MakeBox(x1, y1, x2, y2);
    detection.score = score;
    detection.classId = classId;
    return detection;
}

Keypoint MakeKeypoint(float x, float y, float score) {
    Keypoint keypoint;
    keypoint.x = x;
    keypoint.y = y;
    keypoint.score = score;
    return keypoint;
}

void ExpectDetection(const Detection& detection, float x1, float y1, float x2, float y2, float score, int classId) {
    EXPECT_FLOAT_EQ(x1, detection.box.x1);
    EXPECT_FLOAT_EQ(y1, detection.box.y1);
    EXPECT_FLOAT_EQ(x2, detection.box.x2);
    EXPECT_FLOAT_EQ(y2, detection.box.y2);
    EXPECT_FLOAT_EQ(score, detection.score);
    EXPECT_EQ(classId, detection.classId);
}

void ExpectPose(const PoseDetection& pose,
                float x1,
                float y1,
                float x2,
                float y2,
                float score,
                const std::vector<Keypoint>& keypoints) {
    EXPECT_FLOAT_EQ(x1, pose.box.x1);
    EXPECT_FLOAT_EQ(y1, pose.box.y1);
    EXPECT_FLOAT_EQ(x2, pose.box.x2);
    EXPECT_FLOAT_EQ(y2, pose.box.y2);
    EXPECT_FLOAT_EQ(score, pose.score);
    ASSERT_EQ(keypoints.size(), pose.keypoints.size());
    for (std::size_t i = 0; i < keypoints.size(); ++i) {
        EXPECT_FLOAT_EQ(keypoints[i].x, pose.keypoints[i].x);
        EXPECT_FLOAT_EQ(keypoints[i].y, pose.keypoints[i].y);
        EXPECT_FLOAT_EQ(keypoints[i].score, pose.keypoints[i].score);
    }
}

struct PoseAnchorSpec {
    float cx;
    float cy;
    float w;
    float h;
    float score;
    std::vector<float> kpX;
    std::vector<float> kpY;
    std::vector<float> kpScore;
};

PoseAnchorSpec MakeAnchor(float cx,
                          float cy,
                          float w,
                          float h,
                          float score,
                          const std::vector<float>& kpX,
                          const std::vector<float>& kpY,
                          const std::vector<float>& kpScore) {
    PoseAnchorSpec spec;
    spec.cx = cx;
    spec.cy = cy;
    spec.w = w;
    spec.h = h;
    spec.score = score;
    spec.kpX = kpX;
    spec.kpY = kpY;
    spec.kpScore = kpScore;
    return spec;
}

std::vector<float> BuildPoseData(const std::vector<std::vector<PoseAnchorSpec>>& batches,
                                 std::size_t numKeypoints,
                                 std::size_t numAnchors) {
    const std::size_t channels = 5 + 3 * numKeypoints;
    std::vector<float> out;
    for (std::size_t b = 0; b < batches.size(); ++b) {
        const std::size_t base = out.size();
        out.resize(base + channels * numAnchors, 0.0f);
        for (std::size_t a = 0; a < numAnchors; ++a) {
            const PoseAnchorSpec& spec = batches[b][a];
            out[base + 0 * numAnchors + a] = spec.cx;
            out[base + 1 * numAnchors + a] = spec.cy;
            out[base + 2 * numAnchors + a] = spec.w;
            out[base + 3 * numAnchors + a] = spec.h;
            out[base + 4 * numAnchors + a] = spec.score;
            for (std::size_t k = 0; k < numKeypoints; ++k) {
                out[base + (5 + 3 * k) * numAnchors + a] = spec.kpX[k];
                out[base + (6 + 3 * k) * numAnchors + a] = spec.kpY[k];
                out[base + (7 + 3 * k) * numAnchors + a] = spec.kpScore[k];
            }
        }
    }
    return out;
}

class PostprocessOpTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (GpuDevice::GetDeviceCount() == 0) {
            GTEST_SKIP() << "No GPU device available on this host";
        }
        m_stream = GpuStream::Create(0);
        ASSERT_NE(nullptr, m_stream);
        m_pool.reset(new GpuMemoryPool(0));
    }

    PostprocessOutput Run(PostprocessOp& op, const PostprocessInput& input) {
        const std::shared_ptr<PostprocessJob> job = op.Submit(input, *m_stream, *m_pool);
        return op.WaitAndComplete(*job);
    }

    std::shared_ptr<GpuStream> m_stream;
    std::unique_ptr<GpuMemoryPool> m_pool;
};

TEST_F(PostprocessOpTest, Xyxy6BatchDecodeIdentityAndRouteIds) {
    PostprocessOp op;
    EXPECT_FLOAT_EQ(0.25f, op.GetConfig().scoreThreshold);
    EXPECT_EQ("xyxy6", op.GetConfig().format);

    const std::vector<float> data = {
        10.0f,  10.0f,  50.0f,  50.0f,  0.9f, 0.0f, 10.0f, 10.0f, 50.0f, 50.0f, 0.8f, 0.0f,
        100.0f, 100.0f, 150.0f, 150.0f, 0.7f, 1.0f, 5.0f,  5.0f,  25.0f, 25.0f, 0.6f, 2.0f,
        5.0f,   5.0f,   25.0f,  25.0f,  0.2f, 2.0f, 30.0f, 30.0f, 60.0f, 60.0f, 0.4f, 2.0f,
    };
    const GpuTensor tensor = MakeTensor(data, {2, 3, 6});
    const FrameRef ref0 = std::make_shared<FrameRecord>();
    const FrameRef ref1 = std::make_shared<FrameRecord>();
    const FrameStamp stamp0 = MakeStamp(5, 100, 1000);
    const FrameStamp stamp1 = MakeStamp(6, 200, 2000);
    PostprocessInput input;
    input.tensor = tensor;
    input.items.push_back(MakeItem(stamp0, ref0, 9));
    input.items.push_back(MakeItem(stamp1, ref1, 10));
    input.hasRouteIds = false;

    PostprocessOutput output = Run(op, input);
    ASSERT_EQ(PostprocessKind::kDetection, output.kind);
    ASSERT_EQ(2u, output.detections.size());
    EXPECT_TRUE(output.poses.empty());
    EXPECT_TRUE(output.classifications.empty());

    const DetectResult& result0 = output.detections[0];
    EXPECT_EQ(100u, result0.frameId);
    EXPECT_EQ(5u, result0.streamId);
    EXPECT_EQ(stamp0, result0.stamp);
    EXPECT_EQ(ref0.get(), result0.frameRef.get());
    ASSERT_EQ(2u, result0.detections.size());
    ExpectDetection(result0.detections[0], 10.0f, 10.0f, 50.0f, 50.0f, 0.9f, 0);
    ExpectDetection(result0.detections[1], 100.0f, 100.0f, 150.0f, 150.0f, 0.7f, 1);

    const DetectResult& result1 = output.detections[1];
    EXPECT_EQ(200u, result1.frameId);
    EXPECT_EQ(6u, result1.streamId);
    EXPECT_EQ(stamp1, result1.stamp);
    EXPECT_EQ(ref1.get(), result1.frameRef.get());
    ASSERT_EQ(2u, result1.detections.size());
    ExpectDetection(result1.detections[0], 5.0f, 5.0f, 25.0f, 25.0f, 0.6f, 2);
    ExpectDetection(result1.detections[1], 30.0f, 30.0f, 60.0f, 60.0f, 0.4f, 2);

    input.hasRouteIds = true;
    output = Run(op, input);
    ASSERT_EQ(2u, output.detections.size());
    EXPECT_EQ(9u, output.detections[0].streamId);
    EXPECT_EQ(10u, output.detections[1].streamId);
    EXPECT_EQ(100u, output.detections[0].frameId);
    EXPECT_EQ(200u, output.detections[1].frameId);
}

TEST_F(PostprocessOpTest, Xyxy6Single2DThresholdAndTopKReuse) {
    PostprocessConfig config;
    config.scoreThreshold = 0.5f;
    config.maxDetections = 2;
    PostprocessOp op(config);
    EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(config));

    const std::vector<float> data = {
        0.0f,  0.0f,  10.0f, 10.0f, 0.9f, 0.0f, 20.0f, 20.0f, 30.0f, 30.0f, 0.8f, 0.0f,
        40.0f, 40.0f, 50.0f, 50.0f, 0.7f, 0.0f, 60.0f, 60.0f, 70.0f, 70.0f, 0.4f, 0.0f,
    };
    const GpuTensor tensor = MakeTensor(data, {4, 6});
    const PostprocessInput input = MakeSingleInput(tensor, 1, 11);

    PostprocessOutput output = Run(op, input);
    ASSERT_EQ(1u, output.detections.size());
    const std::vector<Detection>& detections0 = output.detections[0].detections;
    ASSERT_EQ(2u, detections0.size());
    ExpectDetection(detections0[0], 0.0f, 0.0f, 10.0f, 10.0f, 0.9f, 0);
    ExpectDetection(detections0[1], 20.0f, 20.0f, 30.0f, 30.0f, 0.8f, 0);

    PostprocessConfig highThreshold;
    highThreshold.scoreThreshold = 0.95f;
    ASSERT_EQ(ErrorCode::SUCCESS, op.Configure(highThreshold));
    output = Run(op, input);
    ASSERT_EQ(1u, output.detections.size());
    EXPECT_TRUE(output.detections[0].detections.empty());

    PostprocessConfig lowThreshold;
    lowThreshold.scoreThreshold = 0.25f;
    lowThreshold.maxDetections = 2;
    ASSERT_EQ(ErrorCode::SUCCESS, op.Configure(lowThreshold));
    output = Run(op, input);
    ASSERT_EQ(1u, output.detections.size());
    ASSERT_EQ(2u, output.detections[0].detections.size());
    EXPECT_FLOAT_EQ(0.9f, output.detections[0].detections[0].score);
    EXPECT_FLOAT_EQ(0.8f, output.detections[0].detections[1].score);
}

TEST_F(PostprocessOpTest, FromTensorUsesEffectiveStampAndFrameRef) {
    const std::vector<float> data = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.9f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.5f,
        1.0f,
    };
    GpuTensor tensor = MakeTensor(data, {2, 6});
    const FrameRef frameRef = std::make_shared<FrameRecord>();
    tensor.frameRef = frameRef;
    tensor.stamp = MakeStamp(12, 34, 560);
    tensor.frameId = 999;
    tensor.streamId = 998;

    const PostprocessInput input = PostprocessInput::FromTensor(tensor);
    ASSERT_EQ(1u, input.items.size());
    EXPECT_FALSE(input.hasRouteIds);
    EXPECT_EQ(34u, input.items[0].stamp.key.frameIndex);
    EXPECT_EQ(12u, input.items[0].stamp.key.sourceId);
    EXPECT_EQ(560, input.items[0].stamp.ptsUs);
    EXPECT_EQ(frameRef.get(), input.items[0].frameRef.get());

    PostprocessOp op;
    const PostprocessOutput output = Run(op, input);
    ASSERT_EQ(1u, output.detections.size());
    EXPECT_EQ(34u, output.detections[0].frameId);
    EXPECT_EQ(12u, output.detections[0].streamId);
    EXPECT_EQ(frameRef.get(), output.detections[0].frameRef.get());
}

TEST_F(PostprocessOpTest, YoloV8BatchDecodeAnd2D) {
    const std::vector<float> data = {
        // batch 0: cx, cy, w, h, class0 scores, class1 scores
        20.0f,
        40.0f,
        60.0f,
        20.0f,
        40.0f,
        60.0f,
        10.0f,
        10.0f,
        10.0f,
        10.0f,
        10.0f,
        10.0f,
        0.9f,
        0.2f,
        0.3f,
        0.1f,
        0.7f,
        0.8f,
        // batch 1
        10.0f,
        12.0f,
        100.0f,
        10.0f,
        14.0f,
        100.0f,
        4.0f,
        4.0f,
        4.0f,
        4.0f,
        4.0f,
        4.0f,
        0.6f,
        0.6f,
        0.4f,
        0.1f,
        0.65f,
        0.2f,
    };
    PostprocessConfig config;
    config.format = "yolov8";
    config.scoreThreshold = 0.25f;
    config.nmsIouThreshold = 0.45f;
    config.maxDetections = 100;
    config.nmsBackend = "cpu";
    PostprocessOp op(config);

    PostprocessInput input;
    input.tensor = MakeTensor(data, {2, 6, 3});
    input.items.push_back(MakeItem(MakeStamp(1, 10)));
    input.items.push_back(MakeItem(MakeStamp(2, 20)));
    PostprocessOutput output = Run(op, input);
    ASSERT_EQ(2u, output.detections.size());

    const std::vector<Detection>& batch0 = output.detections[0].detections;
    ASSERT_EQ(3u, batch0.size());
    ExpectDetection(batch0[0], 15.0f, 15.0f, 25.0f, 25.0f, 0.9f, 0);
    ExpectDetection(batch0[1], 55.0f, 55.0f, 65.0f, 65.0f, 0.8f, 1);
    ExpectDetection(batch0[2], 35.0f, 35.0f, 45.0f, 45.0f, 0.7f, 1);

    const std::vector<Detection>& batch1 = output.detections[1].detections;
    ASSERT_EQ(3u, batch1.size());
    ExpectDetection(batch1[0], 10.0f, 12.0f, 14.0f, 16.0f, 0.65f, 1);
    ExpectDetection(batch1[1], 8.0f, 8.0f, 12.0f, 12.0f, 0.6f, 0);
    ExpectDetection(batch1[2], 98.0f, 98.0f, 102.0f, 102.0f, 0.4f, 0);

    // The 2D form is one batch item with channels as the first dimension.
    std::vector<float> singleData(data.begin(), data.begin() + 18);
    const PostprocessInput singleInput = MakeSingleInput(MakeTensor(singleData, {6, 3}), 3, 30);
    output = Run(op, singleInput);
    ASSERT_EQ(1u, output.detections.size());
    ASSERT_EQ(3u, output.detections[0].detections.size());
    ExpectDetection(output.detections[0].detections[0], 15.0f, 15.0f, 25.0f, 25.0f, 0.9f, 0);
    ExpectDetection(output.detections[0].detections[1], 55.0f, 55.0f, 65.0f, 65.0f, 0.8f, 1);
    ExpectDetection(output.detections[0].detections[2], 35.0f, 35.0f, 45.0f, 45.0f, 0.7f, 1);
}

TEST_F(PostprocessOpTest, ApplyNmsAndComputeIouSemantics) {
    EXPECT_NEAR(0.5f, PostprocessOp::ComputeIoU(MakeBox(0, 0, 10, 10), MakeBox(0, 0, 5, 10)), 1e-6f);
    EXPECT_NEAR(0.25f, PostprocessOp::ComputeIoU(MakeBox(0, 0, 10, 10), MakeBox(0, 0, 20, 20)), 1e-6f);
    EXPECT_FLOAT_EQ(0.0f, PostprocessOp::ComputeIoU(MakeBox(0, 0, 10, 10), MakeBox(20, 20, 30, 30)));

    std::vector<Detection> raw;
    raw.push_back(MakeDetection(0, 0, 10, 10, 0.9f, 0));     // A
    raw.push_back(MakeDetection(0, 0, 10, 9, 0.8f, 0));      // B overlaps A (IoU 0.9)
    raw.push_back(MakeDetection(0, 0, 10, 10, 0.7f, 1));     // C overlaps A but other class
    raw.push_back(MakeDetection(0, 0, 10, 10, 0.6f, 1));     // D overlaps C
    raw.push_back(MakeDetection(20, 20, 30, 30, 0.5f, 2));   // E separate
    raw.push_back(MakeDetection(40, 40, 50, 50, 0.45f, 3));  // F separate

    std::vector<Detection> kept = PostprocessOp::ApplyNms(raw, 0.4f, 0.45f, 3);
    ASSERT_EQ(3u, kept.size());
    EXPECT_EQ(0, kept[0].classId);
    EXPECT_EQ(1, kept[1].classId);
    EXPECT_EQ(2, kept[2].classId);
    EXPECT_FLOAT_EQ(0.9f, kept[0].score);
    EXPECT_FLOAT_EQ(0.7f, kept[1].score);
    EXPECT_FLOAT_EQ(0.5f, kept[2].score);

    // At an IoU threshold of 0.95, B is no longer suppressed by A.
    kept = PostprocessOp::ApplyNms(raw, 0.4f, 0.95f, 10);
    ASSERT_EQ(5u, kept.size());
    EXPECT_EQ(0, kept[0].classId);
    EXPECT_EQ(0, kept[1].classId);
    EXPECT_EQ(1, kept[2].classId);
    EXPECT_EQ(2, kept[3].classId);
    EXPECT_EQ(3, kept[4].classId);
    EXPECT_FLOAT_EQ(0.8f, kept[1].score);

    // Score threshold is inclusive and filters before greedy NMS.
    kept = PostprocessOp::ApplyNms(raw, 0.7f, 0.45f, 10);
    ASSERT_EQ(2u, kept.size());
    EXPECT_FLOAT_EQ(0.9f, kept[0].score);
    EXPECT_FLOAT_EQ(0.7f, kept[1].score);

    std::vector<Detection> equalScore;
    equalScore.push_back(MakeDetection(100, 100, 110, 110, 0.5f, 4));
    kept = PostprocessOp::ApplyNms(equalScore, 0.5f, 0.45f, 1);
    ASSERT_EQ(1u, kept.size());
    EXPECT_EQ(4, kept[0].classId);

    // Stable ordering for equal scores: original order for different classes.
    std::vector<Detection> ties;
    ties.push_back(MakeDetection(0, 0, 10, 10, 0.8f, 5));
    ties.push_back(MakeDetection(20, 20, 30, 30, 0.8f, 6));
    kept = PostprocessOp::ApplyNms(ties, 0.25f, 0.45f, 10);
    ASSERT_EQ(2u, kept.size());
    EXPECT_EQ(5, kept[0].classId);
    EXPECT_EQ(6, kept[1].classId);

    EXPECT_TRUE(PostprocessOp::ApplyNms(raw, 0.4f, 0.45f, 0).empty());
}

TEST_F(PostprocessOpTest, CpuAndGpuNmsBackendParity) {
    const std::vector<float> data = {
        0.0f, 0.0f, 10.0f, 10.0f, 0.9f, 0.0f, 0.0f,  0.0f,  10.0f, 10.0f, 0.8f, 0.0f,
        0.0f, 0.0f, 10.0f, 10.0f, 0.7f, 1.0f, 0.0f,  0.0f,  5.0f,  5.0f,  0.9f, 0.0f,
        0.0f, 0.0f, 5.0f,  5.0f,  0.8f, 0.0f, 20.0f, 20.0f, 25.0f, 25.0f, 0.6f, 1.0f,
    };
    PostprocessConfig cpuConfig;
    cpuConfig.nmsBackend = "cpu";
    PostprocessConfig gpuConfig;
    gpuConfig.nmsBackend = "gpu";
    PostprocessOp cpuOp(cpuConfig);
    PostprocessOp gpuOp(gpuConfig);
    const GpuTensor tensor = MakeTensor(data, {2, 3, 6});
    PostprocessInput batchInput;
    batchInput.tensor = tensor;
    batchInput.items.push_back(MakeItem(MakeStamp(1, 10)));
    batchInput.items.push_back(MakeItem(MakeStamp(2, 20)));

    const PostprocessOutput cpuOut = Run(cpuOp, batchInput);
    const PostprocessOutput gpuOut = Run(gpuOp, batchInput);
    ASSERT_EQ(2u, cpuOut.detections.size());
    ASSERT_EQ(cpuOut.detections.size(), gpuOut.detections.size());
    for (std::size_t b = 0; b < cpuOut.detections.size(); ++b) {
        const std::vector<Detection>& cpu = cpuOut.detections[b].detections;
        const std::vector<Detection>& gpu = gpuOut.detections[b].detections;
        ASSERT_EQ(cpu.size(), gpu.size());
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            EXPECT_NEAR(cpu[i].box.x1, gpu[i].box.x1, 1e-5f);
            EXPECT_NEAR(cpu[i].box.y1, gpu[i].box.y1, 1e-5f);
            EXPECT_NEAR(cpu[i].box.x2, gpu[i].box.x2, 1e-5f);
            EXPECT_NEAR(cpu[i].box.y2, gpu[i].box.y2, 1e-5f);
            EXPECT_NEAR(cpu[i].score, gpu[i].score, 1e-5f);
            EXPECT_EQ(cpu[i].classId, gpu[i].classId);
        }
    }
    ASSERT_EQ(2u, cpuOut.detections[0].detections.size());
    ExpectDetection(cpuOut.detections[0].detections[0], 0, 0, 10, 10, 0.9f, 0);
    ExpectDetection(cpuOut.detections[0].detections[1], 0, 0, 10, 10, 0.7f, 1);
    ASSERT_EQ(2u, cpuOut.detections[1].detections.size());
    ExpectDetection(cpuOut.detections[1].detections[0], 0, 0, 5, 5, 0.9f, 0);
    ExpectDetection(cpuOut.detections[1].detections[1], 20, 20, 25, 25, 0.6f, 1);

    // The pinned-host tensor exercises the host decode path even with CUDA on.
    const GpuTensor hostTensor = MakeTensor(data, {2, 3, 6}, MemoryType::kPinnedHost);
    PostprocessInput hostInput = batchInput;
    hostInput.tensor = hostTensor;
    const PostprocessOutput hostOut = Run(gpuOp, hostInput);
    ASSERT_EQ(cpuOut.detections.size(), hostOut.detections.size());
    for (std::size_t b = 0; b < cpuOut.detections.size(); ++b) {
        ASSERT_EQ(cpuOut.detections[b].detections.size(), hostOut.detections[b].detections.size());
        for (std::size_t i = 0; i < cpuOut.detections[b].detections.size(); ++i) {
            EXPECT_FLOAT_EQ(cpuOut.detections[b].detections[i].score, hostOut.detections[b].detections[i].score);
            EXPECT_EQ(cpuOut.detections[b].detections[i].classId, hostOut.detections[b].detections[i].classId);
        }
    }

    // YOLOv8 GPU NMS path parity (including overlapping boxes of different classes).
    const std::vector<float> yoloData = {
        10.0f,
        10.0f,
        50.0f,
        10.0f,
        10.0f,
        50.0f,
        10.0f,
        10.0f,
        10.0f,
        10.0f,
        10.0f,
        10.0f,
        0.9f,
        0.4f,
        0.2f,
        0.1f,
        0.8f,
        0.3f,
    };
    PostprocessConfig yoloCpu = cpuConfig;
    yoloCpu.format = "yolov8";
    PostprocessConfig yoloGpu = gpuConfig;
    yoloGpu.format = "yolov8";
    PostprocessOp yoloCpuOp(yoloCpu);
    PostprocessOp yoloGpuOp(yoloGpu);
    PostprocessInput yoloInput = MakeSingleInput(MakeTensor(yoloData, {1, 6, 3}), 1, 10);
    const PostprocessOutput yoloCpuOut = Run(yoloCpuOp, yoloInput);
    const PostprocessOutput yoloGpuOut = Run(yoloGpuOp, yoloInput);
    ASSERT_EQ(1u, yoloCpuOut.detections.size());
    ASSERT_EQ(1u, yoloGpuOut.detections.size());
    const std::vector<Detection>& yc = yoloCpuOut.detections[0].detections;
    const std::vector<Detection>& yg = yoloGpuOut.detections[0].detections;
    ASSERT_EQ(yc.size(), yg.size());
    ASSERT_EQ(3u, yc.size());
    for (std::size_t i = 0; i < yc.size(); ++i) {
        EXPECT_NEAR(yc[i].box.x1, yg[i].box.x1, 1e-5f);
        EXPECT_NEAR(yc[i].box.y1, yg[i].box.y1, 1e-5f);
        EXPECT_NEAR(yc[i].box.x2, yg[i].box.x2, 1e-5f);
        EXPECT_NEAR(yc[i].box.y2, yg[i].box.y2, 1e-5f);
        EXPECT_NEAR(yc[i].score, yg[i].score, 1e-5f);
        EXPECT_EQ(yc[i].classId, yg[i].classId);
    }
    ExpectDetection(yc[0], 5, 5, 15, 15, 0.9f, 0);
    ExpectDetection(yc[1], 5, 5, 15, 15, 0.8f, 1);
    ExpectDetection(yc[2], 45, 45, 55, 55, 0.3f, 1);
}

TEST_F(PostprocessOpTest, YoloV8CandidateStrideIndependentOfInputChannels) {
    // C = 5 and A = 2 make the input batch stride (C * A = 10 floats) differ
    // from the compacted candidate batch stride (6 * A = 12 floats).
    const std::vector<float> data = {
        // batch 0, channel-major: cx[A], cy[A], w[A], h[A], score[A]
        10.0f,
        10.5f,
        10.0f,
        10.5f,
        4.0f,
        4.0f,
        4.0f,
        4.0f,
        0.9f,
        0.8f,
        // batch 1: the remaining values belong to batch 1, not batch 0.
        50.0f,
        100.0f,
        50.0f,
        100.0f,
        8.0f,
        4.0f,
        8.0f,
        4.0f,
        0.8f,
        0.1f,
    };
    PostprocessConfig cpuConfig;
    cpuConfig.format = "yolov8";
    cpuConfig.nmsBackend = "cpu";
    PostprocessConfig gpuConfig = cpuConfig;
    gpuConfig.nmsBackend = "gpu";
    PostprocessOp cpuOp(cpuConfig);
    PostprocessOp gpuOp(gpuConfig);

    PostprocessInput input;
    input.tensor = MakeTensor(data, {2, 5, 2});
    input.items.push_back(MakeItem(MakeStamp(1, 10)));
    input.items.push_back(MakeItem(MakeStamp(2, 20)));

    const PostprocessOutput cpuOut = Run(cpuOp, input);
    const PostprocessOutput gpuOut = Run(gpuOp, input);
    ASSERT_EQ(2u, cpuOut.detections.size());
    ASSERT_EQ(2u, gpuOut.detections.size());
    ASSERT_EQ(1u, cpuOut.detections[0].detections.size());
    ExpectDetection(cpuOut.detections[0].detections[0], 8, 8, 12, 12, 0.9f, 0);
    ExpectDetection(cpuOut.detections[1].detections[0], 46, 46, 54, 54, 0.8f, 0);
    ASSERT_EQ(cpuOut.detections[0].detections.size(), gpuOut.detections[0].detections.size());
    ASSERT_EQ(cpuOut.detections[1].detections.size(), gpuOut.detections[1].detections.size());
    ExpectDetection(gpuOut.detections[0].detections[0], 8, 8, 12, 12, 0.9f, 0);
    ExpectDetection(gpuOut.detections[1].detections[0], 46, 46, 54, 54, 0.8f, 0);
}

TEST_F(PostprocessOpTest, PoseGoldenB1And2D) {
    const PoseAnchorSpec a0 = MakeAnchor(20, 20, 10, 10, 0.9f, {15, 24}, {16, 25}, {0.9f, 0.8f});
    const PoseAnchorSpec a1 = MakeAnchor(60, 60, 20, 20, 0.8f, {55, 65}, {56, 66}, {0.7f, 0.6f});
    const PoseAnchorSpec a2 = MakeAnchor(20, 20, 10, 10, 0.7f, {16, 25}, {17, 26}, {0.5f, 0.4f});
    const std::vector<float> data = BuildPoseData({{a0, a1, a2}}, 2, 3);

    PostprocessConfig config;
    config.kind = PostprocessKind::kPose;
    PostprocessOp op(config);
    const FrameRef ref = std::make_shared<FrameRecord>();
    const FrameStamp stamp = MakeStamp(7, 42, 99);
    PostprocessInput input = MakeSingleInput(MakeTensor(data, {1, 11, 3}), 7, 42, false, 0, ref);
    input.items[0].stamp = stamp;

    PostprocessOutput output = Run(op, input);
    ASSERT_EQ(PostprocessKind::kPose, output.kind);
    ASSERT_EQ(1u, output.poses.size());
    const PoseResult& result = output.poses[0];
    EXPECT_EQ(42u, result.frameId);
    EXPECT_EQ(7u, result.streamId);
    EXPECT_EQ(stamp, result.stamp);
    EXPECT_EQ(ref.get(), result.frameRef.get());
    ASSERT_EQ(2u, result.poses.size());
    ExpectPose(result.poses[0], 15, 15, 25, 25, 0.9f, {MakeKeypoint(15, 16, 0.9f), MakeKeypoint(24, 25, 0.8f)});
    ExpectPose(result.poses[1], 50, 50, 70, 70, 0.8f, {MakeKeypoint(55, 56, 0.7f), MakeKeypoint(65, 66, 0.6f)});

    // 2D [C, A] is a single item.
    const PostprocessInput input2D = MakeSingleInput(MakeTensor(data, {11, 3}), 7, 42);
    output = Run(op, input2D);
    ASSERT_EQ(1u, output.poses.size());
    ASSERT_EQ(2u, output.poses[0].poses.size());
    ExpectPose(
        output.poses[0].poses[0], 15, 15, 25, 25, 0.9f, {MakeKeypoint(15, 16, 0.9f), MakeKeypoint(24, 25, 0.8f)});
    ExpectPose(
        output.poses[0].poses[1], 50, 50, 70, 70, 0.8f, {MakeKeypoint(55, 56, 0.7f), MakeKeypoint(65, 66, 0.6f)});

    PostprocessConfig topOne;
    topOne.kind = PostprocessKind::kPose;
    topOne.maxDetections = 1;
    ASSERT_EQ(ErrorCode::SUCCESS, op.Configure(topOne));
    output = Run(op, input);
    ASSERT_EQ(1u, output.poses.size());
    ASSERT_EQ(1u, output.poses[0].poses.size());
    EXPECT_FLOAT_EQ(0.9f, output.poses[0].poses[0].score);
}

TEST_F(PostprocessOpTest, PoseDynamicBatchAndRouteIds) {
    const PoseAnchorSpec a0 = MakeAnchor(20, 20, 10, 10, 0.9f, {15, 24}, {16, 25}, {0.9f, 0.8f});
    const PoseAnchorSpec a1 = MakeAnchor(60, 60, 20, 20, 0.8f, {55, 65}, {56, 66}, {0.7f, 0.6f});
    const PoseAnchorSpec a2 = MakeAnchor(20, 20, 10, 10, 0.7f, {16, 25}, {17, 26}, {0.5f, 0.4f});
    const PoseAnchorSpec b0 = MakeAnchor(10, 10, 4, 4, 0.6f, {9, 11}, {9, 11}, {0.6f, 0.5f});
    const PoseAnchorSpec b1 = MakeAnchor(10, 10, 4, 4, 0.3f, {8, 12}, {8, 12}, {0.2f, 0.2f});
    const PoseAnchorSpec b2 = MakeAnchor(80, 80, 10, 10, 0.5f, {78, 82}, {79, 81}, {0.4f, 0.3f});
    const std::vector<float> data = BuildPoseData({{a0, a1, a2}, {b0, b1, b2}}, 2, 3);

    PostprocessConfig config;
    config.kind = PostprocessKind::kPose;
    PostprocessOp op(config);
    const FrameRef ref0 = std::make_shared<FrameRecord>();
    const FrameRef ref1 = std::make_shared<FrameRecord>();
    PostprocessInput input;
    input.tensor = MakeTensor(data, {2, 11, 3});
    input.items.push_back(MakeItem(MakeStamp(10, 100), ref0, 3));
    input.items.push_back(MakeItem(MakeStamp(11, 101), ref1, 4));
    input.hasRouteIds = true;

    const PostprocessOutput output = Run(op, input);
    ASSERT_EQ(2u, output.poses.size());
    EXPECT_EQ(3u, output.poses[0].streamId);
    EXPECT_EQ(100u, output.poses[0].frameId);
    EXPECT_EQ(ref0.get(), output.poses[0].frameRef.get());
    ASSERT_EQ(2u, output.poses[0].poses.size());
    ExpectPose(
        output.poses[0].poses[0], 15, 15, 25, 25, 0.9f, {MakeKeypoint(15, 16, 0.9f), MakeKeypoint(24, 25, 0.8f)});
    ExpectPose(
        output.poses[0].poses[1], 50, 50, 70, 70, 0.8f, {MakeKeypoint(55, 56, 0.7f), MakeKeypoint(65, 66, 0.6f)});

    EXPECT_EQ(4u, output.poses[1].streamId);
    EXPECT_EQ(101u, output.poses[1].frameId);
    EXPECT_EQ(ref1.get(), output.poses[1].frameRef.get());
    ASSERT_EQ(2u, output.poses[1].poses.size());
    ExpectPose(output.poses[1].poses[0], 8, 8, 12, 12, 0.6f, {MakeKeypoint(9, 9, 0.6f), MakeKeypoint(11, 11, 0.5f)});
    ExpectPose(
        output.poses[1].poses[1], 75, 75, 85, 85, 0.5f, {MakeKeypoint(78, 79, 0.4f), MakeKeypoint(82, 81, 0.3f)});

    // Batch size must match items count for 3D pose tensors.
    PostprocessInput badInput = input;
    badInput.items.pop_back();
    EXPECT_THROW(op.Submit(badInput, *m_stream, *m_pool), std::runtime_error);

    // A 2D pose tensor accepts exactly one item.
    PostprocessInput bad2D = MakeSingleInput(MakeTensor(data, {11, 3}), 1, 1);
    bad2D.items.push_back(MakeItem(MakeStamp(2, 2)));
    EXPECT_THROW(op.Submit(bad2D, *m_stream, *m_pool), std::runtime_error);
}

TEST_F(PostprocessOpTest, Classification2DAnd3D) {
    const std::vector<float> data = {
        -1.0f,
        3.5f,
        2.0f,
        0.2f,
        -0.4f,
        0.9f,
    };
    PostprocessConfig config;
    config.kind = PostprocessKind::kClassification;
    // Classification must ignore every detection/pose tuning field, including
    // values that would be invalid for those kinds.
    config.format = "invalid-format";
    config.nmsBackend = "invalid-backend";
    config.scoreThreshold = std::numeric_limits<float>::quiet_NaN();
    config.nmsIouThreshold = std::numeric_limits<float>::infinity();
    config.maxDetections = 0;
    PostprocessOp op(config);

    PostprocessInput input;
    input.tensor = MakeTensor(data, {2, 3});
    input.items.push_back(MakeItem(MakeStamp(21, 301)));
    input.items.push_back(MakeItem(MakeStamp(22, 302)));
    PostprocessOutput output = Run(op, input);
    ASSERT_EQ(PostprocessKind::kClassification, output.kind);
    ASSERT_EQ(2u, output.classifications.size());
    EXPECT_TRUE(output.detections.empty());
    EXPECT_TRUE(output.poses.empty());

    const ClassifyResult& first = output.classifications[0];
    EXPECT_EQ(1, first.classId);
    EXPECT_FLOAT_EQ(3.5f, first.score);
    EXPECT_EQ(301u, first.frameId);
    EXPECT_EQ(21u, first.streamId);
    ASSERT_EQ(3u, first.scores.size());
    EXPECT_FLOAT_EQ(-1.0f, first.scores[0]);
    EXPECT_FLOAT_EQ(3.5f, first.scores[1]);
    EXPECT_FLOAT_EQ(2.0f, first.scores[2]);
    EXPECT_FLOAT_EQ(4.5f, first.scores[0] + first.scores[1] + first.scores[2]);

    const ClassifyResult& second = output.classifications[1];
    EXPECT_EQ(2, second.classId);
    EXPECT_FLOAT_EQ(0.9f, second.score);
    EXPECT_EQ(302u, second.frameId);
    EXPECT_EQ(22u, second.streamId);
    ASSERT_EQ(3u, second.scores.size());
    EXPECT_FLOAT_EQ(0.2f, second.scores[0]);
    EXPECT_FLOAT_EQ(-0.4f, second.scores[1]);
    EXPECT_FLOAT_EQ(0.9f, second.scores[2]);

    // [B, C, 1] layout.
    PostprocessInput inputC1 = input;
    inputC1.tensor = MakeTensor(data, {2, 3, 1});
    output = Run(op, inputC1);
    ASSERT_EQ(2u, output.classifications.size());
    EXPECT_EQ(1, output.classifications[0].classId);
    EXPECT_FLOAT_EQ(3.5f, output.classifications[0].score);
    EXPECT_EQ(2, output.classifications[1].classId);
    EXPECT_FLOAT_EQ(0.9f, output.classifications[1].score);

    // [B, 1, C] layout with different raw scores.
    const std::vector<float> dataB1C = {
        0.1f,
        0.9f,
        0.2f,
        2.0f,
        0.5f,
        1.5f,
    };
    PostprocessInput input1C = input;
    input1C.tensor = MakeTensor(dataB1C, {2, 1, 3});
    output = Run(op, input1C);
    ASSERT_EQ(2u, output.classifications.size());
    EXPECT_EQ(1, output.classifications[0].classId);
    EXPECT_FLOAT_EQ(0.9f, output.classifications[0].score);
    ASSERT_EQ(3u, output.classifications[1].scores.size());
    EXPECT_FLOAT_EQ(2.0f, output.classifications[1].scores[0]);
    EXPECT_EQ(0, output.classifications[1].classId);
    EXPECT_FLOAT_EQ(2.0f, output.classifications[1].score);

    // Invalid classification shapes.
    PostprocessInput bad = input;
    bad.tensor = MakeTensor(std::vector<float>(8, 0.5f), {2, 2, 2});
    EXPECT_THROW(op.Submit(bad, *m_stream, *m_pool), std::runtime_error);
    bad.tensor = MakeTensor(std::vector<float>(3, 0.5f), {3});
    bad.items.clear();
    bad.items.push_back(MakeItem(MakeStamp(1, 1)));
    EXPECT_THROW(op.Submit(bad, *m_stream, *m_pool), std::runtime_error);
    bad.tensor = MakeTensor(std::vector<float>(3, 0.5f), {1, 3});
    bad.items.push_back(MakeItem(MakeStamp(2, 2)));
    EXPECT_THROW(op.Submit(bad, *m_stream, *m_pool), std::runtime_error);
    bad.tensor = MakeTensor(std::vector<float>(3, 0.5f), {1, 3});
    bad.items.clear();
    bad.items.push_back(MakeItem(MakeStamp(1, 1)));
    bad.tensor.dtype = DataType::kFloat16;
    EXPECT_THROW(op.Submit(bad, *m_stream, *m_pool), std::runtime_error);
}

TEST_F(PostprocessOpTest, ConfigureValidationAndAtomicity) {
    PostprocessOp op;
    const PostprocessConfig base = op.GetConfig();

    {
        PostprocessConfig bad = base;
        bad.kind = static_cast<PostprocessKind>(99);
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }
    {
        PostprocessConfig bad = base;
        bad.format = "yolo";
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }
    {
        PostprocessConfig bad = base;
        bad.nmsBackend = "tensorrt";
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }
    {
        PostprocessConfig bad = base;
        bad.scoreThreshold = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }
    {
        PostprocessConfig bad = base;
        bad.nmsIouThreshold = std::numeric_limits<float>::infinity();
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }
    {
        PostprocessConfig bad = base;
        bad.maxDetections = 0;
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }
    {
        PostprocessConfig bad = base;
        bad.kind = PostprocessKind::kPose;
        bad.scoreThreshold = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }
    {
        PostprocessConfig bad = base;
        bad.kind = PostprocessKind::kPose;
        bad.maxDetections = 0;
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(bad));
    }

    EXPECT_FLOAT_EQ(base.scoreThreshold, op.GetConfig().scoreThreshold);
    EXPECT_FLOAT_EQ(base.nmsIouThreshold, op.GetConfig().nmsIouThreshold);
    EXPECT_EQ(base.maxDetections, op.GetConfig().maxDetections);
    EXPECT_EQ(base.format, op.GetConfig().format);
    EXPECT_EQ(base.nmsBackend, op.GetConfig().nmsBackend);
    EXPECT_EQ(base.kind, op.GetConfig().kind);

    // Finite thresholds outside [0, 1] were accepted by the legacy module and
    // must remain accepted (only non-finite values are rejected).
    {
        PostprocessConfig legacy = base;
        legacy.scoreThreshold = -0.01f;
        legacy.nmsIouThreshold = 1.1f;
        EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(legacy));
        EXPECT_FLOAT_EQ(-0.01f, op.GetConfig().scoreThreshold);
        EXPECT_FLOAT_EQ(1.1f, op.GetConfig().nmsIouThreshold);
        EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(base));
    }

    // Pose ignores detection-only fields (format and NMS backend) but still
    // validates its thresholds and maxDetections.
    {
        PostprocessConfig pose = base;
        pose.kind = PostprocessKind::kPose;
        pose.format = "bad";
        pose.nmsBackend = "bad";
        EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(pose));
        EXPECT_EQ(PostprocessKind::kPose, op.GetConfig().kind);
        EXPECT_EQ("bad", op.GetConfig().format);
        EXPECT_EQ("bad", op.GetConfig().nmsBackend);
        EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(base));
    }

    // Classification ignores all tuning fields, including invalid ones.
    {
        PostprocessConfig classification = base;
        classification.kind = PostprocessKind::kClassification;
        classification.format = "bad";
        classification.nmsBackend = "bad";
        classification.scoreThreshold = std::numeric_limits<float>::quiet_NaN();
        classification.nmsIouThreshold = std::numeric_limits<float>::infinity();
        classification.maxDetections = 0;
        EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(classification));
        EXPECT_EQ(PostprocessKind::kClassification, op.GetConfig().kind);
        EXPECT_EQ("bad", op.GetConfig().format);
        EXPECT_EQ("bad", op.GetConfig().nmsBackend);
        EXPECT_EQ(0u, op.GetConfig().maxDetections);
        EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(base));
    }

    PostprocessConfig boundary = base;
    boundary.scoreThreshold = 0.0f;
    boundary.nmsIouThreshold = 1.0f;
    boundary.maxDetections = 1;
    EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(boundary));
    EXPECT_FLOAT_EQ(0.0f, op.GetConfig().scoreThreshold);
    EXPECT_FLOAT_EQ(1.0f, op.GetConfig().nmsIouThreshold);
    EXPECT_EQ(1u, op.GetConfig().maxDetections);

    PostprocessConfig invalidCtor = base;
    invalidCtor.scoreThreshold = std::numeric_limits<float>::quiet_NaN();
    PostprocessOp fallback(invalidCtor);
    EXPECT_FLOAT_EQ(PostprocessConfig().scoreThreshold, fallback.GetConfig().scoreThreshold);
    EXPECT_EQ(PostprocessConfig().format, fallback.GetConfig().format);
}

TEST_F(PostprocessOpTest, AsyncTryCompletePendingReadyErrorAndCaching) {
    PostprocessConfig config;
    config.scoreThreshold = 0.25f;
    config.maxDetections = 10;
    PostprocessOp op(config);
    const std::vector<float> data = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.9f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.6f,
        1.0f,
    };
    const GpuTensor tensor = MakeTensor(data, {2, 6});
    PostprocessInput input = MakeSingleInput(tensor, 3, 9);
    const std::shared_ptr<PostprocessJob> job = op.Submit(input, *m_stream, *m_pool);
    ASSERT_NE(nullptr, job);
    EXPECT_EQ(PostprocessKind::kDetection, job->Kind());
    EXPECT_EQ(1u, job->ItemCount());
    EXPECT_FALSE(job->IsCompleted());
    std::shared_ptr<GpuEvent> readyEvent = job->ReadyEvent();
    ASSERT_NE(nullptr, readyEvent);

    readyEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);
    EXPECT_EQ(GpuEventStatus::kPending, job->Status());
    EXPECT_FALSE(job->IsCompleted());
    PostprocessOutput pendingOutput;
    EXPECT_FALSE(op.TryComplete(*job, pendingOutput));
    EXPECT_FALSE(job->IsCompleted());
    EXPECT_TRUE(pendingOutput.detections.empty());

    readyEvent->SetTestStatusOverride(false);
    PostprocessOutput output = op.WaitAndComplete(*job);
    EXPECT_TRUE(job->IsCompleted());
    EXPECT_EQ(GpuEventStatus::kReady, job->Status());
    ASSERT_EQ(1u, output.detections.size());
    ASSERT_EQ(2u, output.detections[0].detections.size());
    ExpectDetection(output.detections[0].detections[0], 0, 0, 10, 10, 0.9f, 0);
    ExpectDetection(output.detections[0].detections[1], 20, 20, 30, 30, 0.6f, 1);

    PostprocessOutput cached;
    EXPECT_TRUE(op.TryComplete(*job, cached));
    ASSERT_EQ(1u, cached.detections.size());
    ASSERT_EQ(2u, cached.detections[0].detections.size());
    EXPECT_FLOAT_EQ(output.detections[0].detections[0].score, cached.detections[0].detections[0].score);
    EXPECT_EQ(output.detections[0].detections[1].classId, cached.detections[0].detections[1].classId);

    PostprocessOutput repeated = op.WaitAndComplete(*job);
    ASSERT_EQ(1u, repeated.detections.size());
    ASSERT_EQ(2u, repeated.detections[0].detections.size());
    EXPECT_FLOAT_EQ(0.6f, repeated.detections[0].detections[1].score);

    // An event error is surfaced by TryComplete and WaitAndComplete.
    const std::shared_ptr<PostprocessJob> errorJob = op.Submit(input, *m_stream, *m_pool);
    ASSERT_NE(nullptr, errorJob);
    errorJob->ReadyEvent()->SetTestStatusOverride(true, GpuEventStatus::kError);
    EXPECT_EQ(GpuEventStatus::kError, errorJob->Status());
    PostprocessOutput errorOutput;
    EXPECT_THROW(op.TryComplete(*errorJob, errorOutput), std::runtime_error);
    EXPECT_THROW(op.WaitAndComplete(*errorJob), std::runtime_error);
    EXPECT_FALSE(errorJob->IsCompleted());

    errorJob->ReadyEvent()->SetTestStatusOverride(false);
    output = op.WaitAndComplete(*errorJob);
    ASSERT_EQ(1u, output.detections.size());
    ASSERT_EQ(2u, output.detections[0].detections.size());
}

TEST_F(PostprocessOpTest, GpuBufferRemoveCompletionEventRequiresExactReadyEvent) {
    const std::shared_ptr<GpuBuffer> buffer = GpuBuffer::Allocate(64, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, buffer);
    const std::shared_ptr<GpuEvent> pending = GpuEvent::Create(0);
    const std::shared_ptr<GpuEvent> ready = GpuEvent::Create(0);
    const std::shared_ptr<GpuEvent> otherReady = GpuEvent::Create(0);
    const std::shared_ptr<GpuEvent> errored = GpuEvent::Create(0);
    ASSERT_NE(nullptr, pending);
    ASSERT_NE(nullptr, ready);
    ASSERT_NE(nullptr, otherReady);
    ASSERT_NE(nullptr, errored);
    pending->SetTestStatusOverride(true, GpuEventStatus::kPending);
    ready->SetTestStatusOverride(true, GpuEventStatus::kReady);
    otherReady->SetTestStatusOverride(true, GpuEventStatus::kReady);
    errored->SetTestStatusOverride(true, GpuEventStatus::kError);
    buffer->AttachCompletionEvent(pending);
    buffer->AttachCompletionEvent(ready);
    buffer->AttachCompletionEvent(ready);
    buffer->AttachCompletionEvent(errored);
    ASSERT_EQ(3u, buffer->CompletionEventCount());

    // Exact pointer match: another ready event is not removed.
    EXPECT_FALSE(buffer->RemoveCompletionEvent(otherReady));
    // Pending and errored events must remain attached.
    EXPECT_FALSE(buffer->RemoveCompletionEvent(pending));
    EXPECT_FALSE(buffer->RemoveCompletionEvent(errored));
    EXPECT_EQ(3u, buffer->CompletionEventCount());

    EXPECT_TRUE(buffer->RemoveCompletionEvent(ready));
    EXPECT_EQ(2u, buffer->CompletionEventCount());
    EXPECT_FALSE(buffer->RemoveCompletionEvent(ready));  // already gone
    EXPECT_EQ(2u, buffer->CompletionEventCount());
    EXPECT_FALSE(buffer->RemoveCompletionEvent(std::shared_ptr<GpuEvent>()));

    // Once ready, a previously pending event can be removed.
    pending->SetTestStatusOverride(true, GpuEventStatus::kReady);
    EXPECT_TRUE(buffer->RemoveCompletionEvent(pending));
    EXPECT_EQ(1u, buffer->CompletionEventCount());
    errored->SetTestStatusOverride(true, GpuEventStatus::kReady);
    EXPECT_TRUE(buffer->RemoveCompletionEvent(errored));
    EXPECT_EQ(0u, buffer->CompletionEventCount());
}

TEST_F(PostprocessOpTest, CompletedJobsReleaseInputCompletionEvents) {
    PostprocessConfig config;
    config.scoreThreshold = 0.25f;
    config.maxDetections = 10;
    PostprocessOp op(config);
    const std::vector<float> data = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.9f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.6f,
        1.0f,
    };
    PostprocessInput input = MakeSingleInput(MakeTensor(data, {2, 6}), 7, 70);
    ASSERT_NE(nullptr, input.tensor.buffer);
    EXPECT_EQ(0u, input.tensor.buffer->CompletionEventCount());

    // Overlapping jobs sharing one input buffer must each detach only their
    // own completion event.
    const std::shared_ptr<PostprocessJob> first = op.Submit(input, *m_stream, *m_pool);
    ASSERT_NE(nullptr, first);
    const std::shared_ptr<PostprocessJob> second = op.Submit(input, *m_stream, *m_pool);
    ASSERT_NE(nullptr, second);
    EXPECT_EQ(2u, input.tensor.buffer->CompletionEventCount());

    PostprocessOutput output = op.WaitAndComplete(*first);
    ASSERT_EQ(1u, output.detections.size());
    ASSERT_EQ(2u, output.detections[0].detections.size());
    EXPECT_EQ(1u, input.tensor.buffer->CompletionEventCount());

    output = op.WaitAndComplete(*second);
    ASSERT_EQ(1u, output.detections.size());
    ASSERT_EQ(2u, output.detections[0].detections.size());
    EXPECT_EQ(0u, input.tensor.buffer->CompletionEventCount());

    // Repeated polling of an already completed job takes the cached fast path
    // and must not leave or recreate an event on the input buffer.
    for (int i = 0; i < 4; ++i) {
        PostprocessOutput cached;
        EXPECT_TRUE(op.TryComplete(*first, cached));
        EXPECT_TRUE(op.TryComplete(*second, cached));
        EXPECT_EQ(0u, input.tensor.buffer->CompletionEventCount());
    }

    // A long-lived input reused for every inference keeps event retention
    // bounded: one event while a job is in flight, none once it is reaped.
    for (int i = 0; i < 128; ++i) {
        const std::shared_ptr<PostprocessJob> job = op.Submit(input, *m_stream, *m_pool);
        ASSERT_NE(nullptr, job);
        ASSERT_EQ(1u, input.tensor.buffer->CompletionEventCount());
        const PostprocessOutput current = op.WaitAndComplete(*job);
        ASSERT_EQ(1u, current.detections.size());
        ASSERT_EQ(2u, current.detections[0].detections.size());
        ASSERT_EQ(0u, input.tensor.buffer->CompletionEventCount());

        PostprocessOutput cached;
        ASSERT_TRUE(op.TryComplete(*job, cached));
        ASSERT_EQ(1u, cached.detections.size());
        ASSERT_EQ(0u, input.tensor.buffer->CompletionEventCount());
    }
}

TEST_F(PostprocessOpTest, PendingAndAbandonedJobsKeepInputCompletionEvent) {
    PostprocessConfig config;
    config.scoreThreshold = 0.25f;
    config.maxDetections = 10;
    PostprocessOp op(config);
    const std::vector<float> data = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.9f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.6f,
        1.0f,
    };
    PostprocessInput input = MakeSingleInput(MakeTensor(data, {2, 6}), 8, 80);
    std::shared_ptr<GpuBuffer> inputBuffer = input.tensor.buffer;
    ASSERT_NE(nullptr, inputBuffer);
    std::shared_ptr<PostprocessJob> job = op.Submit(input, *m_stream, *m_pool);
    ASSERT_NE(nullptr, job);
    const std::shared_ptr<GpuEvent> readyEvent = job->ReadyEvent();
    ASSERT_NE(nullptr, readyEvent);
    EXPECT_EQ(1u, inputBuffer->CompletionEventCount());

    // Simulate an unfinished GPU job. Pending polling and abandoning the job
    // must leave the completion event attached to protect the input buffer.
    ASSERT_TRUE(m_stream->Synchronize());
    readyEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);
    PostprocessOutput pendingOutput;
    EXPECT_FALSE(op.TryComplete(*job, pendingOutput));
    EXPECT_EQ(1u, inputBuffer->CompletionEventCount());
    job.reset();
    EXPECT_EQ(1u, inputBuffer->CompletionEventCount());
    EXPECT_EQ(GpuEventStatus::kPending, readyEvent->QueryStatus());

    // No job remains to reap an abandoned event, so it stays attached even
    // after completion until the input buffer itself is released.
    readyEvent->SetTestStatusOverride(false);
    EXPECT_EQ(GpuEventStatus::kReady, readyEvent->QueryStatus());
    EXPECT_EQ(1u, inputBuffer->CompletionEventCount());
    input.tensor.buffer.reset();
    input.tensor.shape.clear();
    input.items.clear();

    // The final reference is released here; GpuBuffer sees the ready event and
    // safely invokes its raw deleter without waiting.
    inputBuffer.reset();
}

TEST_F(PostprocessOpTest, JobRetainsInputAndScratchAcrossOperatorAndPoolDestruction) {
    PostprocessConfig config;
    config.nmsBackend = "gpu";
    config.maxDetections = 10;
    const std::vector<float> data = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.9f,
        0.0f,
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.8f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.5f,
        1.0f,
    };
    const FrameRef ref = std::make_shared<FrameRecord>();
    const std::shared_ptr<GpuStream> stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);
    std::shared_ptr<PostprocessJob> job;
    {
        GpuMemoryPool localPool(0);
        PostprocessInput input;
        input.tensor = MakeTensor(data, {1, 3, 6});
        input.items.push_back(MakeItem(MakeStamp(4, 40), ref));
        {
            PostprocessOp op(config);
            job = op.Submit(input, *stream, localPool);
        }
        // Drop the caller's input references before the job completes.
        input.tensor.buffer.reset();
        input.tensor.shape.clear();
        input.items.clear();
    }  // localPool is destroyed while the job still owns every scratch buffer.

    PostprocessOp waiter(config);
    const PostprocessOutput output = waiter.WaitAndComplete(*job);
    ASSERT_EQ(1u, output.detections.size());
    ASSERT_EQ(2u, output.detections[0].detections.size());
    ExpectDetection(output.detections[0].detections[0], 0, 0, 10, 10, 0.9f, 0);
    ExpectDetection(output.detections[0].detections[1], 20, 20, 30, 30, 0.5f, 1);
    EXPECT_EQ(ref.get(), output.detections[0].frameRef.get());
    job.reset();
}

TEST_F(PostprocessOpTest, AbandonedPendingJobKeepsPoolBuffersUntilCompletion) {
    PostprocessConfig config;
    config.nmsBackend = "gpu";
    config.maxDetections = 10;
    const std::vector<float> data = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.9f,
        0.0f,
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.8f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.5f,
        1.0f,
    };

    // Local pool so retirement/reuse statistics are isolated to this test.
    GpuMemoryPool pool(0);
    std::shared_ptr<GpuBuffer> backing = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, backing);
    ASSERT_TRUE(backing->CopyFromHost(data.data(), data.size() * sizeof(float)));

    std::vector<std::shared_ptr<GpuEvent>> inputEvents;
    std::shared_ptr<PostprocessJob> job;
    std::shared_ptr<GpuEvent> readyEvent;
    std::shared_ptr<GpuBuffer> externalInput;
    {
        PostprocessInput input;
        // Wrap a real device allocation with a completion-aware deleter. The
        // deleter is invoked when the job's input reference is finally dropped,
        // and records the events that were attached to the input buffer.
        input.tensor.buffer =
            GpuBuffer::WrapExternal(backing->Data(),
                                    data.size() * sizeof(float),
                                    0,
                                    MemoryType::kDevice,
                                    [backing, &inputEvents](void*, std::vector<std::shared_ptr<GpuEvent>>&& events) {
                                        inputEvents = std::move(events);
                                    });
        ASSERT_NE(nullptr, input.tensor.buffer);
        externalInput = input.tensor.buffer;
        input.tensor.shape.push_back(1);
        input.tensor.shape.push_back(static_cast<std::int64_t>(data.size() / 6));
        input.tensor.shape.push_back(6);
        input.tensor.dtype = DataType::kFloat32;
        input.items.push_back(MakeItem(MakeStamp(5, 50)));
        {
            PostprocessOp op(config);
            job = op.Submit(input, *m_stream, pool);
        }
        ASSERT_NE(nullptr, job);
        readyEvent = job->ReadyEvent();
        ASSERT_NE(nullptr, readyEvent);
        EXPECT_GE(externalInput->CompletionEventCount(), 1u);

        // Let the real GPU work finish, then behave as if the completion event
        // were still pending. Any pool recycle before it is ready is therefore
        // observable as premature reuse.
        ASSERT_TRUE(m_stream->Synchronize());
        readyEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);
    }
    externalInput.reset();

    const GpuMemoryPoolStats beforeAbandon = pool.GetStats();
    ASSERT_GT(beforeAbandon.inUseBuffers, 0u);

    // Abandon the pending job: both operator and caller input are already gone,
    // so only pool scratch buffers remain in use. Their completion event is
    // still pending, so they must move to the retiring queue, not the cache.
    job.reset();
    ASSERT_EQ(1u, inputEvents.size());
    EXPECT_EQ(GpuEventStatus::kPending, inputEvents[0]->QueryStatus());
    const GpuMemoryPoolStats abandoned = pool.GetStats();
    EXPECT_EQ(0u, abandoned.inUseBuffers);
    EXPECT_EQ(beforeAbandon.inUseBuffers, abandoned.retiringBuffers);
    EXPECT_EQ(0u, abandoned.cachedBuffers);
    EXPECT_EQ(0u, abandoned.recycledTotal);

    // Acquiring a same-sized device buffer must not recycle any abandoned
    // scratch memory while the completion event is pending.
    const std::size_t probeBytes = data.size() * sizeof(float);
    std::shared_ptr<GpuBuffer> probe = pool.Acquire(probeBytes, MemoryType::kDevice);
    ASSERT_NE(nullptr, probe);
    const GpuMemoryPoolStats pending = pool.GetStats();
    EXPECT_EQ(beforeAbandon.hitsTotal, pending.hitsTotal);
    EXPECT_EQ(beforeAbandon.allocationsTotal + 1, pending.allocationsTotal);
    EXPECT_EQ(abandoned.retiringBuffers, pending.retiringBuffers);
    EXPECT_EQ(0u, pending.cachedBuffers);

    // Once the event is ready, the next pool operation reaps the retired
    // buffers and they become available for reuse.
    probe.reset();
    readyEvent->SetTestStatusOverride(false);
    std::shared_ptr<GpuBuffer> recycled = pool.Acquire(probeBytes, MemoryType::kDevice);
    ASSERT_NE(nullptr, recycled);
    const GpuMemoryPoolStats reaped = pool.GetStats();
    EXPECT_EQ(0u, reaped.retiringBuffers);
    EXPECT_GT(reaped.recycledTotal, beforeAbandon.recycledTotal);
    EXPECT_GT(reaped.hitsTotal, pending.hitsTotal);

    recycled.reset();
    inputEvents.clear();
    externalInput.reset();
    backing.reset();
}

TEST_F(PostprocessOpTest, MultipleJobsInFlightAreIndependent) {
    PostprocessConfig config;
    config.scoreThreshold = 0.25f;
    config.maxDetections = 10;
    PostprocessOp op(config);
    const std::vector<float> data1 = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.95f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.5f,
        1.0f,
    };
    const std::vector<float> data2 = {
        0.0f,
        0.0f,
        5.0f,
        5.0f,
        0.4f,
        2.0f,
        10.0f,
        10.0f,
        20.0f,
        20.0f,
        0.3f,
        3.0f,
    };
    const PostprocessInput input1 = MakeSingleInput(MakeTensor(data1, {2, 6}), 1, 100);
    PostprocessInput input2;
    input2.tensor = MakeTensor(data2, {2, 1, 6});
    input2.items.push_back(MakeItem(MakeStamp(2, 200)));
    input2.items.push_back(MakeItem(MakeStamp(3, 300)));

    const std::shared_ptr<PostprocessJob> job1 = op.Submit(input1, *m_stream, *m_pool);
    const std::shared_ptr<PostprocessJob> job2 = op.Submit(input2, *m_stream, *m_pool);
    ASSERT_NE(nullptr, job1);
    ASSERT_NE(nullptr, job2);
    EXPECT_EQ(1u, job1->ItemCount());
    EXPECT_EQ(2u, job2->ItemCount());

    job1->ReadyEvent()->SetTestStatusOverride(true, GpuEventStatus::kPending);
    const PostprocessOutput output2 = op.WaitAndComplete(*job2);
    ASSERT_EQ(2u, output2.detections.size());
    ASSERT_EQ(1u, output2.detections[0].detections.size());
    ASSERT_EQ(1u, output2.detections[1].detections.size());
    EXPECT_FLOAT_EQ(0.4f, output2.detections[0].detections[0].score);
    EXPECT_EQ(2, output2.detections[0].detections[0].classId);
    EXPECT_FLOAT_EQ(0.3f, output2.detections[1].detections[0].score);
    EXPECT_EQ(3, output2.detections[1].detections[0].classId);

    PostprocessOutput output1;
    EXPECT_FALSE(op.TryComplete(*job1, output1));
    job1->ReadyEvent()->SetTestStatusOverride(false);
    output1 = op.WaitAndComplete(*job1);
    ASSERT_EQ(1u, output1.detections.size());
    ASSERT_EQ(2u, output1.detections[0].detections.size());
    EXPECT_FLOAT_EQ(0.95f, output1.detections[0].detections[0].score);
    EXPECT_FLOAT_EQ(0.5f, output1.detections[0].detections[1].score);

    PostprocessOutput cached2;
    EXPECT_TRUE(op.TryComplete(*job2, cached2));
    ASSERT_EQ(2u, cached2.detections.size());
    EXPECT_FLOAT_EQ(0.3f, cached2.detections[1].detections[0].score);
}

TEST_F(PostprocessOpTest, InvalidDetectionAndPoseShapesAreRejected) {
    PostprocessOp detection;
    const FrameStamp stamp = MakeStamp(1, 1);
    PostprocessInput input;
    input.tensor = MakeTensor(std::vector<float>(30, 0.5f), {2, 3, 5});
    input.items.push_back(MakeItem(stamp));
    EXPECT_THROW(detection.Submit(input, *m_stream, *m_pool), std::runtime_error);

    input.tensor = MakeTensor(std::vector<float>(24, 0.5f), {2, 2, 6});
    EXPECT_THROW(detection.Submit(input, *m_stream, *m_pool), std::runtime_error);  // B=2, one item

    input.tensor = MakeTensor(std::vector<float>(12, 0.5f), {2, 6});
    input.items.push_back(MakeItem(MakeStamp(2, 2)));
    EXPECT_THROW(detection.Submit(input, *m_stream, *m_pool), std::runtime_error);  // packed 2D, two items

    // Zero rows is a valid empty batch for xyxy6.
    input.items.clear();
    input.items.push_back(MakeItem(stamp));
    input.tensor = MakeTensor(std::vector<float>(), {1, 0, 6});
    const PostprocessOutput emptyOutput = Run(detection, input);
    ASSERT_EQ(1u, emptyOutput.detections.size());
    EXPECT_TRUE(emptyOutput.detections[0].detections.empty());

    PostprocessConfig yoloConfig;
    yoloConfig.format = "yolov8";
    PostprocessOp yolo(yoloConfig);
    input.tensor = MakeTensor(std::vector<float>(24, 0.5f), {2, 4, 3});
    input.items.clear();
    input.items.push_back(MakeItem(stamp));
    input.items.push_back(MakeItem(MakeStamp(2, 2)));
    EXPECT_THROW(yolo.Submit(input, *m_stream, *m_pool), std::runtime_error);  // C=4 < 5
    input.tensor = MakeTensor(std::vector<float>(12, 0.5f), {6, 2});
    EXPECT_THROW(yolo.Submit(input, *m_stream, *m_pool), std::runtime_error);  // 2D with two items
    input.tensor = MakeTensor(std::vector<float>(12, 0.5f), {2, 6, 1});
    input.items.pop_back();
    EXPECT_THROW(yolo.Submit(input, *m_stream, *m_pool), std::runtime_error);

    PostprocessConfig poseConfig;
    poseConfig.kind = PostprocessKind::kPose;
    PostprocessOp pose(poseConfig);
    input.items.clear();
    input.items.push_back(MakeItem(stamp));
    input.tensor = MakeTensor(std::vector<float>(18, 0.5f), {1, 9, 2});
    EXPECT_THROW(pose.Submit(input, *m_stream, *m_pool), std::runtime_error);  // not 5 + 3K
    input.tensor = MakeTensor(std::vector<float>(10, 0.5f), {1, 5, 2});
    EXPECT_THROW(pose.Submit(input, *m_stream, *m_pool), std::runtime_error);  // C < 8
    input.tensor = MakeTensor(std::vector<float>(), {1, 8, 0});
    EXPECT_THROW(pose.Submit(input, *m_stream, *m_pool), std::runtime_error);  // A == 0
    input.tensor = MakeTensor(std::vector<float>(32, 0.5f), {2, 8, 2});
    EXPECT_THROW(pose.Submit(input, *m_stream, *m_pool), std::runtime_error);  // B=2, one item
}

}  // namespace
}  // namespace gpu
}  // namespace nexusflow

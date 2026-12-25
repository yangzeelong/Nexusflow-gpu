#include <nexusflow/Message.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

constexpr std::size_t kChannels = 56;   // 4 box + 1 person score + 17 * 3 keypoints
constexpr std::size_t kAnchors = 8400;
constexpr std::size_t kKeypoints = 17;

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class FramePosesSink : public Module {
public:
    FramePosesSink(std::string name, std::promise<FramePoses>& promise)
        : Module(std::move(name)), m_promise(promise) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<FramePoses>()) {
            m_promise.set_value(inputMessage.Borrow<FramePoses>());
        }
    }

private:
    std::promise<FramePoses>& m_promise;
};

/// Writes one anchor of a channel-major [C, A] YOLOv8-pose tensor.
void SetAnchor(std::vector<float>& data,
               std::size_t anchor,
               float cx,
               float cy,
               float w,
               float h,
               float score,
               float keypointX0,
               float keypointY0,
               float keypointScore0) {
    data[0u * kAnchors + anchor] = cx;
    data[1u * kAnchors + anchor] = cy;
    data[2u * kAnchors + anchor] = w;
    data[3u * kAnchors + anchor] = h;
    data[4u * kAnchors + anchor] = score;
    for (std::size_t k = 0; k < kKeypoints; ++k) {
        const std::size_t base = 5u + 3u * k;
        data[base * kAnchors + anchor] = keypointX0 + static_cast<float>(k);
        data[(base + 1u) * kAnchors + anchor] = keypointY0 + 2.0f * static_cast<float>(k);
        data[(base + 2u) * kAnchors + anchor] = keypointScore0 + 0.01f * static_cast<float>(k);
    }
}

FramePoses RunPosePostprocess(const std::vector<float>& data,
                              const std::vector<std::int64_t>& shape,
                              float scoreThreshold = 0.25f,
                              float nmsIouThreshold = 0.45f,
                              int maxDetections = 100) {
    Config cfg;
    cfg.Add("scoreThreshold", scoreThreshold);
    cfg.Add("nmsIouThreshold", nmsIouThreshold);
    cfg.Add("maxDetections", maxDetections);

    std::promise<FramePoses> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto post = std::make_shared<GpuPosePostprocessModule>("pose_post");
    EXPECT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));
    auto sink = std::make_shared<FramePosesSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
    auto pipeline = builder.Build(8);
    EXPECT_NE(nullptr, pipeline);
    if (!pipeline) {
        return FramePoses();
    }
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuTensor tensor;
    tensor.name = "pose";
    tensor.shape = shape;
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = 55;
    tensor.streamId = 2;
    tensor.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
    EXPECT_NE(nullptr, tensor.buffer);
    if (tensor.buffer) {
        EXPECT_TRUE(tensor.buffer->CopyFromHost(data.data(), data.size() * sizeof(float)));
    }

    EXPECT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(tensor))));

    FramePoses out;
    if (future.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
        out = future.get();
    }

    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    return out;
}

TEST(GpuPosePostprocessTest, DecodesHighScorePoseAndFiltersLowScorePose) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::vector<float> data(kChannels * kAnchors, 0.0f);
    // Anchor 0: person box (cx=100, cy=120, w=40, h=60) with score 0.90.
    SetAnchor(data, 0, 100.0f, 120.0f, 40.0f, 60.0f, 0.90f, 100.0f, 120.0f, 0.50f);
    // Anchor 1: score 0.10 -> below scoreThreshold and must be filtered out.
    SetAnchor(data, 1, 300.0f, 300.0f, 20.0f, 20.0f, 0.10f, 300.0f, 300.0f, 0.10f);

    const FramePoses poses = RunPosePostprocess(data, {1, 56, 8400});

    ASSERT_EQ(1u, poses.poses.size());
    EXPECT_EQ(55u, poses.frameId);
    EXPECT_EQ(2u, poses.streamId);

    const PoseDetection& pose = poses.poses[0];
    EXPECT_FLOAT_EQ(0.90f, pose.score);
    EXPECT_FLOAT_EQ(80.0f, pose.box.x1);
    EXPECT_FLOAT_EQ(90.0f, pose.box.y1);
    EXPECT_FLOAT_EQ(120.0f, pose.box.x2);
    EXPECT_FLOAT_EQ(150.0f, pose.box.y2);

    ASSERT_EQ(kKeypoints, pose.keypoints.size());
    EXPECT_FLOAT_EQ(100.0f, pose.keypoints[0].x);
    EXPECT_FLOAT_EQ(120.0f, pose.keypoints[0].y);
    EXPECT_FLOAT_EQ(0.50f, pose.keypoints[0].score);
    EXPECT_FLOAT_EQ(116.0f, pose.keypoints[16].x);
    EXPECT_FLOAT_EQ(152.0f, pose.keypoints[16].y);
    EXPECT_NEAR(0.66f, pose.keypoints[16].score, 1e-5f);
}

TEST(GpuPosePostprocessTest, NmsSuppressesOverlappingPosesAndKeepsTheirKeypoints) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::vector<float> data(kChannels * kAnchors, 0.0f);
    // Anchor 0 and 1 overlap heavily (IoU ~0.82) -> anchor 1 is suppressed.
    SetAnchor(data, 0, 100.0f, 100.0f, 40.0f, 40.0f, 0.90f, 100.0f, 100.0f, 0.90f);
    SetAnchor(data, 1, 102.0f, 102.0f, 40.0f, 40.0f, 0.80f, 200.0f, 200.0f, 0.80f);
    // Anchor 2 is far away -> kept.
    SetAnchor(data, 2, 500.0f, 500.0f, 40.0f, 40.0f, 0.70f, 500.0f, 500.0f, 0.70f);

    const FramePoses poses = RunPosePostprocess(data, {1, 56, 8400});

    ASSERT_EQ(2u, poses.poses.size());
    EXPECT_FLOAT_EQ(0.90f, poses.poses[0].score);
    ASSERT_EQ(kKeypoints, poses.poses[0].keypoints.size());
    EXPECT_FLOAT_EQ(100.0f, poses.poses[0].keypoints[0].x);
    EXPECT_FLOAT_EQ(100.0f, poses.poses[0].keypoints[0].y);

    EXPECT_FLOAT_EQ(0.70f, poses.poses[1].score);
    ASSERT_EQ(kKeypoints, poses.poses[1].keypoints.size());
    EXPECT_FLOAT_EQ(500.0f, poses.poses[1].keypoints[0].x);
    EXPECT_FLOAT_EQ(500.0f, poses.poses[1].keypoints[0].y);
}

TEST(GpuPosePostprocessTest, ModuleIsRegisteredInModuleFactory) {
    RegisterBuiltinGpuModules();

    Config cfg;
    cfg.Add("scoreThreshold", 0.3f);
    cfg.Add("nmsIouThreshold", 0.5f);
    cfg.Add("maxDetections", 20);
    auto module = ModuleFactory::GetInstance().CreateModule("GpuPosePostprocessModule", "pose_post", cfg);
    ASSERT_NE(nullptr, module);
    EXPECT_EQ("pose_post", module->GetModuleName());
}

} // namespace

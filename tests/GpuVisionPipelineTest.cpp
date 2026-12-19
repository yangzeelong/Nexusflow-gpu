#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class TensorCaptureSink : public GpuModuleBase {
public:
    TensorCaptureSink(std::string name, std::promise<std::vector<float>>& promise)
        : GpuModuleBase(std::move(name)), m_promise(promise) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        ASSERT_TRUE(WaitInputReady(tensor.readyEvent));
        std::vector<float> host(tensor.ElementCount(), 0.0f);
        ASSERT_TRUE(tensor.buffer->CopyToHost(host.data(), host.size() * sizeof(float), &stream));
        ASSERT_TRUE(stream.Synchronize());
        m_promise.set_value(std::move(host));
    }

private:
    std::promise<std::vector<float>>& m_promise;
};

class DetectionBatchSink : public Module {
public:
    DetectionBatchSink(std::string name, std::promise<DetectionBatch>& promise)
        : Module(std::move(name)), m_promise(promise) {}

    void Process(Message& inputMessage) override {
        m_promise.set_value(inputMessage.Borrow<DetectionBatch>());
    }

private:
    std::promise<DetectionBatch>& m_promise;
};

class SyntheticDetectorEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "synthetic_det"; }

    ErrorCode Load(const InferenceEngineConfig& config) override {
        m_deviceId = config.deviceId;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    void Unload() override { m_loaded = false; }
    bool IsLoaded() const override { return m_loaded; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override { return {}; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return {}; }

    ErrorCode InferAsync(const std::vector<GpuTensor>& inputs,
                         std::vector<GpuTensor>& outputs,
                         GpuStream& stream) override {
        outputs.clear();
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const float rows[4 * 6] = {
                0.0f,  0.0f,  10.0f, 10.0f, 0.90f, 0.0f, // kept (class 0)
                1.0f,  1.0f,  10.0f, 10.0f, 0.80f, 0.0f, // high IoU overlap with class 0 -> suppressed
                1.0f,  1.0f,  10.0f, 10.0f, 0.70f, 1.0f, // different class 1 -> kept
                20.0f, 20.0f, 30.0f, 30.0f, 0.10f, 0.0f, // below threshold -> filtered
            };
            GpuTensor out;
            out.name = "dets";
            out.shape = {4, 6};
            out.dtype = DataType::kFloat32;
            out.frameId = inputs[i].frameId;
            out.buffer = GpuBuffer::Allocate(sizeof(rows), m_deviceId, MemoryType::kDevice);
            if (!out.buffer || !out.buffer->CopyFromHost(rows, sizeof(rows), &stream)) {
                return ErrorCode::FAILURE;
            }
            stream.Synchronize();
            outputs.push_back(std::move(out));
        }
        return ErrorCode::SUCCESS;
    }

private:
    int m_deviceId = 0;
    bool m_loaded = false;
};

TEST(GpuVisionPipelineTest, PreprocessConvertsBgr8ToNormalizedNchwRgb) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::promise<std::vector<float>> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto pre = std::make_shared<GpuPreprocessModule>("pre");
    Config cfg;
    cfg.Add("targetWidth", 2);
    cfg.Add("targetHeight", 2);
    cfg.Add("scale", 1.0f / 255.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, pre->Configure(cfg));

    auto sink = std::make_shared<TensorCaptureSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, pre, sink).Connect(src, pre).Connect(pre, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // 2x2 BGR8 frame with constant pixel (B=51, G=102, R=255) -> RGB = (1.0, 0.4, 0.2)
    std::vector<std::uint8_t> bgr(2u * 2u * 3u);
    for (std::size_t i = 0; i < 4; ++i) {
        bgr[i * 3u + 0u] = 51;  // B
        bgr[i * 3u + 1u] = 102; // G
        bgr[i * 3u + 2u] = 255; // R
    }

    GpuFrame frame;
    frame.frameId = 1;
    frame.width = 2;
    frame.height = 2;
    frame.format = PixelFormat::kBGR8;
    frame.buffer = GpuBuffer::Allocate(bgr.size(), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, frame.buffer);
    ASSERT_TRUE(frame.buffer->CopyFromHost(bgr.data(), bgr.size()));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    auto nchw = future.get();
    ASSERT_EQ(3u * 4u, nchw.size());
    // Plane 0 = R (1.0), Plane 1 = G (0.4), Plane 2 = B (0.2)
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(1.0f, nchw[0u * 4u + i], 1e-4f);
        EXPECT_NEAR(0.4f, nchw[1u * 4u + i], 1e-4f);
        EXPECT_NEAR(0.2f, nchw[2u * 4u + i], 1e-4f);
    }

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuVisionPipelineTest, FullVisionPipelinePreprocessBatchInferPostprocess) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    auto src = std::make_shared<PassiveSource>("src");

    Config preCfg;
    preCfg.Add("targetWidth", 4);
    preCfg.Add("targetHeight", 4);
    auto pre = ModuleFactory::GetInstance().CreateModule("GpuPreprocessModule", "pre", preCfg);
    ASSERT_NE(nullptr, pre);

    Config batchCfg;
    batchCfg.Add("batchSize", 2);
    auto batcher = ModuleFactory::GetInstance().CreateModule("GpuBatcherModule", "batcher", batchCfg);
    ASSERT_NE(nullptr, batcher);

    auto infer = std::make_shared<GpuInferModule>("infer");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new SyntheticDetectorEngine()));

    Config postCfg;
    postCfg.Add("scoreThreshold", 0.5f);
    postCfg.Add("nmsIouThreshold", 0.45f);
    postCfg.Add("maxDetections", 10);
    auto post = ModuleFactory::GetInstance().CreateModule("GpuPostprocessModule", "post", postCfg);
    ASSERT_NE(nullptr, post);

    std::promise<DetectionBatch> promise;
    auto future = promise.get_future();
    auto sink = std::make_shared<DetectionBatchSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, pre, batcher, infer, post, sink)
        .Connect(src, pre)
        .Connect(pre, batcher)
        .Connect(batcher, infer)
        .Connect(infer, post)
        .Connect(post, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuMemoryPool pool(0);
    for (int f = 1; f <= 2; ++f) {
        std::vector<std::uint8_t> rgb(4u * 4u * 3u, 128);
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(f);
        frame.width = 4;
        frame.height = 4;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = pool.Acquire(rgb.size(), MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        ASSERT_TRUE(frame.buffer->CopyFromHost(rgb.data(), rgb.size()));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    }

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    DetectionBatch detBatch = future.get();
    ASSERT_EQ(2u, detBatch.items.size());

    // Each frame should keep 2 detections: class 0 (0.90) and class 1 (0.70).
    for (std::size_t i = 0; i < detBatch.items.size(); ++i) {
        EXPECT_EQ(static_cast<std::uint64_t>(i + 1), detBatch.items[i].frameId);
        ASSERT_EQ(2u, detBatch.items[i].detections.size());
        EXPECT_EQ(0, detBatch.items[i].detections[0].classId);
        EXPECT_FLOAT_EQ(0.90f, detBatch.items[i].detections[0].score);
        EXPECT_EQ(1, detBatch.items[i].detections[1].classId);
        EXPECT_FLOAT_EQ(0.70f, detBatch.items[i].detections[1].score);
    }

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    auto poolStats = pool.GetStats();
    EXPECT_EQ(0u, poolStats.inUseBuffers);
}

TEST(GpuVisionPipelineTest, PostprocessDecodesYoloV8TensorShape) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const int kChannels = 84;   // 4 box + 80 COCO classes
    const int kAnchors = 8400;  // 640x640 YOLOv8 anchors
    std::vector<float> yoloOut(static_cast<std::size_t>(kChannels) * kAnchors, 0.0f);

    auto setAnchor = [&](int a, float cx, float cy, float w, float h, int cls, float score) {
        yoloOut[0u * kAnchors + a] = cx;
        yoloOut[1u * kAnchors + a] = cy;
        yoloOut[2u * kAnchors + a] = w;
        yoloOut[3u * kAnchors + a] = h;
        yoloOut[static_cast<std::size_t>(4 + cls) * kAnchors + a] = score;
    };

    // Anchor 10: person (class 0), score 0.92 -> kept
    setAnchor(10, 100.0f, 100.0f, 40.0f, 40.0f, 0, 0.92f);
    // Anchor 11: overlapping person (class 0), score 0.78 -> suppressed by NMS
    setAnchor(11, 102.0f, 101.0f, 40.0f, 40.0f, 0, 0.78f);
    // Anchor 200: car (class 2), score 0.85 -> kept
    setAnchor(200, 300.0f, 250.0f, 80.0f, 60.0f, 2, 0.85f);
    // Anchor 500: low confidence -> filtered
    setAnchor(500, 50.0f, 50.0f, 20.0f, 20.0f, 5, 0.15f);

    std::promise<FrameDetections> promise;
    auto future = promise.get_future();

    class FrameDetSink : public Module {
    public:
        FrameDetSink(std::string name, std::promise<FrameDetections>& p) : Module(std::move(name)), m_p(p) {}
        void Process(Message& msg) override { m_p.set_value(msg.Borrow<FrameDetections>()); }
    private:
        std::promise<FrameDetections>& m_p;
    };

    auto src = std::make_shared<PassiveSource>("src");
    auto post = std::make_shared<GpuPostprocessModule>("yolo_post");
    Config cfg;
    cfg.Add("format", std::string("yolov8"));
    cfg.Add("scoreThreshold", 0.25f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 10);
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));

    auto sink = std::make_shared<FrameDetSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuTensor tensor;
    tensor.name = "output0";
    tensor.shape = {1, kChannels, kAnchors};
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = 99;
    tensor.buffer = GpuBuffer::Allocate(yoloOut.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, tensor.buffer);
    ASSERT_TRUE(tensor.buffer->CopyFromHost(yoloOut.data(), yoloOut.size() * sizeof(float)));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(tensor))));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    FrameDetections fd = future.get();
    EXPECT_EQ(99u, fd.frameId);
    ASSERT_EQ(2u, fd.detections.size());
    EXPECT_EQ(0, fd.detections[0].classId);
    EXPECT_NEAR(0.92f, fd.detections[0].score, 1e-5f);
    EXPECT_NEAR(80.0f, fd.detections[0].box.x1, 1e-4f);
    EXPECT_NEAR(120.0f, fd.detections[0].box.x2, 1e-4f);
    EXPECT_EQ(2, fd.detections[1].classId);
    EXPECT_NEAR(0.85f, fd.detections[1].score, 1e-5f);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

} // namespace

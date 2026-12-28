#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/inference/ModelEngine.hpp>
#include <nexusflow_gpu/modules/GpuModelInferModule.hpp>
#include <nexusflow_gpu/ops/CascadeTypes.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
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

template <typename T>
class CaptureSink : public Module {
public:
    explicit CaptureSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (!inputMessage.HasType<T>()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_batches.push_back(inputMessage.Borrow<T>());
        }
        m_cv.notify_all();
    }

    bool WaitForCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() {
            return m_batches.size() >= count;
        });
    }

    std::vector<T> Snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

private:
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_cv;
    std::vector<T> m_batches;
};

class FinalOnlySink : public Module {
public:
    explicit FinalOnlySink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (!inputMessage.HasType<DetectionAttrBatch>()) {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                ++m_unexpected;
            }
            m_cv.notify_all();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_batches.push_back(inputMessage.Borrow<DetectionAttrBatch>());
        }
        m_cv.notify_all();
    }

    bool WaitForCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() {
            return m_batches.size() >= count;
        });
    }

    std::vector<DetectionAttrBatch> Snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

    std::size_t UnexpectedCount() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_unexpected;
    }

private:
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_cv;
    std::vector<DetectionAttrBatch> m_batches;
    std::size_t m_unexpected = 0;
};

Config MakeCascadeConfig(const std::string& role,
                         const std::string& kind,
                         int maxBatchSize = 1,
                         int numContexts = 1,
                         int maxPending = 4,
                         int blockWaitTimeoutMs = 250,
                         int reloadSwitchTimeoutMs = 300,
                         bool fillOutput = true) {
    Config cfg;
    cfg.Add("backend", std::string("mock"));
    cfg.Add("modelPath", std::string("mock"));
    cfg.Add("modelVersion", std::string(role == "primary" ? "v-primary" : "v-secondary"));
    cfg.Add("deviceId", 0);
    cfg.Add("maxBatchSize", maxBatchSize);
    cfg.Add("numContexts", numContexts);
    cfg.Add("maxBufferedFramesPerCamera", 1);
    cfg.Add("bufferPolicy", std::string("dropOldest"));
    cfg.Add("blockWaitTimeoutMs", blockWaitTimeoutMs);
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("pollIntervalMs", 1);
    cfg.Add("idleWakeMs", 2);
    cfg.Add("reloadSwitchTimeoutMs", reloadSwitchTimeoutMs);
    cfg.Add("cascadeRole", role);
    cfg.Add("maxPendingCascadeBatches", maxPending);
    cfg.Add("targetWidth", 64);
    cfg.Add("targetHeight", 64);
    cfg.Add("outputName", std::string("input"));
    cfg.Add("postprocessKind", kind);
    cfg.Add("format", std::string("xyxy6"));
    cfg.Add("scoreThreshold", kind == "detection" ? 0.0f : 0.25f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 2);
    cfg.Add("nmsBackend", std::string("cpu"));
    cfg.Add("backendOption.mock.input.shape", std::string("-1,3,64,64"));
    if (kind == "classification") {
        cfg.Add("backendOption.mock.output.shape", std::string("-1,4"));
        cfg.Add("backendOption.mock.output.fill", std::string("1.0"));
    } else if (kind == "pose") {
        cfg.Add("backendOption.mock.output.shape", std::string("-1,56,100"));
        cfg.Add("backendOption.mock.output.fill", std::string("0.5"));
    } else if (!fillOutput) {
        // The mock backend's copy mode requires equal input/output byte counts.
        // 2048 * 6 floats equals the preprocessed 3 * 64 * 64 input.
        cfg.Add("backendOption.mock.output.shape", std::string("-1,2048,6"));
    } else {
        cfg.Add("backendOption.mock.output.shape", std::string("-1,1,6"));
        cfg.Add("backendOption.mock.output.fill", std::string("1.0"));
    }
    return cfg;
}

ModelEngineConfig MakeEngineConfig(const std::string& version) {
    ModelEngineConfig cfg;
    cfg.backend = "mock";
    cfg.modelPath = "mock";
    cfg.modelVersion = version;
    cfg.deviceId = 0;
    cfg.maxBatchSize = 1;
    cfg.backendOptions["mock.input.shape"] = "-1,3,64,64";
    cfg.backendOptions["mock.output.shape"] = "-1,4";
    cfg.backendOptions["mock.output.fill"] = "1.0";
    return cfg;
}

GpuFrame MakeFrame(std::uint32_t cameraId,
                   std::uint64_t frameId,
                   int width = 64,
                   int height = 64) {
    GpuFrame frame;
    frame.width = width;
    frame.height = height;
    frame.pitch = width * 3;
    frame.format = PixelFormat::kRGB8;
    frame.frameId = frameId;
    frame.ptsUs = static_cast<std::int64_t>(frameId) * 1000;
    frame.streamId = cameraId;
    frame.stamp.key.sourceId = cameraId;
    frame.stamp.key.frameIndex = frameId;
    frame.stamp.ptsUs = frame.ptsUs;

    const std::size_t bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    frame.buffer = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    if (frame.buffer != nullptr) {
        std::vector<std::uint8_t> pixels(bytes, 96);
        frame.buffer->CopyFromHost(pixels.data(), pixels.size());
    }

    auto record = std::make_shared<FrameRecord>();
    record->stamp = frame.EffectiveStamp();
    record->buffer = frame.buffer;
    record->width = width;
    record->height = height;
    record->pitch = width * 3;
    record->format = PixelFormat::kRGB8;
    frame.frameRef = record;
    return frame;
}

GpuFrame MakePrimaryDetectionFrame(std::uint32_t cameraId,
                                   std::uint64_t frameId,
                                   int width = 64,
                                   int height = 64) {
    GpuFrame frame = MakeFrame(cameraId, frameId, width, height);
    const std::size_t bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    std::vector<std::uint8_t> pixels(bytes, 0);
    // With the mock copy backend, the first xyxy6 row is the first six
    // preprocessed channel-0 pixels. RGB normalization is identity / 255, so
    // this becomes a valid, non-degenerate source-frame detection.
    // The 128x64 source is reduced to the 64x64 target by nearest-neighbor
    // preprocessing, so target columns 0..5 sample source x=0,2,4,6,8,10
    // (scaleX=2, scaleY=1). The fixture deliberately uses this non-identity
    // mapping to verify source-coordinate mapping. RGB8 is interleaved, so
    // the red bytes are at offsets 0,6,12,18,24,30 for that 128-wide source.
    const int stepBytes = (width / 64) * 3;
    pixels[0] = 26;
    pixels[stepBytes] = 26;
    pixels[2 * stepBytes] = 230;
    pixels[3 * stepBytes] = 230;
    pixels[4 * stepBytes] = 230;
    pixels[5 * stepBytes] = 255;
    if (frame.buffer != nullptr) {
        frame.buffer->CopyFromHost(pixels.data(), pixels.size());
    }
    return frame;
}

Detection MakeDetection(float x1,
                        float y1,
                        float x2,
                        float y2,
                        float score = 0.9f,
                        int classId = 1) {
    Detection detection;
    detection.box.x1 = x1;
    detection.box.y1 = y1;
    detection.box.x2 = x2;
    detection.box.y2 = y2;
    detection.score = score;
    detection.classId = classId;
    return detection;
}

DetectResult MakePrimaryResult(const GpuFrame& frame,
                               std::uint32_t cameraId,
                               std::uint32_t streamId,
                               const std::vector<Detection>& detections) {
    DetectResult result;
    result.frameId = frame.EffectiveStamp().key.frameIndex;
    result.streamId = streamId;
    result.stamp = frame.EffectiveStamp();
    result.frameRef = frame.frameRef;
    result.detections = detections;
    result.cameraId = cameraId;
    result.modelVersion = "primary-v";
    return result;
}

bool WaitForIsFailed(const GpuModelInferModule& module,
                     std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (module.IsFailed()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return module.IsFailed();
}

bool WaitForDrainingCount(const GpuModelInferModule& module,
                          std::size_t expected,
                          std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (module.GetTestGroupCounts().drainingGroups == expected) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return module.GetTestGroupCounts().drainingGroups == expected;
}

bool WaitForEdgePoppedCount(const Pipeline& pipeline,
                            const std::string& from,
                            const std::string& to,
                            std::uint64_t expected,
                            std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        const PipelineSnapshot snapshot = pipeline.GetSnapshot();
        for (std::size_t i = 0; i < snapshot.edges.size(); ++i) {
            if (snapshot.edges[i].from == from && snapshot.edges[i].to == to &&
                snapshot.edges[i].poppedTotal >= expected) {
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

template <typename DataType>
void ExpectControlSignalForwarded(const Config& cfg) {
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto signalSink = std::make_shared<CaptureSink<GpuRouteControlSignal>>("signal_sink");
    auto dataSink = std::make_shared<CaptureSink<DataType>>("data_sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, signalSink, dataSink)
        .Connect(source, module)
        .Connect(module, signalSink)
        .Connect(module, dataSink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuRouteControlSignal signal;
    signal.kind = GpuRouteControlKind::kRouteRemoved;
    signal.routeId = 5;
    signal.routeEpoch = 2;
    signal.controlSeq = 9;
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(signal)));
    ASSERT_TRUE(signalSink->WaitForCount(1, std::chrono::seconds(5)));
    const std::vector<GpuRouteControlSignal> forwarded = signalSink->Snapshot();
    ASSERT_EQ(1u, forwarded.size());
    EXPECT_EQ(signal, forwarded[0]);
    EXPECT_FALSE(dataSink->WaitForCount(1, std::chrono::milliseconds(60)));
    EXPECT_TRUE(dataSink->Snapshot().empty());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, ControlSignalDoesNotStarveReloadSwitch) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    const Config cfg = MakeCascadeConfig("primary", "detection", 1, 1, 4, 250, 2000);
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    GpuRouteControlSignal signal;
    signal.kind = GpuRouteControlKind::kRouteRemoved;
    signal.routeId = 5;
    signal.routeEpoch = 2;
    signal.controlSeq = 9;

    std::atomic<bool> stop(false);
    std::thread pump([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            Message msg = MakeMessage(signal);
            module->Process(msg);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    std::string error;
    const GpuModelInferModule::ReloadStatus status =
        module->ReloadModel(MakeEngineConfig("v-new"), &error);
    stop.store(true, std::memory_order_relaxed);
    pump.join();

    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kOk, status) << error;
    EXPECT_EQ("v-new", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferCascadeTest, ConfigureValidatesRolesAndPrimaryTask) {
    {
        auto module = std::make_shared<GpuModelInferModule>("infer");
        Config bad = MakeCascadeConfig("not-a-role", "detection");
        EXPECT_EQ(ErrorCode::FAILURE, module->Configure(bad));
    }
    {
        auto module = std::make_shared<GpuModelInferModule>("infer");
        Config bad = MakeCascadeConfig("primary", "classification");
        EXPECT_EQ(ErrorCode::FAILURE, module->Configure(bad));
    }
    {
        auto module = std::make_shared<GpuModelInferModule>("infer");
        Config bad = MakeCascadeConfig("primary", "detection", 1, 1, 0);
        EXPECT_EQ(ErrorCode::FAILURE, module->Configure(bad));
    }
    {
        auto module = std::make_shared<GpuModelInferModule>("infer");
        EXPECT_EQ(ErrorCode::SUCCESS,
                  module->Configure(MakeCascadeConfig("standalone", "classification")));
        EXPECT_EQ(ErrorCode::SUCCESS,
                  module->Configure(MakeCascadeConfig("secondary", "pose")));
    }
}

TEST(GpuModelInferCascadeTest, PrimaryEmitsOnlyDetectBatchResult) {
    Config cfg = MakeCascadeConfig("primary", "detection");
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto detectSink = std::make_shared<CaptureSink<DetectBatchResult>>("detect_sink");
    auto attrSink = std::make_shared<CaptureSink<DetectionAttrBatch>>("attr_sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, detectSink, attrSink)
        .Connect(source, module)
        .Connect(module, detectSink)
        .Connect(module, attrSink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(MakeFrame(3, 7, 128, 64))));
    ASSERT_TRUE(detectSink->WaitForCount(1, std::chrono::seconds(5)));
    const std::vector<DetectBatchResult> batches = detectSink->Snapshot();
    ASSERT_EQ(1u, batches.size());
    ASSERT_EQ(1u, batches[0].size());
    const DetectResult& result = batches[0][0];
    EXPECT_EQ(7u, result.frameId);
    EXPECT_EQ(3u, result.streamId);
    EXPECT_EQ(3u, result.cameraId);
    EXPECT_EQ("v-primary", result.modelVersion);
    EXPECT_NE(nullptr, result.frameRef);
    ASSERT_FALSE(result.detections.empty());
    EXPECT_FLOAT_EQ(2.0f, result.detections[0].box.x1);
    EXPECT_FLOAT_EQ(1.0f, result.detections[0].box.y1);
    EXPECT_FALSE(attrSink->WaitForCount(1, std::chrono::milliseconds(60)));
    EXPECT_TRUE(attrSink->Snapshot().empty());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, SecondaryEmitsOneOrderedBatchForMixedFrames) {
    Config cfg = MakeCascadeConfig("secondary", "classification", 2, 2);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const GpuFrame frame1 = MakeFrame(7, 101);
    const GpuFrame frame2 = MakeFrame(7, 102);
    const GpuFrame frame3 = MakeFrame(7, 103);
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(frame1, 7, 7,
                                      std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
    input.push_back(MakePrimaryResult(frame2, 7, 7, std::vector<Detection>()));
    std::vector<Detection> two;
    two.push_back(MakeDetection(2, 3, 20, 30));
    two.push_back(MakeDetection(30, 40, 50, 55));
    input.push_back(MakePrimaryResult(frame3, 7, 7, two));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(input)));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));
    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    const DetectionAttrBatch& attrs = output[0];
    ASSERT_EQ(4u, attrs.size());

    EXPECT_TRUE(attrs[0].hasPrimary);
    EXPECT_TRUE(attrs[1].hasPrimary == false);
    EXPECT_EQ(102u, attrs[1].frameId);
    EXPECT_FALSE(attrs[1].hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kNone, attrs[1].kind);
    EXPECT_NE(nullptr, attrs[1].frameRef);

    EXPECT_TRUE(attrs[2].hasPrimary);
    EXPECT_EQ(103u, attrs[2].frameId);
    EXPECT_EQ(0u, attrs[2].detectionIndex);
    EXPECT_TRUE(attrs[3].hasPrimary);
    EXPECT_EQ(1u, attrs[3].detectionIndex);
    EXPECT_TRUE(attrs[0].hasSecondary);
    EXPECT_TRUE(attrs[2].hasSecondary);
    EXPECT_TRUE(attrs[3].hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kClassification, attrs[0].kind);
    EXPECT_EQ(4u, attrs[0].classScores.size());
    EXPECT_EQ("v-secondary", attrs[0].secondaryModelVersion);
    EXPECT_EQ("primary-v", attrs[0].primaryModelVersion);
    EXPECT_EQ(101u, attrs[0].frameId);
    EXPECT_EQ(7u, attrs[0].cameraId);
    EXPECT_EQ(7u, attrs[0].streamId);
    EXPECT_FALSE(sink->WaitForCount(2, std::chrono::milliseconds(60)));
    EXPECT_EQ(1u, sink->Snapshot().size());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, SecondaryMapsSubDetectionsOnceAndSkipsInvalidBox) {
    Config cfg = MakeCascadeConfig("secondary", "detection", 1, 1);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const GpuFrame frame = MakeFrame(7, 50, 100, 80);
    std::vector<Detection> detections;
    detections.push_back(MakeDetection(10.0f, 20.0f, 74.0f, 60.0f));
    Detection invalid = MakeDetection(1.0f, 1.0f, 2.0f, 2.0f);
    invalid.box.x1 = std::numeric_limits<float>::quiet_NaN();
    detections.push_back(invalid);
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(frame, 42, 11, detections));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(input)));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));
    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    const DetectionAttrBatch& attrs = output[0];
    ASSERT_EQ(2u, attrs.size());

    const DetectionAttr& valid = attrs[0];
    EXPECT_EQ(42u, valid.cameraId);
    EXPECT_EQ(11u, valid.streamId);
    EXPECT_TRUE(valid.hasPrimary);
    EXPECT_TRUE(valid.hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kSubDetection, valid.kind);
    EXPECT_FLOAT_EQ(10.0f, valid.primary.box.x1);
    EXPECT_FLOAT_EQ(20.0f, valid.primary.box.y1);
    EXPECT_FLOAT_EQ(74.0f, valid.primary.box.x2);
    EXPECT_FLOAT_EQ(60.0f, valid.primary.box.y2);
    EXPECT_EQ("primary-v", valid.primaryModelVersion);
    EXPECT_EQ("v-secondary", valid.secondaryModelVersion);
    EXPECT_EQ(100, valid.transform.srcWidth);
    EXPECT_EQ(80, valid.transform.srcHeight);
    EXPECT_EQ(64, valid.transform.dstWidth);
    EXPECT_EQ(64, valid.transform.dstHeight);
    EXPECT_FLOAT_EQ(1.0f, valid.transform.scaleX);
    EXPECT_FLOAT_EQ(0.625f, valid.transform.scaleY);
    EXPECT_FLOAT_EQ(10.0f, valid.transform.offsetX);
    EXPECT_FLOAT_EQ(20.0f, valid.transform.offsetY);
    ASSERT_EQ(1u, valid.subDetections.size());
    // Model output box is (1,1,1,1) in ROI model space. It must be mapped
    // through the ROI transform exactly once.
    EXPECT_NEAR(11.0f, valid.subDetections[0].box.x1, 1e-4f);
    EXPECT_NEAR(20.625f, valid.subDetections[0].box.y1, 1e-4f);
    EXPECT_NEAR(11.0f, valid.subDetections[0].box.x2, 1e-4f);
    EXPECT_NEAR(20.625f, valid.subDetections[0].box.y2, 1e-4f);

    EXPECT_TRUE(attrs[1].hasPrimary);
    EXPECT_FALSE(attrs[1].hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kNone, attrs[1].kind);
    EXPECT_TRUE(attrs[1].subDetections.empty());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, SecondaryPosePopulatesPoseFields) {
    Config cfg = MakeCascadeConfig("secondary", "pose", 1, 1);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const GpuFrame frame = MakeFrame(7, 55, 100, 80);
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(
        frame, 7, 7,
        std::vector<Detection>(1, MakeDetection(10.0f, 20.0f, 74.0f, 60.0f))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(input)));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    ASSERT_EQ(1u, output[0].size());
    const DetectionAttr& attr = output[0][0];
    EXPECT_TRUE(attr.hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kPose, attr.kind);
    EXPECT_EQ("v-secondary", attr.secondaryModelVersion);
    ASSERT_FALSE(attr.poses.empty());
    ASSERT_EQ(17u, attr.poses[0].keypoints.size());
    EXPECT_FLOAT_EQ(0.5f, attr.poses[0].score);
    EXPECT_NEAR(10.25f, attr.poses[0].box.x1, 1e-4f);
    EXPECT_NEAR(20.15625f, attr.poses[0].box.y1, 1e-4f);
    EXPECT_NEAR(10.5f, attr.poses[0].keypoints[0].x, 1e-4f);
    EXPECT_NEAR(20.3125f, attr.poses[0].keypoints[0].y, 1e-4f);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, SuccessfulEmptySubDetectionStillMarksSecondary) {
    Config cfg = MakeCascadeConfig("secondary", "detection", 1, 1);
    cfg.Add("backendOption.mock.output.fill", std::string("0.1"));
    cfg.Add("scoreThreshold", 0.95f);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const GpuFrame frame = MakeFrame(7, 56);
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(
        frame, 7, 7,
        std::vector<Detection>(1, MakeDetection(1.0f, 2.0f, 20.0f, 30.0f))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(input)));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    ASSERT_EQ(1u, output[0].size());
    EXPECT_TRUE(output[0][0].hasPrimary);
    EXPECT_TRUE(output[0][0].hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kSubDetection, output[0][0].kind);
    EXPECT_TRUE(output[0][0].subDetections.empty());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, ZeroRoiDoesNotSubmitGpuWork) {
    Config cfg = MakeCascadeConfig("secondary", "classification", 1, 1);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);

    const GpuFrame frame = MakeFrame(7, 57);
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(frame, 7, 7, std::vector<Detection>()));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(input)));
    const bool emitted = sink->WaitForCount(1, std::chrono::milliseconds(400));
    event->SetTestStatusOverride(false);
    ASSERT_TRUE(emitted);
    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    ASSERT_EQ(1u, output[0].size());
    EXPECT_FALSE(output[0][0].hasPrimary);
    EXPECT_FALSE(output[0][0].hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kNone, output[0][0].kind);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, MultiContextChunksAggregateIntoOneOutput) {
    Config cfg = MakeCascadeConfig("secondary", "classification", 1, 2);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const std::shared_ptr<GpuEvent> firstEvent = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, firstEvent);
    firstEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);
    const GpuFrame frame = MakeFrame(7, 58);
    std::vector<Detection> detections;
    detections.push_back(MakeDetection(1.0f, 2.0f, 20.0f, 30.0f));
    detections.push_back(MakeDetection(30.0f, 32.0f, 50.0f, 55.0f));
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(frame, 7, 7, detections));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(input)));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 1,
                                       std::chrono::milliseconds(500)));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_TRUE(sink->Snapshot().empty());
    firstEvent->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    ASSERT_EQ(2u, output[0].size());
    EXPECT_TRUE(output[0][0].hasSecondary);
    EXPECT_TRUE(output[0][1].hasSecondary);
    EXPECT_FALSE(sink->WaitForCount(2, std::chrono::milliseconds(60)));
    EXPECT_EQ(1u, sink->Snapshot().size());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, MissingOrContradictoryFrameRefIsTerminal) {
    {
        auto module = std::make_shared<GpuModelInferModule>("infer");
        ASSERT_EQ(ErrorCode::SUCCESS,
                  module->Configure(MakeCascadeConfig("secondary", "classification")));
        ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
        DetectBatchResult input(1);
        input[0].frameId = 60;
        input[0].streamId = 7;
        input[0].stamp.key.frameIndex = 60;
        input[0].stamp.key.sourceId = 7;
        Message message = MakeMessage(input);
        EXPECT_THROW(module->Process(message), std::runtime_error);
        std::string error;
        EXPECT_TRUE(module->IsFailed(&error));
        EXPECT_NE(std::string::npos, error.find("no FrameRef"));
        ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    }
    {
        auto module = std::make_shared<GpuModelInferModule>("infer");
        ASSERT_EQ(ErrorCode::SUCCESS,
                  module->Configure(MakeCascadeConfig("secondary", "classification")));
        ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
        const GpuFrame frame = MakeFrame(7, 61);
        DetectBatchResult input;
        input.push_back(MakePrimaryResult(
            frame, 7, 7, std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
        input[0].frameId = 999;
        Message message = MakeMessage(input);
        EXPECT_THROW(module->Process(message), std::runtime_error);
        std::string error;
        EXPECT_TRUE(module->IsFailed(&error));
        EXPECT_NE(std::string::npos, error.find("identity contradicts"));
        ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    }
}

TEST(GpuModelInferCascadeTest, PreprocessSubmitValidationFailureSyncsBeforeReleasingFrames) {
    Config cfg = MakeCascadeConfig("secondary", "classification", 2, 1);
    // Fill mode keeps Load valid; the static output batch of 2 makes Submit
    // reject the single-ROI chunk after RunRoiBatch enqueued its kernel.
    cfg.Add("backendOption.mock.output.shape", std::string("2,4"));
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    const GpuFrame frame = MakeFrame(7, 70);
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(
        frame, 7, 7, std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
    Message message = MakeMessage(input);
    EXPECT_THROW(module->Process(message), std::runtime_error);

    std::string error;
    EXPECT_TRUE(module->IsFailed(&error));
    EXPECT_NE(std::string::npos, error.find("static batch 2 does not match input batch size 1"));
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferCascadeTest, PrimaryForwardsControlSignalWithoutDataOutput) {
    ExpectControlSignalForwarded<DetectBatchResult>(
        MakeCascadeConfig("primary", "detection"));
}

TEST(GpuModelInferCascadeTest, SecondaryForwardsControlSignalWithoutDataOutput) {
    ExpectControlSignalForwarded<DetectionAttrBatch>(
        MakeCascadeConfig("secondary", "classification"));
}

TEST(GpuModelInferCascadeTest, MaxPendingWaitsAndThenAcceptsTheBatch) {
    Config cfg = MakeCascadeConfig("secondary", "classification", 1, 1, 1, 1200);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);

    DetectBatchResult first;
    const GpuFrame frame1 = MakeFrame(7, 62);
    first.push_back(MakePrimaryResult(
        frame1, 7, 7, std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
    DetectBatchResult second;
    const GpuFrame frame2 = MakeFrame(7, 63);
    second.push_back(MakePrimaryResult(
        frame2, 7, 7, std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(first)));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 1,
                                       std::chrono::milliseconds(500)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(second)));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 2,
                                       std::chrono::milliseconds(500)));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_TRUE(sink->Snapshot().empty());
    event->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(2u, output.size());
    EXPECT_EQ(62u, output[0][0].frameId);
    EXPECT_EQ(63u, output[1][0].frameId);
    EXPECT_FALSE(module->IsFailed());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, MaxPendingTimesOutExplicitly) {
    Config cfg = MakeCascadeConfig("secondary", "classification", 1, 1, 1, 60);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);
    DetectBatchResult first;
    const GpuFrame frame1 = MakeFrame(7, 64);
    first.push_back(MakePrimaryResult(
        frame1, 7, 7, std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
    DetectBatchResult second;
    const GpuFrame frame2 = MakeFrame(7, 65);
    second.push_back(MakePrimaryResult(
        frame2, 7, 7, std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(first)));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 1,
                                       std::chrono::milliseconds(500)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(second)));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 2,
                                       std::chrono::milliseconds(500)));
    ASSERT_TRUE(WaitForIsFailed(*module, std::chrono::seconds(3)));
    std::string error;
    EXPECT_TRUE(module->IsFailed(&error));
    EXPECT_NE(std::string::npos, error.find("Cascade pending-batch wait timeout"));
    EXPECT_TRUE(sink->Snapshot().empty());
    event->SetTestStatusOverride(false);
    pipeline->Stop();
    pipeline->DeInit();
}

TEST(GpuModelInferCascadeTest, HotSwitchKeepsChunksOnOldModelGroup) {
    Config cfg = MakeCascadeConfig("secondary", "classification", 1, 1, 4, 250, 500);
    auto source = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectionAttrBatch>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const std::shared_ptr<GpuEvent> oldEvent = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, oldEvent);
    oldEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);

    const GpuFrame frame = MakeFrame(7, 66);
    std::vector<Detection> detections;
    detections.push_back(MakeDetection(1.0f, 2.0f, 20.0f, 30.0f));
    detections.push_back(MakeDetection(25.0f, 26.0f, 45.0f, 50.0f));
    DetectBatchResult input;
    input.push_back(MakePrimaryResult(frame, 7, 7, detections));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(input)));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 1,
                                       std::chrono::milliseconds(500)));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    GpuModelInferModule::ReloadStatus status = GpuModelInferModule::ReloadStatus::kError;
    std::string error;
    std::thread loader([&]() {
        status = module->ReloadModel(MakeEngineConfig("v-new"), &error);
    });
    loader.join();
    ASSERT_EQ(GpuModelInferModule::ReloadStatus::kOk, status) << error;
    EXPECT_EQ("v-new", module->GetActiveModelVersion());
    const GpuModelInferModule::TestGroupCounts duringDrain = module->GetTestGroupCounts();
    EXPECT_EQ(1u, duringDrain.drainingGroups);
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kBusy,
              module->ReloadModel(MakeEngineConfig("v-third"), &error));
    EXPECT_EQ("v-new", module->GetActiveModelVersion());
    EXPECT_TRUE(sink->Snapshot().empty());

    oldEvent->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));
    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    ASSERT_EQ(2u, output[0].size());
    EXPECT_TRUE(output[0][0].hasSecondary);
    EXPECT_TRUE(output[0][1].hasSecondary);
    EXPECT_EQ("v-secondary", output[0][0].secondaryModelVersion);
    EXPECT_EQ("v-secondary", output[0][1].secondaryModelVersion);
    EXPECT_TRUE(WaitForDrainingCount(*module, 0, std::chrono::seconds(5)));

    const GpuFrame newFrame = MakeFrame(7, 67);
    DetectBatchResult newInput;
    newInput.push_back(MakePrimaryResult(
        newFrame, 7, 7, std::vector<Detection>(1, MakeDetection(1, 2, 20, 30))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(newInput)));
    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    const std::vector<DetectionAttrBatch> after = sink->Snapshot();
    ASSERT_EQ(2u, after.size());
    EXPECT_EQ(67u, after[1][0].frameId);
    EXPECT_EQ("v-new", after[1][0].secondaryModelVersion);
    EXPECT_FALSE(module->IsFailed());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferCascadeTest, PrimaryToSecondaryEndToEndDeliversOnlyFinalBatch) {
    const Config primaryCfg =
        MakeCascadeConfig("primary", "detection", 1, 1, 4, 250, 300, false);
    const Config secondaryCfg =
        MakeCascadeConfig("secondary", "classification");

    auto source = std::make_shared<PassiveSource>("src");
    auto primary = std::make_shared<GpuModelInferModule>("primary");
    auto secondary = std::make_shared<GpuModelInferModule>("secondary");
    auto sink = std::make_shared<FinalOnlySink>("final");
    ASSERT_EQ(ErrorCode::SUCCESS, primary->Configure(primaryCfg));
    ASSERT_EQ(ErrorCode::SUCCESS, secondary->Configure(secondaryCfg));

    PipelineBuilder builder;
    builder.AddModules(source, primary, secondary, sink)
        .Connect(source, primary)
        .Connect(primary, secondary)
        .Connect(secondary, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // 128x64 -> 64x64 gives scaleX=2; x2 must map to > 1 in source coordinates.
    const GpuFrame frame = MakePrimaryDetectionFrame(8, 900, 128, 64);
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(frame)));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));
    // Give an erroneous duplicate or additional primary output time to arrive.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    const std::vector<DetectionAttrBatch> output = sink->Snapshot();
    ASSERT_EQ(1u, output.size());
    EXPECT_EQ(0u, sink->UnexpectedCount());
    EXPECT_FALSE(primary->IsFailed());
    EXPECT_FALSE(secondary->IsFailed());

    bool foundSecondary = false;
    for (std::size_t i = 0; i < output[0].size(); ++i) {
        const DetectionAttr& attr = output[0][i];
        if (!attr.hasSecondary) {
            continue;
        }
        foundSecondary = true;
        EXPECT_TRUE(attr.hasPrimary);
        EXPECT_EQ(DetectionAttrKind::kClassification, attr.kind);
        EXPECT_EQ("v-primary", attr.primaryModelVersion);
        EXPECT_EQ("v-secondary", attr.secondaryModelVersion);
        EXPECT_EQ(4u, attr.classScores.size());
        // Mapping back to the source frame must not leave normalized model
        // coordinates (the 64x64 source would put x2 well above 1.0).
        EXPECT_GT(attr.primary.box.x2, 1.0f);
        EXPECT_LT(attr.primary.box.x1, attr.primary.box.x2);
        EXPECT_LT(attr.primary.box.y1, attr.primary.box.y2);
    }
    EXPECT_TRUE(foundSecondary);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

} // namespace

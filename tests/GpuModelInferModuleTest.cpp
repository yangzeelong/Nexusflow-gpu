#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/modules/GpuModelInferModule.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>
#include <nexusflow_gpu/types/CoordTransform.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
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
        return m_cv.wait_for(lock, timeout, [this, count]() { return m_batches.size() >= count; });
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

Config MakeBaseConfig() {
    Config cfg;
    cfg.Add("backend", std::string("mock"));
    cfg.Add("modelPath", std::string("mock"));
    cfg.Add("modelVersion", std::string("v-test"));
    cfg.Add("deviceId", 0);
    cfg.Add("maxBatchSize", 1);
    cfg.Add("numContexts", 1);
    cfg.Add("maxBufferedFramesPerCamera", 1);
    cfg.Add("bufferPolicy", std::string("dropOldest"));
    cfg.Add("blockWaitTimeoutMs", 250);
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("pollIntervalMs", 1);
    cfg.Add("idleWakeMs", 2);
    cfg.Add("reloadSwitchTimeoutMs", 100);
    cfg.Add("targetWidth", 64);
    cfg.Add("targetHeight", 64);
    cfg.Add("outputName", std::string("input"));
    cfg.Add("postprocessKind", std::string("classification"));
    cfg.Add("format", std::string("xyxy6"));
    cfg.Add("scoreThreshold", 0.25f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 10);
    cfg.Add("nmsBackend", std::string("cpu"));
    cfg.Add("backendOption.mock.input.shape", std::string("-1,3,64,64"));
    cfg.Add("backendOption.mock.output.shape", std::string("-1,4"));
    cfg.Add("backendOption.mock.output.fill", std::string("1.0"));
    return cfg;
}

GpuFrame MakeFrame(std::uint32_t cameraId, std::uint64_t frameId, int width = 64, int height = 64) {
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

    const std::size_t bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    frame.buffer = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    std::vector<std::uint8_t> pixels(bytes, 96);
    if (frame.buffer != nullptr) {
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

TEST(GpuModelInferModuleTest, CoordTransformMapsStretchWithoutClamping) {
    CoordTransform transform;
    transform.srcWidth = 1280;
    transform.srcHeight = 720;
    transform.dstWidth = 640;
    transform.dstHeight = 640;
    transform.scaleX = 2.0f;
    transform.scaleY = 1.125f;

    float x1 = 10.0f;
    float y1 = 20.0f;
    float x2 = 30.0f;
    float y2 = 40.0f;
    transform.MapBoxToSource(x1, y1, x2, y2);
    EXPECT_FLOAT_EQ(20.0f, x1);
    EXPECT_FLOAT_EQ(22.5f, y1);
    EXPECT_FLOAT_EQ(60.0f, x2);
    EXPECT_FLOAT_EQ(45.0f, y2);

    float x = 700.0f;
    float y = 700.0f;
    transform.MapPointToSource(x, y);
    EXPECT_FLOAT_EQ(1400.0f, x);
    EXPECT_FLOAT_EQ(787.5f, y);
}

TEST(GpuModelInferModuleTest, ConfigureRejectsInvalidValuesAndPreservesPreviousConfig) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

    Config badPolicy = MakeBaseConfig();
    badPolicy.Add("bufferPolicy", std::string("not-a-policy"));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badPolicy));

    Config badTimeout = MakeBaseConfig();
    badTimeout.Add("blockWaitTimeoutMs", -1);
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badTimeout));

    Config badBatch = MakeBaseConfig();
    badBatch.Add("maxBatchSize", 0);
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badBatch));

    Config badContexts = MakeBaseConfig();
    badContexts.Add("numContexts", 0);
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badContexts));

    Config badKind = MakeBaseConfig();
    badKind.Add("postprocessKind", std::string("embedding"));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badKind));

    // The first valid configuration is still active after all rejected configurations.
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
    EXPECT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferModuleTest, ClassificationPipelineCarriesCameraIdZeroAndVersion) {
    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<ClassifyBatchResult>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 5))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const std::vector<ClassifyBatchResult> batches = sink->Snapshot();
    ASSERT_EQ(1u, batches.size());
    ASSERT_EQ(1u, batches[0].size());
    const ClassifyResult& result = batches[0][0];
    EXPECT_EQ(0u, result.cameraId);
    EXPECT_EQ(0u, result.streamId);
    EXPECT_EQ(5u, result.frameId);
    EXPECT_EQ("v-test", result.modelVersion);
    EXPECT_NE(nullptr, result.frameRef);
    EXPECT_EQ(0u, result.stamp.key.sourceId);
    EXPECT_EQ(5u, result.stamp.key.frameIndex);
    EXPECT_EQ("v-test", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->GetSnapshot().code);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferModuleTest, DetectionOutputMapsBoxBackToSourceCoordinates) {
    Config cfg = MakeBaseConfig();
    cfg.Add("postprocessKind", std::string("detection"));
    cfg.Add("backendOption.mock.output.shape", std::string("-1,1,6"));
    cfg.Add("backendOption.mock.output.fill", std::string("1.0"));
    cfg.Add("scoreThreshold", 0.0f);

    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<DetectBatchResult>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(7, 11, 128, 64))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const std::vector<DetectBatchResult> batches = sink->Snapshot();
    ASSERT_EQ(1u, batches.size());
    ASSERT_EQ(1u, batches[0].size());
    const DetectResult& result = batches[0][0];
    EXPECT_EQ(7u, result.cameraId);
    EXPECT_EQ(7u, result.streamId);
    EXPECT_EQ(11u, result.frameId);
    EXPECT_EQ("v-test", result.modelVersion);
    EXPECT_EQ(128, result.transform.srcWidth);
    EXPECT_EQ(64, result.transform.srcHeight);
    EXPECT_EQ(64, result.transform.dstWidth);
    EXPECT_EQ(64, result.transform.dstHeight);
    EXPECT_FLOAT_EQ(2.0f, result.transform.scaleX);
    EXPECT_FLOAT_EQ(1.0f, result.transform.scaleY);
    ASSERT_FALSE(result.detections.empty());
    // Mock fill=1.0 gives box (1,1,1,1) in 64x64 dst space. Source width
    // 128->64 gives scaleX=2, while source height 64->64 gives scaleY=1, so
    // stretch mapping produces (2,1,2,1) without clamping.
    EXPECT_FLOAT_EQ(2.0f, result.detections[0].box.x1);
    EXPECT_FLOAT_EQ(1.0f, result.detections[0].box.y1);
    EXPECT_FLOAT_EQ(2.0f, result.detections[0].box.x2);
    EXPECT_FLOAT_EQ(1.0f, result.detections[0].box.y2);
    EXPECT_NE(nullptr, result.frameRef);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferModuleTest, BlockTimeoutIsExplicitAndCountsPendingFrame) {
    Config cfg = MakeBaseConfig();
    cfg.Add("bufferPolicy", std::string("block"));
    cfg.Add("blockWaitTimeoutMs", 30);
    cfg.Add("maxBatchWaitMs", 0);

    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);

    // 1) submits into the held context; 2) fills the per-camera buffer;
    // 3) has nowhere to go and must time out explicitly instead of dropping.
    Message first = MakeMessage(MakeFrame(0, 1));
    ASSERT_NO_THROW(module->Process(first));
    Message second = MakeMessage(MakeFrame(0, 2));
    ASSERT_NO_THROW(module->Process(second));
    Message third = MakeMessage(MakeFrame(0, 3));
    EXPECT_THROW(module->Process(third), std::runtime_error);

    std::string error;
    EXPECT_TRUE(module->IsFailed(&error));
    EXPECT_NE(std::string::npos, error.find("Block wait timeout"));
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kInvalidState,
              module->ReloadModel(ModelEngineConfig()));

    event->SetTestStatusOverride(false);
    // DeInit is the only blocking GPU cleanup point under Option B.
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    EXPECT_FALSE(module->IsFailed());
}

TEST(GpuModelInferModuleTest, DeInitWaitsForHeldGpuJobAndReleasesContexts) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
    std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);

    Message frame = MakeMessage(MakeFrame(0, 9));
    ASSERT_NO_THROW(module->Process(frame));
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeGroups);
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeContexts);

    event->SetTestStatusOverride(false);
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    const GpuModelInferModule::TestGroupCounts counts = module->GetTestGroupCounts();
    EXPECT_EQ(0u, counts.activeGroups);
    EXPECT_EQ(0u, counts.activeContexts);
    EXPECT_EQ(0u, counts.drainingGroups);
    EXPECT_EQ(0u, counts.drainingContexts);
}

TEST(GpuModelInferModuleTest, MultipleContextsEmitInCompletionOrder) {
    Config cfg = MakeBaseConfig();
    cfg.Add("numContexts", 2);
    cfg.Add("maxBufferedFramesPerCamera", 2);

    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<ClassifyBatchResult>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const GpuModelInferModule::TestGroupCounts initialCounts = module->GetTestGroupCounts();
    EXPECT_EQ(1u, initialCounts.activeGroups);
    EXPECT_EQ(2u, initialCounts.activeContexts);

    std::shared_ptr<GpuEvent> slot0 = module->GetTestActiveCompletionEvent(0);
    std::shared_ptr<GpuEvent> slot1 = module->GetTestActiveCompletionEvent(1);
    ASSERT_NE(nullptr, slot0);
    ASSERT_NE(nullptr, slot1);
    ASSERT_NE(slot0, slot1);
    slot0->SetTestStatusOverride(true, GpuEventStatus::kPending);

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(1, 10))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(2, 11))));

    // Frame 10 occupies context 0 and stays pending. Frame 11 must run on
    // context 1 and be emitted first; completion order is not reordered.
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));
    std::vector<ClassifyBatchResult> batches = sink->Snapshot();
    ASSERT_EQ(1u, batches[0].size());
    EXPECT_EQ(11u, batches[0][0].frameId);
    EXPECT_EQ(2u, batches[0][0].cameraId);

    slot0->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    batches = sink->Snapshot();
    ASSERT_EQ(2u, batches.size());
    ASSERT_EQ(1u, batches[1].size());
    EXPECT_EQ(10u, batches[1][0].frameId);
    EXPECT_EQ(1u, batches[1][0].cameraId);
    EXPECT_FALSE(module->IsFailed());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferModuleTest, BlockWaitMakesRoomWithoutDroppingFrames) {
    Config cfg = MakeBaseConfig();
    cfg.Add("bufferPolicy", std::string("block"));
    cfg.Add("blockWaitTimeoutMs", 2000);
    cfg.Add("numContexts", 1);
    cfg.Add("maxBufferedFramesPerCamera", 1);

    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<ClassifyBatchResult>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 20))));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 21))));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 22))));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_EQ(0u, sink->Snapshot().size());
    EXPECT_FALSE(module->IsFailed());

    event->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(3, std::chrono::seconds(5)));
    std::vector<ClassifyBatchResult> batches = sink->Snapshot();
    ASSERT_EQ(3u, batches.size());
    for (std::size_t i = 0; i < batches.size(); ++i) {
        ASSERT_EQ(1u, batches[i].size());
        EXPECT_EQ(20u + i, batches[i][0].frameId);
        EXPECT_EQ(0u, batches[i][0].cameraId);
        EXPECT_EQ("v-test", batches[i][0].modelVersion);
    }
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->GetSnapshot().code);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferModuleTest, IdleDeadlineAdvancesWhenPartialBatchDueButAllContextsBusy) {
    Config cfg = MakeBaseConfig();
    cfg.Add("maxBatchSize", 2);
    cfg.Add("numContexts", 1);
    cfg.Add("maxBufferedFramesPerCamera", 4);
    cfg.Add("maxBatchWaitMs", 5);
    cfg.Add("pollIntervalMs", 50);
    cfg.Add("idleWakeMs", 200);

    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);

    // Frame 1 flushes as a due partial batch and occupies the only context.
    Message first = MakeMessage(MakeFrame(0, 1));
    ASSERT_NO_THROW(module->Process(first));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    module->OnIdleTimeout();

    // Frame 2 is buffered; its partial-batch deadline expires while the only
    // context is still held pending.
    Message second = MakeMessage(MakeFrame(0, 2));
    ASSERT_NO_THROW(module->Process(second));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    module->OnIdleTimeout();

    const auto before = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point deadline;
    ASSERT_TRUE(module->GetNextIdleDeadline(deadline));
    // Regression: when the partial batch is due but every context is busy, the
    // deadline must advance to the next poll/idle wake instead of returning an
    // already-expired "now" that makes the worker busy-spin.
    const auto delta = deadline - before;
    EXPECT_GE(delta, std::chrono::milliseconds(20));
    EXPECT_LE(delta, std::chrono::milliseconds(100));
    EXPECT_FALSE(module->IsFailed());

    event->SetTestStatusOverride(false);
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferModuleTest, PreprocessSubmitValidationFailureSyncsBeforeReleasingFrames) {
    Config cfg = MakeBaseConfig();
    cfg.Add("maxBatchSize", 2);
    cfg.Add("maxBufferedFramesPerCamera", 4);
    cfg.Add("maxBatchWaitMs", 20);
    cfg.Add("pollIntervalMs", 5);
    cfg.Add("idleWakeMs", 10);
    // Fill mode keeps Load valid, while the static output batch of 2 makes
    // InferContext::Submit reject a partial batch of 1 after preprocess has
    // already enqueued its kernel on the context stream.
    cfg.Add("backendOption.mock.output.shape", std::string("2,4"));

    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    Message frame = MakeMessage(MakeFrame(0, 1));
    ASSERT_NO_THROW(module->Process(frame));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    EXPECT_THROW(module->OnIdleTimeout(), std::runtime_error);

    std::string error;
    EXPECT_TRUE(module->IsFailed(&error));
    EXPECT_NE(std::string::npos, error.find("static batch 2 does not match input batch size 1"));
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferModuleTest, PipelineStopDoesNotWaitForPendingGpuJob) {
    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<CaptureSink<ClassifyBatchResult>>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::shared_ptr<GpuEvent> event = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, event);
    event->SetTestStatusOverride(true, GpuEventStatus::kPending);
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 30))));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const auto start = std::chrono::steady_clock::now();
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_LT(elapsed, std::chrono::seconds(1));
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(0u, sink->Snapshot().size());

    // Option B: DeInit is where the held GPU job is waited and released.
    event->SetTestStatusOverride(false);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_EQ(0u, module->GetTestGroupCounts().activeGroups);
}

} // namespace

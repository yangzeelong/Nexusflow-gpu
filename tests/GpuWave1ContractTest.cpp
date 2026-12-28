#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class TensorCaptureSink : public Module {
public:
    explicit TensorCaptureSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<GpuTensor>()) {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_tensors.push_back(inputMessage.Borrow<GpuTensor>());
            m_cv.notify_all();
        }
    }

    bool WaitForCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_tensors.size() >= count; });
    }

    GpuTensor GetTensor(std::size_t idx) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_tensors[idx];
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<GpuTensor> m_tensors;
};

class DetectionBatchSink : public Module {
public:
    DetectionBatchSink(std::string name, std::promise<DetectionBatch>& promise)
        : Module(std::move(name)), m_promise(promise) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<DetectionBatch>()) {
            m_promise.set_value(inputMessage.Borrow<DetectionBatch>());
        }
    }

private:
    std::promise<DetectionBatch>& m_promise;
};

class MultiOutputSink : public Module {
public:
    MultiOutputSink(std::string name, std::promise<GpuMultiOutput>& promise)
        : Module(std::move(name)), m_promise(promise) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<GpuMultiOutput>()) {
            m_promise.set_value(inputMessage.Borrow<GpuMultiOutput>());
        }
    }

private:
    std::promise<GpuMultiOutput>& m_promise;
};

/// Fake packed YOLOv8 engine: consumes B input tensors and produces 1 packed
/// [B, 5, 1] output tensor whose box cx encodes the input's first float so tests
/// can verify both identity and data alignment.
class PackedYoloV8FakeEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "fake_packed_yolov8"; }

    ErrorCode Load(const InferenceEngineConfig& config) override {
        m_deviceId = config.deviceId;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    void Unload() override { m_loaded = false; }
    bool IsLoaded() const override { return m_loaded; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override { return {}; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return {}; }

    ErrorCode
    InferAsync(const std::vector<GpuTensor>& inputs, std::vector<GpuTensor>& outputs, GpuStream& stream) override {
        if (!m_loaded || inputs.empty()) {
            return ErrorCode::FAILURE;
        }
        const std::size_t B = inputs.size();
        const std::size_t C = 5;  // 4 box + 1 class
        const std::size_t A = 1;
        std::vector<float> packedData(B * C * A, 0.0f);
        for (std::size_t b = 0; b < B; ++b) {
            float tag = 0.0f;
            if (!inputs[b].buffer->CopyToHost(&tag, sizeof(float), &stream) || !stream.Synchronize()) {
                return ErrorCode::FAILURE;
            }
            float* base = packedData.data() + b * C * A;
            base[0] = tag;    // cx = tag
            base[1] = 20.0f;  // cy
            base[2] = 10.0f;  // w
            base[3] = 10.0f;  // h
            base[4] = 0.90f;  // score
        }

        GpuTensor out;
        out.name = "yolov8_packed";
        out.dtype = DataType::kFloat32;
        out.shape = {static_cast<std::int64_t>(B), static_cast<std::int64_t>(C), static_cast<std::int64_t>(A)};
        // Deliberately stamp only slot 0's frameId (like TensorRT does).
        out.frameId = inputs[0].frameId;
        out.streamId = inputs[0].streamId;
        out.buffer = GpuBuffer::Allocate(packedData.size() * sizeof(float), m_deviceId, MemoryType::kDevice);
        if (!out.buffer || !out.buffer->CopyFromHost(packedData.data(), packedData.size() * sizeof(float), &stream)) {
            return ErrorCode::FAILURE;
        }
        outputs.clear();
        outputs.push_back(std::move(out));
        return ErrorCode::SUCCESS;
    }

private:
    int m_deviceId = 0;
    bool m_loaded = false;
};

/// Fake multi-head single-frame engine: produces 2 named output tensors per input.
class MultiHeadFakeEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "fake_multi_head"; }

    ErrorCode Load(const InferenceEngineConfig& config) override {
        m_deviceId = config.deviceId;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    void Unload() override { m_loaded = false; }
    bool IsLoaded() const override { return m_loaded; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override { return {}; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return {}; }

    ErrorCode
    InferAsync(const std::vector<GpuTensor>& inputs, std::vector<GpuTensor>& outputs, GpuStream& stream) override {
        if (!m_loaded || inputs.size() != 1) {
            return ErrorCode::FAILURE;
        }
        outputs.clear();
        const char* names[2] = {"boxes", "masks"};
        for (int h = 0; h < 2; ++h) {
            GpuTensor out;
            out.name = names[h];
            out.dtype = DataType::kFloat32;
            out.shape = {1, 4};
            out.buffer = GpuBuffer::Allocate(4 * sizeof(float), m_deviceId, MemoryType::kDevice);
            if (!out.buffer) {
                return ErrorCode::FAILURE;
            }
            float vals[4] = {static_cast<float>(h + 1), 2.0f, 3.0f, 4.0f};
            if (!out.buffer->CopyFromHost(vals, sizeof(vals), &stream)) {
                return ErrorCode::FAILURE;
            }
            outputs.push_back(std::move(out));
        }
        return ErrorCode::SUCCESS;
    }

private:
    int m_deviceId = 0;
    bool m_loaded = false;
};

/// Exposes protected GpuModuleBase helpers for direct contract unit tests.
class TestableGpuStage : public GpuModuleBase {
public:
    explicit TestableGpuStage(std::string name) : GpuModuleBase(std::move(name)) {}

    void SetNextInputEvent(std::shared_ptr<GpuEvent> ev) { m_nextInputEvent = std::move(ev); }
    void SetNextRetained(std::shared_ptr<GpuBuffer> buf, std::shared_ptr<GpuEvent> ev) {
        m_nextRetainBuf = std::move(buf);
        m_nextRetainEvent = std::move(ev);
    }

    std::size_t GetRetainedCount() const { return RetainedInputCount(); }

protected:
    void ProcessGpu(Message& /*inputMessage*/, GpuStream& /*stream*/) override {
        if (m_nextInputEvent) {
            auto ev = m_nextInputEvent;
            m_nextInputEvent.reset();
            RequireInputReady(ev);
        }
        if (m_nextRetainBuf && m_nextRetainEvent) {
            RetainInputUntil(m_nextRetainBuf, m_nextRetainEvent);
            m_nextRetainBuf.reset();
            m_nextRetainEvent.reset();
        }
    }

private:
    std::shared_ptr<GpuEvent> m_nextInputEvent;
    std::shared_ptr<GpuBuffer> m_nextRetainBuf;
    std::shared_ptr<GpuEvent> m_nextRetainEvent;
};

// -----------------------------------------------------------------------------
// 1. Completion-aware GpuMemoryPool: pending does not reuse, ready recycles once,
//    error poisons and never returns to freeLists.
// -----------------------------------------------------------------------------
TEST(GpuWave1ContractTest, MemoryPoolDefersPendingRecyclesOnceAndPoisonsError) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuMemoryPool pool(0, 0);

    auto pendingEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, pendingEv);
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kPending);
    EXPECT_EQ(GpuEventStatus::kPending, pendingEv->QueryStatus());
    EXPECT_FALSE(pendingEv->Query());

    void* ptr1 = nullptr;
    {
        auto b1 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b1);
        ptr1 = b1->Data();
        b1->AttachCompletionEvent(pendingEv);
        EXPECT_EQ(1u, b1->CompletionEventCount());
    }

    // Last shared_ptr dropped while event is kPending: must NOT be recycled yet.
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(0u, stats.inUseBuffers);
        EXPECT_EQ(0u, stats.cachedBuffers);
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.recycledTotal);
        EXPECT_EQ(0u, stats.poisonedBuffersTotal);
    }

    // Acquiring same bucket while still kPending must allocate a fresh buffer (no reuse of ptr1).
    auto b2 = pool.Acquire(512, MemoryType::kDevice);
    ASSERT_NE(nullptr, b2);
    EXPECT_NE(ptr1, b2->Data());
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(0u, stats.hitsTotal);
        EXPECT_EQ(2u, stats.missesTotal);
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.recycledTotal);
    }

    // Mark event kReady: next Acquire reaps ptr1 once and reuses it.
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kReady);
    EXPECT_EQ(GpuEventStatus::kReady, pendingEv->QueryStatus());
    EXPECT_TRUE(pendingEv->Query());

    {
        auto b3 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b3);
        EXPECT_EQ(ptr1, b3->Data());

        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.hitsTotal);
        EXPECT_EQ(1u, stats.recycledTotal);
        EXPECT_EQ(0u, stats.retiringBuffers);
    }
    // b3 dropped (no pending event) -> recycled into freeLists (recycledTotal == 2).
    b2.reset();

    pool.Trim();
    auto statsAfterTrim = pool.GetStats();
    EXPECT_EQ(0u, statsAfterTrim.cachedBuffers);
    EXPECT_EQ(0u, statsAfterTrim.retiringBuffers);

    // Direct kError on retire -> poisoned immediately, never enters freeLists.
    auto errEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, errEv);
    errEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    EXPECT_EQ(GpuEventStatus::kError, errEv->QueryStatus());
    EXPECT_FALSE(errEv->Query());

    {
        auto b4 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b4);
        b4->AttachCompletionEvent(errEv);
    }
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
        EXPECT_EQ(0u, stats.retiringBuffers);
    }

    // Pending -> later flips to kError -> poisoned on Trim/Acquire, never returns to freeLists.
    auto delayedErrEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, delayedErrEv);
    delayedErrEv->SetTestStatusOverride(true, GpuEventStatus::kPending);
    {
        auto b5 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b5);
        b5->AttachCompletionEvent(delayedErrEv);
    }
    EXPECT_EQ(1u, pool.GetStats().retiringBuffers);

    delayedErrEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    pool.Trim();
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(2u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
        EXPECT_EQ(0u, stats.retiringBuffers);
    }
}

// -----------------------------------------------------------------------------
// 2. GpuPreprocess independent input retention without FrameCache + GpuModuleBase
//    RequireInputReady / ReapRetainedInputs error propagation.
// -----------------------------------------------------------------------------
TEST(GpuWave1ContractTest, GpuPreprocessRetainsInputIndependentlyWithoutFrameCache) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<PassiveSource>("src");
    auto preprocess = std::make_shared<GpuPreprocessModule>("prep_retain");
    Config cfg;
    cfg.Add("targetWidth", 4);
    cfg.Add("targetHeight", 4);
    ASSERT_EQ(ErrorCode::SUCCESS, preprocess->Configure(cfg));
    auto sink = std::make_shared<TensorCaptureSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, preprocess, sink).Connect(src, preprocess).Connect(preprocess, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto makeFrame = [](std::uint64_t id) {
        GpuFrame f;
        f.width = 4;
        f.height = 4;
        f.format = PixelFormat::kRGB8;
        f.frameId = id;
        f.streamId = 1;
        f.buffer = GpuBuffer::Allocate(4 * 4 * 3, 0, MemoryType::kDevice);
        EXPECT_NE(nullptr, f.buffer);
        return f;
    };

    std::weak_ptr<GpuBuffer> weakFirstBuf;
    std::shared_ptr<GpuEvent> firstReadyEvent;
    {
        GpuFrame f1 = makeFrame(10);
        weakFirstBuf = f1.buffer;
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(f1))));
        ASSERT_TRUE(sink->WaitForCount(1u, std::chrono::seconds(5)));
        firstReadyEvent = sink->GetTensor(0).readyEvent;
        ASSERT_NE(nullptr, firstReadyEvent);
        // Simulate GPU kernel still in-flight when msg1 and f1 have left the caller.
        firstReadyEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);
    }

    // No FrameCache exists anywhere, yet first input buffer MUST still be alive!
    EXPECT_FALSE(weakFirstBuf.expired());

    // Process a second frame while first event is still kPending -> first buffer stays alive.
    {
        GpuFrame f2 = makeFrame(20);
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(f2))));
        ASSERT_TRUE(sink->WaitForCount(2u, std::chrono::seconds(5)));
    }
    EXPECT_FALSE(weakFirstBuf.expired());

    // Mark first event kReady and process a third frame -> first buffer is reaped and freed!
    firstReadyEvent->SetTestStatusOverride(true, GpuEventStatus::kReady);
    {
        GpuFrame f3 = makeFrame(30);
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(f3))));
        ASSERT_TRUE(sink->WaitForCount(3u, std::chrono::seconds(5)));
    }
    EXPECT_TRUE(weakFirstBuf.expired());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuWave1ContractTest, GpuModuleBaseErrorPropagationAndNoPermanentBreakOnReap) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<PassiveSource>("src");
    auto stage = std::make_shared<TestableGpuStage>("err_stage");
    PipelineBuilder builder;
    builder.AddModules(src, stage).Connect(src, stage);
    auto pipeline = builder.Build(4);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    // 1. RequireInputReady throws and increments gpuSyncErrorsTotal on kError event.
    auto badInEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, badInEv);
    badInEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    stage->SetNextInputEvent(badInEv);
    Message dummy = MakeMessage(1);
    EXPECT_THROW(stage->Process(dummy), std::runtime_error);

    CounterSnapshot syncErrors;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("err_stage.gpuSyncErrorsTotal", syncErrors));
    EXPECT_EQ(1u, syncErrors.total);

    // 2. RetainInputUntil with an event that flips to kError throws on next Process()
    //    entry AND removes the failed entry (no permanent break / wedge).
    auto buf1 = GpuBuffer::Allocate(64, 0, MemoryType::kDevice);
    auto ev1 = GpuEvent::Create(0, false);
    ev1->SetTestStatusOverride(true, GpuEventStatus::kPending);
    stage->SetNextRetained(buf1, ev1);
    EXPECT_NO_THROW(stage->Process(dummy));
    EXPECT_EQ(1u, stage->GetRetainedCount());

    ev1->SetTestStatusOverride(true, GpuEventStatus::kError);
    EXPECT_THROW(stage->Process(dummy), std::runtime_error);
    EXPECT_EQ(0u, stage->GetRetainedCount());

    ASSERT_TRUE(ctx->GetMetrics().GetCounter("err_stage.gpuSyncErrorsTotal", syncErrors));
    EXPECT_EQ(2u, syncErrors.total);

    // Subsequent Process() succeeds because the failed entry was drained.
    EXPECT_NO_THROW(stage->Process(dummy));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// -----------------------------------------------------------------------------
// 3. Non-consecutive frameIndex (0, 5, 100) preserved across single-route and
//    multi-route Batcher -> Infer -> Postprocess (plus shape[0] & xyxy6 checks).
// -----------------------------------------------------------------------------
TEST(GpuWave1ContractTest, NonConsecutiveFrameIndexPreservedAcrossSingleAndMultiRoute) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::vector<std::uint64_t> kFrameIndices = {0ull, 5ull, 100ull};

    // --- Case A: Single-route (routeCount=0, maxBatchSize=3) with packed YOLOv8 engine ---
    {
        Config batchCfg;
        batchCfg.Add("maxBatchSize", 3);
        batchCfg.Add("routeCount", 0);

        Config postCfg;
        postCfg.Add("format", std::string("yolov8"));
        postCfg.Add("scoreThreshold", 0.5f);
        postCfg.Add("nmsIouThreshold", 0.45f);
        postCfg.Add("maxDetections", 10);

        std::promise<DetectionBatch> promise;
        auto future = promise.get_future();

        auto src = std::make_shared<PassiveSource>("src");
        auto batcher = std::make_shared<GpuBatcherModule>("batcher_sr");
        ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(batchCfg));
        auto infer = std::make_shared<GpuInferModule>("infer_sr");
        infer->SetEngine(std::unique_ptr<IInferenceEngine>(new PackedYoloV8FakeEngine()));
        auto post = std::make_shared<GpuPostprocessModule>("post_sr");
        ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(postCfg));
        auto sink = std::make_shared<DetectionBatchSink>("sink_sr", promise);

        PipelineBuilder builder;
        builder.AddModules(src, batcher, infer, post, sink)
            .Connect(src, batcher)
            .Connect(batcher, infer)
            .Connect(infer, post)
            .Connect(post, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        for (std::size_t i = 0; i < kFrameIndices.size(); ++i) {
            GpuTensor t;
            t.name = "input";
            t.shape = {1, 4};
            t.dtype = DataType::kFloat32;
            t.stamp.key.sourceId = 0;
            t.stamp.key.epoch = 0;
            t.stamp.key.frameIndex = kFrameIndices[i];
            t.frameId = kFrameIndices[i];
            t.streamId = 0;
            t.buffer = GpuBuffer::Allocate(4 * sizeof(float), 0, MemoryType::kDevice);
            ASSERT_NE(nullptr, t.buffer);
            float vals[4] = {10.0f + static_cast<float>(kFrameIndices[i]), 0.0f, 0.0f, 0.0f};
            ASSERT_TRUE(t.buffer->CopyFromHost(vals, sizeof(vals)));
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));
        }

        ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
        DetectionBatch out = future.get();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        ASSERT_EQ(3u, out.items.size());
        EXPECT_TRUE(out.routeIds.empty());
        for (std::size_t i = 0; i < kFrameIndices.size(); ++i) {
            EXPECT_EQ(kFrameIndices[i], out.items[i].frameId);
            EXPECT_EQ(kFrameIndices[i], out.items[i].stamp.key.frameIndex);
            EXPECT_EQ(0u, out.items[i].stamp.key.epoch);
            ASSERT_EQ(1u, out.items[i].detections.size());
            const float expectedCx = 10.0f + static_cast<float>(kFrameIndices[i]);
            EXPECT_FLOAT_EQ(expectedCx - 5.0f, out.items[i].detections[0].box.x1);
        }
    }

    // --- Case B: Multi-route (routeCount=3, maxBatchSize=3) with packed YOLOv8 engine ---
    {
        Config batchCfg;
        batchCfg.Add("maxBatchSize", 3);
        batchCfg.Add("routeCount", 3);

        Config postCfg;
        postCfg.Add("format", std::string("yolov8"));
        postCfg.Add("scoreThreshold", 0.5f);
        postCfg.Add("nmsIouThreshold", 0.45f);
        postCfg.Add("maxDetections", 10);

        std::promise<DetectionBatch> promise;
        auto future = promise.get_future();

        auto src = std::make_shared<PassiveSource>("src");
        auto batcher = std::make_shared<GpuBatcherModule>("batcher_mr");
        ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(batchCfg));
        auto infer = std::make_shared<GpuInferModule>("infer_mr");
        infer->SetEngine(std::unique_ptr<IInferenceEngine>(new PackedYoloV8FakeEngine()));
        auto post = std::make_shared<GpuPostprocessModule>("post_mr");
        ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(postCfg));
        auto sink = std::make_shared<DetectionBatchSink>("sink_mr", promise);

        PipelineBuilder builder;
        builder.AddModules(src, batcher, infer, post, sink)
            .Connect(src, batcher)
            .Connect(batcher, infer)
            .Connect(infer, post)
            .Connect(post, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        // Deliver out-of-order routes: route 2 (frame 100), route 0 (frame 0), route 1 (frame 5).
        const std::uint32_t sendOrder[3] = {2u, 0u, 1u};
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t route = sendOrder[k];
            GpuTensor t;
            t.name = "input";
            t.shape = {1, 4};
            t.dtype = DataType::kFloat32;
            t.stamp.key.sourceId = route;
            t.stamp.key.epoch = 0;
            t.stamp.key.frameIndex = kFrameIndices[route];
            t.frameId = kFrameIndices[route];
            t.streamId = route;
            t.buffer = GpuBuffer::Allocate(4 * sizeof(float), 0, MemoryType::kDevice);
            ASSERT_NE(nullptr, t.buffer);
            float vals[4] = {10.0f + static_cast<float>(kFrameIndices[route]), 0.0f, 0.0f, 0.0f};
            ASSERT_TRUE(t.buffer->CopyFromHost(vals, sizeof(vals)));
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));
        }

        ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
        DetectionBatch out = future.get();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        ASSERT_EQ(3u, out.items.size());
        EXPECT_EQ((std::vector<std::uint32_t>{0u, 1u, 2u}), out.routeIds);
        for (std::size_t route = 0; route < 3; ++route) {
            EXPECT_EQ(kFrameIndices[route], out.items[route].frameId);
            EXPECT_EQ(kFrameIndices[route], out.items[route].stamp.key.frameIndex);
            EXPECT_EQ(static_cast<std::uint32_t>(route), out.items[route].streamId);
            ASSERT_EQ(1u, out.items[route].detections.size());
            const float expectedCx = 10.0f + static_cast<float>(kFrameIndices[route]);
            EXPECT_FLOAT_EQ(expectedCx - 5.0f, out.items[route].detections[0].box.x1);
        }
    }
}

TEST(GpuWave1ContractTest, PostprocessValidatesShape0AndXyxy6BatchStrategy) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // 1. xyxy6 3D [B=3, R=1, 6] splits cleanly preserving {0, 5, 100}.
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto post = std::make_shared<GpuPostprocessModule>("post_xyxy6_3d");
        Config cfg;
        cfg.Add("format", std::string("xyxy6"));
        cfg.Add("scoreThreshold", 0.5f);
        ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));

        std::promise<DetectionBatch> promise;
        auto future = promise.get_future();
        auto sink = std::make_shared<DetectionBatchSink>("sink", promise);

        PipelineBuilder builder;
        builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        const std::vector<float> rows = {
            1.0f,
            2.0f,
            10.0f,
            20.0f,
            0.90f,
            0.0f,
            3.0f,
            4.0f,
            30.0f,
            40.0f,
            0.85f,
            1.0f,
            5.0f,
            6.0f,
            50.0f,
            60.0f,
            0.80f,
            2.0f,
        };
        GpuTensor packed;
        packed.shape = {3, 1, 6};
        packed.dtype = DataType::kFloat32;
        packed.buffer = GpuBuffer::Allocate(rows.size() * sizeof(float), 0, MemoryType::kDevice);
        ASSERT_TRUE(packed.buffer->CopyFromHost(rows.data(), rows.size() * sizeof(float)));

        GpuBatch batch;
        batch.batchId = 9;
        batch.packedOutputs.push_back(std::move(packed));
        const std::uint64_t ids[3] = {0ull, 5ull, 100ull};
        for (int i = 0; i < 3; ++i) {
            GpuBatchItem item;
            item.kind = GpuBatchItemKind::kTensor;
            item.stamp.key.frameIndex = ids[i];
            batch.items.push_back(std::move(item));
        }

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));

        ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
        DetectionBatch out = future.get();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        ASSERT_EQ(3u, out.items.size());
        EXPECT_EQ(0ull, out.items[0].frameId);
        EXPECT_EQ(5ull, out.items[1].frameId);
        EXPECT_EQ(100ull, out.items[2].frameId);
        EXPECT_EQ(0, out.items[0].detections[0].classId);
        EXPECT_EQ(1, out.items[1].detections[0].classId);
        EXPECT_EQ(2, out.items[2].detections[0].classId);
    }

    // 2. xyxy6 2D [2, 6] with packed B=2 must throw explicitly.
    {
        auto post = std::make_shared<GpuPostprocessModule>("post_xyxy6_2d_err");
        Config cfg;
        cfg.Add("format", std::string("xyxy6"));
        ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));
        ASSERT_EQ(ErrorCode::SUCCESS, post->Init());

        std::vector<float> rows(12, 0.0f);
        GpuTensor packed;
        packed.shape = {2, 6};
        packed.dtype = DataType::kFloat32;
        packed.buffer = GpuBuffer::Allocate(rows.size() * sizeof(float), 0, MemoryType::kDevice);
        ASSERT_TRUE(packed.buffer->CopyFromHost(rows.data(), rows.size() * sizeof(float)));

        GpuBatch batch;
        batch.packedOutputs.push_back(std::move(packed));
        batch.items.resize(2);

        Message msg = MakeMessage(std::move(batch));
        EXPECT_THROW(post->Process(msg), std::runtime_error);
        ASSERT_EQ(ErrorCode::SUCCESS, post->DeInit());
    }

    // 3. yolov8 shape[0] mismatch (tensor B=2 vs 3 GpuBatchItems) must throw.
    {
        auto post = std::make_shared<GpuPostprocessModule>("post_yolo_mismatch");
        Config cfg;
        cfg.Add("format", std::string("yolov8"));
        ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));
        ASSERT_EQ(ErrorCode::SUCCESS, post->Init());

        std::vector<float> data(2 * 5 * 2, 0.0f);
        GpuTensor packed;
        packed.shape = {2, 5, 2};
        packed.dtype = DataType::kFloat32;
        packed.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
        ASSERT_TRUE(packed.buffer->CopyFromHost(data.data(), data.size() * sizeof(float)));

        GpuBatch batch;
        batch.packedOutputs.push_back(std::move(packed));
        batch.items.resize(3);

        Message msg = MakeMessage(std::move(batch));
        EXPECT_THROW(post->Process(msg), std::runtime_error);
        ASSERT_EQ(ErrorCode::SUCCESS, post->DeInit());
    }
}

// -----------------------------------------------------------------------------
// 4. Single-frame multi-head output preserves FrameStamp via GpuMultiOutput.
// -----------------------------------------------------------------------------
TEST(GpuWave1ContractTest, SingleFrameMultiOutputPreservesFrameStamp) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::promise<GpuMultiOutput> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto infer = std::make_shared<GpuInferModule>("multi_head_infer");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new MultiHeadFakeEngine()));
    auto sink = std::make_shared<MultiOutputSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    FrameStamp expectedStamp;
    expectedStamp.key.sourceId = 3u;
    expectedStamp.key.epoch = 0ull;
    expectedStamp.key.frameIndex = 42ull;
    expectedStamp.ptsUs = 999000;

    GpuTensor inTensor;
    inTensor.name = "input";
    inTensor.shape = {1, 4};
    inTensor.dtype = DataType::kFloat32;
    inTensor.stamp = expectedStamp;
    inTensor.frameId = expectedStamp.key.frameIndex;
    inTensor.streamId = expectedStamp.key.sourceId;
    inTensor.buffer = GpuBuffer::Allocate(4 * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, inTensor.buffer);

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(inTensor))));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    GpuMultiOutput out = future.get();
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_EQ(expectedStamp, out.stamp);
    ASSERT_EQ(2u, out.outputs.size());
    EXPECT_NE(nullptr, out.readyEvent);
    EXPECT_EQ("boxes", out.outputs[0].name);
    EXPECT_EQ("masks", out.outputs[1].name);
    for (std::size_t i = 0; i < out.outputs.size(); ++i) {
        EXPECT_EQ(expectedStamp, out.outputs[i].stamp);
        EXPECT_EQ(42ull, out.outputs[i].frameId);
        EXPECT_EQ(3u, out.outputs[i].streamId);
    }

    // Verify CloneAble<GpuMultiOutput> preserves stamp and deep-clones buffers.
    Message origMsg = MakeMessage(std::move(out));
    Message clonedMsg = origMsg.Clone();
    ASSERT_TRUE(clonedMsg.HasType<GpuMultiOutput>());
    EXPECT_EQ(expectedStamp, clonedMsg.Borrow<GpuMultiOutput>().stamp);
    ASSERT_EQ(2u, clonedMsg.Borrow<GpuMultiOutput>().outputs.size());
    EXPECT_NE(origMsg.Borrow<GpuMultiOutput>().outputs[0].buffer->Id(),
              clonedMsg.Borrow<GpuMultiOutput>().outputs[0].buffer->Id());
}

// -----------------------------------------------------------------------------
// 5. GpuPosePostprocessModule explicitly rejects GpuBatch and increments
//    unsupportedBatchTotal.
// -----------------------------------------------------------------------------
TEST(GpuWave1ContractTest, GpuPosePostprocessRejectsGpuBatchAndCountsMetric) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<PassiveSource>("src");
    auto posePost = std::make_shared<GpuPosePostprocessModule>("pose_reject");
    PipelineBuilder builder;
    builder.AddModules(src, posePost).Connect(src, posePost);
    auto pipeline = builder.Build(4);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    GpuBatch batch;
    batch.batchId = 1;
    GpuBatchItem item;
    item.kind = GpuBatchItemKind::kTensor;
    batch.items.push_back(std::move(item));

    Message msg = MakeMessage(std::move(batch));
    EXPECT_THROW(posePost->Process(msg), std::runtime_error);

    CounterSnapshot unsupported;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("pose_reject.unsupportedBatchTotal", unsupported));
    EXPECT_EQ(1u, unsupported.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// -----------------------------------------------------------------------------
// 6. Mixed kError + kPending completion events on one pooled buffer: must stay
//    in retiringQueue until kPending finishes, then poison & never reuse.
// -----------------------------------------------------------------------------
TEST(GpuWave1ContractTest, MemoryPoolMixedErrorAndPendingWaitsBeforePoison) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuMemoryPool pool(0, 0);
    auto errEv = GpuEvent::Create(0, false);
    auto pendingEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, errEv);
    ASSERT_NE(nullptr, pendingEv);
    errEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kPending);

    {
        auto buf = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, buf);
        // Attach kError FIRST, kPending SECOND to catch early-return bugs.
        buf->AttachCompletionEvent(errEv);
        buf->AttachCompletionEvent(pendingEv);
    }

    // While pendingEv is still kPending, buffer MUST remain retiring (NOT freed/poisoned).
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
    }

    // Reap via Acquire while pendingEv is still kPending: still must stay retiring.
    auto other = pool.Acquire(512, MemoryType::kDevice);
    ASSERT_NE(nullptr, other);
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.poisonedBuffersTotal);
    }
    other.reset();

    // Once pendingEv completes, Reap/Trim must poison the buffer (never recycle it).
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kReady);
    pool.Trim();
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(0u, stats.retiringBuffers);
        EXPECT_EQ(1u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
    }
}

}  // namespace

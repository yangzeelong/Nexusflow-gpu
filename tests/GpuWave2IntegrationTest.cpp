#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class Wave2PassiveSource : public Module {
public:
    explicit Wave2PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class Wave2BatchCollectorSink : public Module {
public:
    explicit Wave2BatchCollectorSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<GpuBatch>()) {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_batches.push_back(inputMessage.Borrow<GpuBatch>());
            m_receiveTimes.push_back(std::chrono::steady_clock::now());
            m_cv.notify_all();
        }
    }

    bool WaitForCount(std::size_t expected, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_batches.size() >= expected; });
    }

    std::vector<GpuBatch> Batches() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

    std::vector<std::chrono::steady_clock::time_point> ReceiveTimes() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_receiveTimes;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<GpuBatch> m_batches;
    std::vector<std::chrono::steady_clock::time_point> m_receiveTimes;
};

class Wave2DetCollectorSink : public Module {
public:
    explicit Wave2DetCollectorSink(std::string name, bool releaseImageRefImmediately = false)
        : Module(std::move(name)), m_releaseImmediately(releaseImageRefImmediately) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<FrameDetections>()) {
            FrameDetections dets = inputMessage.Borrow<FrameDetections>();
            const FrameRecord* rawPtr = dets.frameRef.get();
            if (m_releaseImmediately) {
                dets.ReleaseImageRef();
            }
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_rawFramePtrs.push_back(rawPtr);
                m_items.push_back(std::move(dets));
            }
            m_cv.notify_all();
            return;
        }
        if (inputMessage.HasType<DetectionBatch>()) {
            DetectionBatch batch = inputMessage.Borrow<DetectionBatch>();
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                for (std::size_t i = 0; i < batch.items.size(); ++i) {
                    const FrameRecord* rawPtr = batch.items[i].frameRef.get();
                    if (m_releaseImmediately) {
                        batch.items[i].ReleaseImageRef();
                    }
                    m_rawFramePtrs.push_back(rawPtr);
                    m_items.push_back(std::move(batch.items[i]));
                }
            }
            m_cv.notify_all();
        }
    }

    bool WaitForCount(std::size_t expected, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_items.size() >= expected; });
    }

    std::vector<FrameDetections> Items() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_items;
    }

    std::vector<const FrameRecord*> RawFramePtrs() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_rawFramePtrs;
    }

    void ReleaseAllHeldRefs() {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (std::size_t i = 0; i < m_items.size(); ++i) {
            m_items[i].ReleaseImageRef();
        }
    }

private:
    bool m_releaseImmediately = false;
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<FrameDetections> m_items;
    std::vector<const FrameRecord*> m_rawFramePtrs;
};

/// Simple YOLOv8 fake engine outputting one [B, 5, 1] tensor with a valid box per batch slot.
class Wave2FakeYoloEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "wave2_fake_yolo"; }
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
        if (!m_loaded || inputs.empty()) {
            return ErrorCode::FAILURE;
        }
        const std::size_t B = inputs.size();
        const std::size_t C = 5;
        const std::size_t A = 1;
        std::vector<float> data(B * C * A, 0.0f);
        for (std::size_t b = 0; b < B; ++b) {
            float* slot = data.data() + b * C * A;
            slot[0] = 32.0f;
            slot[1] = 32.0f;
            slot[2] = 16.0f;
            slot[3] = 16.0f;
            slot[4] = 0.90f;
        }
        GpuTensor out;
        out.name = "output0";
        out.dtype = DataType::kFloat32;
        out.shape = {static_cast<std::int64_t>(B), 5, 1};
        out.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), m_deviceId, MemoryType::kDevice);
        if (!out.buffer || !out.buffer->CopyFromHost(data.data(), data.size() * sizeof(float), &stream)) {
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

GpuFrame MakeStampedGpuFrame(std::uint32_t sourceId,
                             std::uint64_t epoch,
                             std::uint64_t frameIndex,
                             std::int64_t ptsUs,
                             std::uint8_t fillByte,
                             std::shared_ptr<std::atomic<bool>> releasedFlag = nullptr) {
    const int w = 8;
    const int h = 8;
    const std::size_t bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;

    auto backing = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    std::vector<std::uint8_t> pixels(bytes, fillByte);
    backing->CopyFromHost(pixels.data(), bytes);

    std::shared_ptr<GpuBuffer> buf;
    if (releasedFlag) {
        buf = GpuBuffer::WrapExternal(
            backing->Data(),
            bytes,
            0,
            MemoryType::kDevice,
            [backing, releasedFlag](void*) mutable {
                backing.reset();
                releasedFlag->store(true, std::memory_order_release);
            });
    } else {
        buf = backing;
    }

    FrameStamp stamp;
    stamp.key.sourceId = sourceId;
    stamp.key.epoch = epoch;
    stamp.key.frameIndex = frameIndex;
    stamp.ptsUs = ptsUs;

    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    record->buffer = buf;
    record->width = w;
    record->height = h;
    record->pitch = w * 3;
    record->format = PixelFormat::kBGR8;

    GpuFrame frame;
    frame.buffer = buf;
    frame.stamp = stamp;
    frame.frameRef = record;
    frame.frameId = frameIndex;
    frame.ptsUs = ptsUs;
    frame.streamId = sourceId;
    frame.width = w;
    frame.height = h;
    frame.pitch = w * 3;
    frame.format = PixelFormat::kBGR8;
    return frame;
}

GpuTensor MakeDummyTensor(std::uint32_t streamId, std::uint64_t frameIndex) {
    GpuTensor t;
    t.name = "input";
    t.shape = {1, 4};
    t.dtype = DataType::kFloat32;
    t.stamp.key.sourceId = streamId;
    t.stamp.key.epoch = 0;
    t.stamp.key.frameIndex = frameIndex;
    t.frameId = frameIndex;
    t.streamId = streamId;
    t.buffer = GpuBuffer::Allocate(4 * sizeof(float), 0, MemoryType::kDevice);
    std::vector<float> vals(4, static_cast<float>(frameIndex));
    t.buffer->CopyFromHost(vals.data(), vals.size() * sizeof(float));
    return t;
}

} // namespace

// -----------------------------------------------------------------------------
// 1. Reconnect epoch+1 prevents ABA collision for identical frameIndex=0
// -----------------------------------------------------------------------------
TEST(GpuWave2IntegrationTest, ReconnectEpochIncrementPreventsAbaMismatch) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<Wave2PassiveSource>("src");
    auto prep = std::make_shared<GpuPreprocessModule>("prep");
    Config prepCfg;
    prepCfg.Add("targetWidth", 16);
    prepCfg.Add("targetHeight", 16);
    ASSERT_EQ(ErrorCode::SUCCESS, prep->Configure(prepCfg));

    auto infer = std::make_shared<GpuInferModule>("infer");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new Wave2FakeYoloEngine()));
    auto post = std::make_shared<GpuPostprocessModule>("post");
    Config postCfg;
    postCfg.Add("format", std::string("yolov8"));
    postCfg.Add("scoreThreshold", 0.5f);
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(postCfg));

    auto sink = std::make_shared<Wave2DetCollectorSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, prep, infer, post, sink)
        .Connect(src, prep)
        .Connect(prep, infer)
        .Connect(infer, post)
        .Connect(post, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Two frames from the same source with the SAME frameIndex=0 but epoch=0 vs epoch=1.
    GpuFrame fEpoch0 = MakeStampedGpuFrame(0u, 0u, 0u, 1000, 0x11);
    GpuFrame fEpoch1 = MakeStampedGpuFrame(0u, 1u, 0u, 2000, 0x22);
    const void* bufPtr0 = fEpoch0.buffer->Data();
    const void* bufPtr1 = fEpoch1.buffer->Data();
    ASSERT_NE(bufPtr0, bufPtr1);

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fEpoch0))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fEpoch1))));

    ASSERT_TRUE(sink->WaitForCount(2u, std::chrono::milliseconds(2000)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto items = sink->Items();
    ASSERT_EQ(2u, items.size());
    EXPECT_EQ(0u, items[0].stamp.key.epoch);
    EXPECT_EQ(0u, items[0].stamp.key.frameIndex);
    ASSERT_NE(nullptr, items[0].frameRef);
    EXPECT_EQ(bufPtr0, items[0].frameRef->buffer->Data());

    EXPECT_EQ(1u, items[1].stamp.key.epoch);
    EXPECT_EQ(0u, items[1].stamp.key.frameIndex);
    ASSERT_NE(nullptr, items[1].frameRef);
    EXPECT_EQ(bufPtr1, items[1].frameRef->buffer->Data());
}

// -----------------------------------------------------------------------------
// 2. Dual-branch (Display + StructuredOutput) shares FrameRef without FrameCache
//    and releases underlying surface promptly after ReleaseImageRef().
// -----------------------------------------------------------------------------
TEST(GpuWave2IntegrationTest, DualBranchSharesFrameRefAndReleasesSurfaceEarly) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<Wave2PassiveSource>("src");
    auto prep = std::make_shared<GpuPreprocessModule>("prep");
    Config prepCfg;
    prepCfg.Add("targetWidth", 16);
    prepCfg.Add("targetHeight", 16);
    ASSERT_EQ(ErrorCode::SUCCESS, prep->Configure(prepCfg));

    auto infer = std::make_shared<GpuInferModule>("infer");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new Wave2FakeYoloEngine()));
    auto post = std::make_shared<GpuPostprocessModule>("post");
    Config postCfg;
    postCfg.Add("format", std::string("yolov8"));
    postCfg.Add("scoreThreshold", 0.5f);
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(postCfg));

    auto visualSink = std::make_shared<Wave2DetCollectorSink>("display_branch", /*releaseImmediately=*/false);
    auto nonVisualSink = std::make_shared<Wave2DetCollectorSink>("structured_branch", /*releaseImmediately=*/true);

    PipelineBuilder builder;
    builder.AddModules(src, prep, infer, post, visualSink, nonVisualSink)
        .Connect(src, prep)
        .Connect(prep, infer)
        .Connect(infer, post)
        .Connect(post, visualSink)
        .Connect(post, nonVisualSink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto surfaceReleased = std::make_shared<std::atomic<bool>>(false);
    GpuFrame frame = MakeStampedGpuFrame(2u, 3u, 77u, 55555, 0x33, surfaceReleased);
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));

    ASSERT_TRUE(visualSink->WaitForCount(1u, std::chrono::milliseconds(2000)));
    ASSERT_TRUE(nonVisualSink->WaitForCount(1u, std::chrono::milliseconds(2000)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto visualPtrs = visualSink->RawFramePtrs();
    const auto nonVisualPtrs = nonVisualSink->RawFramePtrs();
    ASSERT_EQ(1u, visualPtrs.size());
    ASSERT_EQ(1u, nonVisualPtrs.size());
    // Both branches observed the exact same FrameRecord (zero-copy share, no FrameCache).
    EXPECT_NE(nullptr, visualPtrs[0]);
    EXPECT_EQ(visualPtrs[0], nonVisualPtrs[0]);

    // Non-visual branch called ReleaseImageRef() while keeping FrameStamp intact.
    const auto nonVisualItems = nonVisualSink->Items();
    ASSERT_EQ(1u, nonVisualItems.size());
    EXPECT_EQ(nullptr, nonVisualItems[0].frameRef);
    EXPECT_EQ(2u, nonVisualItems[0].stamp.key.sourceId);
    EXPECT_EQ(3u, nonVisualItems[0].stamp.key.epoch);
    EXPECT_EQ(77u, nonVisualItems[0].stamp.key.frameIndex);

    // Visual branch still holds its FrameRef -> surface must still be alive.
    EXPECT_FALSE(surfaceReleased->load(std::memory_order_acquire));

    // Once visual branch releases its FrameRef, surface returns immediately.
    visualSink->ReleaseAllHeldRefs();
    EXPECT_TRUE(surfaceReleased->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 3. Single-route maxBatchSize=4 with 1 frame auto-flushes within maxWaitMs
//    via OnIdleTimeout(), and Stop() is prompt under a 10s maxWaitMs.
// -----------------------------------------------------------------------------
TEST(GpuWave2IntegrationTest, SingleRouteIdleTimeoutEmitsTailBatchAndStopIsPrompt) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // Part A: 1 frame with maxBatchSize=4, maxWaitMs=60 auto-emits tail batch.
    {
        auto src = std::make_shared<Wave2PassiveSource>("src");
        auto batcher = std::make_shared<GpuBatcherModule>("batcher", 4);
        Config cfg;
        cfg.Add("maxBatchSize", 4);
        cfg.Add("maxWaitMs", 60);
        ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(cfg));
        auto sink = std::make_shared<Wave2BatchCollectorSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        const auto pushTime = std::chrono::steady_clock::now();
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 11u))));

        ASSERT_TRUE(sink->WaitForCount(1u, std::chrono::milliseconds(1500)));
        const auto recvTimes = sink->ReceiveTimes();
        const auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(recvTimes[0] - pushTime).count();

        auto ctx = pipeline->GetContext();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        const auto batches = sink->Batches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(1u, batches[0].Size());
        EXPECT_EQ(11u, batches[0].items[0].stamp.key.frameIndex);
        EXPECT_GE(elapsedMs, 35);
        EXPECT_LT(elapsedMs, 1000);

        CounterSnapshot partial;
        ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher.partialBatchesTotal", partial));
        EXPECT_EQ(1u, partial.total);
    }

    // Part B: 10s maxWaitMs interrupted immediately by Pipeline::Stop() (< 100ms).
    {
        auto src = std::make_shared<Wave2PassiveSource>("src");
        auto batcher = std::make_shared<GpuBatcherModule>("batcher_long", 4);
        Config cfg;
        cfg.Add("maxBatchSize", 4);
        cfg.Add("maxWaitMs", 10000);
        ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(cfg));
        auto sink = std::make_shared<Wave2BatchCollectorSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        auto ctx = pipeline->GetContext();
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 99u))));

        // Wait until batcher has ingested the single item and armed its 10s deadline.
        const auto waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < waitDeadline) {
            CounterSnapshot proc;
            if (ctx->GetMetrics().GetCounter("batcher_long.gpuProcessTotal", proc) && proc.total >= 1) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        const auto stopStart = std::chrono::steady_clock::now();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        const auto stopMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - stopStart).count();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        EXPECT_LT(stopMs, 100) << "Pipeline::Stop() stalled for " << stopMs << " ms";
        EXPECT_TRUE(sink->Batches().empty());

        CounterSnapshot abandoned;
        ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher_long.abandonedOnStopTotal", abandoned));
        EXPECT_EQ(1u, abandoned.total);
    }
}

// -----------------------------------------------------------------------------
// 4. Multi-route single-route EOS shrinks effectiveTargetBatch so live routes
//    never stall; GpuFlushSignal flushes regardless of maxWaitMs and skips empty.
// -----------------------------------------------------------------------------
TEST(GpuWave2IntegrationTest, MultiRouteSingleRouteEosAndUnconditionalFlush) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<Wave2PassiveSource>("src");
    auto batcher = std::make_shared<GpuBatcherModule>("batcher_eos", 3);
    Config cfg;
    cfg.Add("maxBatchSize", 3);
    cfg.Add("routeCount", 3);
    cfg.Add("maxWaitMs", 0); // strict full-batch mode (no idle timeout)
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(cfg));
    auto sink = std::make_shared<Wave2BatchCollectorSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Route 2 finishes -> activeRoutes becomes 2, effectiveTargetBatch becomes 2.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuEosSignal{2u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 10u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(1u, 20u))));

    ASSERT_TRUE(sink->WaitForCount(1u, std::chrono::milliseconds(1500)));

    // Push 1 item on route 0 and send GpuFlushSignal (must flush even with maxWaitMs==0).
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 11u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{1u})));
    // Second GpuFlushSignal on empty buffer must NOT emit an empty batch.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{2u})));

    ASSERT_TRUE(sink->WaitForCount(2u, std::chrono::milliseconds(1500)));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto batches = sink->Batches();
    ASSERT_EQ(2u, batches.size());
    ASSERT_EQ(2u, batches[0].Size());
    EXPECT_EQ(0u, batches[0].items[0].routeId);
    EXPECT_EQ(10u, batches[0].items[0].stamp.key.frameIndex);
    EXPECT_EQ(1u, batches[0].items[1].routeId);
    EXPECT_EQ(20u, batches[0].items[1].stamp.key.frameIndex);

    ASSERT_EQ(1u, batches[1].Size());
    EXPECT_EQ(0u, batches[1].items[0].routeId);
    EXPECT_EQ(11u, batches[1].items[0].stamp.key.frameIndex);
}

// -----------------------------------------------------------------------------
// 5. GpuBatcherModule with maxWaitMs==0 fully drains mixed tensor/frame,
//    single-route multi-item, and uneven multi-route buffers on Flush & EOS.
// -----------------------------------------------------------------------------
TEST(GpuWave2IntegrationTest, GpuBatcherMaxWaitZeroDrainsMixedAndUnevenQueuesOnFlushAndEos) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<Wave2PassiveSource>("src");
    auto batcher = std::make_shared<GpuBatcherModule>("batcher", 2);
    Config cfg;
    cfg.Add("maxBatchSize", 2);
    cfg.Add("routeCount", 3);
    cfg.Add("maxWaitMs", 0);
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(cfg));
    auto sink = std::make_shared<Wave2BatchCollectorSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Push uneven items on route 0 (2 tensors + 1 frame) while routes 1 & 2 are idle,
    // so targetBatch=2 is never met on arrival and maxWaitMs==0 has no timeout.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 100u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 101u))));

    GpuFrame dummyFrame;
    dummyFrame.streamId = 0u;
    dummyFrame.frameId = 200u;
    dummyFrame.stamp.key = {0u, 1u, 200u};
    dummyFrame.width = 4;
    dummyFrame.height = 4;
    dummyFrame.pitch = 12;
    dummyFrame.format = PixelFormat::kBGR8;
    dummyFrame.buffer = GpuBuffer::Allocate(48, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, dummyFrame.buffer);
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(dummyFrame)));

    // Single GpuFlushSignal must drain ALL 3 batches (tensor #1, tensor #2, frame #1)
    // via ADR-0004-compliant immediate OnIdleTimeout() turns even with maxWaitMs==0.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{1u})));
    ASSERT_TRUE(sink->WaitForCount(3u, std::chrono::milliseconds(1500)));

    // Now push uneven multi-route items (route 0: 2 tensors, route 1: 1 tensor) and
    // send EOS for all 3 routes -> must drain every remaining item to zero.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 300u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 301u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(1u, 302u))));
    // Route 0 + Route 1 already reached targetBatch=2 on arrival -> emits batch #4 (2 items).
    // Route 0 still has 1 leftover tensor (301). Send EOS on all 3 routes -> drains batch #5.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuEosSignal{0u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuEosSignal{1u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuEosSignal{2u})));
    ASSERT_TRUE(sink->WaitForCount(5u, std::chrono::milliseconds(1500)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    // Nothing left abandoned on stop.
    CounterSnapshot abandoned;
    if (ctx->GetMetrics().GetCounter("batcher.abandonedOnStopTotal", abandoned)) {
        EXPECT_EQ(0u, abandoned.total);
    }

    const auto batches = sink->Batches();
    ASSERT_EQ(5u, batches.size());
    std::size_t totalTensors = 0;
    std::size_t totalFrames = 0;
    for (const auto& b : batches) {
        for (const auto& item : b.items) {
            if (item.IsTensor()) {
                ++totalTensors;
            } else {
                ++totalFrames;
            }
        }
    }
    EXPECT_EQ(5u, totalTensors);
    EXPECT_EQ(1u, totalFrames);
}

// -----------------------------------------------------------------------------
// 6. GpuBatcherModule with maxWaitMs==0 drains pre-flush items even when new
//    inputs arrive continuously right after GpuFlushSignal (no idle starvation).
// -----------------------------------------------------------------------------
TEST(GpuWave2IntegrationTest, GpuBatcherMaxWaitZeroDrainsFlushUnderContinuousArrivals) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<Wave2PassiveSource>("src");
    auto batcher = std::make_shared<GpuBatcherModule>("batcher", 2);
    Config cfg;
    cfg.Add("maxBatchSize", 2);
    cfg.Add("routeCount", 3);
    cfg.Add("maxWaitMs", 0);
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(cfg));
    auto sink = std::make_shared<Wave2BatchCollectorSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Enqueue 3 items on route 0 (all pre-flush), then immediately send Flush
    // followed back-to-back (zero delay) by continuous new items on route 0.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 10u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 11u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 12u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{1u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 20u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 21u))));

    // All 3 pre-flush items (10, 11, 12) must be emitted promptly despite continuous arrivals.
    ASSERT_TRUE(sink->WaitForCount(3u, std::chrono::milliseconds(1500)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto batches = sink->Batches();
    ASSERT_GE(batches.size(), 3u);
    EXPECT_EQ(10u, batches[0].items[0].stamp.key.frameIndex);
    EXPECT_EQ(11u, batches[1].items[0].stamp.key.frameIndex);
    EXPECT_EQ(12u, batches[2].items[0].stamp.key.frameIndex);
}

// -----------------------------------------------------------------------------
// 7. Mixed-type multi-route Flush (T(route0) + F(route1)) under maxWaitMs==0:
//    a post-flush T(route1) arriving immediately MUST NOT steal credit from or
//    strand the pre-flush F(route1).
// -----------------------------------------------------------------------------
TEST(GpuWave2IntegrationTest, GpuBatcherMaxWaitZeroMixedTypeFlushNotStarvedByPostFlushTensor) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<Wave2PassiveSource>("src");
    auto batcher = std::make_shared<GpuBatcherModule>("batcher", 2);
    Config cfg;
    cfg.Add("maxBatchSize", 2);
    cfg.Add("routeCount", 2);
    cfg.Add("maxWaitMs", 0);
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(cfg));
    auto sink = std::make_shared<Wave2BatchCollectorSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuFrame preFlushFrame;
    preFlushFrame.streamId = 1u;
    preFlushFrame.frameId = 55u;
    preFlushFrame.stamp.key = {1u, 1u, 55u};
    preFlushFrame.width = 4;
    preFlushFrame.height = 4;
    preFlushFrame.pitch = 12;
    preFlushFrame.format = PixelFormat::kBGR8;
    preFlushFrame.buffer = GpuBuffer::Allocate(48, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, preFlushFrame.buffer);

    // Pre-flush: T(route0, idx=10) + F(route1, idx=55), then Flush, then
    // immediately push post-flush T(route1, idx=99) with zero delay.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(0u, 10u))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(preFlushFrame)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{1u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeDummyTensor(1u, 99u))));

    // Both pre-flush T(route0, idx=10) and pre-flush F(route1, idx=55) MUST be
    // emitted (post-flush T(route1, idx=99) stays buffered waiting for full batch).
    ASSERT_TRUE(sink->WaitForCount(2u, std::chrono::milliseconds(1500)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto batches = sink->Batches();
    ASSERT_EQ(2u, batches.size());
    bool sawPreTensor = false;
    bool sawPreFrame = false;
    for (const auto& b : batches) {
        for (const auto& item : b.items) {
            if (item.IsTensor() && item.routeId == 0u && item.stamp.key.frameIndex == 10u) {
                sawPreTensor = true;
            }
            if (!item.IsTensor() && item.routeId == 1u && item.stamp.key.frameIndex == 55u) {
                sawPreFrame = true;
            }
        }
    }
    EXPECT_TRUE(sawPreTensor);
    EXPECT_TRUE(sawPreFrame);
}

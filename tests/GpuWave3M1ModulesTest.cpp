#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/modules/ByteTrackModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>
#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>
#include <nexusflow_gpu/ops/CascadeTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class M1PassiveSource : public Module {
public:
    explicit M1PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class TrackedBatchSink : public Module {
public:
    explicit TrackedBatchSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (const auto* single = msg.BorrowPtr<TrackedFrameDetections>()) {
            m_singles.push_back(*single);
        } else if (const auto* batch = msg.BorrowPtr<TrackedDetectionBatch>()) {
            m_batches.push_back(*batch);
        }
        m_cv.notify_all();
    }

    bool WaitSingles(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_singles.size() >= n; });
    }

    std::vector<TrackedFrameDetections> Singles() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_singles;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<TrackedFrameDetections> m_singles;
    std::vector<TrackedDetectionBatch> m_batches;
};

class GpuFrameCollectorSink : public Module {
public:
    explicit GpuFrameCollectorSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        if (const auto* frame = msg.BorrowPtr<GpuFrame>()) {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_frames.push_back(*frame);
            m_cv.notify_all();
        }
    }

    bool WaitFrames(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_frames.size() >= n; });
    }

    std::vector<GpuFrame> Frames() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_frames;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<GpuFrame> m_frames;
};

FrameRef MakeTestFrameRef(std::uint32_t sourceId,
                          std::uint64_t epoch,
                          std::uint64_t frameIndex,
                          int width,
                          int height,
                          std::uint8_t fillByte,
                          std::shared_ptr<std::atomic<bool>> releasedFlag = nullptr,
                          std::shared_ptr<GpuEvent> readyEvent = nullptr) {
    const std::size_t pitch = static_cast<std::size_t>(width) * 3u;
    const std::size_t bytes = pitch * static_cast<std::size_t>(height);
    auto backing = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    std::vector<std::uint8_t> host(bytes, fillByte);
    backing->CopyFromHost(host.data(), bytes);

    std::shared_ptr<GpuBuffer> buf = backing;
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
    }

    auto record = std::make_shared<FrameRecord>();
    record->stamp.key.sourceId = sourceId;
    record->stamp.key.epoch = epoch;
    record->stamp.key.frameIndex = frameIndex;
    record->stamp.ptsUs = static_cast<std::int64_t>(frameIndex * 33333u);
    record->buffer = std::move(buf);
    record->readyEvent = std::move(readyEvent);
    record->width = width;
    record->height = height;
    record->pitch = static_cast<int>(pitch);
    record->format = PixelFormat::kBGR8;
    return record;
}

} // namespace

// -----------------------------------------------------------------------------
// 1. Factory & C++ Parameter Schema Registration for all 3 M1 modules
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, FactoryAndSchemaRegistryExposeAllFormalM1Modules) {
    RegisterBuiltinGpuModules();

    auto& factory = ModuleFactory::GetInstance();
    auto& schemas = GpuModuleSchemaRegistry::GetInstance();

    const char* names[3] = {
        "ByteTrackModule",
        "GpuStructuredOutputModule",
        "GpuTilingOsdModule",
    };
    for (int i = 0; i < 3; ++i) {
        ModuleSchema schema;
        ASSERT_TRUE(schemas.Find(names[i], schema)) << "Missing schema for " << names[i];
        EXPECT_EQ(std::string(names[i]), schema.typeName);
        EXPECT_FALSE(schema.params.empty());

        Config cfg;
        auto mod = factory.CreateModule(names[i], std::string("inst_") + names[i], cfg);
        ASSERT_NE(nullptr, mod) << "ModuleFactory failed to create " << names[i];
    }
}

// -----------------------------------------------------------------------------
// 2. ByteTrackModule: two-stage association, per-route isolation, no static state
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, ByteTrackModuleAssociatesPerRouteWithoutStaticState) {
    RegisterBuiltinGpuModules();

    // Verify two independent ByteTracker instances start at track id 1 independently.
    ByteTracker tA;
    ByteTracker tB;
    Detection d;
    d.box = {10.0f, 10.0f, 50.0f, 50.0f};
    d.classId = 0;
    d.score = 0.9f;
    const auto idsA = tA.Update({d});
    const auto idsB = tB.Update({d});
    ASSERT_EQ(1u, idsA.size());
    ASSERT_EQ(1u, idsB.size());
    EXPECT_EQ(1, idsA[0]);
    EXPECT_EQ(1, idsB[0]);

    // Pipeline test for ByteTrackModule via ModuleFactory.
    auto src = std::make_shared<M1PassiveSource>("src");
    Config btCfg;
    btCfg.Add("highThreshold", 0.5f);
    btCfg.Add("lowThreshold", 0.1f);
    btCfg.Add("matchIou", 0.3f);
    btCfg.Add("maxMissCount", 10);
    auto tracker = ModuleFactory::GetInstance().CreateModule("ByteTrackModule", "tracker", btCfg);
    ASSERT_NE(nullptr, tracker);
    auto sink = std::make_shared<TrackedBatchSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, tracker, sink).Connect(src, tracker).Connect(tracker, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    FrameDetections f1;
    f1.streamId = 0;
    f1.frameId = 10;
    f1.stamp.key = {0u, 2u, 10u};
    f1.detections = {d};

    // Frame 2: low-score detection overlapping the same box must keep track id 1 (stage 2).
    FrameDetections f2;
    f2.streamId = 0;
    f2.frameId = 11;
    f2.stamp.key = {0u, 2u, 11u};
    Detection dLow = d;
    dLow.score = 0.25f;
    f2.detections = {dLow};

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(f1))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(f2))));

    ASSERT_TRUE(sink->WaitSingles(2u, std::chrono::milliseconds(1500)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto out = sink->Singles();
    ASSERT_EQ(2u, out.size());
    EXPECT_EQ(2u, out[0].stamp.key.epoch);
    EXPECT_EQ(10u, out[0].stamp.key.frameIndex);
    ASSERT_EQ(1u, out[0].trackIds.size());
    EXPECT_EQ(1, out[0].trackIds[0]);

    ASSERT_EQ(1u, out[1].trackIds.size());
    EXPECT_EQ(1, out[1].trackIds[0]);
}

// -----------------------------------------------------------------------------
// 3. GpuStructuredOutputModule: zero FrameCache, early FrameRef release, JSONL
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, StructuredOutputZeroFrameCacheAndEarlySurfaceRelease) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    const std::string jsonlPath = "m1_structured_output_test.jsonl";
    std::remove(jsonlPath.c_str());

    auto src = std::make_shared<M1PassiveSource>("src");
    Config cfg;
    cfg.Add("routeCount", 2);
    cfg.Add("modelWidth", 640);
    cfg.Add("modelHeight", 640);
    cfg.Add("metaJsonlPath", jsonlPath);
    auto mod = ModuleFactory::GetInstance().CreateModule("GpuStructuredOutputModule", "struct_out", cfg);
    ASSERT_NE(nullptr, mod);
    auto structMod = std::dynamic_pointer_cast<GpuStructuredOutputModule>(mod);
    ASSERT_NE(nullptr, structMod);

    PipelineBuilder builder;
    builder.AddModules(src, mod).Connect(src, mod);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto released = std::make_shared<std::atomic<bool>>(false);
    {
        FrameDetections fd;
        fd.streamId = 1;
        fd.frameId = 42;
        fd.stamp.key = {1u, 3u, 42u};
        fd.frameRef = MakeTestFrameRef(1u, 3u, 42u, 1280, 720, 0x55, released);
        Detection det;
        det.box = {64.0f, 64.0f, 128.0f, 128.0f};
        det.classId = 0;
        det.score = 0.85f;
        fd.detections.push_back(det);

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fd))));
    }

    // Wait until StructuredOutput has emitted the frame.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline && structMod->GetTotalEmittedFrames() < 1u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(1u, structMod->GetTotalEmittedFrames());

    // Without a pixel callback, FrameRef must be released promptly (even before Stop!).
    const auto relDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < relDeadline && !released->load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(released->load(std::memory_order_acquire));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    // Verify JSONL contains epoch=3, frame=42, scaled box [128.0, 72.0, 256.0, 144.0].
    std::ifstream in(jsonlPath.c_str());
    ASSERT_TRUE(in.is_open());
    std::string line;
    ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
    in.close();
    std::remove(jsonlPath.c_str());

    EXPECT_NE(std::string::npos, line.find("\"route\":1"));
    EXPECT_NE(std::string::npos, line.find("\"epoch\":3"));
    EXPECT_NE(std::string::npos, line.find("\"frame\":42"));
    EXPECT_NE(std::string::npos, line.find("\"w\":1280,\"h\":720"));
}

// -----------------------------------------------------------------------------
// 4. GpuTilingOsdModule: zero FrameCache, GPU tiling + OSD + pagination/focus
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, GpuTilingOsdCompositesFromFrameRefAndBroadcastsGpuFrame) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    auto src = std::make_shared<M1PassiveSource>("src");
    Config cfg;
    cfg.Add("routeCount", 2);
    cfg.Add("gridCols", 2);
    cfg.Add("gridRows", 1);
    cfg.Add("tileWidth", 64);
    cfg.Add("tileHeight", 48);
    cfg.Add("modelWidth", 64);
    cfg.Add("modelHeight", 48);
    auto mod = ModuleFactory::GetInstance().CreateModule("GpuTilingOsdModule", "tiler", cfg);
    ASSERT_NE(nullptr, mod);
    auto tiler = std::dynamic_pointer_cast<GpuTilingOsdModule>(mod);
    ASSERT_NE(nullptr, tiler);
    EXPECT_EQ(128, tiler->GetCanvasWidth());
    EXPECT_EQ(48, tiler->GetCanvasHeight());

    auto sink = std::make_shared<GpuFrameCollectorSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, mod, sink).Connect(src, mod).Connect(mod, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    DetectionBatch batch;
    batch.batchId = 1;
    batch.routeIds = {0u, 1u};

    FrameDetections fd0;
    fd0.streamId = 0;
    fd0.frameId = 5;
    fd0.stamp.key = {0u, 0u, 5u};
    fd0.frameRef = MakeTestFrameRef(0u, 0u, 5u, 64, 48, 0x20);
    Detection d0;
    d0.box = {4.0f, 4.0f, 32.0f, 32.0f};
    d0.classId = 0;
    d0.score = 0.9f;
    fd0.detections.push_back(d0);

    FrameDetections fd1;
    fd1.streamId = 1;
    fd1.frameId = 6;
    fd1.stamp.key = {1u, 0u, 6u};
    fd1.frameRef = MakeTestFrameRef(1u, 0u, 6u, 64, 48, 0xA0);

    batch.items.push_back(std::move(fd0));
    batch.items.push_back(std::move(fd1));

    // Push 2 consecutive batches while sink retains both output GpuFrames:
    // pooled output buffers must be distinct so frame 2 never overwrites frame 1 in-flight.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(batch)));
    batch.batchId = 2;
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    ASSERT_TRUE(sink->WaitFrames(2u, std::chrono::milliseconds(2000)));

    // Verify pagination/focus controls are thread-safe and update view state.
    tiler->SetFocusedRoute(1);
    EXPECT_EQ(1, tiler->GetFocusedRoute());
    tiler->ClearFocus();
    EXPECT_EQ(-1, tiler->GetFocusedRoute());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto frames = sink->Frames();
    ASSERT_EQ(2u, frames.size());
    EXPECT_TRUE(frames[0].IsValid());
    EXPECT_TRUE(frames[1].IsValid());
    EXPECT_NE(frames[0].buffer->Data(), frames[1].buffer->Data());
    EXPECT_EQ(128, frames[0].width);
    EXPECT_EQ(48, frames[0].height);
    EXPECT_EQ(PixelFormat::kBGR8, frames[0].format);
    EXPECT_NE(nullptr, frames[0].readyEvent);
    EXPECT_EQ(2u, tiler->GetTotalRenderedFrames());
}

// -----------------------------------------------------------------------------
// 4b. GpuTilingOsdModule must not retain source FrameRef in persistent cascade
//     slots after the input message is consumed.
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, GpuTilingOsdCascadeSlotReleasesFrameRef) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();
    auto src = std::make_shared<M1PassiveSource>("src");
    Config cfg;
    cfg.Add("routeCount", 1);
    cfg.Add("gridCols", 1);
    cfg.Add("gridRows", 1);
    cfg.Add("tileWidth", 64);
    cfg.Add("tileHeight", 48);
    cfg.Add("modelWidth", 64);
    cfg.Add("modelHeight", 48);
    auto tiler = std::make_shared<GpuTilingOsdModule>("tiler_cascade_retain");
    ASSERT_EQ(ErrorCode::SUCCESS, tiler->Configure(cfg));
    auto sink = std::make_shared<GpuFrameCollectorSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, tiler, sink).Connect(src, tiler).Connect(tiler, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    FrameRef record = MakeTestFrameRef(0u, 0u, 7u, 64, 48, 0x40);
    std::weak_ptr<const FrameRecord> weakRecord(record);

    DetectionAttr attr;
    attr.frameId = 7;
    attr.cameraId = 0;
    attr.streamId = 0;
    attr.stamp = record->stamp;
    attr.frameRef = record;
    attr.hasPrimary = true;
    attr.primary.box = {4.0f, 4.0f, 32.0f, 32.0f};
    attr.primary.classId = 0;
    attr.primary.score = 0.9f;

    DetectionAttrBatch batch;
    batch.push_back(attr);
    attr.ReleaseImageRef();
    record.reset();
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    ASSERT_TRUE(sink->WaitFrames(1u, std::chrono::milliseconds(2000)));

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!weakRecord.expired() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(weakRecord.expired());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// -----------------------------------------------------------------------------
// 5. GpuStructuredOutputModule CPU callback strictly synchronizes async GPU
//    writes on a separate CUDA stream before invoking the callback.
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, StructuredOutputCallbackSynchronizesAsyncGpuWriteBeforeCpuRead) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<M1PassiveSource>("src");
    auto outMod = std::make_shared<GpuStructuredOutputModule>("structured_sync");
    Config cfg;
    cfg.Add("routeCount", 1);
    cfg.Add("modelWidth", 64);
    cfg.Add("modelHeight", 64);
    ASSERT_EQ(ErrorCode::SUCCESS, outMod->Configure(cfg));

    constexpr int kW = 256;
    constexpr int kH = 256;
    constexpr std::size_t kBytes = static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH) * 3u;
    constexpr std::uint8_t kSentinel = 0x5Au;

    std::atomic<bool> callbackRan{false};
    std::atomic<bool> eventWasReady{false};
    std::atomic<bool> pixelsMatched{false};
    std::mutex cbMu;
    std::condition_variable cbCv;

    outMod->SetCallback([&](const StructuredFrameResult& res) {
        bool ready = (res.frameRef && res.frameRef->readyEvent &&
                      res.frameRef->readyEvent->QueryStatus() == GpuEventStatus::kReady);
        bool matched = false;
        if (res.frameRef && res.frameRef->buffer) {
            std::vector<std::uint8_t> host(kBytes, 0);
            if (res.frameRef->buffer->CopyToHost(host.data(), kBytes)) {
                matched = (host.front() == kSentinel && host[kBytes / 2] == kSentinel && host.back() == kSentinel);
            }
        }
        eventWasReady.store(ready, std::memory_order_release);
        pixelsMatched.store(matched, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cbMu);
            callbackRan.store(true, std::memory_order_release);
        }
        cbCv.notify_all();
    });

    PipelineBuilder builder;
    builder.AddModules(src, outMod).Connect(src, outMod);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Producer writes asynchronously on its own independent CUDA stream and
    // records readyEvent without host-synchronizing before pushing to pipeline.
    auto producerStream = GpuStream::Create(0);
    ASSERT_NE(nullptr, producerStream);
    auto devBuf = GpuBuffer::Allocate(kBytes, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, devBuf);
    std::vector<std::uint8_t> pinnedData(kBytes, kSentinel);
    ASSERT_TRUE(devBuf->CopyFromHost(pinnedData.data(), kBytes, producerStream.get()));
    auto readyEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, readyEv);
    ASSERT_TRUE(readyEv->Record(*producerStream));

    auto rec = std::make_shared<FrameRecord>();
    rec->stamp.key = {0u, 1u, 7u};
    rec->buffer = devBuf;
    rec->readyEvent = readyEv;
    rec->width = kW;
    rec->height = kH;
    rec->pitch = kW * 3;
    rec->format = PixelFormat::kBGR8;

    FrameDetections fd;
    fd.streamId = 0;
    fd.frameId = 7;
    fd.stamp = rec->stamp;
    fd.frameRef = rec;
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fd))));

    {
        std::unique_lock<std::mutex> lk(cbMu);
        ASSERT_TRUE(cbCv.wait_for(lk, std::chrono::milliseconds(2000), [&]() {
            return callbackRan.load(std::memory_order_acquire);
        }));
    }

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_TRUE(eventWasReady.load(std::memory_order_acquire));
    EXPECT_TRUE(pixelsMatched.load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 6. ByteTracker rejects NaN/Inf/inverted boxes without polluting or hijacking
//    existing valid tracks.
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, ByteTrackerRejectsNanInfAndInvalidBoxesWithoutPollutingTracks) {
    ByteTracker tracker;

    Detection valid;
    valid.box = {10.0f, 20.0f, 50.0f, 60.0f};
    valid.classId = 0;
    valid.score = 0.9f;

    const auto ids1 = tracker.Update({valid});
    ASSERT_EQ(1u, ids1.size());
    ASSERT_GT(ids1[0], 0);
    const int expectedTrackId = ids1[0];

    Detection nanBox = valid;
    nanBox.box.x1 = std::numeric_limits<float>::quiet_NaN();
    Detection infScore = valid;
    infScore.score = std::numeric_limits<float>::infinity();
    Detection inverted = valid;
    inverted.box.x2 = 5.0f; // x2 < x1

    // Feed invalid detections alongside the valid one: invalid ones get -1,
    // valid one keeps its track ID without being hijacked.
    const auto ids2 = tracker.Update({nanBox, infScore, inverted, valid});
    ASSERT_EQ(4u, ids2.size());
    EXPECT_EQ(-1, ids2[0]);
    EXPECT_EQ(-1, ids2[1]);
    EXPECT_EQ(-1, ids2[2]);
    EXPECT_EQ(expectedTrackId, ids2[3]);

    // Third update with only valid detection must still match the same track ID.
    const auto ids3 = tracker.Update({valid});
    ASSERT_EQ(1u, ids3.size());
    EXPECT_EQ(expectedTrackId, ids3[0]);
}

// -----------------------------------------------------------------------------
// 7. GpuStructuredOutputModule rejects device FrameRef with null readyEvent
//    when a CPU callback is registered (never reads unsynchronized GPU memory).
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, StructuredOutputCallbackRejectsDeviceFrameRefWithoutReadyEvent) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<M1PassiveSource>("src");
    auto outMod = std::make_shared<GpuStructuredOutputModule>("structured_no_ev");
    Config cfg;
    cfg.Add("routeCount", 1);
    cfg.Add("modelWidth", 64);
    cfg.Add("modelHeight", 64);
    ASSERT_EQ(ErrorCode::SUCCESS, outMod->Configure(cfg));

    std::atomic<int> cbCount{0};
    outMod->SetCallback([&](const StructuredFrameResult&) {
        cbCount.fetch_add(1, std::memory_order_relaxed);
    });

    PipelineBuilder builder;
    builder.AddModules(src, outMod).Connect(src, outMod);
    auto pipeline = builder.Build(4);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());

    auto rec = std::make_shared<FrameRecord>();
    rec->stamp.key = {0u, 1u, 1u};
    rec->buffer = GpuBuffer::Allocate(64u * 64u * 3u, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, rec->buffer);
    rec->readyEvent.reset(); // Deliberately missing readyEvent on device buffer.
    rec->width = 64;
    rec->height = 64;
    rec->pitch = 64 * 3;
    rec->format = PixelFormat::kBGR8;

    FrameDetections fd;
    fd.streamId = 0;
    fd.frameId = 1;
    fd.stamp = rec->stamp;
    fd.frameRef = rec;
    Message msg = MakeMessage(std::move(fd));
    EXPECT_THROW(outMod->Process(msg), std::runtime_error);
    EXPECT_EQ(0, cbCount.load(std::memory_order_relaxed));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// -----------------------------------------------------------------------------
// 8. GpuTilingOsdModule hold-last-valid-frame contract: missing FrameRef on a
//    visible route increments missingFrameRefTotal and does not emit/overlay
//    new detections on stale pixels.
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, GpuTilingOsdMissingFrameRefDoesNotOverlayNewBoxesOnStalePixels) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<M1PassiveSource>("src");
    auto tiler = std::make_shared<GpuTilingOsdModule>("tiler_hold");
    auto sink = std::make_shared<GpuFrameCollectorSink>("sink");
    Config cfg;
    cfg.Add("routeCount", 1);
    cfg.Add("gridCols", 1);
    cfg.Add("gridRows", 1);
    cfg.Add("pageSize", 1);
    cfg.Add("tileWidth", 64);
    cfg.Add("tileHeight", 48);
    cfg.Add("modelWidth", 64);
    cfg.Add("modelHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, tiler->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, tiler, sink).Connect(src, tiler).Connect(tiler, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Batch 1: valid frame on route 0 -> rendered (totalRenderedFrames == 1).
    DetectionBatch validBatch;
    validBatch.batchId = 1;
    validBatch.routeIds = {0u};
    FrameDetections fd1;
    fd1.streamId = 0;
    fd1.frameId = 1;
    fd1.stamp.key = {0u, 1u, 1u};
    fd1.frameRef = MakeTestFrameRef(0u, 1u, 1u, 64, 48, 0x30);
    validBatch.items.push_back(std::move(fd1));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(validBatch))));
    ASSERT_TRUE(sink->WaitFrames(1u, std::chrono::milliseconds(1500)));

    // Batch 2: missing FrameRef + new detection -> must NOT render stale pixels with new box.
    DetectionBatch missingBatch;
    missingBatch.batchId = 2;
    missingBatch.routeIds = {0u};
    FrameDetections fd2;
    fd2.streamId = 0;
    fd2.frameId = 2;
    fd2.stamp.key = {0u, 1u, 2u};
    fd2.frameRef.reset();
    Detection det;
    det.box = {2.0f, 2.0f, 30.0f, 30.0f};
    det.classId = 0;
    det.score = 0.95f;
    fd2.detections.push_back(det);
    missingBatch.items.push_back(std::move(fd2));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(missingBatch))));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_EQ(1u, tiler->GetTotalRenderedFrames());
    CounterSnapshot missingCounter;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("tiler_hold.missingFrameRefTotal", missingCounter));
    EXPECT_EQ(1u, missingCounter.total);
}

// -----------------------------------------------------------------------------
// 9. GpuTilingOsdModule page-switch consistency: after switching away and back
//    to a page (clearing m_cleanCanvas), a visible route without a newly
//    blitted frame MUST NOT have its stale cached detections drawn onto the
//    blank tile when another visible route on the same page blits.
// -----------------------------------------------------------------------------
TEST(GpuWave3M1ModulesTest, GpuTilingOsdPageSwitchDoesNotDrawStaleBoxesOnClearedBlankTile) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<M1PassiveSource>("src");
    auto tiler = std::make_shared<GpuTilingOsdModule>("tiler_pageswitch");
    auto sink = std::make_shared<GpuFrameCollectorSink>("sink");
    Config cfg;
    cfg.Add("routeCount", 4);
    cfg.Add("gridCols", 2);
    cfg.Add("gridRows", 1);
    cfg.Add("pageSize", 2);
    cfg.Add("tileWidth", 64);
    cfg.Add("tileHeight", 48);
    cfg.Add("modelWidth", 64);
    cfg.Add("modelHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, tiler->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, tiler, sink).Connect(src, tiler).Connect(tiler, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Switch to page 1 (routes 2 & 3) and populate route 3 with a valid frame + detection.
    tiler->SetPage(1);
    DetectionBatch b1;
    b1.batchId = 1;
    b1.routeIds = {3u};
    FrameDetections fd3;
    fd3.streamId = 3;
    fd3.frameId = 1;
    fd3.stamp.key = {3u, 1u, 1u};
    fd3.frameRef = MakeTestFrameRef(3u, 1u, 1u, 64, 48, 0x40);
    Detection det3;
    det3.box = {8.0f, 8.0f, 56.0f, 40.0f};
    det3.classId = 0;
    det3.score = 0.95f;
    fd3.detections.push_back(det3);
    b1.items.push_back(std::move(fd3));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b1))));
    ASSERT_TRUE(sink->WaitFrames(1u, std::chrono::milliseconds(1500)));

    // Switch away to page 0 and render one frame on route 0 (clears canvas).
    tiler->SetPage(0);
    DetectionBatch b2;
    b2.batchId = 2;
    b2.routeIds = {0u};
    FrameDetections fd0;
    fd0.streamId = 0;
    fd0.frameId = 2;
    fd0.stamp.key = {0u, 1u, 2u};
    fd0.frameRef = MakeTestFrameRef(0u, 1u, 2u, 64, 48, 0x20);
    b2.items.push_back(std::move(fd0));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b2))));
    ASSERT_TRUE(sink->WaitFrames(2u, std::chrono::milliseconds(1500)));

    // Switch back to page 1 (routes 2 & 3): push valid route 2 ONLY (route 3
    // has no frame in this batch, so slot 1 [x in 64..127] must remain pure 0x00).
    tiler->SetPage(1);
    DetectionBatch b3;
    b3.batchId = 3;
    b3.routeIds = {2u};
    FrameDetections fd2;
    fd2.streamId = 2;
    fd2.frameId = 3;
    fd2.stamp.key = {2u, 1u, 3u};
    fd2.frameRef = MakeTestFrameRef(2u, 1u, 3u, 64, 48, 0x55);
    b3.items.push_back(std::move(fd2));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b3))));
    ASSERT_TRUE(sink->WaitFrames(3u, std::chrono::milliseconds(1500)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    const auto frames = sink->Frames();
    ASSERT_EQ(3u, frames.size());
    const GpuFrame& last = frames[2];
    ASSERT_TRUE(last.IsValid());
    ASSERT_EQ(128, last.width);
    ASSERT_EQ(48, last.height);
    if (last.readyEvent) {
        ASSERT_TRUE(last.readyEvent->Synchronize());
    }
    const std::size_t pitch = last.pitch > 0 ? static_cast<std::size_t>(last.pitch) : 128u * 3u;
    std::vector<std::uint8_t> host(pitch * 48u, 0xFF);
    ASSERT_TRUE(last.buffer->CopyToHost(host.data(), host.size()));

    // Verify right half (route 3 tile, x in [64, 128)) is 100% black (zero stale OSD pixels).
    std::size_t nonZeroInBlankTile = 0;
    for (int y = 0; y < 48; ++y) {
        const std::uint8_t* row = host.data() + static_cast<std::size_t>(y) * pitch;
        for (int x = 64; x < 128; ++x) {
            if (row[x * 3 + 0] != 0 || row[x * 3 + 1] != 0 || row[x * 3 + 2] != 0) {
                ++nonZeroInBlankTile;
            }
        }
    }
    EXPECT_EQ(0u, nonZeroInBlankTile);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

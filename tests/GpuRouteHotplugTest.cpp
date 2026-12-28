#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/ByteTrackModule.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>
#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>
#include <nexusflow_gpu/modules/MultiStreamSourceModule.hpp>
#include <nexusflow_gpu/payload/FrameIdentity.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/QueueFullPolicy.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class HotplugPassiveSource : public Module {
public:
    explicit HotplugPassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class ControlAndPayloadCollector : public Module {
public:
    explicit ControlAndPayloadCollector(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (const auto* ctrl = msg.BorrowPtr<GpuRouteControlSignal>()) {
            m_controls.push_back(*ctrl);
        } else if (const auto* batch = msg.BorrowPtr<GpuBatch>()) {
            m_gpuBatches.push_back(*batch);
        } else if (const auto* detBatch = msg.BorrowPtr<DetectionBatch>()) {
            m_detBatches.push_back(*detBatch);
        } else if (const auto* tracked = msg.BorrowPtr<TrackedFrameDetections>()) {
            m_trackedSingles.push_back(*tracked);
        } else if (const auto* trackedBatch = msg.BorrowPtr<TrackedDetectionBatch>()) {
            m_trackedBatches.push_back(*trackedBatch);
        } else if (const auto* frame = msg.BorrowPtr<GpuFrame>()) {
            m_frames.push_back(*frame);
        }
        m_cv.notify_all();
    }

    bool WaitControls(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_controls.size() >= n; });
    }

    bool WaitControlMatch(GpuRouteControlKind kind,
                          std::uint32_t routeId,
                          std::uint64_t routeEpoch,
                          std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() {
            for (std::size_t i = 0; i < m_controls.size(); ++i) {
                if (m_controls[i].kind == kind && m_controls[i].routeId == routeId &&
                    m_controls[i].routeEpoch == routeEpoch) {
                    return true;
                }
            }
            return false;
        });
    }

    bool WaitGpuBatches(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_gpuBatches.size() >= n; });
    }

    bool WaitTrackedSingles(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_trackedSingles.size() >= n; });
    }

    bool WaitFrames(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_frames.size() >= n; });
    }

    std::vector<GpuRouteControlSignal> Controls() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_controls;
    }
    std::vector<GpuBatch> GpuBatches() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_gpuBatches;
    }
    std::vector<TrackedFrameDetections> TrackedSingles() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_trackedSingles;
    }
    std::vector<GpuFrame> Frames() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_frames;
    }

    void ClearAll() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_controls.clear();
        m_gpuBatches.clear();
        m_detBatches.clear();
        m_trackedSingles.clear();
        m_trackedBatches.clear();
        m_frames.clear();
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<GpuRouteControlSignal> m_controls;
    std::vector<GpuBatch> m_gpuBatches;
    std::vector<DetectionBatch> m_detBatches;
    std::vector<TrackedFrameDetections> m_trackedSingles;
    std::vector<TrackedDetectionBatch> m_trackedBatches;
    std::vector<GpuFrame> m_frames;
};

/// Fake xyxy6 engine emitting 1 consistent detection per input tensor so
/// end-to-end hotplug pipelines can verify ByteTrack track ID resets and OSD boxes.
class FixedDetectionFakeEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "fixed_det_fake"; }
    ErrorCode Load(const InferenceEngineConfig& cfg) override {
        m_deviceId = cfg.deviceId;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }
    void Unload() override { m_loaded = false; }
    bool IsLoaded() const override { return m_loaded; }
    std::vector<TensorBindingSpec> GetInputSpecs() const override { return {}; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return {}; }

    ErrorCode
    InferAsync(const std::vector<GpuTensor>& inputs, std::vector<GpuTensor>& outputs, GpuStream& stream) override {
        outputs.clear();
        outputs.reserve(inputs.size());
        const float detRow[6] = {10.0f, 10.0f, 40.0f, 36.0f, 0.92f, 0.0f};
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            GpuTensor out;
            out.name = "dets";
            out.dtype = DataType::kFloat32;
            out.shape = {1, 6};
            out.buffer = GpuBuffer::Allocate(sizeof(detRow), m_deviceId, MemoryType::kDevice);
            if (!out.buffer || !out.buffer->CopyFromHost(detRow, sizeof(detRow), &stream)) {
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

FrameRef MakeTrackedFrameRef(std::uint32_t routeId,
                             std::uint64_t routeEpoch,
                             std::uint64_t frameIndex,
                             int width,
                             int height,
                             std::uint8_t fillByte,
                             const std::shared_ptr<std::atomic<std::int64_t>>& liveCounter = nullptr) {
    const std::size_t pitch = static_cast<std::size_t>(width) * 3u;
    const std::size_t bytes = pitch * static_cast<std::size_t>(height);
    auto backing = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    std::vector<std::uint8_t> host(bytes, fillByte);
    backing->CopyFromHost(host.data(), bytes);

    std::shared_ptr<GpuBuffer> buf = backing;
    if (liveCounter) {
        liveCounter->fetch_add(1, std::memory_order_acq_rel);
        buf = GpuBuffer::WrapExternal(
            backing->Data(), bytes, 0, MemoryType::kDevice, [backing, liveCounter](void*) mutable {
                backing.reset();
                liveCounter->fetch_sub(1, std::memory_order_acq_rel);
            });
    }

    auto stream = GpuStream::Create(0);
    auto readyEv = GpuEvent::Create(0, false);
    if (stream && readyEv) {
        readyEv->Record(*stream);
    }

    auto rec = std::make_shared<FrameRecord>();
    rec->stamp.key.sourceId = routeId;
    rec->stamp.key.epoch = 1u;
    rec->stamp.key.frameIndex = frameIndex;
    rec->stamp.key.routeEpoch = routeEpoch;
    rec->stamp.ptsUs = static_cast<std::int64_t>(frameIndex * 33333u);
    rec->buffer = std::move(buf);
    rec->readyEvent = std::move(readyEv);
    rec->width = width;
    rec->height = height;
    rec->pitch = static_cast<int>(pitch);
    rec->format = PixelFormat::kBGR8;
    return rec;
}

}  // namespace

// -----------------------------------------------------------------------------
// Task 1: FrameKey trailing routeEpoch, hash, ToString, CloneAble, Tombstone
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task1FrameKeyRouteEpochAndTombstoneTrackerContracts) {
    // 3-field aggregate initialization stays compatible and defaults routeEpoch = 0.
    const FrameKey legacyKey{7u, 2u, 100u};
    EXPECT_EQ(7u, legacyKey.sourceId);
    EXPECT_EQ(2u, legacyKey.epoch);
    EXPECT_EQ(100u, legacyKey.frameIndex);
    EXPECT_EQ(0u, legacyKey.routeEpoch);

    const FrameKey k1{7u, 2u, 100u, 1u};
    const FrameKey k2{7u, 2u, 100u, 2u};
    EXPECT_NE(legacyKey, k1);
    EXPECT_NE(k1, k2);
    EXPECT_EQ(k1, (FrameKey{7u, 2u, 100u, 1u}));

    std::unordered_set<FrameKey> keySet;
    keySet.insert(legacyKey);
    keySet.insert(k1);
    keySet.insert(k2);
    EXPECT_EQ(3u, keySet.size());
    EXPECT_NE(std::string::npos, ToString(k2).find("routeEpoch=2"));

    // CloneAble<GpuRouteControlSignal> via Message::Clone().
    GpuRouteControlSignal sig{GpuRouteControlKind::kRouteRemoved, 5u, 42u, 99u};
    Message origMsg = MakeMessage(sig, "src");
    Message clonedMsg = origMsg.Clone();
    ASSERT_TRUE(clonedMsg.HasType<GpuRouteControlSignal>());
    EXPECT_EQ(sig, clonedMsg.Borrow<GpuRouteControlSignal>());

    // RouteEpochTracker distinguishes never-closed vs closed-at-epoch-0.
    RouteEpochTracker tracker;
    EXPECT_FALSE(tracker.HasClosedEpoch(0u));
    EXPECT_FALSE(tracker.IsClosedOrStale(0u, 0u));
    EXPECT_EQ(RouteEpochVerdict::kAccept, tracker.EvaluateFrame(0u, 0u));

    // Close route 0 at epoch 0 -> tombstone persists; late epoch-0 frame must be dropped.
    EXPECT_TRUE(tracker.OnRouteRemoved(0u, 0u));
    EXPECT_TRUE(tracker.HasClosedEpoch(0u));
    EXPECT_TRUE(tracker.IsClosedOrStale(0u, 0u));
    EXPECT_EQ(RouteEpochVerdict::kDropStale, tracker.EvaluateFrame(0u, 0u));
    EXPECT_FALSE(tracker.IsActive(0u));  // Must NOT resurrect!

    // Re-adding with epoch 1 succeeds; older kRouteRemoved(0, 0) must NOT remove active epoch 1.
    EXPECT_TRUE(tracker.OnRouteAdded(0u, 1u));
    EXPECT_TRUE(tracker.IsActive(0u));
    EXPECT_FALSE(tracker.OnRouteRemoved(0u, 0u));
    EXPECT_TRUE(tracker.IsActive(0u));
    EXPECT_EQ(RouteEpochVerdict::kAccept, tracker.EvaluateFrame(0u, 1u));

    // Implicit advance fallback when higher epoch arrives without prior kRouteAdded.
    std::uint64_t prevEpoch = 999;
    EXPECT_EQ(RouteEpochVerdict::kImplicitAdvance, tracker.EvaluateFrame(0u, 3u, &prevEpoch));
    EXPECT_EQ(1u, prevEpoch);
    EXPECT_EQ(RouteEpochVerdict::kDropStale, tracker.EvaluateFrame(0u, 2u));

    // Reset clears tombstones (DeInit semantics).
    tracker.Reset();
    EXPECT_FALSE(tracker.HasClosedEpoch(0u));
    EXPECT_EQ(RouteEpochVerdict::kAccept, tracker.EvaluateFrame(0u, 0u));
}

// -----------------------------------------------------------------------------
// Task 2: Intermediate operator pass-through (Preprocess/Infer/Postprocess/Pose)
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task2IntermediateModulesPassThroughRouteControlSignals) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<HotplugPassiveSource>("src");
    auto pre = std::make_shared<GpuPreprocessModule>("pre");
    Config preCfg;
    preCfg.Add("targetWidth", 16);
    preCfg.Add("targetHeight", 16);
    ASSERT_EQ(ErrorCode::SUCCESS, pre->Configure(preCfg));

    auto infer = std::make_shared<GpuInferModule>("infer");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new FixedDetectionFakeEngine()));

    auto post = std::make_shared<GpuPostprocessModule>("post");
    Config postCfg;
    postCfg.Add("format", std::string("xyxy6"));
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(postCfg));

    auto pose = std::make_shared<GpuPosePostprocessModule>("pose");
    auto detSink = std::make_shared<ControlAndPayloadCollector>("det_sink");
    auto poseSink = std::make_shared<ControlAndPayloadCollector>("pose_sink");

    PipelineBuilder builder;
    builder.AddModules(src, pre, infer, post, pose, detSink, poseSink)
        .Connect(src, pre)
        .Connect(pre, infer)
        .Connect(infer, post)
        .Connect(post, detSink)
        .Connect(infer, pose)
        .Connect(pose, poseSink);

    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const GpuRouteControlSignal addSig{GpuRouteControlKind::kRouteAdded, 3u, 11u, 1u};
    const GpuRouteControlSignal remSig{GpuRouteControlKind::kRouteRemoved, 3u, 11u, 2u};
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(addSig)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(remSig)));

    ASSERT_TRUE(detSink->WaitControls(2u, std::chrono::milliseconds(2000)));
    ASSERT_TRUE(poseSink->WaitControls(2u, std::chrono::milliseconds(2000)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto detCtrls = detSink->Controls();
    const auto poseCtrls = poseSink->Controls();
    ASSERT_EQ(2u, detCtrls.size());
    ASSERT_EQ(2u, poseCtrls.size());
    EXPECT_EQ(addSig, detCtrls[0]);
    EXPECT_EQ(remSig, detCtrls[1]);
    EXPECT_EQ(addSig, poseCtrls[0]);
    EXPECT_EQ(remSig, poseCtrls[1]);
}

// -----------------------------------------------------------------------------
// Task 3: GpuBatcherModule dynamic routes, purge on kRouteRemoved, tombstone
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task3GpuBatcherDynamicPurgeFrameRefReleaseAndTombstone) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<HotplugPassiveSource>("src");
    auto batcher = std::make_shared<GpuBatcherModule>("dyn_batcher", 4);
    Config cfg;
    cfg.Add("maxBatchSize", 4);
    cfg.Add("routeCount", 0);
    cfg.Add("dynamicRoutes", true);
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(cfg));

    auto sink = std::make_shared<ControlAndPayloadCollector>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Add 3 dynamic routes: 10(epoch 1), 20(epoch 2), 30(epoch 3) -> effectiveTargetBatch = 3.
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 10u, 1u, 1u})));
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 20u, 2u, 2u})));
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 30u, 3u, 3u})));
    ASSERT_TRUE(sink->WaitControls(3u, std::chrono::milliseconds(1500)));

    auto route20Refs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto makeTensor = [](std::uint32_t r,
                         std::uint64_t ep,
                         std::uint64_t idx,
                         const std::shared_ptr<std::atomic<std::int64_t>>& counter) {
        GpuTensor t;
        t.name = "x";
        t.shape = {1, 3, 4, 4};
        t.dtype = DataType::kFloat32;
        t.streamId = r;
        t.frameId = idx;
        t.stamp.key = {r, 1u, idx, ep};
        t.buffer = GpuBuffer::Allocate(48 * sizeof(float), 0, MemoryType::kDevice);
        t.frameRef = MakeTrackedFrameRef(r, ep, idx, 16, 16, 0x33, counter);
        return t;
    };

    // Push route 10 & route 20 (buffered because targetBatch == 3, route 30 not ready yet).
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeTensor(10u, 1u, 1u, nullptr))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeTensor(20u, 2u, 1u, route20Refs))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeTensor(20u, 2u, 2u, route20Refs))));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(0u, sink->GpuBatches().size());
    EXPECT_EQ(2, route20Refs->load(std::memory_order_acquire));

    // Remove route 20(epoch 2):
    // 1) Must purge route 20's 2 buffered tensors and release FrameRefs immediately (NOT emit them!).
    // 2) effectiveTargetBatch shrinks to 2 (routes 10 & 30).
    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteRemoved, 20u, 2u, 4u})));
    ASSERT_TRUE(sink->WaitControls(4u, std::chrono::milliseconds(1500)));

    const auto relDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < relDeadline && route20Refs->load(std::memory_order_acquire) != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(0, route20Refs->load(std::memory_order_acquire));

    // Push a late stale tensor for route 20(epoch 2): must be dropped immediately & release FrameRef!
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeTensor(20u, 2u, 3u, route20Refs))));

    // Push route 30(epoch 3): now routes 10 & 30 form a full batch of 2 (zero items from route 20!).
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeTensor(30u, 3u, 1u, nullptr))));
    ASSERT_TRUE(sink->WaitGpuBatches(1u, std::chrono::milliseconds(1500)));

    const auto relDeadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < relDeadline2 && route20Refs->load(std::memory_order_acquire) != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(0, route20Refs->load(std::memory_order_acquire));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    const auto batches = sink->GpuBatches();
    ASSERT_EQ(1u, batches.size());
    ASSERT_EQ(2u, batches[0].items.size());
    for (std::size_t i = 0; i < batches[0].items.size(); ++i) {
        EXPECT_NE(20u, batches[0].items[i].routeId);
    }

    CounterSnapshot staleCnt;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("dyn_batcher.staleRouteEpochDroppedTotal", staleCnt));
    EXPECT_GE(staleCnt.total, 1u);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// -----------------------------------------------------------------------------
// Task 4: Downstream ByteTrack / StructuredOutput / TilingOsd hotplug contracts
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task4ByteTrackAndStructuredOutputResetTracksAndDropStaleEpochs) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<HotplugPassiveSource>("src");
    auto bt = std::make_shared<ByteTrackModule>("bt");
    auto btSink = std::make_shared<ControlAndPayloadCollector>("bt_sink");

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_out");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    sCfg.Add("modelWidth", 64);
    sCfg.Add("modelHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    std::mutex resMu;
    std::vector<StructuredFrameResult> structResults;
    std::vector<GpuRouteControlSignal> structCtrls;
    std::condition_variable resCv;
    structOut->SetCallback([&](const StructuredFrameResult& r) {
        std::lock_guard<std::mutex> lk(resMu);
        StructuredFrameResult copy = r;
        copy.ReleaseImageRef();
        structResults.push_back(std::move(copy));
        resCv.notify_all();
    });
    structOut->SetControlCallback([&](const GpuRouteControlSignal& c) {
        std::lock_guard<std::mutex> lk(resMu);
        structCtrls.push_back(c);
        resCv.notify_all();
    });

    PipelineBuilder builder;
    builder.AddModules(src, bt, btSink, structOut).Connect(src, bt).Connect(bt, btSink).Connect(src, structOut);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto staleRefs = std::make_shared<std::atomic<std::int64_t>>(0);

    Detection d1{{4.0f, 4.0f, 20.0f, 20.0f}, 0, 0.9f};
    Detection d2{{30.0f, 10.0f, 50.0f, 30.0f}, 0, 0.9f};

    auto makeFd = [&](std::uint32_t r,
                      std::uint64_t ep,
                      std::uint64_t idx,
                      const std::vector<Detection>& dets,
                      const std::shared_ptr<std::atomic<std::int64_t>>& counter) {
        FrameDetections fd;
        fd.streamId = r;
        fd.frameId = idx;
        fd.stamp.key = {r, 1u, idx, ep};
        fd.frameRef = MakeTrackedFrameRef(r, ep, idx, 64, 48, 0x44, counter);
        fd.detections = dets;
        return fd;
    };

    // Route 7 epoch 1: 2 objects -> track IDs 1 and 2.
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 7u, 1u, 1u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeFd(7u, 1u, 1u, {d1, d2}, nullptr))));
    ASSERT_TRUE(btSink->WaitTrackedSingles(1u, std::chrono::milliseconds(1500)));

    // Remove route 7 epoch 1.
    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteRemoved, 7u, 1u, 2u})));
    ASSERT_TRUE(btSink->WaitControls(2u, std::chrono::milliseconds(1500)));

    // Late stale frame (7, epoch 1): MUST be dropped by both ByteTrack & StructuredOutput and release FrameRef!
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeFd(7u, 1u, 2u, {d1}, staleRefs))));

    // Re-add route 7 with epoch 2: track ID MUST restart at 1!
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 7u, 2u, 3u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeFd(7u, 2u, 1u, {d2}, nullptr))));

    ASSERT_TRUE(btSink->WaitTrackedSingles(2u, std::chrono::milliseconds(1500)));
    {
        std::unique_lock<std::mutex> lk(resMu);
        ASSERT_TRUE(resCv.wait_for(lk, std::chrono::milliseconds(1500), [&]() {
            return structResults.size() >= 2u && structCtrls.size() >= 3u;
        }));
    }

    const auto relDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < relDeadline && staleRefs->load(std::memory_order_acquire) != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(0, staleRefs->load(std::memory_order_acquire));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto btOut = btSink->TrackedSingles();
    ASSERT_EQ(2u, btOut.size());
    EXPECT_EQ(1u, btOut[0].stamp.key.routeEpoch);
    ASSERT_EQ(2u, btOut[0].trackIds.size());
    EXPECT_EQ(1, btOut[0].trackIds[0]);
    EXPECT_EQ(2, btOut[0].trackIds[1]);

    EXPECT_EQ(2u, btOut[1].stamp.key.routeEpoch);
    ASSERT_EQ(1u, btOut[1].trackIds.size());
    EXPECT_EQ(1, btOut[1].trackIds[0]);  // Restarted at 1!

    ASSERT_EQ(2u, structResults.size());
    EXPECT_EQ(1u, structResults[0].stamp.key.routeEpoch);
    EXPECT_EQ(2u, structResults[1].stamp.key.routeEpoch);
    ASSERT_EQ(1u, structResults[1].trackIds.size());
    EXPECT_EQ(1, structResults[1].trackIds[0]);  // Restarted at 1!
}

TEST(GpuRouteHotplugTest, Task4GpuTilingOsdClearsInPlacePreservesOrderAndBlocksStaleOverwrite) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<HotplugPassiveSource>("src");
    auto tiler = std::make_shared<GpuTilingOsdModule>("tiler_hotplug");
    Config cfg;
    cfg.Add("routeCount", 0);
    cfg.Add("gridCols", 2);
    cfg.Add("gridRows", 1);
    cfg.Add("tileWidth", 64);
    cfg.Add("tileHeight", 48);
    cfg.Add("modelWidth", 64);
    cfg.Add("modelHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, tiler->Configure(cfg));

    auto sink = std::make_shared<ControlAndPayloadCollector>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, tiler, sink).Connect(src, tiler).Connect(tiler, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto makeBatch = [](std::uint64_t bid,
                        const std::vector<std::tuple<std::uint32_t, std::uint64_t, std::uint8_t>>& entries) {
        DetectionBatch b;
        b.batchId = bid;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const std::uint32_t r = std::get<0>(entries[i]);
            const std::uint64_t ep = std::get<1>(entries[i]);
            const std::uint8_t fill = std::get<2>(entries[i]);
            FrameDetections fd;
            fd.streamId = r;
            fd.frameId = bid;
            fd.stamp.key = {r, 1u, bid, ep};
            fd.frameRef = MakeTrackedFrameRef(r, ep, bid, 64, 48, fill, nullptr);
            b.routeIds.push_back(r);
            b.items.push_back(std::move(fd));
        }
        return b;
    };

    // Add route 10 (slot 0) and route 20 (slot 1).
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 10u, 1u, 1u})));
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 20u, 2u, 2u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(1, {{10u, 1u, 0x40}, {20u, 2u, 0xA0}}))));
    ASSERT_TRUE(sink->WaitFrames(1u, std::chrono::milliseconds(2000)));

    // Remove route 20 (slot 1): right half must clear to pure black while route 10 stays in slot 0!
    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteRemoved, 20u, 2u, 3u})));
    // Send batch with live route 10 + late stale route 20 (epoch 2, fill=0xEE).
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(2, {{10u, 1u, 0x40}, {20u, 2u, 0xEE}}))));
    ASSERT_TRUE(sink->WaitFrames(2u, std::chrono::milliseconds(2000)));

    // Add route 30 (epoch 3): reuses freed slot 1; render route 30 with fill=0x77.
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 30u, 3u, 4u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(3, {{10u, 1u, 0x40}, {30u, 3u, 0x77}}))));
    ASSERT_TRUE(sink->WaitFrames(3u, std::chrono::milliseconds(2000)));

    // Late stale route 20 (epoch 2, fill=0xFF) arrives alongside route 10: must NOT overwrite slot 1 (route 30 = 0x77)!
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(4, {{10u, 1u, 0x40}, {20u, 2u, 0xFF}}))));
    ASSERT_TRUE(sink->WaitFrames(4u, std::chrono::milliseconds(2000)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    const auto frames = sink->Frames();
    ASSERT_EQ(4u, frames.size());

    auto samplePixel = [](const GpuFrame& f, int x, int y) -> std::uint8_t {
        if (f.readyEvent) {
            f.readyEvent->Synchronize();
        }
        const std::size_t pitch =
            f.pitch > 0 ? static_cast<std::size_t>(f.pitch) : static_cast<std::size_t>(f.width) * 3u;
        std::vector<std::uint8_t> host(pitch * static_cast<std::size_t>(f.height), 0xCC);
        f.buffer->CopyToHost(host.data(), host.size());
        return host[static_cast<std::size_t>(y) * pitch + static_cast<std::size_t>(x) * 3u];
    };

    // Frame 0: slot 0 = 0x40, slot 1 = 0xA0.
    EXPECT_EQ(0x40, samplePixel(frames[0], 32, 24));
    EXPECT_EQ(0xA0, samplePixel(frames[0], 96, 24));

    // Frame 1 (after kRouteRemoved(20, 2) + stale 20): slot 0 STILL 0x40, slot 1 PURE BLACK 0x00!
    EXPECT_EQ(0x40, samplePixel(frames[1], 32, 24));
    EXPECT_EQ(0x00, samplePixel(frames[1], 96, 24));

    // Frame 2 (route 30 reused slot 1): slot 0 = 0x40, slot 1 = 0x77.
    EXPECT_EQ(0x40, samplePixel(frames[2], 32, 24));
    EXPECT_EQ(0x77, samplePixel(frames[2], 96, 24));

    // Frame 3 (stale route 20 attempted overwrite): slot 1 STILL 0x77 (never overwritten by 0xFF)!
    EXPECT_EQ(0x40, samplePixel(frames[3], 32, 24));
    EXPECT_EQ(0x77, samplePixel(frames[3], 96, 24));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// -----------------------------------------------------------------------------
// Task 5: Dual QueueFullPolicy::kBlock fail-fast check (Init + first ProcessGpu)
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task5DualBlockPolicyFailFastInInitAndFirstProcess) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // Case A: non-kBlock set BEFORE Init() -> Init() fails fast.
    {
        auto src = std::make_shared<MultiStreamSourceModule>("multi_src_init_fail");
        auto sink = std::make_shared<ControlAndPayloadCollector>("sink");
        PipelineBuilder builder;
        builder.AddModules(src, sink).Connect(src, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kDropOldest);
        EXPECT_NE(ErrorCode::SUCCESS, pipeline->Init());
        pipeline->DeInit();
    }

    // Case B: kBlock during Init(), mutated to kDropCurrent BEFORE Start() -> first ProcessGpu() fails fast!
    {
        auto src = std::make_shared<MultiStreamSourceModule>("multi_src_proc_fail");
        auto sink = std::make_shared<ControlAndPayloadCollector>("sink");
        PipelineBuilder builder;
        builder.AddModules(src, sink).Connect(src, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());

        // Mutate policy between Init() and Start().
        pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kDropCurrent);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline) {
            if (pipeline->GetSnapshot().code != ErrorCode::SUCCESS) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto snap = pipeline->GetSnapshot();
        EXPECT_NE(ErrorCode::SUCCESS, snap.code);

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }
}

// -----------------------------------------------------------------------------
// Task 5: State machine, Starting/Retiring busy, monotonic epoch, EOF/failOpen,
//         ReloadRoute invalid arg + timeoutMs budget, hung reader async reap
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task5StateMachineBoundarySemanticsAndHungReaderAsyncReap) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();
    ModuleSchema schema;
    ASSERT_TRUE(GpuModuleSchemaRegistry::GetInstance().Find("MultiStreamSourceModule", schema));

    auto src = std::make_shared<MultiStreamSourceModule>("multi_src_sm");
    auto sink = std::make_shared<ControlAndPayloadCollector>("sink");

    std::atomic<bool> failFactory{false};
    std::atomic<bool> blockFactory{false};
    std::mutex factoryGateMu;
    std::condition_variable factoryGateCv;
    bool factoryEntered = false;
    bool factoryRelease = false;

    std::atomic<bool> makeFailOpen{false};
    std::atomic<bool> makeHung{false};
    std::atomic<int> hungDelayMs{120};
    std::atomic<std::uint64_t> maxFramesCfg{0};

    src->SetReaderFactory([&](std::uint32_t routeId, const StreamRouteConfig&) -> std::unique_ptr<IStreamReader> {
        if (blockFactory.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(factoryGateMu);
            factoryEntered = true;
            factoryGateCv.notify_all();
            factoryGateCv.wait(lk, [&]() { return factoryRelease; });
        }
        if (failFactory.load(std::memory_order_acquire)) {
            return nullptr;
        }
        MockStreamReaderConfig mcfg;
        mcfg.width = 16;
        mcfg.height = 16;
        mcfg.frameIntervalMs = 5;
        mcfg.failOpen = makeFailOpen.load(std::memory_order_acquire);
        mcfg.blockReadUntilInterrupt = makeHung.load(std::memory_order_acquire);
        mcfg.interruptDelayMs = hungDelayMs.load(std::memory_order_acquire);
        mcfg.maxFrames = maxFramesCfg.load(std::memory_order_acquire);
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    StreamRouteConfig validCfg;
    validCfg.uri = "mock://cam";

    // 1. Invalid config & unknown RemoveRoute.
    StreamRouteConfig badCfg;
    badCfg.uri = "";
    EXPECT_EQ(RouteOpStatus::kInvalidArg, src->AddRoute(1u, badCfg));
    EXPECT_EQ(RouteOpStatus::kNotFound, src->RemoveRoute(99u, 100));

    // 2. Reader construction failure rolls back cleanly with ZERO kRouteAdded emitted.
    failFactory.store(true, std::memory_order_release);
    EXPECT_EQ(RouteOpStatus::kFailure, src->AddRoute(1u, validCfg));
    EXPECT_EQ(RouteLifecycleState::kClosed, src->GetRouteState(1u));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_TRUE(sink->Controls().empty());
    failFactory.store(false, std::memory_order_release);

    // 3. RemoveRoute during Starting returns kRouteBusy without mutating state or emitting signals.
    blockFactory.store(true, std::memory_order_release);
    std::uint64_t ep1 = 0;
    std::thread addThread([&]() { EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(1u, validCfg, &ep1)); });
    {
        std::unique_lock<std::mutex> lk(factoryGateMu);
        ASSERT_TRUE(factoryGateCv.wait_for(lk, std::chrono::seconds(2), [&]() { return factoryEntered; }));
    }
    EXPECT_EQ(RouteLifecycleState::kStarting, src->GetRouteState(1u));
    EXPECT_EQ(RouteOpStatus::kAlreadyExists, src->AddRoute(1u, validCfg));
    EXPECT_EQ(RouteOpStatus::kRouteBusy, src->RemoveRoute(1u, 100));
    EXPECT_EQ(RouteLifecycleState::kStarting, src->GetRouteState(1u));
    {
        std::lock_guard<std::mutex> lk(factoryGateMu);
        factoryRelease = true;
    }
    factoryGateCv.notify_all();
    addThread.join();
    blockFactory.store(false, std::memory_order_release);
    EXPECT_EQ(1u, ep1);
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(1u));
    EXPECT_EQ(RouteOpStatus::kAlreadyExists, src->AddRoute(1u, validCfg));

    // 4. ReloadRoute with invalid config returns kInvalidArg and does NOT harm existing route 1!
    EXPECT_EQ(RouteOpStatus::kInvalidArg, src->ReloadRoute(1u, badCfg, 500));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(1u));

    // 5. Unexpected EOF keeps route Active (no auto kRouteRemoved).
    maxFramesCfg.store(2u, std::memory_order_release);
    std::uint64_t epEof = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(2u, validCfg, &epEof));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(2u));
    EXPECT_EQ(RouteOpStatus::kOk, src->RemoveRoute(2u, 500));
    maxFramesCfg.store(0u, std::memory_order_release);

    // 6. Async remote open failure keeps route Active until explicit RemoveRoute.
    makeFailOpen.store(true, std::memory_order_release);
    std::uint64_t epFailOpen = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(3u, validCfg, &epFailOpen));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(3u));
    EXPECT_EQ(RouteOpStatus::kOk, src->RemoveRoute(3u, 500));
    makeFailOpen.store(false, std::memory_order_release);

    // 7. Hung reader: RemoveRoute times out -> async reaper -> Retiring returns kRouteBusy -> recovers to Closed!
    makeHung.store(true, std::memory_order_release);
    hungDelayMs.store(150, std::memory_order_release);
    std::uint64_t epHung = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(4u, validCfg, &epHung));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    EXPECT_EQ(RouteOpStatus::kOk, src->RemoveRoute(4u, 15));
    EXPECT_EQ(RouteLifecycleState::kRetiring, src->GetRouteState(4u));
    EXPECT_EQ(RouteOpStatus::kRouteBusy, src->AddRoute(4u, validCfg));
    EXPECT_EQ(RouteOpStatus::kRouteBusy, src->RemoveRoute(4u, 15));

    // Wait for background reaper to finish joining hung reader.
    const auto closedDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < closedDeadline &&
           src->GetRouteState(4u) != RouteLifecycleState::kClosed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(RouteLifecycleState::kClosed, src->GetRouteState(4u));

    // 8. ReloadRoute total timeoutMs budget: hung reader exceeding budget returns kRouteBusy promptly!
    std::uint64_t epHung2 = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(4u, validCfg, &epHung2));
    EXPECT_GT(epHung2, epHung);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(RouteOpStatus::kRouteBusy, src->ReloadRoute(4u, validCfg, 20));
    const auto elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 120);  // Must not wait for full 150ms reader exit!
    makeHung.store(false, std::memory_order_release);

    // 9. Monotonic never-reset routeEpoch across 25 consecutive remove/add cycles on route 1.
    std::uint64_t prevEpoch = ep1;
    for (int i = 0; i < 25; ++i) {
        std::uint64_t nextEpoch = 0;
        ASSERT_EQ(RouteOpStatus::kOk, src->ReloadRoute(1u, validCfg, 500, &nextEpoch));
        EXPECT_GT(nextEpoch, prevEpoch);
        prevEpoch = nextEpoch;
    }

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_EQ(RouteOpStatus::kShuttingDown, src->AddRoute(1u, validCfg));
    EXPECT_EQ(RouteOpStatus::kShuttingDown, src->RemoveRoute(1u, 100));
    EXPECT_EQ(RouteOpStatus::kShuttingDown, src->ReloadRoute(1u, validCfg, 100));
}

// -----------------------------------------------------------------------------
// Task 5/6: Concurrent Add/Remove/Reload racing with Pipeline::Stop() & DeInit()
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task5ConcurrentAddRemoveReloadWithStopAndDeInit) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto src = std::make_shared<MultiStreamSourceModule>("multi_src_race");
    src->SetReaderFactory([liveRefs](std::uint32_t routeId, const StreamRouteConfig&) {
        MockStreamReaderConfig mcfg;
        mcfg.width = 16;
        mcfg.height = 16;
        mcfg.frameIntervalMs = 2;
        mcfg.liveFrameRefs = liveRefs;
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    auto batcher = std::make_shared<GpuBatcherModule>("batcher_race", 8);
    Config bCfg;
    bCfg.Add("maxBatchSize", 8);
    bCfg.Add("routeCount", 0);
    bCfg.Add("dynamicRoutes", true);
    bCfg.Add("maxWaitMs", 10);
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(bCfg));

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_race");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    PipelineBuilder builder;
    builder.AddModules(src, batcher, structOut).Connect(src, batcher).Connect(batcher, structOut);
    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::atomic<bool> stopWorkers{false};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            StreamRouteConfig cfg;
            cfg.uri = "mock://race_" + std::to_string(t);
            std::uint32_t base = static_cast<std::uint32_t>(t * 4);
            while (!stopWorkers.load(std::memory_order_acquire)) {
                for (std::uint32_t r = base; r < base + 4; ++r) {
                    const RouteOpStatus a = src->AddRoute(r, cfg);
                    if (a == RouteOpStatus::kShuttingDown) {
                        return;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    const RouteOpStatus rem = src->RemoveRoute(r, 50);
                    if (rem == RouteOpStatus::kShuttingDown) {
                        return;
                    }
                    const RouteOpStatus rel = src->ReloadRoute(r, cfg, 50);
                    if (rel == RouteOpStatus::kShuttingDown) {
                        return;
                    }
                }
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    stopWorkers.store(true, std::memory_order_release);
    for (std::size_t i = 0; i < workers.size(); ++i) {
        workers[i].join();
    }

    // All FrameRefs must be zero after Stop + DeInit!
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// Task 6: Full E2E pipeline hotplug (causal order, track reset, FrameRef == 0
//         after downstream drain + GPU completionEvent kReady)
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task6EndToEndPipelineHotplugZeroStaleAndZeroFrameRefAfterDrain) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto src = std::make_shared<MultiStreamSourceModule>("src_e2e");
    src->SetReaderFactory([liveRefs](std::uint32_t routeId, const StreamRouteConfig&) {
        MockStreamReaderConfig mcfg;
        mcfg.width = 32;
        mcfg.height = 24;
        mcfg.fillByte = static_cast<std::uint8_t>(0x20 + (routeId % 8) * 16);
        mcfg.frameIntervalMs = 4;
        mcfg.liveFrameRefs = liveRefs;
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    auto pre = std::make_shared<GpuPreprocessModule>("pre_e2e");
    Config preCfg;
    preCfg.Add("targetWidth", 16);
    preCfg.Add("targetHeight", 16);
    ASSERT_EQ(ErrorCode::SUCCESS, pre->Configure(preCfg));

    auto batcher = std::make_shared<GpuBatcherModule>("batcher_e2e", 4);
    Config bCfg;
    bCfg.Add("maxBatchSize", 4);
    bCfg.Add("routeCount", 0);
    bCfg.Add("dynamicRoutes", true);
    bCfg.Add("maxWaitMs", 15);
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(bCfg));

    auto infer = std::make_shared<GpuInferModule>("infer_e2e");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new FixedDetectionFakeEngine()));

    auto post = std::make_shared<GpuPostprocessModule>("post_e2e");
    Config pCfg;
    pCfg.Add("format", std::string("xyxy6"));
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(pCfg));

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_e2e");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    sCfg.Add("modelWidth", 64);
    sCfg.Add("modelHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    auto osd = std::make_shared<GpuTilingOsdModule>("osd_e2e");
    Config oCfg;
    oCfg.Add("routeCount", 0);
    oCfg.Add("gridCols", 2);
    oCfg.Add("gridRows", 2);
    oCfg.Add("tileWidth", 32);
    oCfg.Add("tileHeight", 24);
    oCfg.Add("modelWidth", 64);
    oCfg.Add("modelHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, osd->Configure(oCfg));

    auto osdSink = std::make_shared<ControlAndPayloadCollector>("osd_sink_e2e");

    std::mutex sinkMu;
    std::condition_variable sinkCv;
    std::unordered_map<std::uint32_t, std::uint64_t> sinkClosedEpochs;
    std::unordered_map<std::uint64_t, int> firstTrackIdPerEpoch;
    std::atomic<std::uint64_t> staleObserved{0};

    structOut->SetCallback([&](const StructuredFrameResult& res) {
        std::lock_guard<std::mutex> lk(sinkMu);
        const auto closedIt = sinkClosedEpochs.find(res.routeId);
        if (closedIt != sinkClosedEpochs.end() && res.stamp.key.routeEpoch <= closedIt->second) {
            staleObserved.fetch_add(1, std::memory_order_relaxed);
        }
        if (!res.trackIds.empty() &&
            firstTrackIdPerEpoch.find(res.stamp.key.routeEpoch) == firstTrackIdPerEpoch.end()) {
            firstTrackIdPerEpoch[res.stamp.key.routeEpoch] = res.trackIds[0];
        }
    });
    structOut->SetControlCallback([&](const GpuRouteControlSignal& ctrl) {
        std::lock_guard<std::mutex> lk(sinkMu);
        if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
            auto it = sinkClosedEpochs.find(ctrl.routeId);
            if (it == sinkClosedEpochs.end() || ctrl.routeEpoch > it->second) {
                sinkClosedEpochs[ctrl.routeId] = ctrl.routeEpoch;
            }
            sinkCv.notify_all();
        }
    });

    PipelineBuilder builder;
    builder.AddModules(src, pre, batcher, infer, post, structOut, osd, osdSink)
        .Connect(src, pre)
        .Connect(pre, batcher)
        .Connect(batcher, infer)
        .Connect(infer, post)
        .Connect(post, structOut)
        .Connect(post, osd)
        .Connect(osd, osdSink);

    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    StreamRouteConfig cfg;
    cfg.uri = "mock://e2e";

    std::uint64_t epA1 = 0, epB1 = 0, epA2 = 0;
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(0u, cfg, &epA1));
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(1u, cfg, &epB1));

    // Wait for both routes to emit frames.
    const auto waitFramesDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < waitFramesDeadline &&
           (structOut->GetRouteFrameCount(0u) < 3u || structOut->GetRouteFrameCount(1u) < 3u)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_GE(structOut->GetRouteFrameCount(0u), 3u);
    EXPECT_GE(structOut->GetRouteFrameCount(1u), 3u);

    // Remove route 0, then re-add route 0 with epA2 -> track ID must restart at 1!
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(0u, 1000));
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(0u, cfg, &epA2));
    EXPECT_GT(epA2, epB1);

    const auto waitReaddDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < waitReaddDeadline) {
        {
            std::lock_guard<std::mutex> lk(sinkMu);
            if (firstTrackIdPerEpoch.find(epA2) != firstTrackIdPerEpoch.end()) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Now remove BOTH routes and wait until BOTH downstream sinks process kRouteRemoved!
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(0u, 1000));
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(1u, 1000));

    // Wait for StructuredOutput sink to observe both kRouteRemoved signals.
    {
        std::unique_lock<std::mutex> lk(sinkMu);
        ASSERT_TRUE(sinkCv.wait_for(lk, std::chrono::seconds(3), [&]() {
            return sinkClosedEpochs.count(0u) && sinkClosedEpochs[0u] >= epA2 && sinkClosedEpochs.count(1u) &&
                   sinkClosedEpochs[1u] >= epB1;
        }));
    }
    // Wait for OSD sink to observe both kRouteRemoved signals.
    ASSERT_TRUE(
        osdSink->WaitControlMatch(GpuRouteControlKind::kRouteRemoved, 0u, epA2, std::chrono::milliseconds(3000)));
    ASSERT_TRUE(
        osdSink->WaitControlMatch(GpuRouteControlKind::kRouteRemoved, 1u, epB1, std::chrono::milliseconds(3000)));

    // Wait for GPU completion events of composite frames and drop collector references
    // (exact §3.5 measurement point: after kRouteRemoved processed by all sinks + GPU events kReady).
    const auto osdFrames = osdSink->Frames();
    for (std::size_t i = 0; i < osdFrames.size(); ++i) {
        if (osdFrames[i].readyEvent) {
            ASSERT_TRUE(osdFrames[i].readyEvent->Synchronize());
        }
    }
    osdSink->ClearAll();

    // Push a fresh harmless control signal to trigger GpuModuleBase::ReapRetainedInputs()
    // on Preprocess/Infer/OSD so already-kReady retained input buffers are reaped BEFORE Stop().
    // (Or wait briefly; even better, check after GPU sync + brief tick.)
    const auto drainDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < drainDeadline && liveRefs->load(std::memory_order_acquire) != 0) {
        // Trigger reaping of kReady retained inputs if any stage hasn't received another message yet.
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Note: stages like GpuPreprocessModule and GpuTilingOsdModule reap their last
    // `m_inFlightInputs` on the next `Process()` call (which happened when `kRouteRemoved`
    // arrived!) or on `DeInit()`. Verify liveRefs == 0 RIGHT HERE (while pipeline is still running,
    // or right after GPU work finishes)!
    if (liveRefs->load(std::memory_order_acquire) != 0) {
        // Send a dummy add+remove or check if last retained input is waiting for a post-sync reap.
        std::uint64_t epDummy = 0;
        ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(999u, cfg, &epDummy));
        ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(999u, 1000));
        ASSERT_TRUE(osdSink->WaitControlMatch(
            GpuRouteControlKind::kRouteRemoved, 999u, epDummy, std::chrono::milliseconds(2000)));
        osdSink->ClearAll();
    }
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_EQ(0u, staleObserved.load(std::memory_order_relaxed));
    {
        std::lock_guard<std::mutex> lk(sinkMu);
        ASSERT_TRUE(firstTrackIdPerEpoch.count(epA1) > 0);
        ASSERT_TRUE(firstTrackIdPerEpoch.count(epA2) > 0);
        EXPECT_EQ(1, firstTrackIdPerEpoch[epA1]);
        EXPECT_EQ(1, firstTrackIdPerEpoch[epA2]);  // Re-added route restarts ByteTrack ID at 1!
    }
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// Task 5 (P1 regression): Repeated kRetryableError reconnects with fresh reader
// instances, strictly monotonic streamEpoch within same routeEpoch, and clean
// ReloadRoute advancing routeEpoch with zero stale output and FrameRef == 0.
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, Task5RetryableDisconnectReconnectsRepeatedlyAndReloadsCleanly) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    std::atomic<int> readerGeneration{0};

    auto src = std::make_shared<MultiStreamSourceModule>("src_reconnect");
    src->SetReaderFactory([liveRefs, &readerGeneration](std::uint32_t routeId, const StreamRouteConfig&) {
        const int gen = readerGeneration.fetch_add(1, std::memory_order_acq_rel);
        MockStreamReaderConfig mcfg;
        mcfg.width = 16;
        mcfg.height = 16;
        mcfg.frameIntervalMs = 3;
        mcfg.liveFrameRefs = liveRefs;
        if (gen == 0) {
            // Generation 0: emit 3 frames then trigger first retryable disconnect.
            mcfg.retryableErrorAfterFrames = 3;
        } else if (gen == 1) {
            // Generation 1: recover and emit 3 frames, then trigger second retryable disconnect.
            mcfg.retryableErrorAfterFrames = 3;
        } else if (gen == 2) {
            // Generation 2: simulate transient failed reopen once before generation 3 succeeds.
            mcfg.failOpen = true;
        } else {
            // Generation 3+: steady healthy stream (both post-2nd-reconnect and post-reload).
            mcfg.retryableErrorAfterFrames = 0;
        }
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    auto pre = std::make_shared<GpuPreprocessModule>("pre_reconnect");
    Config preCfg;
    preCfg.Add("targetWidth", 16);
    preCfg.Add("targetHeight", 16);
    ASSERT_EQ(ErrorCode::SUCCESS, pre->Configure(preCfg));

    auto batcher = std::make_shared<GpuBatcherModule>("batcher_reconnect", 2);
    Config bCfg;
    bCfg.Add("maxBatchSize", 2);
    bCfg.Add("routeCount", 0);
    bCfg.Add("dynamicRoutes", true);
    bCfg.Add("maxWaitMs", 10);
    ASSERT_EQ(ErrorCode::SUCCESS, batcher->Configure(bCfg));

    auto infer = std::make_shared<GpuInferModule>("infer_reconnect");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new FixedDetectionFakeEngine()));

    auto post = std::make_shared<GpuPostprocessModule>("post_reconnect");
    Config pCfg;
    pCfg.Add("format", std::string("xyxy6"));
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(pCfg));

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_reconnect");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    sCfg.Add("modelWidth", 64);
    sCfg.Add("modelHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    std::mutex sinkMu;
    std::condition_variable sinkCv;
    std::unordered_map<std::uint32_t, std::uint64_t> sinkClosedEpochs;
    std::atomic<std::uint64_t> staleObserved{0};
    bool sinkSawEp1Stream1 = false;
    bool sinkSawEp1Stream2 = false;
    bool sinkSawEp1Stream3 = false;
    bool sinkSawEp2 = false;
    int ep2FirstTrackId = -1;

    structOut->SetCallback([&](const StructuredFrameResult& res) {
        std::lock_guard<std::mutex> lk(sinkMu);
        const auto it = sinkClosedEpochs.find(res.routeId);
        if (it != sinkClosedEpochs.end() && res.stamp.key.routeEpoch <= it->second) {
            staleObserved.fetch_add(1, std::memory_order_relaxed);
        }
        if (res.routeId == 10u) {
            if (res.stamp.key.routeEpoch == 1u) {
                if (res.stamp.key.epoch == 1u)
                    sinkSawEp1Stream1 = true;
                if (res.stamp.key.epoch == 2u)
                    sinkSawEp1Stream2 = true;
                if (res.stamp.key.epoch == 3u)
                    sinkSawEp1Stream3 = true;
            } else if (res.stamp.key.routeEpoch > 1u) {
                sinkSawEp2 = true;
                if (ep2FirstTrackId < 0 && !res.trackIds.empty()) {
                    ep2FirstTrackId = res.trackIds[0];
                }
            }
            sinkCv.notify_all();
        }
    });
    structOut->SetControlCallback([&](const GpuRouteControlSignal& ctrl) {
        std::lock_guard<std::mutex> lk(sinkMu);
        if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
            auto it = sinkClosedEpochs.find(ctrl.routeId);
            if (it == sinkClosedEpochs.end() || ctrl.routeEpoch > it->second) {
                sinkClosedEpochs[ctrl.routeId] = ctrl.routeEpoch;
            }
            sinkCv.notify_all();
        }
    });

    // Also attach a direct collector after source to verify exact GpuFrame streamEpoch & control signals.
    auto directSink = std::make_shared<ControlAndPayloadCollector>("direct_sink");

    PipelineBuilder builder;
    builder.AddModules(src, directSink, pre, batcher, infer, post, structOut)
        .Connect(src, directSink)
        .Connect(src, pre)
        .Connect(pre, batcher)
        .Connect(batcher, infer)
        .Connect(infer, post)
        .Connect(post, structOut);
    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    StreamRouteConfig cfg;
    cfg.uri = "mock://flaky_rtsp";

    std::uint64_t ep1 = 0;
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(10u, cfg, &ep1));
    EXPECT_EQ(1u, ep1);

    // Wait until frames from streamEpoch 1, 2, AND 3 (after two retryable disconnects + 1 failed reopen)
    // all flow through the entire GPU pipeline to StructuredOutput under routeEpoch == ep1.
    {
        std::unique_lock<std::mutex> lk(sinkMu);
        ASSERT_TRUE(sinkCv.wait_for(lk, std::chrono::seconds(5), [&]() {
            return sinkSawEp1Stream1 && sinkSawEp1Stream2 && sinkSawEp1Stream3;
        }));
    }
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(10u));

    // Verify ZERO kRouteRemoved was emitted during retryable reconnects.
    {
        const auto ctrls = directSink->Controls();
        for (std::size_t i = 0; i < ctrls.size(); ++i) {
            EXPECT_NE(GpuRouteControlKind::kRouteRemoved, ctrls[i].kind);
        }
    }

    // Now ReloadRoute(10): routeEpoch MUST increment (ep2 > ep1), track ID resets to 1,
    // and ZERO stale ep1 outputs may arrive after kRouteRemoved(10, ep1).
    std::uint64_t ep2 = 0;
    ASSERT_EQ(RouteOpStatus::kOk, src->ReloadRoute(10u, cfg, 1000, &ep2));
    EXPECT_GT(ep2, ep1);

    {
        std::unique_lock<std::mutex> lk(sinkMu);
        ASSERT_TRUE(sinkCv.wait_for(lk, std::chrono::seconds(4), [&]() { return sinkSawEp2 && ep2FirstTrackId > 0; }));
    }
    EXPECT_EQ(1, ep2FirstTrackId);

    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(10u, 1000));
    ASSERT_TRUE(
        directSink->WaitControlMatch(GpuRouteControlKind::kRouteRemoved, 10u, ep2, std::chrono::milliseconds(2000)));
    {
        std::unique_lock<std::mutex> lk(sinkMu);
        ASSERT_TRUE(sinkCv.wait_for(lk, std::chrono::seconds(3), [&]() {
            const auto it = sinkClosedEpochs.find(10u);
            return it != sinkClosedEpochs.end() && it->second >= ep2;
        }));
    }
    directSink->ClearAll();

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_EQ(0u, staleObserved.load(std::memory_order_relaxed));
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

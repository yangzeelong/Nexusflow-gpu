#include <nexusflow_gpu/GpuExtension.hpp>

#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuStream.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"
#include "pipeline/infer/GpuInferModule.hpp"
#include "pipeline/sink/GpuStructuredOutputModule.hpp"
#include "pipeline/sink/GpuTilingOsdModule.hpp"
#include "pipeline/source/MultiStreamSourceModule.hpp"
#include "pipeline/tracker/ByteTrackModule.hpp"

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
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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

class HotplugCollector : public Module {
public:
    explicit HotplugCollector(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (const auto* ctrl = msg.BorrowPtr<GpuRouteControlSignal>()) {
            m_controls.push_back(*ctrl);
        } else if (const auto* batch = msg.BorrowPtr<FrameResultBatch>()) {
            m_resultBatches.push_back(*batch);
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

    bool WaitResultBatches(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_resultBatches.size() >= n; });
    }

    bool WaitFrames(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_frames.size() >= n; });
    }

    std::vector<GpuRouteControlSignal> Controls() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_controls;
    }

    std::vector<FrameResultBatch> ResultBatches() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_resultBatches;
    }

    std::vector<GpuFrame> Frames() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_frames;
    }

    void ClearAll() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_controls.clear();
        m_resultBatches.clear();
        m_frames.clear();
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<GpuRouteControlSignal> m_controls;
    std::vector<FrameResultBatch> m_resultBatches;
    std::vector<GpuFrame> m_frames;
};

/// Deterministic xyxy6 IModelBackend emitting 1 consistent detection per sample
/// in the batch so E2E hotplug pipelines verify ByteTrack track ID resets & OSD.
class FixedDetectionContextBackend : public IInferContextBackend {
public:
    InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                           std::vector<GpuTensor>& outputs,
                           GpuStream& stream,
                           GpuMemoryPool& pool,
                           const std::shared_ptr<GpuEvent>& completionEvent,
                           std::string* error) override {
        if (inputs.empty() || inputs[0].shape.empty() || inputs[0].shape[0] <= 0) {
            if (error) {
                *error = "invalid batch input";
            }
            return InferStatus::kInvalidInput;
        }
        const std::int64_t batch = inputs[0].shape[0];
        const std::size_t elems = static_cast<std::size_t>(batch) * 6u;
        std::vector<float> host(elems, 0.0f);
        for (std::int64_t b = 0; b < batch; ++b) {
            host[static_cast<std::size_t>(b) * 6u + 0u] = 2.0f;
            host[static_cast<std::size_t>(b) * 6u + 1u] = 2.0f;
            host[static_cast<std::size_t>(b) * 6u + 2u] = 14.0f;
            host[static_cast<std::size_t>(b) * 6u + 3u] = 14.0f;
            host[static_cast<std::size_t>(b) * 6u + 4u] = 0.92f;
            host[static_cast<std::size_t>(b) * 6u + 5u] = 0.0f;
        }
        const std::size_t bytes = elems * sizeof(float);
        auto outBuf = pool.Acquire(bytes, MemoryType::kDevice);
        if (!outBuf || !outBuf->CopyFromHost(host.data(), bytes, &stream)) {
            if (error) {
                *error = "failed to write output buffer";
            }
            return InferStatus::kExecutionError;
        }
        if (completionEvent) {
            outBuf->AttachCompletionEvent(completionEvent);
        }

        GpuTensor out;
        out.name = "dets";
        out.dtype = DataType::kFloat32;
        out.shape = {batch, 1, 6};
        out.buffer = std::move(outBuf);
        outputs.clear();
        outputs.push_back(std::move(out));
        return InferStatus::kOk;
    }
};

class FixedDetectionModelBackend : public IModelBackend {
public:
    std::string BackendName() const override { return "hotplug_fixed_xyxy6"; }

    ErrorCode LoadModel(const ModelEngineConfig& config, std::string* /*error*/) override {
        m_deviceId = config.deviceId;
        m_maxBatch = config.maxBatchSize > 0 ? config.maxBatchSize : 1;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    bool IsLoaded() const override { return m_loaded; }
    int DeviceId() const override { return m_deviceId; }
    int MaxBatchSize() const override { return m_maxBatch; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override {
        TensorBindingSpec spec;
        spec.name = "input";
        spec.dtype = DataType::kFloat32;
        spec.shape = {-1, 3, 16, 16};
        spec.isInput = true;
        return {spec};
    }

    std::vector<TensorBindingSpec> GetOutputSpecs() const override {
        TensorBindingSpec spec;
        spec.name = "dets";
        spec.dtype = DataType::kFloat32;
        spec.shape = {-1, 1, 6};
        spec.isInput = false;
        return {spec};
    }

    std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& /*stream*/, std::string* /*error*/) override {
        return std::unique_ptr<IInferContextBackend>(new FixedDetectionContextBackend());
    }

private:
    int m_deviceId = 0;
    int m_maxBatch = 1;
    bool m_loaded = false;
};

struct ScopedBackendRegistration {
    std::string name;
    ScopedBackendRegistration(std::string backendName, ModelBackendFactory::CreatorFunc creator)
        : name(std::move(backendName)) {
        ModelBackendFactory::GetInstance().Register(name, std::move(creator));
    }
    ~ScopedBackendRegistration() { ModelBackendFactory::GetInstance().Unregister(name); }
};

Config MakeHotplugInferConfig(const std::string& backendName, int maxBatchSize, int maxBatchWaitMs) {
    Config cfg;
    cfg.Add("backend", backendName);
    cfg.Add("modelVersion", std::string("hotplug-v1"));
    cfg.Add("deviceId", 0);
    cfg.Add("maxBatchSize", maxBatchSize);
    cfg.Add("numContexts", 1);
    cfg.Add("overflowPolicy", std::string("dropOldest"));
    cfg.Add("maxBufferedFramesPerRoute", maxBatchSize);
    cfg.Add("maxBatchWaitMs", maxBatchWaitMs);
    cfg.Add("pollIntervalMs", 1);
    cfg.Add("idleWakeMs", 2);
    cfg.Add("cropFromObjects", false);
    cfg.Add("preprocessor", std::string("resize_norm"));
    cfg.Add("preprocess.targetWidth", 16);
    cfg.Add("preprocess.targetHeight", 16);
    cfg.Add("preprocess.outputName", std::string("input"));
    cfg.Add("postprocessor", std::string("xyxy6_det"));
    cfg.Add("postprocess.scoreThreshold", 0.5f);
    cfg.Add("postprocess.nmsIouThreshold", 0.45f);
    cfg.Add("postprocess.maxDetections", 10);
    return cfg;
}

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

ObjectInfo MakeHotplugObject(float x1, float y1, float x2, float y2) {
    ObjectInfo obj;
    obj.box = {x1, y1, x2, y2};
    obj.classId = 0;
    obj.score = 0.9f;
    obj.parentIndex = -1;
    obj.modelName = "det";
    return obj;
}

}  // namespace

// -----------------------------------------------------------------------------
// 1. FrameKey trailing routeEpoch, hash, ToString, CloneAble, Tombstone
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, FrameKeyRouteEpochAndTombstoneTrackerContracts) {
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

    GpuRouteControlSignal sig{GpuRouteControlKind::kRouteRemoved, 5u, 42u, 99u};
    Message origMsg = MakeMessage(sig, "src");
    Message clonedMsg = origMsg.Clone();
    ASSERT_TRUE(clonedMsg.HasType<GpuRouteControlSignal>());
    EXPECT_EQ(sig, clonedMsg.Borrow<GpuRouteControlSignal>());

    RouteEpochTracker tracker;
    EXPECT_FALSE(tracker.HasClosedEpoch(0u));
    EXPECT_FALSE(tracker.IsClosedOrStale(0u, 0u));
    EXPECT_EQ(RouteEpochVerdict::kAccept, tracker.EvaluateFrame(0u, 0u));

    EXPECT_TRUE(tracker.OnRouteRemoved(0u, 0u));
    EXPECT_TRUE(tracker.HasClosedEpoch(0u));
    EXPECT_TRUE(tracker.IsClosedOrStale(0u, 0u));
    EXPECT_EQ(RouteEpochVerdict::kDropStale, tracker.EvaluateFrame(0u, 0u));
    EXPECT_FALSE(tracker.IsActive(0u));

    EXPECT_TRUE(tracker.OnRouteAdded(0u, 1u));
    EXPECT_TRUE(tracker.IsActive(0u));
    EXPECT_FALSE(tracker.OnRouteRemoved(0u, 0u));
    EXPECT_TRUE(tracker.IsActive(0u));
    EXPECT_EQ(RouteEpochVerdict::kAccept, tracker.EvaluateFrame(0u, 1u));

    std::uint64_t prevEpoch = 999;
    EXPECT_EQ(RouteEpochVerdict::kImplicitAdvance, tracker.EvaluateFrame(0u, 3u, &prevEpoch));
    EXPECT_EQ(1u, prevEpoch);
    EXPECT_EQ(RouteEpochVerdict::kDropStale, tracker.EvaluateFrame(0u, 2u));

    tracker.Reset();
    EXPECT_FALSE(tracker.HasClosedEpoch(0u));
    EXPECT_EQ(RouteEpochVerdict::kAccept, tracker.EvaluateFrame(0u, 0u));
}

// -----------------------------------------------------------------------------
// 2. GpuInferModule Scheme B: PurgeRoute + immediate signal forward + tombstone
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, GpuInferPurgesRemovedRouteForwardsControlAndReleasesFrameRefs) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::string kBackend = "hotplug_fixed_xyxy6";
    ScopedBackendRegistration reg(kBackend,
                                  []() { return std::unique_ptr<IModelBackend>(new FixedDetectionModelBackend()); });

    auto src = std::make_shared<HotplugPassiveSource>("src");
    auto infer = std::make_shared<GpuInferModule>("infer");
    // maxBatchSize=4 and long maxBatchWaitMs=2000 so pushed frames stay buffered until PurgeRoute.
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(MakeHotplugInferConfig(kBackend, 4, 2000)));
    auto tracker = std::make_shared<ByteTrackModule>("bt");
    auto sink = std::make_shared<HotplugCollector>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, infer, tracker, sink).Connect(src, infer).Connect(infer, tracker).Connect(tracker, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 20u, 2u, 1u})));
    ASSERT_TRUE(sink->WaitControls(1u, std::chrono::milliseconds(1500)));

    auto route20Refs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto pushGpuFrame = [&](std::uint32_t r, std::uint64_t ep, std::uint64_t idx) {
        FrameRef ref = MakeTrackedFrameRef(r, ep, idx, 16, 16, 0x33, route20Refs);
        GpuFrame f;
        f.buffer = ref->buffer;
        f.readyEvent = ref->readyEvent;
        f.frameRef = ref;
        f.stamp = ref->stamp;
        f.frameId = idx;
        f.streamId = r;
        f.width = 16;
        f.height = 16;
        f.pitch = 16 * 3;
        f.format = PixelFormat::kBGR8;
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(f))));
    };

    // Push 2 frames on route 20 (held in FrameBatcher because batch size is 4).
    pushGpuFrame(20u, 2u, 1u);
    pushGpuFrame(20u, 2u, 2u);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(2, route20Refs->load(std::memory_order_acquire));

    // Remove route 20(epoch 2): PurgeRoute releases buffered FrameRefs & forwards control immediately.
    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteRemoved, 20u, 2u, 2u})));
    ASSERT_TRUE(sink->WaitControls(2u, std::chrono::milliseconds(1500)));

    // Late stale frame on route 20(epoch 2) is dropped by tombstone and releases FrameRef.
    pushGpuFrame(20u, 2u, 3u);

    const auto relDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < relDeadline && route20Refs->load(std::memory_order_acquire) != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(0, route20Refs->load(std::memory_order_acquire));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_TRUE(sink->ResultBatches().empty());
    EXPECT_EQ(0, route20Refs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 3. Downstream ByteTrackModule -> GpuStructuredOutputModule hotplug contracts
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, ByteTrackAndStructuredOutputResetTracksAndDropStaleEpochs) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<HotplugPassiveSource>("src");
    auto bt = std::make_shared<ByteTrackModule>("bt");
    auto btSink = std::make_shared<HotplugCollector>("bt_sink");

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_out");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    std::mutex resMu;
    std::vector<FrameResult> structResults;
    std::vector<GpuRouteControlSignal> structCtrls;
    std::condition_variable resCv;
    structOut->SetCallback([&](const FrameResult& r) {
        std::lock_guard<std::mutex> lk(resMu);
        FrameResult copy = r;
        copy.ReleaseImageRef();
        structResults.push_back(std::move(copy));
        resCv.notify_all();
    });
    structOut->SetControlCallback([&](const GpuRouteControlSignal& c) {
        std::lock_guard<std::mutex> lk(resMu);
        structCtrls.push_back(c);
        resCv.notify_all();
    });

    // Explicit v0.4.0 topology: src -> ByteTrackModule -> [btSink, GpuStructuredOutputModule]
    PipelineBuilder builder;
    builder.AddModules(src, bt, btSink, structOut).Connect(src, bt).Connect(bt, btSink).Connect(bt, structOut);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto staleRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    ObjectInfo o1 = MakeHotplugObject(4.0f, 4.0f, 20.0f, 20.0f);
    ObjectInfo o2 = MakeHotplugObject(30.0f, 10.0f, 50.0f, 30.0f);

    auto makeBatch = [&](std::uint32_t r,
                         std::uint64_t ep,
                         std::uint64_t idx,
                         const std::vector<ObjectInfo>& objs,
                         const std::shared_ptr<std::atomic<std::int64_t>>& counter) {
        FrameResult fr;
        fr.routeId = r;
        fr.stamp.key = {r, 1u, idx, ep};
        fr.frameRef = MakeTrackedFrameRef(r, ep, idx, 64, 48, 0x44, counter);
        fr.frameWidth = 64;
        fr.frameHeight = 48;
        fr.objects = objs;
        return FrameResultBatch{std::move(fr)};
    };

    // Route 7 epoch 1: 2 objects -> track IDs 1 and 2.
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 7u, 1u, 1u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(7u, 1u, 1u, {o1, o2}, nullptr))));
    ASSERT_TRUE(btSink->WaitResultBatches(1u, std::chrono::milliseconds(1500)));

    // Remove route 7 epoch 1.
    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteRemoved, 7u, 1u, 2u})));
    ASSERT_TRUE(btSink->WaitControls(2u, std::chrono::milliseconds(1500)));

    // Late stale frame (7, epoch 1): dropped by ByteTrack tombstone & releases FrameRef!
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(7u, 1u, 2u, {o1}, staleRefs))));

    // Re-add route 7 with epoch 2: track ID MUST restart at 1!
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 7u, 2u, 3u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(7u, 2u, 1u, {o2}, nullptr))));

    ASSERT_TRUE(btSink->WaitResultBatches(2u, std::chrono::milliseconds(1500)));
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

    const auto btOut = btSink->ResultBatches();
    ASSERT_EQ(2u, btOut.size());
    EXPECT_EQ(1u, btOut[0][0].stamp.key.routeEpoch);
    ASSERT_EQ(2u, btOut[0][0].objects.size());
    EXPECT_EQ(1, btOut[0][0].objects[0].trackId);
    EXPECT_EQ(2, btOut[0][0].objects[1].trackId);

    EXPECT_EQ(2u, btOut[1][0].stamp.key.routeEpoch);
    ASSERT_EQ(1u, btOut[1][0].objects.size());
    EXPECT_EQ(1, btOut[1][0].objects[0].trackId);

    ASSERT_EQ(2u, structResults.size());
    EXPECT_EQ(1u, structResults[0].stamp.key.routeEpoch);
    EXPECT_EQ(2u, structResults[1].stamp.key.routeEpoch);
    ASSERT_EQ(1u, structResults[1].objects.size());
    EXPECT_EQ(1, structResults[1].objects[0].trackId);
}

// -----------------------------------------------------------------------------
// 4. GpuTilingOsdModule hotplug: in-place clear, slot reuse, tombstone guard
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, GpuTilingOsdClearsInPlacePreservesOrderAndBlocksStaleOverwrite) {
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
    ASSERT_EQ(ErrorCode::SUCCESS, tiler->Configure(cfg));

    auto sink = std::make_shared<HotplugCollector>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, tiler, sink).Connect(src, tiler).Connect(tiler, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto makeBatch = [](std::uint64_t bid,
                        const std::vector<std::tuple<std::uint32_t, std::uint64_t, std::uint8_t>>& entries) {
        FrameResultBatch b;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const std::uint32_t r = std::get<0>(entries[i]);
            const std::uint64_t ep = std::get<1>(entries[i]);
            const std::uint8_t fill = std::get<2>(entries[i]);
            FrameResult fr;
            fr.routeId = r;
            fr.stamp.key = {r, 1u, bid, ep};
            fr.frameRef = MakeTrackedFrameRef(r, ep, bid, 64, 48, fill, nullptr);
            fr.frameWidth = 64;
            fr.frameHeight = 48;
            b.push_back(std::move(fr));
        }
        return b;
    };

    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 10u, 1u, 1u})));
    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 20u, 2u, 2u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(1, {{10u, 1u, 0x40}, {20u, 2u, 0xA0}}))));
    ASSERT_TRUE(sink->WaitFrames(1u, std::chrono::milliseconds(2000)));

    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteRemoved, 20u, 2u, 3u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(2, {{10u, 1u, 0x40}, {20u, 2u, 0xEE}}))));
    ASSERT_TRUE(sink->WaitFrames(2u, std::chrono::milliseconds(2000)));

    ASSERT_EQ(PushResult::kOk,
              pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 30u, 3u, 4u})));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeBatch(3, {{10u, 1u, 0x40}, {30u, 3u, 0x77}}))));
    ASSERT_TRUE(sink->WaitFrames(3u, std::chrono::milliseconds(2000)));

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

    EXPECT_EQ(0x40, samplePixel(frames[0], 32, 24));
    EXPECT_EQ(0xA0, samplePixel(frames[0], 96, 24));
    EXPECT_EQ(0x40, samplePixel(frames[1], 32, 24));
    EXPECT_EQ(0x00, samplePixel(frames[1], 96, 24));
    EXPECT_EQ(0x40, samplePixel(frames[2], 32, 24));
    EXPECT_EQ(0x77, samplePixel(frames[2], 96, 24));
    EXPECT_EQ(0x40, samplePixel(frames[3], 32, 24));
    EXPECT_EQ(0x77, samplePixel(frames[3], 96, 24));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// -----------------------------------------------------------------------------
// 5. Dual QueueFullPolicy::kBlock fail-fast check (Init + first ProcessGpu)
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, DualBlockPolicyFailFastInInitAndFirstProcess) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    {
        auto src = std::make_shared<MultiStreamSourceModule>("multi_src_init_fail");
        auto sink = std::make_shared<HotplugCollector>("sink");
        PipelineBuilder builder;
        builder.AddModules(src, sink).Connect(src, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kDropOldest);
        EXPECT_NE(ErrorCode::SUCCESS, pipeline->Init());
        pipeline->DeInit();
    }

    {
        auto src = std::make_shared<MultiStreamSourceModule>("multi_src_proc_fail");
        auto sink = std::make_shared<HotplugCollector>("sink");
        PipelineBuilder builder;
        builder.AddModules(src, sink).Connect(src, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());

        pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kDropCurrent);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline) {
            if (pipeline->GetSnapshot().code != ErrorCode::SUCCESS) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        EXPECT_NE(ErrorCode::SUCCESS, pipeline->GetSnapshot().code);

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }
}

// -----------------------------------------------------------------------------
// 6. MultiStreamSourceModule state machine & hung reader async reap
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, MultiStreamSourceStateMachineAndHungReaderAsyncReap) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();
    ModuleSchema schema;
    ASSERT_TRUE(GpuModuleSchemaRegistry::GetInstance().Find("MultiStreamSourceModule", schema));

    auto src = std::make_shared<MultiStreamSourceModule>("multi_src_sm");
    auto sink = std::make_shared<HotplugCollector>("sink");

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
    StreamRouteConfig badCfg;
    badCfg.uri = "";
    EXPECT_EQ(RouteOpStatus::kInvalidArg, src->AddRoute(1u, badCfg));
    EXPECT_EQ(RouteOpStatus::kNotFound, src->RemoveRoute(99u, 100));

    failFactory.store(true, std::memory_order_release);
    EXPECT_EQ(RouteOpStatus::kFailure, src->AddRoute(1u, validCfg));
    EXPECT_EQ(RouteLifecycleState::kClosed, src->GetRouteState(1u));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_TRUE(sink->Controls().empty());
    failFactory.store(false, std::memory_order_release);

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
    {
        std::lock_guard<std::mutex> lk(factoryGateMu);
        factoryRelease = true;
    }
    factoryGateCv.notify_all();
    addThread.join();
    blockFactory.store(false, std::memory_order_release);
    EXPECT_EQ(1u, ep1);
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(1u));

    EXPECT_EQ(RouteOpStatus::kInvalidArg, src->ReloadRoute(1u, badCfg, 500));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(1u));

    maxFramesCfg.store(2u, std::memory_order_release);
    std::uint64_t epEof = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(2u, validCfg, &epEof));
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(2u));
    EXPECT_EQ(RouteOpStatus::kOk, src->RemoveRoute(2u, 500));
    maxFramesCfg.store(0u, std::memory_order_release);

    makeFailOpen.store(true, std::memory_order_release);
    std::uint64_t epFailOpen = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(3u, validCfg, &epFailOpen));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(3u));
    EXPECT_EQ(RouteOpStatus::kOk, src->RemoveRoute(3u, 500));
    makeFailOpen.store(false, std::memory_order_release);

    makeHung.store(true, std::memory_order_release);
    hungDelayMs.store(150, std::memory_order_release);
    std::uint64_t epHung = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(4u, validCfg, &epHung));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    EXPECT_EQ(RouteOpStatus::kOk, src->RemoveRoute(4u, 15));
    EXPECT_EQ(RouteLifecycleState::kRetiring, src->GetRouteState(4u));
    EXPECT_EQ(RouteOpStatus::kRouteBusy, src->AddRoute(4u, validCfg));
    EXPECT_EQ(RouteOpStatus::kRouteBusy, src->RemoveRoute(4u, 15));

    const auto closedDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < closedDeadline &&
           src->GetRouteState(4u) != RouteLifecycleState::kClosed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_EQ(RouteLifecycleState::kClosed, src->GetRouteState(4u));

    std::uint64_t epHung2 = 0;
    EXPECT_EQ(RouteOpStatus::kOk, src->AddRoute(4u, validCfg, &epHung2));
    EXPECT_GT(epHung2, epHung);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(RouteOpStatus::kRouteBusy, src->ReloadRoute(4u, validCfg, 20));
    const auto elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 120);
    makeHung.store(false, std::memory_order_release);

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
// 7. Concurrent Add/Remove/Reload racing with Pipeline::Stop() & DeInit()
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, ConcurrentAddRemoveReloadWithStopAndDeInit) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::string kBackend = "hotplug_fixed_xyxy6";
    ScopedBackendRegistration reg(kBackend,
                                  []() { return std::unique_ptr<IModelBackend>(new FixedDetectionModelBackend()); });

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

    auto infer = std::make_shared<GpuInferModule>("infer_race");
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(MakeHotplugInferConfig(kBackend, 8, 10)));

    auto tracker = std::make_shared<ByteTrackModule>("bt_race");

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_race");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    PipelineBuilder builder;
    builder.AddModules(src, infer, tracker, structOut)
        .Connect(src, infer)
        .Connect(infer, tracker)
        .Connect(tracker, structOut);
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
            const std::uint32_t base = static_cast<std::uint32_t>(t * 4);
            while (!stopWorkers.load(std::memory_order_acquire)) {
                for (std::uint32_t r = base; r < base + 4; ++r) {
                    if (src->AddRoute(r, cfg) == RouteOpStatus::kShuttingDown) {
                        return;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    if (src->RemoveRoute(r, 50) == RouteOpStatus::kShuttingDown) {
                        return;
                    }
                    if (src->ReloadRoute(r, cfg, 50) == RouteOpStatus::kShuttingDown) {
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

    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 8. Full E2E Scheme B Hotplug:
//    MultiStreamSource -> GpuInferModule -> ByteTrack -> [StructuredOutput, TilingOsd]
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, EndToEndSchemeBHotplugZeroStaleTrackResetAndZeroFrameRefAfterDrain) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::string kBackend = "hotplug_fixed_xyxy6";
    ScopedBackendRegistration reg(kBackend,
                                  []() { return std::unique_ptr<IModelBackend>(new FixedDetectionModelBackend()); });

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

    auto infer = std::make_shared<GpuInferModule>("infer_e2e");
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(MakeHotplugInferConfig(kBackend, 4, 15)));

    auto tracker = std::make_shared<ByteTrackModule>("bt_e2e");

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_e2e");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    auto osd = std::make_shared<GpuTilingOsdModule>("osd_e2e");
    Config oCfg;
    oCfg.Add("routeCount", 0);
    oCfg.Add("gridCols", 2);
    oCfg.Add("gridRows", 2);
    oCfg.Add("tileWidth", 32);
    oCfg.Add("tileHeight", 24);
    ASSERT_EQ(ErrorCode::SUCCESS, osd->Configure(oCfg));

    auto osdSink = std::make_shared<HotplugCollector>("osd_sink_e2e");

    std::mutex sinkMu;
    std::condition_variable sinkCv;
    std::unordered_map<std::uint32_t, std::uint64_t> sinkClosedEpochs;
    std::unordered_map<std::uint64_t, int> firstTrackIdPerEpoch;
    std::atomic<std::uint64_t> staleObserved{0};

    structOut->SetCallback([&](const FrameResult& res) {
        std::lock_guard<std::mutex> lk(sinkMu);
        const auto closedIt = sinkClosedEpochs.find(res.routeId);
        if (closedIt != sinkClosedEpochs.end() && res.stamp.key.routeEpoch <= closedIt->second) {
            staleObserved.fetch_add(1, std::memory_order_relaxed);
        }
        if (!res.objects.empty() && firstTrackIdPerEpoch.find(res.stamp.key.routeEpoch) == firstTrackIdPerEpoch.end()) {
            firstTrackIdPerEpoch[res.stamp.key.routeEpoch] = res.objects[0].trackId;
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
    builder.AddModules(src, infer, tracker, structOut, osd, osdSink)
        .Connect(src, infer)
        .Connect(infer, tracker)
        .Connect(tracker, structOut)
        .Connect(tracker, osd)
        .Connect(osd, osdSink);

    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    StreamRouteConfig cfg;
    cfg.uri = "mock://e2e";

    std::uint64_t epA1 = 0;
    std::uint64_t epB1 = 0;
    std::uint64_t epA2 = 0;
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(0u, cfg, &epA1));
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(1u, cfg, &epB1));

    const auto waitFramesDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < waitFramesDeadline &&
           (structOut->GetRouteFrameCount(0u) < 3u || structOut->GetRouteFrameCount(1u) < 3u)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_GE(structOut->GetRouteFrameCount(0u), 3u);
    EXPECT_GE(structOut->GetRouteFrameCount(1u), 3u);

    // Remove route 0, immediately re-add route 0 with new epoch -> ByteTrack resets trackId to 1!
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

    // Remove both routes and wait for BOTH downstream sinks to process kRouteRemoved.
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(0u, 1000));
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(1u, 1000));

    {
        std::unique_lock<std::mutex> lk(sinkMu);
        ASSERT_TRUE(sinkCv.wait_for(lk, std::chrono::seconds(3), [&]() {
            return sinkClosedEpochs.count(0u) && sinkClosedEpochs[0u] >= epA2 && sinkClosedEpochs.count(1u) &&
                   sinkClosedEpochs[1u] >= epB1;
        }));
    }
    ASSERT_TRUE(
        osdSink->WaitControlMatch(GpuRouteControlKind::kRouteRemoved, 0u, epA2, std::chrono::milliseconds(3000)));
    ASSERT_TRUE(
        osdSink->WaitControlMatch(GpuRouteControlKind::kRouteRemoved, 1u, epB1, std::chrono::milliseconds(3000)));

    // Wait for composite GPU output events and release collector references.
    const auto osdFrames = osdSink->Frames();
    for (std::size_t i = 0; i < osdFrames.size(); ++i) {
        if (osdFrames[i].readyEvent) {
            ASSERT_TRUE(osdFrames[i].readyEvent->Synchronize());
        }
    }
    osdSink->ClearAll();

    // Trigger post-sync reaping of retained inputs on GpuTilingOsdModule if needed.
    const auto drainDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (std::chrono::steady_clock::now() < drainDeadline && liveRefs->load(std::memory_order_acquire) != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (liveRefs->load(std::memory_order_acquire) != 0) {
        std::uint64_t epDummy = 0;
        ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(999u, cfg, &epDummy));
        ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(999u, 1000));
        ASSERT_TRUE(osdSink->WaitControlMatch(
            GpuRouteControlKind::kRouteRemoved, 999u, epDummy, std::chrono::milliseconds(2000)));
        osdSink->ClearAll();
    }

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_EQ(0u, staleObserved.load(std::memory_order_relaxed));
    {
        std::lock_guard<std::mutex> lk(sinkMu);
        ASSERT_TRUE(firstTrackIdPerEpoch.count(epA1) > 0);
        ASSERT_TRUE(firstTrackIdPerEpoch.count(epA2) > 0);
        EXPECT_EQ(1, firstTrackIdPerEpoch[epA1]);
        EXPECT_EQ(1, firstTrackIdPerEpoch[epA2]);
    }
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 9. Retryable disconnect reconnects (monotonic streamEpoch, ABA prevention)
//    followed by ReloadRoute advancing routeEpoch cleanly
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, RetryableDisconnectReconnectsRepeatedlyAndReloadsCleanly) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::string kBackend = "hotplug_fixed_xyxy6";
    ScopedBackendRegistration reg(kBackend,
                                  []() { return std::unique_ptr<IModelBackend>(new FixedDetectionModelBackend()); });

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
        if (gen == 0 || gen == 1) {
            mcfg.retryableErrorAfterFrames = 3;
        } else if (gen == 2) {
            mcfg.failOpen = true;
        } else {
            mcfg.retryableErrorAfterFrames = 0;
        }
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    auto infer = std::make_shared<GpuInferModule>("infer_reconnect");
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(MakeHotplugInferConfig(kBackend, 2, 10)));

    auto tracker = std::make_shared<ByteTrackModule>("bt_reconnect");

    auto structOut = std::make_shared<GpuStructuredOutputModule>("struct_reconnect");
    Config sCfg;
    sCfg.Add("routeCount", 0);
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

    structOut->SetCallback([&](const FrameResult& res) {
        std::lock_guard<std::mutex> lk(sinkMu);
        const auto it = sinkClosedEpochs.find(res.routeId);
        if (it != sinkClosedEpochs.end() && res.stamp.key.routeEpoch <= it->second) {
            staleObserved.fetch_add(1, std::memory_order_relaxed);
        }
        if (res.routeId == 10u) {
            if (res.stamp.key.routeEpoch == 1u) {
                if (res.stamp.key.epoch == 1u) {
                    sinkSawEp1Stream1 = true;
                }
                if (res.stamp.key.epoch == 2u) {
                    sinkSawEp1Stream2 = true;
                }
                if (res.stamp.key.epoch == 3u) {
                    sinkSawEp1Stream3 = true;
                }
            } else if (res.stamp.key.routeEpoch > 1u) {
                sinkSawEp2 = true;
                if (ep2FirstTrackId < 0 && !res.objects.empty()) {
                    ep2FirstTrackId = res.objects[0].trackId;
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

    auto directSink = std::make_shared<HotplugCollector>("direct_sink");

    PipelineBuilder builder;
    builder.AddModules(src, directSink, infer, tracker, structOut)
        .Connect(src, directSink)
        .Connect(src, infer)
        .Connect(infer, tracker)
        .Connect(tracker, structOut);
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

    {
        std::unique_lock<std::mutex> lk(sinkMu);
        ASSERT_TRUE(sinkCv.wait_for(lk, std::chrono::seconds(5), [&]() {
            return sinkSawEp1Stream1 && sinkSawEp1Stream2 && sinkSawEp1Stream3;
        }));
    }
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(10u));

    {
        const auto ctrls = directSink->Controls();
        for (std::size_t i = 0; i < ctrls.size(); ++i) {
            EXPECT_NE(GpuRouteControlKind::kRouteRemoved, ctrls[i].kind);
        }
    }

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

TEST(GpuRouteHotplugTest, ReconnectEpochIncrementPreventsAbaMismatch) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::string kBackend = "hotplug_aba_xyxy6";
    ScopedBackendRegistration reg(kBackend,
                                  []() { return std::unique_ptr<IModelBackend>(new FixedDetectionModelBackend()); });

    auto src = std::make_shared<HotplugPassiveSource>("src");
    auto infer = std::make_shared<GpuInferModule>("infer_aba");
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(MakeHotplugInferConfig(kBackend, 1, 5)));
    auto sink = std::make_shared<HotplugCollector>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto makeEpochFrame = [](std::uint64_t streamEpoch, std::uint8_t fillByte) {
        auto ref = MakeTrackedFrameRef(0u, 1u, 0u, 16, 16, fillByte, nullptr);
        auto mutableRec = std::make_shared<FrameRecord>(*ref);
        mutableRec->stamp.key.epoch = streamEpoch;
        mutableRec->stamp.ptsUs = static_cast<std::int64_t>(streamEpoch == 0u ? 1000 : 2000);
        GpuFrame f;
        f.buffer = mutableRec->buffer;
        f.readyEvent = mutableRec->readyEvent;
        f.frameRef = mutableRec;
        f.stamp = mutableRec->stamp;
        f.frameId = 0u;
        f.streamId = 0u;
        f.ptsUs = mutableRec->stamp.ptsUs;
        f.width = 16;
        f.height = 16;
        f.pitch = 16 * 3;
        f.format = PixelFormat::kBGR8;
        return f;
    };

    // Two frames from the same source with identical frameIndex=0 but stream epoch=0 vs epoch=1.
    GpuFrame fEpoch0 = makeEpochFrame(0u, 0x11);
    GpuFrame fEpoch1 = makeEpochFrame(1u, 0x22);
    const void* bufPtr0 = fEpoch0.buffer->Data();
    const void* bufPtr1 = fEpoch1.buffer->Data();
    ASSERT_NE(bufPtr0, bufPtr1);

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fEpoch0))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fEpoch1))));

    ASSERT_TRUE(sink->WaitResultBatches(2u, std::chrono::milliseconds(2000)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const auto batches = sink->ResultBatches();
    ASSERT_EQ(2u, batches.size());
    ASSERT_EQ(1u, batches[0].size());
    ASSERT_EQ(1u, batches[1].size());

    EXPECT_EQ(0u, batches[0][0].stamp.key.epoch);
    EXPECT_EQ(0u, batches[0][0].stamp.key.frameIndex);
    ASSERT_NE(nullptr, batches[0][0].frameRef);
    EXPECT_EQ(bufPtr0, batches[0][0].frameRef->buffer->Data());

    EXPECT_EQ(1u, batches[1][0].stamp.key.epoch);
    EXPECT_EQ(0u, batches[1][0].stamp.key.frameIndex);
    ASSERT_NE(nullptr, batches[1][0].frameRef);
    EXPECT_EQ(bufPtr1, batches[1][0].frameRef->buffer->Data());
}

// -----------------------------------------------------------------------------
// 10. MultiStreamSourceModule loopFile = true: SeekToStart() fast path
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, LoopFileSeekFastPathIncrementsStreamEpochWithoutRouteRemoval) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto seekCount = std::make_shared<std::atomic<std::uint64_t>>(0);
    auto openCount = std::make_shared<std::atomic<std::uint64_t>>(0);

    auto src = std::make_shared<MultiStreamSourceModule>("src_loop_seek");
    auto sink = std::make_shared<HotplugCollector>("sink_loop_seek");

    src->SetReaderFactory([liveRefs, seekCount, openCount](std::uint32_t routeId, const StreamRouteConfig&) {
        MockStreamReaderConfig mcfg;
        mcfg.width = 16;
        mcfg.height = 16;
        mcfg.frameIntervalMs = 2;
        mcfg.maxFrames = 3;
        mcfg.supportSeek = true;
        mcfg.seekCount = seekCount;
        mcfg.liveFrameRefs = liveRefs;
        mcfg.onOpen = [openCount](std::uint32_t) { openCount->fetch_add(1, std::memory_order_relaxed); };
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    StreamRouteConfig cfg;
    cfg.uri = "local_clip.mp4";
    cfg.liveDropOldFrames = false;
    cfg.loopFile = true;
    cfg.paceByPts = false;

    std::uint64_t routeEpoch = 0;
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(0u, cfg, &routeEpoch));
    EXPECT_EQ(1u, routeEpoch);

    ASSERT_TRUE(sink->WaitFrames(10u, std::chrono::seconds(3)));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(0u));
    EXPECT_EQ(1u, openCount->load(std::memory_order_relaxed));
    EXPECT_GE(seekCount->load(std::memory_order_relaxed), 2u);

    {
        const auto frames = sink->Frames();
        ASSERT_GE(frames.size(), 10u);
        std::unordered_set<std::uint64_t> seenStreamEpochs;
        std::uint64_t prevStreamEpoch = 0;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const FrameKey key = frames[i].EffectiveStamp().key;
            EXPECT_EQ(routeEpoch, key.routeEpoch);
            EXPECT_GE(key.epoch, prevStreamEpoch);
            prevStreamEpoch = key.epoch;
            seenStreamEpochs.insert(key.epoch);
        }
        EXPECT_GE(seenStreamEpochs.size(), 3u);
    }

    // No kRouteRemoved should be emitted while looping.
    const auto ctrlsBeforeRemove = sink->Controls();
    for (std::size_t i = 0; i < ctrlsBeforeRemove.size(); ++i) {
        EXPECT_NE(GpuRouteControlKind::kRouteRemoved, ctrlsBeforeRemove[i].kind);
    }

    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(0u, 1000));
    EXPECT_EQ(RouteLifecycleState::kClosed, src->GetRouteState(0u));
    ASSERT_TRUE(
        sink->WaitControlMatch(GpuRouteControlKind::kRouteRemoved, 0u, routeEpoch, std::chrono::milliseconds(1500)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    sink->ClearAll();
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 11. MultiStreamSourceModule loopFile: reopen fallback, loopFile=false,
//     and 0-frame EOF anti-spin guard
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, LoopFileReopenFallbackNonLoopingAndZeroFrameEofGuard) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    class EmptyEofReader final : public IStreamReader {
    public:
        explicit EmptyEofReader(std::shared_ptr<std::atomic<std::uint64_t>> opens) : m_opens(std::move(opens)) {}
        bool Open(const StreamRouteConfig&) override {
            if (m_opens) {
                m_opens->fetch_add(1, std::memory_order_relaxed);
            }
            return true;
        }
        StreamReadResult ReadFrame(int) override {
            StreamReadResult r;
            r.status = m_interrupted.load(std::memory_order_acquire) ? StreamReadStatus::kInterrupted
                                                                     : StreamReadStatus::kEndOfStream;
            r.errorMessage = "empty file EOF";
            return r;
        }
        void InterruptReader() override { m_interrupted.store(true, std::memory_order_release); }
        void Close() override { InterruptReader(); }

    private:
        std::shared_ptr<std::atomic<std::uint64_t>> m_opens;
        std::atomic<bool> m_interrupted{false};
    };

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto reopenOpens = std::make_shared<std::atomic<std::uint64_t>>(0);
    auto noLoopOpens = std::make_shared<std::atomic<std::uint64_t>>(0);
    auto emptyOpens = std::make_shared<std::atomic<std::uint64_t>>(0);

    auto src = std::make_shared<MultiStreamSourceModule>("src_loop_variants");
    auto sink = std::make_shared<HotplugCollector>("sink_loop_variants");

    src->SetReaderFactory([liveRefs, reopenOpens, noLoopOpens, emptyOpens](
                              std::uint32_t routeId, const StreamRouteConfig&) -> std::unique_ptr<IStreamReader> {
        if (routeId == 2u) {
            return std::unique_ptr<IStreamReader>(new EmptyEofReader(emptyOpens));
        }
        MockStreamReaderConfig mcfg;
        mcfg.width = 16;
        mcfg.height = 16;
        mcfg.frameIntervalMs = 2;
        mcfg.maxFrames = 2;
        mcfg.supportSeek = false;
        mcfg.liveFrameRefs = liveRefs;
        auto counter = (routeId == 0u) ? reopenOpens : noLoopOpens;
        mcfg.onOpen = [counter](std::uint32_t) { counter->fetch_add(1, std::memory_order_relaxed); };
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Route 0: loopFile=true with non-seekable reader -> reopens and advances streamEpoch.
    StreamRouteConfig reopenCfg;
    reopenCfg.uri = "reopen_clip.mp4";
    reopenCfg.liveDropOldFrames = false;
    reopenCfg.loopFile = true;
    reopenCfg.paceByPts = false;
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(0u, reopenCfg));

    // Route 1: loopFile=false -> emits exactly 2 frames then stays Active at EOF.
    StreamRouteConfig noLoopCfg;
    noLoopCfg.uri = "once_clip.mp4";
    noLoopCfg.liveDropOldFrames = false;
    noLoopCfg.loopFile = false;
    noLoopCfg.paceByPts = false;
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(1u, noLoopCfg));

    // Route 2: 0-frame EOF reader with loopFile=true -> bounded to 3 attempts, never spins.
    StreamRouteConfig emptyCfg;
    emptyCfg.uri = "empty_clip.mp4";
    emptyCfg.liveDropOldFrames = false;
    emptyCfg.loopFile = true;
    emptyCfg.paceByPts = false;
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(2u, emptyCfg));

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    while (std::chrono::steady_clock::now() < deadline) {
        if (reopenOpens->load(std::memory_order_relaxed) >= 3u && emptyOpens->load(std::memory_order_relaxed) >= 3u) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(120));

    EXPECT_GE(reopenOpens->load(std::memory_order_relaxed), 3u);
    EXPECT_EQ(1u, noLoopOpens->load(std::memory_order_relaxed));
    EXPECT_EQ(3u, emptyOpens->load(std::memory_order_relaxed));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(0u));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(1u));
    EXPECT_EQ(RouteLifecycleState::kActive, src->GetRouteState(2u));

    {
        const auto frames = sink->Frames();
        std::size_t route1Frames = 0;
        std::unordered_set<std::uint64_t> route0Epochs;
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const FrameKey key = frames[i].EffectiveStamp().key;
            if (key.sourceId == 0u) {
                route0Epochs.insert(key.epoch);
            } else if (key.sourceId == 1u) {
                ++route1Frames;
            }
        }
        EXPECT_GE(route0Epochs.size(), 3u);
        EXPECT_EQ(2u, route1Frames);
    }

    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(0u, 1000));
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(1u, 1000));
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(2u, 1000));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    sink->ClearAll();
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 12. Local file mode: PTS pacing + thread-safe shutdown (no Close/ReadFrame race)
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, LocalFilePtsPacingAndSafeShutdownNoConcurrentClose) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    class SyncFileGuardReader final : public IStreamReader {
    public:
        SyncFileGuardReader(std::uint32_t routeId,
                            MockStreamReaderConfig cfg,
                            std::shared_ptr<std::atomic<int>> concurrentCloseRaces)
            : m_inner(routeId, std::move(cfg)), m_races(std::move(concurrentCloseRaces)) {}

        bool Open(const StreamRouteConfig& cfg) override { return m_inner.Open(cfg); }

        StreamReadResult ReadFrame(int timeoutMs) override {
            m_inRead.store(true, std::memory_order_release);
            StreamReadResult res = m_inner.ReadFrame(timeoutMs);
            m_inRead.store(false, std::memory_order_release);
            return res;
        }

        bool SeekToStart() override { return m_inner.SeekToStart(); }

        void InterruptReader() override { m_inner.InterruptReader(); }

        void Close() override {
            if (m_inRead.load(std::memory_order_acquire) && m_races) {
                m_races->fetch_add(1, std::memory_order_relaxed);
            }
            m_inner.Close();
        }

    private:
        MockStreamReader m_inner;
        std::atomic<bool> m_inRead{false};
        std::shared_ptr<std::atomic<int>> m_races;
    };

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto closeRaces = std::make_shared<std::atomic<int>>(0);

    auto src = std::make_shared<MultiStreamSourceModule>("src_local_pace");
    auto sink = std::make_shared<HotplugCollector>("sink_local_pace");

    src->SetReaderFactory([liveRefs, closeRaces](std::uint32_t routeId, const StreamRouteConfig&) {
        MockStreamReaderConfig mcfg;
        mcfg.width = 16;
        mcfg.height = 16;
        mcfg.frameIntervalMs = 0;
        mcfg.framePtsStepUs = 40000;  // 25 fps (40 ms/frame)
        mcfg.maxFrames = 100;
        mcfg.supportSeek = true;
        mcfg.liveFrameRefs = liveRefs;
        return std::unique_ptr<IStreamReader>(new SyncFileGuardReader(routeId, mcfg, closeRaces));
    });

    PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    StreamRouteConfig pacedCfg;
    pacedCfg.uri = "paced_local.mp4";
    pacedCfg.liveDropOldFrames = false;
    pacedCfg.loopFile = true;
    pacedCfg.paceByPts = true;

    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(0u, pacedCfg));
    // 6 frames at 40 ms PTS step should span ~200 ms wall clock (check >= 120 ms for scheduling slack).
    ASSERT_TRUE(sink->WaitFrames(6u, std::chrono::seconds(3)));
    const auto paceElapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_GE(paceElapsedMs, 120);

    // Removing while sleeping in PTS pacing must wake immediately without waiting full timeout.
    const auto remStart = std::chrono::steady_clock::now();
    ASSERT_EQ(RouteOpStatus::kOk, src->RemoveRoute(0u, 1000));
    const auto remElapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - remStart).count();
    EXPECT_LT(remElapsedMs, 250);
    EXPECT_EQ(RouteLifecycleState::kClosed, src->GetRouteState(0u));

    // Add a long-PTS-step route (500 ms/frame) so the reader is guaranteed to be sleeping in
    // gateCv.wait_until(), and verify RemoveRoute() wakes it immediately (< 200 ms) without lost wakeup.
    {
        auto longSrc = std::make_shared<MultiStreamSourceModule>("src_long_pace_wake");
        auto longSink = std::make_shared<HotplugCollector>("sink_long_pace_wake");
        longSrc->SetReaderFactory([liveRefs, closeRaces](std::uint32_t routeId, const StreamRouteConfig&) {
            MockStreamReaderConfig mcfg;
            mcfg.width = 16;
            mcfg.height = 16;
            mcfg.frameIntervalMs = 0;
            mcfg.framePtsStepUs = 500000;  // 500 ms/frame -> enters long PTS wait on frame 1
            mcfg.maxFrames = 100;
            mcfg.supportSeek = true;
            mcfg.liveFrameRefs = liveRefs;
            return std::unique_ptr<IStreamReader>(new SyncFileGuardReader(routeId, mcfg, closeRaces));
        });

        PipelineBuilder longBuilder;
        longBuilder.AddModules(longSrc, longSink).Connect(longSrc, longSink);
        auto longPipe = longBuilder.Build(16);
        ASSERT_NE(nullptr, longPipe);
        longPipe->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
        ASSERT_EQ(ErrorCode::SUCCESS, longPipe->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, longPipe->Start());

        ASSERT_EQ(RouteOpStatus::kOk, longSrc->AddRoute(0u, pacedCfg));
        ASSERT_TRUE(longSink->WaitFrames(1u, std::chrono::seconds(2)));
        // Allow reader thread to advance to frame 1 and enter the 500 ms gateCv.wait_until().
        std::this_thread::sleep_for(std::chrono::milliseconds(30));

        const auto longRemStart = std::chrono::steady_clock::now();
        ASSERT_EQ(RouteOpStatus::kOk, longSrc->RemoveRoute(0u, 1000));
        const auto longRemMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - longRemStart)
                .count();
        EXPECT_LT(longRemMs, 200);
        EXPECT_EQ(RouteLifecycleState::kClosed, longSrc->GetRouteState(0u));

        ASSERT_EQ(ErrorCode::SUCCESS, longPipe->Stop());
        longSink->ClearAll();
        ASSERT_EQ(ErrorCode::SUCCESS, longPipe->DeInit());
    }

    // Add 8 concurrent local-file paced routes and tear down directly via Stop() + DeInit().
    for (std::uint32_t r = 1u; r <= 8u; ++r) {
        ASSERT_EQ(RouteOpStatus::kOk, src->AddRoute(r, pacedCfg));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    sink->ClearAll();
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_EQ(0, closeRaces->load(std::memory_order_relaxed));
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

// -----------------------------------------------------------------------------
// 13. MultiStreamSourceModule YAML initial route map & shorthand bootstrap
// -----------------------------------------------------------------------------
TEST(GpuRouteHotplugTest, YamlInitialRouteMapAndShorthandBootstrap) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    std::mutex openedMu;
    std::vector<std::pair<std::uint32_t, StreamRouteConfig>> openedRoutes;

    auto src = std::make_shared<MultiStreamSourceModule>("src_yaml_routes");
    auto sink = std::make_shared<HotplugCollector>("sink_yaml_routes");
    src->SetReaderFactory([liveRefs, &openedMu, &openedRoutes](std::uint32_t routeId, const StreamRouteConfig& cfg) {
        {
            std::lock_guard<std::mutex> lk(openedMu);
            openedRoutes.emplace_back(routeId, cfg);
        }
        MockStreamReaderConfig mcfg;
        mcfg.width = 16;
        mcfg.height = 16;
        mcfg.frameIntervalMs = 2;
        mcfg.maxFrames = 5;
        mcfg.supportSeek = true;
        mcfg.liveFrameRefs = liveRefs;
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    // Reject invalid configs first (unknown route field, non-numeric map key, routeCount + map, routeCount without
    // uri).
    {
        Config badKeyCfg;
        std::map<std::string, nexusflow::Any> badMap;
        badMap["cam0"] = std::string("local.mp4");
        badKeyCfg.Add("uri", badMap);
        EXPECT_NE(ErrorCode::SUCCESS, src->Configure(badKeyCfg));

        Config badComboCfg;
        std::map<std::string, nexusflow::Any> okMap;
        okMap["0"] = std::string("local.mp4");
        badComboCfg.Add("uri", okMap);
        badComboCfg.Add("routeCount", 2);
        EXPECT_NE(ErrorCode::SUCCESS, src->Configure(badComboCfg));

        Config orphanCountCfg;
        orphanCountCfg.Add("routeCount", 4);
        EXPECT_NE(ErrorCode::SUCCESS, src->Configure(orphanCountCfg));

        Config badFieldCfg;
        std::map<std::string, nexusflow::Any> sub;
        sub["uri"] = std::string("local.mp4");
        sub["bogusOption"] = 123;
        std::map<std::string, nexusflow::Any> mapWithBadSub;
        mapWithBadSub["0"] = sub;
        badFieldCfg.Add("uri", mapWithBadSub);
        EXPECT_NE(ErrorCode::SUCCESS, src->Configure(badFieldCfg));
    }

    // Valid dict/map config with mixed string + per-route override map + non-contiguous numeric keys.
    Config mapCfg;
    mapCfg.Add("outputWidth", 320);
    mapCfg.Add("outputHeight", 240);
    mapCfg.Add("staggerMs", 15);
    std::map<std::string, nexusflow::Any> uriMap;
    uriMap["0"] = std::string("local_a.mp4");
    std::map<std::string, nexusflow::Any> rtspEntry;
    rtspEntry["uri"] = std::string("rtsp://127.0.0.1:8554/cam2");
    rtspEntry["skipInterval"] = 2;
    uriMap["2"] = rtspEntry;
    uriMap["10"] = std::string("local_b.mp4");
    mapCfg.Add("uri", uriMap);

    ASSERT_EQ(ErrorCode::SUCCESS, src->Configure(mapCfg));
    EXPECT_EQ(3u, src->GetConfiguredInitialRouteCount());

    PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(64);
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_TRUE(sink->WaitControls(3u, std::chrono::seconds(3)));
    ASSERT_TRUE(sink->WaitFrames(9u, std::chrono::seconds(3)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    {
        std::lock_guard<std::mutex> lk(openedMu);
        ASSERT_EQ(3u, openedRoutes.size());
        // Sorted numerically: 0, 2, 10 (not lexicographical "0", "10", "2").
        EXPECT_EQ(0u, openedRoutes[0].first);
        EXPECT_EQ("local_a.mp4", openedRoutes[0].second.uri);
        EXPECT_FALSE(openedRoutes[0].second.liveDropOldFrames);
        EXPECT_TRUE(openedRoutes[0].second.loopFile);
        EXPECT_TRUE(openedRoutes[0].second.paceByPts);
        EXPECT_EQ(320, openedRoutes[0].second.outputWidth);

        EXPECT_EQ(2u, openedRoutes[1].first);
        EXPECT_EQ("rtsp://127.0.0.1:8554/cam2", openedRoutes[1].second.uri);
        EXPECT_TRUE(openedRoutes[1].second.liveDropOldFrames);
        EXPECT_FALSE(openedRoutes[1].second.loopFile);
        EXPECT_FALSE(openedRoutes[1].second.paceByPts);
        EXPECT_EQ(2, openedRoutes[1].second.skipInterval);

        EXPECT_EQ(10u, openedRoutes[2].first);
        EXPECT_EQ("local_b.mp4", openedRoutes[2].second.uri);
        EXPECT_FALSE(openedRoutes[2].second.liveDropOldFrames);
    }

    sink->ClearAll();
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));

    // Also verify uniform shorthand (uri string + routeCount).
    Config shorthandCfg;
    shorthandCfg.Add("uri", std::string("third_party/test_clip_1080p.mp4"));
    shorthandCfg.Add("routeCount", 4);
    ASSERT_EQ(ErrorCode::SUCCESS, src->Configure(shorthandCfg));
    EXPECT_EQ(4u, src->GetConfiguredInitialRouteCount());
}

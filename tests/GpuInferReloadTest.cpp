#include "core/GpuBuffer.hpp"
#include "core/GpuEvent.hpp"
#include "inference/ModelEngine.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/infer/GpuInferModule.hpp"
#include "pipeline/infer/GpuInferTestProbe.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class ReloadSource : public Module {
public:
    explicit ReloadSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class ReloadSink : public Module {
public:
    explicit ReloadSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<GpuRouteControlSignal>()) {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                ++m_controlsReceived;
            }
            m_cv.notify_all();
            return;
        }
        if (!inputMessage.HasType<FrameResultBatch>()) {
            return;
        }
        const FrameResultBatch* batch = inputMessage.BorrowPtr<FrameResultBatch>();
        if (batch == nullptr) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            for (std::size_t i = 0; i < batch->size(); ++i) {
                m_results.push_back((*batch)[i]);
            }
        }
        m_cv.notify_all();
    }

    bool WaitForCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() { return m_results.size() >= count; });
    }

    bool WaitForControls(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() { return m_controlsReceived >= count; });
    }

    std::size_t ControlCount() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_controlsReceived;
    }

    std::vector<FrameResult> Snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_results;
    }

private:
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_cv;
    std::vector<FrameResult> m_results;
    std::size_t m_controlsReceived = 0;
};

Config MakeBaseConfig(int maxBatchSize = 1, int reloadSwitchTimeoutMs = 40) {
    Config cfg;
    cfg.Add("backend", std::string("mock"));
    cfg.Add("modelVersion", std::string("v-old"));
    cfg.Add("deviceId", 0);
    cfg.Add("maxBatchSize", maxBatchSize);
    cfg.Add("numContexts", 1);
    cfg.Add("overflowPolicy", std::string("dropOldest"));
    cfg.Add("maxBufferedFramesPerRoute", 4);
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("pollIntervalMs", 1);
    cfg.Add("blockWaitTimeoutMs", 250);
    cfg.Add("reloadSwitchTimeoutMs", reloadSwitchTimeoutMs);
    cfg.Add("idleWakeMs", 2);
    cfg.Add("cropFromObjects", false);
    cfg.Add("preprocessor", std::string("resize_norm"));
    cfg.Add("preprocess.targetWidth", 64);
    cfg.Add("preprocess.targetHeight", 64);
    cfg.Add("preprocess.outputName", std::string("input"));
    cfg.Add("postprocessor", std::string("classification"));
    cfg.Add("backendOption.mock.input.shape", std::string("-1,3,64,64"));
    cfg.Add("backendOption.mock.output.shape", std::string("-1,4"));
    cfg.Add("backendOption.mock.output.fill", std::string("1.0"));
    return cfg;
}

ModelEngineConfig MakeEngineConfig(const std::string& version, int maxBatchSize = 1) {
    ModelEngineConfig cfg;
    cfg.backend = "mock";
    cfg.modelVersion = version;
    cfg.deviceId = 0;
    cfg.maxBatchSize = maxBatchSize;
    cfg.backendOptions["mock.input.shape"] = "-1,3,64,64";
    cfg.backendOptions["mock.output.shape"] = "-1,4";
    cfg.backendOptions["mock.output.fill"] = "1.0";
    return cfg;
}

GpuFrame MakeFrame(std::uint32_t routeId, std::uint64_t frameIndex) {
    GpuFrame frame;
    frame.width = 64;
    frame.height = 64;
    frame.pitch = 64 * 3;
    frame.format = PixelFormat::kRGB8;
    frame.frameId = frameIndex;
    frame.ptsUs = static_cast<std::int64_t>(frameIndex) * 1000;
    frame.streamId = routeId;
    frame.stamp.key.sourceId = routeId;
    frame.stamp.key.frameIndex = frameIndex;
    frame.stamp.ptsUs = frame.ptsUs;
    frame.buffer = GpuBuffer::Allocate(64u * 64u * 3u, 0, MemoryType::kDevice);
    if (frame.buffer != nullptr) {
        std::vector<std::uint8_t> bytes(64u * 64u * 3u, 64);
        frame.buffer->CopyFromHost(bytes.data(), bytes.size());
    }
    std::shared_ptr<FrameRecord> rec(new FrameRecord());
    rec->stamp = frame.EffectiveStamp();
    rec->buffer = frame.buffer;
    rec->width = 64;
    rec->height = 64;
    rec->pitch = 64 * 3;
    rec->format = PixelFormat::kRGB8;
    frame.frameRef = rec;
    return frame;
}

bool WaitForRetiringCount(const GpuInferModule& module, std::size_t expected, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (GpuInferTestProbe::GetRuntimeCounts(module).retiringRuntimes == expected) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return GpuInferTestProbe::GetRuntimeCounts(module).retiringRuntimes == expected;
}

TEST(GpuInferReloadTest, ReloadBeforeInitAndAfterDeInitReturnsInvalidState) {
    auto module = std::make_shared<GpuInferModule>("infer");
    std::string err;
    EXPECT_EQ(GpuInferModule::ReloadStatus::kInvalidState, module->ReloadModel(MakeEngineConfig("v-new"), &err));
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(0u, GpuInferTestProbe::GetRuntimeCounts(*module).activeRuntimes);

    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));
    EXPECT_EQ(GpuInferModule::ReloadStatus::kInvalidState, module->ReloadModel(MakeEngineConfig("v-new"), &err));

    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    EXPECT_EQ(GpuInferModule::ReloadStatus::kInvalidState, module->ReloadModel(MakeEngineConfig("v-new"), &err));
}

TEST(GpuInferReloadTest, ReloadWithoutWorkerTimesOutAndWithdrawsCandidateCleanly) {
    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig(1, 30)));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    const std::shared_ptr<GpuEvent> oldEvent = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    ASSERT_NE(nullptr, oldEvent);

    std::string err;
    EXPECT_EQ(GpuInferModule::ReloadStatus::kTimeout, module->ReloadModel(MakeEngineConfig("v-new"), &err));
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());

    const GpuInferTestProbe::RuntimeCounts counts = GpuInferTestProbe::GetRuntimeCounts(*module);
    EXPECT_EQ(1u, counts.activeRuntimes);
    EXPECT_EQ(1u, counts.activeRunners);
    EXPECT_EQ(0u, counts.retiringRuntimes);
    EXPECT_EQ(oldEvent, GpuInferTestProbe::GetActiveCompletionEvent(*module, 0));

    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuInferReloadTest, ReloadLoadFailureLeavesActiveRuntimeUntouched) {
    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig(1, 30)));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    ModelEngineConfig badBackend = MakeEngineConfig("v-bad");
    badBackend.backend = "nonexistent";
    std::string err;
    EXPECT_EQ(GpuInferModule::ReloadStatus::kLoadFailed, module->ReloadModel(badBackend, &err));
    EXPECT_FALSE(err.empty());
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());

    ModelEngineConfig badDevice = MakeEngineConfig("v-bad-dev");
    badDevice.deviceId = 1;
    EXPECT_EQ(GpuInferModule::ReloadStatus::kLoadFailed, module->ReloadModel(badDevice, &err));
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    EXPECT_EQ(1u, GpuInferTestProbe::GetRuntimeCounts(*module).activeRuntimes);
    EXPECT_EQ(0u, GpuInferTestProbe::GetRuntimeCounts(*module).retiringRuntimes);

    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuInferReloadTest, ParallelReloadCallsNeverBothInstall) {
    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig(1, 40)));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    GpuInferModule::ReloadStatus statusA = GpuInferModule::ReloadStatus::kOk;
    GpuInferModule::ReloadStatus statusB = GpuInferModule::ReloadStatus::kOk;
    std::thread t1([&]() { statusA = module->ReloadModel(MakeEngineConfig("v-a")); });
    std::thread t2([&]() { statusB = module->ReloadModel(MakeEngineConfig("v-b")); });
    t1.join();
    t2.join();

    auto isRejected = [](GpuInferModule::ReloadStatus s) {
        return s == GpuInferModule::ReloadStatus::kBusy || s == GpuInferModule::ReloadStatus::kTimeout;
    };
    EXPECT_TRUE(isRejected(statusA));
    EXPECT_TRUE(isRejected(statusB));
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuInferReloadTest, LiveReloadSwitchesVersionForceFlushesRetiringAndReleasesOutsideLock) {
    Config cfg = MakeBaseConfig(2, 1000);
    cfg.Add("maxBatchWaitMs", 60000);

    auto src = std::make_shared<ReloadSource>("src");
    auto module = std::make_shared<GpuInferModule>("reloadMod");
    auto sink = std::make_shared<ReloadSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::shared_ptr<GpuEvent> oldEvent = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    ASSERT_NE(nullptr, oldEvent);
    oldEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);

    // Push 2 frames to fill batch=2 and occupy old runner, plus 1 buffered partial frame on old runtime.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 1))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 2))));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 3))));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // Trigger live reload from caller thread; worker switches immediately without waiting for oldEvent!
    std::string reloadErr;
    const GpuInferModule::ReloadStatus status = module->ReloadModel(MakeEngineConfig("v-new", 1), &reloadErr);
    ASSERT_EQ(GpuInferModule::ReloadStatus::kOk, status) << reloadErr;
    EXPECT_EQ("v-new", module->GetActiveModelVersion());

    // Retiring runtime is still alive holding old in-flight + buffered frame 3.
    const GpuInferTestProbe::RuntimeCounts during = GpuInferTestProbe::GetRuntimeCounts(*module);
    EXPECT_EQ(1u, during.activeRuntimes);
    EXPECT_EQ(1u, during.retiringRuntimes);

    // Another reload while retiring runtime exists must return kBusy.
    EXPECT_EQ(GpuInferModule::ReloadStatus::kBusy, module->ReloadModel(MakeEngineConfig("v-busy", 1)));

    // New frame pushed after switch runs immediately on the new runtime ("v-new")!
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(1, 100))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));
    {
        const auto results = sink->Snapshot();
        ASSERT_EQ(1u, results.size());
        EXPECT_EQ(100u, results[0].stamp.key.frameIndex);
        ASSERT_EQ(1u, results[0].attrs.size());
        EXPECT_EQ("v-new", results[0].attrs[0].modelVersion);
    }

    // Release old runner -> frames 1, 2 finish, buffered partial frame 3 force-flushes on retiring
    // runtime with "v-old", and retiring runtime is cleanly released!
    oldEvent->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(4, std::chrono::seconds(5)));
    ASSERT_TRUE(WaitForRetiringCount(*module, 0u, std::chrono::seconds(5)));

    const auto allResults = sink->Snapshot();
    ASSERT_EQ(4u, allResults.size());
    std::size_t oldCount = 0;
    std::size_t newCount = 0;
    for (std::size_t i = 0; i < allResults.size(); ++i) {
        ASSERT_EQ(1u, allResults[i].attrs.size());
        if (allResults[i].attrs[0].modelVersion == "v-old") {
            ++oldCount;
        } else if (allResults[i].attrs[0].modelVersion == "v-new") {
            ++newCount;
        }
    }
    EXPECT_EQ(3u, oldCount);
    EXPECT_EQ(1u, newCount);

    CounterSnapshot okSnap;
    ASSERT_TRUE(pipeline->GetContext()->GetMetrics().GetCounter("reloadMod.reloadsSucceededTotal", okSnap));
    EXPECT_EQ(1u, okSnap.total);
    CounterSnapshot failSnap;
    ASSERT_TRUE(pipeline->GetContext()->GetMetrics().GetCounter("reloadMod.reloadsFailedTotal", failSnap));
    EXPECT_EQ(1u, failSnap.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferReloadTest, DeInitAbortsPendingReloadPromptly) {
    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig(1, 5000)));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    GpuInferModule::ReloadStatus status = GpuInferModule::ReloadStatus::kOk;
    std::thread loader([&]() { status = module->ReloadModel(MakeEngineConfig("v-new")); });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    const auto start = std::chrono::steady_clock::now();
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    loader.join();

    EXPECT_LT(elapsed, std::chrono::seconds(2));
    EXPECT_EQ(GpuInferModule::ReloadStatus::kInvalidState, status);
}

TEST(GpuInferReloadTest, WorkerTerminalErrorWakesWaitingReloadCallerWithoutDeadlock) {
    // Configure static output batch=2 with maxBatchSize=2, maxBatchWaitMs=60000 so a single
    // buffered frame stays unsubmitted until reload switch triggers FlushBuffered().
    // FlushBuffered() then attempts to submit batch=1 to the static batch=2 retiring runtime,
    // which throws mid-switch and must trigger RAII SwitchTransaction abort (kError) without deadlock!
    Config cfg = MakeBaseConfig(2, 5000);
    cfg.Add("maxBatchWaitMs", 60000);
    cfg.Add("backendOption.mock.output.shape", std::string("2,4"));

    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    // Buffer 1 frame on the active runtime (below maxBatchSize=2, so not yet submitted).
    Message m1 = MakeMessage(MakeFrame(0, 1));
    ASSERT_NO_THROW(module->Process(m1));

    GpuInferModule::ReloadStatus status = GpuInferModule::ReloadStatus::kOk;
    std::string reloadErr;
    std::thread loader([&]() { status = module->ReloadModel(MakeEngineConfig("v-new", 1), &reloadErr); });
    std::this_thread::sleep_for(std::chrono::milliseconds(60));

    // Worker claims SwitchTransaction, swaps active->retiring, and calls FlushBuffered()
    // which throws on static batch 2 vs 1 -> RAII SwitchTransaction must abort & wake loader!
    const auto start = std::chrono::steady_clock::now();
    EXPECT_THROW(module->OnIdleTimeout(), std::runtime_error);
    loader.join();
    const auto elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_LT(elapsed, std::chrono::seconds(2));
    EXPECT_TRUE(module->IsFailed());
    EXPECT_EQ(GpuInferModule::ReloadStatus::kError, status);
    EXPECT_FALSE(reloadErr.empty());

    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuInferReloadTest, CropModeLiveReloadFinishesBoundChunksOnRetiringAndRoutesNewBatchesToActive) {
    Config cfg = MakeBaseConfig(1, 1500);
    cfg.Add("cropFromObjects", true);
    cfg.Add("maxPendingCropBatches", 4);

    auto src = std::make_shared<ReloadSource>("src");
    auto module = std::make_shared<GpuInferModule>("roiReload");
    auto sink = std::make_shared<ReloadSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::shared_ptr<GpuEvent> oldEvent = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    ASSERT_NE(nullptr, oldEvent);
    oldEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);

    // Push an ROI batch with 2 objects while maxBatchSize=1: chunk 0 is in-flight on old runtime
    // and chunk 1 stays bound by runtimeId to the old runtime.
    auto makeCropBatch = [](std::uint32_t routeId, std::uint64_t frameIndex, std::size_t numObjects) {
        GpuFrame frame = MakeFrame(routeId, frameIndex);
        FrameResult fr;
        fr.routeId = routeId;
        fr.stamp = frame.EffectiveStamp();
        fr.frameRef = frame.frameRef;
        fr.frameWidth = 64;
        fr.frameHeight = 64;
        for (std::size_t i = 0; i < numObjects; ++i) {
            ObjectInfo obj;
            obj.box = {4.0f + static_cast<float>(i * 4), 4.0f, 32.0f + static_cast<float>(i * 4), 32.0f};
            obj.classId = 0;
            obj.modelName = "UpDet";
            fr.objects.push_back(obj);
        }
        FrameResultBatch batch;
        batch.push_back(std::move(fr));
        return batch;
    };

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeCropBatch(0, 10, 2))));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    // Reload to v-new while retiring runtime holds chunk 0 in-flight + chunk 1 unsubmitted.
    std::string reloadErr;
    ASSERT_EQ(GpuInferModule::ReloadStatus::kOk, module->ReloadModel(MakeEngineConfig("v-new", 1), &reloadErr))
        << reloadErr;
    EXPECT_EQ("v-new", module->GetActiveModelVersion());
    EXPECT_EQ(1u, GpuInferTestProbe::GetRuntimeCounts(*module).retiringRuntimes);

    // Push a second ROI batch after switch -> bound to new runtime ("v-new").
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(makeCropBatch(1, 20, 1))));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    // Release old runtime -> retiring chunks finish ("v-old"), then FIFO emits batch 1 (v-old)
    // and batch 2 (v-new), and retiring runtime releases cleanly outside locks.
    oldEvent->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    ASSERT_TRUE(WaitForRetiringCount(*module, 0u, std::chrono::seconds(5)));

    const auto results = sink->Snapshot();
    ASSERT_EQ(2u, results.size());
    EXPECT_EQ(10u, results[0].stamp.key.frameIndex);
    ASSERT_EQ(2u, results[0].objects.size());
    ASSERT_EQ(1u, results[0].objects[0].attrs.size());
    ASSERT_EQ(1u, results[0].objects[1].attrs.size());
    EXPECT_EQ("v-old", results[0].objects[0].attrs[0].modelVersion);
    EXPECT_EQ("v-old", results[0].objects[1].attrs[0].modelVersion);

    EXPECT_EQ(20u, results[1].stamp.key.frameIndex);
    ASSERT_EQ(1u, results[1].objects.size());
    ASSERT_EQ(1u, results[1].objects[0].attrs.size());
    EXPECT_EQ("v-new", results[1].objects[0].attrs[0].modelVersion);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferReloadTest, RouteControlStreamDoesNotStarvePendingReloadSwitch) {
    Config cfg = MakeBaseConfig(1, 2000);
    auto src = std::make_shared<ReloadSource>("src");
    auto module = std::make_shared<GpuInferModule>("ctrlReload");
    auto sink = std::make_shared<ReloadSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::atomic<bool> stopControls{false};
    std::atomic<std::size_t> pushedControls{0};
    std::thread controlFeeder([&]() {
        std::uint64_t seq = 1;
        while (!stopControls.load(std::memory_order_acquire)) {
            GpuRouteControlSignal sig{
                GpuRouteControlKind::kRouteAdded, 100u + static_cast<std::uint32_t>(seq % 8u), seq, seq};
            if (pipeline->Push("src", MakeMessage(sig)) == PushResult::kOk) {
                pushedControls.fetch_add(1, std::memory_order_acq_rel);
                ++seq;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::string reloadErr;
    const GpuInferModule::ReloadStatus status = module->ReloadModel(MakeEngineConfig("v-ctrl-new", 1), &reloadErr);
    stopControls.store(true, std::memory_order_release);
    controlFeeder.join();

    ASSERT_EQ(GpuInferModule::ReloadStatus::kOk, status) << reloadErr;
    EXPECT_EQ("v-ctrl-new", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    ASSERT_TRUE(sink->WaitForControls(pushedControls.load(std::memory_order_acquire), std::chrono::seconds(5)));

    CounterSnapshot ctrlSnap;
    ASSERT_TRUE(pipeline->GetContext()->GetMetrics().GetCounter("ctrlReload.routeControlsForwardedTotal", ctrlSnap));
    EXPECT_EQ(pushedControls.load(std::memory_order_acquire), ctrlSnap.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

}  // namespace

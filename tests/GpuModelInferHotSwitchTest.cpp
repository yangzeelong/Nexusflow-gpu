#include <nexusflow/Config.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/inference/ModelEngine.hpp>
#include <nexusflow_gpu/modules/GpuModelInferModule.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

Config MakeBaseConfig() {
    Config cfg;
    cfg.Add("backend", std::string("mock"));
    cfg.Add("modelPath", std::string("mock"));
    cfg.Add("modelVersion", std::string("v-old"));
    cfg.Add("deviceId", 0);
    cfg.Add("maxBatchSize", 1);
    cfg.Add("numContexts", 1);
    cfg.Add("maxBufferedFramesPerCamera", 1);
    cfg.Add("bufferPolicy", std::string("dropOldest"));
    cfg.Add("blockWaitTimeoutMs", 100);
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("pollIntervalMs", 1);
    cfg.Add("idleWakeMs", 2);
    cfg.Add("reloadSwitchTimeoutMs", 30);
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

GpuFrame MakeFrame(std::uint32_t cameraId, std::uint64_t frameId) {
    GpuFrame frame;
    frame.width = 64;
    frame.height = 64;
    frame.pitch = 64 * 3;
    frame.format = PixelFormat::kRGB8;
    frame.frameId = frameId;
    frame.ptsUs = static_cast<std::int64_t>(frameId) * 1000;
    frame.streamId = cameraId;
    frame.stamp.key.sourceId = cameraId;
    frame.stamp.key.frameIndex = frameId;
    frame.stamp.ptsUs = frame.ptsUs;
    frame.buffer = GpuBuffer::Allocate(64u * 64u * 3u, 0, MemoryType::kDevice);
    if (frame.buffer != nullptr) {
        std::vector<std::uint8_t> bytes(64u * 64u * 3u, 64);
        frame.buffer->CopyFromHost(bytes.data(), bytes.size());
    }
    auto record = std::make_shared<FrameRecord>();
    record->stamp = frame.EffectiveStamp();
    record->buffer = frame.buffer;
    record->width = 64;
    record->height = 64;
    record->pitch = 64 * 3;
    record->format = PixelFormat::kRGB8;
    frame.frameRef = record;
    return frame;
}

class HotSwitchSource : public Module {
public:
    explicit HotSwitchSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class HotSwitchSink : public Module {
public:
    explicit HotSwitchSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (!inputMessage.HasType<ClassifyBatchResult>()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            const ClassifyBatchResult& batch = inputMessage.Borrow<ClassifyBatchResult>();
            for (std::size_t i = 0; i < batch.size(); ++i) {
                m_results.push_back(batch[i]);
            }
        }
        m_cv.notify_all();
    }

    bool WaitForCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() {
            return m_results.size() >= count;
        });
    }

    std::vector<ClassifyResult> Snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_results;
    }

private:
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_cv;
    std::vector<ClassifyResult> m_results;
};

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

TEST(GpuModelInferHotSwitchTest, ReloadBeforeInitReturnsInvalidState) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    std::string error;
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kInvalidState,
              module->ReloadModel(MakeEngineConfig("v-new"), &error));
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(0u, module->GetTestGroupCounts().activeGroups);
}

TEST(GpuModelInferHotSwitchTest, ReloadWithoutWorkerTimesOutAndKeepsOldGroup) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
    const std::shared_ptr<GpuEvent> oldEvent = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, oldEvent);

    // Nobody services the switch point (no pipeline worker). The candidate is
    // withdrawn explicitly; the old group must remain active and untouched.
    std::string error;
    const GpuModelInferModule::ReloadStatus status =
        module->ReloadModel(MakeEngineConfig("v-new"), &error);
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kTimeout, status);
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeGroups);
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeContexts);
    EXPECT_EQ(0u, module->GetTestGroupCounts().drainingGroups);
    EXPECT_EQ(oldEvent, module->GetTestActiveCompletionEvent(0));
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferHotSwitchTest, ReloadLoadFailureLeavesOldGroupRunning) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    ModelEngineConfig bad = MakeEngineConfig("v-bad");
    bad.backend = "not-a-backend";
    std::string error;
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kLoadFailed,
              module->ReloadModel(bad, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeGroups);
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeContexts);
    EXPECT_EQ(0u, module->GetTestGroupCounts().drainingGroups);

    // A failed candidate must not poison a later reload.
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kTimeout,
              module->ReloadModel(MakeEngineConfig("v-later"), &error));
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferHotSwitchTest, ParallelReloadCallsNeverBothInstallWithoutWorker) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
    const std::shared_ptr<GpuEvent> oldEvent = module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, oldEvent);

    GpuModelInferModule::ReloadStatus statusA = GpuModelInferModule::ReloadStatus::kOk;
    GpuModelInferModule::ReloadStatus statusB = GpuModelInferModule::ReloadStatus::kOk;
    std::string errorA;
    std::string errorB;
    std::thread first([&]() {
        statusA = module->ReloadModel(MakeEngineConfig("v-a"), &errorA);
    });
    std::thread second([&]() {
        statusB = module->ReloadModel(MakeEngineConfig("v-b"), &errorB);
    });
    first.join();
    second.join();

    auto isNonInstalling = [](GpuModelInferModule::ReloadStatus s) {
        return s == GpuModelInferModule::ReloadStatus::kBusy ||
               s == GpuModelInferModule::ReloadStatus::kTimeout;
    };
    EXPECT_TRUE(isNonInstalling(statusA));
    EXPECT_TRUE(isNonInstalling(statusB));
    EXPECT_EQ("v-old", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeGroups);
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeContexts);
    EXPECT_EQ(oldEvent, module->GetTestActiveCompletionEvent(0));
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferHotSwitchTest, DeInitAbortsPendingReloadPromptly) {
    Config cfg = MakeBaseConfig();
    cfg.Add("reloadSwitchTimeoutMs", 5000);
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    GpuModelInferModule::ReloadStatus status = GpuModelInferModule::ReloadStatus::kOk;
    std::thread loader([&]() {
        status = module->ReloadModel(MakeEngineConfig("v-new"));
    });
    // Give the loader time to publish the candidate and start waiting.
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    const auto start = std::chrono::steady_clock::now();
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    const auto elapsed = std::chrono::steady_clock::now() - start;
    loader.join();

    EXPECT_LT(elapsed, std::chrono::seconds(2));
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kInvalidState, status);
}

TEST(GpuModelInferHotSwitchTest, DirectProcessKeepsCameraZeroAsLegalIdentity) {
    auto module = std::make_shared<GpuModelInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
    // Direct Process has no pipeline dispatcher, so only verify it accepts the
    // frame (no throw) and does not mark cameraId 0 as invalid.
    Message frame = MakeMessage(MakeFrame(0, 1));
    ASSERT_NO_THROW(module->Process(frame));
    EXPECT_FALSE(module->IsFailed());
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuModelInferHotSwitchTest, ReloadOnIdlePipelineSwitchesActiveVersion) {
    auto source = std::make_shared<HotSwitchSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<HotSwitchSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());
    EXPECT_EQ("v-old", module->GetActiveModelVersion());

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(4, 1))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));
    std::vector<ClassifyResult> results = sink->Snapshot();
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ("v-old", results[0].modelVersion);
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeGroups);
    EXPECT_EQ(0u, module->GetTestGroupCounts().drainingGroups);

    GpuModelInferModule::ReloadStatus status = GpuModelInferModule::ReloadStatus::kError;
    std::string error;
    std::thread loader([&]() {
        status = module->ReloadModel(MakeEngineConfig("v-new"), &error);
    });
    loader.join();

    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kOk, status) << error;
    EXPECT_EQ("v-new", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeGroups);
    EXPECT_EQ(1u, module->GetTestGroupCounts().activeContexts);
    EXPECT_EQ(0u, module->GetTestGroupCounts().drainingGroups);

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(4, 2))));
    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    results = sink->Snapshot();
    ASSERT_EQ(2u, results.size());
    EXPECT_EQ(2u, results[1].frameId);
    EXPECT_EQ("v-new", results[1].modelVersion);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferHotSwitchTest, ReloadUsesCandidateMaxBatchSize) {
    Config cfg = MakeBaseConfig();
    cfg.Add("maxBufferedFramesPerCamera", 2);
    cfg.Add("maxBatchWaitMs", 50);
    auto source = std::make_shared<HotSwitchSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<HotSwitchSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());
    EXPECT_EQ("v-old", module->GetActiveModelVersion());

    ModelEngineConfig candidate = MakeEngineConfig("v-batch2");
    candidate.maxBatchSize = 2;
    candidate.backendOptions["mock.input.shape"] = "2,3,64,64";
    GpuModelInferModule::ReloadStatus status = GpuModelInferModule::ReloadStatus::kError;
    std::string error;
    std::thread loader([&]() {
        status = module->ReloadModel(candidate, &error);
    });
    loader.join();

    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kOk, status) << error;
    EXPECT_EQ("v-batch2", module->GetActiveModelVersion());
    EXPECT_FALSE(module->IsFailed());

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(4, 1))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(4, 2))));
    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    const std::vector<ClassifyResult> results = sink->Snapshot();
    ASSERT_EQ(2u, results.size());
    EXPECT_EQ("v-batch2", results[0].modelVersion);
    EXPECT_EQ("v-batch2", results[1].modelVersion);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferHotSwitchTest, ReloadDrainsOldGroupAndRejectsSecondReload) {
    Config cfg = MakeBaseConfig();
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("maxBufferedFramesPerCamera", 1);
    auto source = std::make_shared<HotSwitchSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<HotSwitchSink>("sink");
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

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(3, 100))));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 1,
                                       std::chrono::milliseconds(1000)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(3, 101))));
    ASSERT_TRUE(WaitForEdgePoppedCount(*pipeline, "src", "infer", 2,
                                       std::chrono::milliseconds(1000)));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(0u, sink->Snapshot().size());

    GpuModelInferModule::ReloadStatus status = GpuModelInferModule::ReloadStatus::kError;
    std::string error;
    std::thread loader([&]() {
        status = module->ReloadModel(MakeEngineConfig("v-new"), &error);
    });
    loader.join();
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kOk, status) << error;
    EXPECT_EQ("v-new", module->GetActiveModelVersion());
    const GpuModelInferModule::TestGroupCounts duringDrain = module->GetTestGroupCounts();
    EXPECT_EQ(1u, duringDrain.activeGroups);
    EXPECT_EQ(1u, duringDrain.activeContexts);
    EXPECT_EQ(1u, duringDrain.drainingGroups);
    EXPECT_EQ(1u, duringDrain.drainingContexts);
    EXPECT_NE(oldEvent, module->GetTestActiveCompletionEvent(0));

    // A second reload must be rejected immediately while the old group drains.
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kBusy,
              module->ReloadModel(MakeEngineConfig("v-third"), &error));
    EXPECT_EQ("v-new", module->GetActiveModelVersion());

    oldEvent->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    std::vector<ClassifyResult> results = sink->Snapshot();
    ASSERT_EQ(2u, results.size());
    EXPECT_EQ(100u, results[0].frameId);
    EXPECT_EQ(101u, results[1].frameId);
    EXPECT_EQ("v-old", results[0].modelVersion);
    EXPECT_EQ("v-old", results[1].modelVersion);
    EXPECT_EQ(3u, results[0].cameraId);
    EXPECT_EQ(3u, results[1].cameraId);
    EXPECT_TRUE(WaitForDrainingCount(*module, 0, std::chrono::seconds(5)));

    // New frames use the new active group while the old version was draining,
    // and the module remains healthy after the old group is released.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(3, 102))));
    ASSERT_TRUE(sink->WaitForCount(3, std::chrono::seconds(5)));
    results = sink->Snapshot();
    ASSERT_EQ(3u, results.size());
    EXPECT_EQ(102u, results[2].frameId);
    EXPECT_EQ("v-new", results[2].modelVersion);
    EXPECT_FALSE(module->IsFailed());
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->GetSnapshot().code);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuModelInferHotSwitchTest,
     BlockTimeoutTerminalAbortsPendingReloadAndDropsIdleWake) {
    Config cfg = MakeBaseConfig();
    cfg.Add("bufferPolicy", std::string("block"));
    cfg.Add("blockWaitTimeoutMs", 1500);
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("numContexts", 1);
    cfg.Add("maxBufferedFramesPerCamera", 1);
    // Much longer than the Block timeout so a terminal transition that leaves
    // the candidate unpublished would be visible as a long kTimeout.
    cfg.Add("reloadSwitchTimeoutMs", 5000);

    auto source = std::make_shared<HotSwitchSource>("src");
    auto module = std::make_shared<GpuModelInferModule>("infer");
    auto sink = std::make_shared<HotSwitchSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(source, module, sink).Connect(source, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const std::shared_ptr<GpuEvent> heldEvent =
        module->GetTestActiveCompletionEvent(0);
    ASSERT_NE(nullptr, heldEvent);
    heldEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);

    // 1) occupies the only context; 2) fills the per-camera buffer;
    // 3) enters the Block wait and will turn the module terminal.
    for (std::uint64_t frameId = 1; frameId <= 3; ++frameId) {
        ASSERT_EQ(PushResult::kOk,
                  pipeline->Push("src", MakeMessage(MakeFrame(4, frameId))));
        ASSERT_TRUE(WaitForEdgePoppedCount(
            *pipeline, "src", "infer", frameId, std::chrono::seconds(1)));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    GpuModelInferModule::ReloadStatus firstStatus =
        GpuModelInferModule::ReloadStatus::kError;
    std::string firstError;
    std::chrono::steady_clock::time_point reloadFinished;
    const auto reloadStart = std::chrono::steady_clock::now();
    std::thread loader([&]() {
        firstStatus = module->ReloadModel(MakeEngineConfig("v-new"), &firstError);
        reloadFinished = std::chrono::steady_clock::now();
    });

    const bool failed = WaitForIsFailed(*module, std::chrono::seconds(6));
    (void)pipeline->Stop();

    // With the worker stopped, release the held GPU job and drive the public
    // terminal idle path. No pending-switch wakeup may remain in terminal state.
    heldEvent->SetTestStatusOverride(false);
    module->OnIdleTimeout();
    std::chrono::steady_clock::time_point staleDeadline;
    const bool hasStaleDeadline = module->GetNextIdleDeadline(staleDeadline);

    std::string secondError;
    const auto secondStart = std::chrono::steady_clock::now();
    const GpuModelInferModule::ReloadStatus secondStatus =
        module->ReloadModel(MakeEngineConfig("v-second"), &secondError);
    const auto secondElapsed = std::chrono::steady_clock::now() - secondStart;

    loader.join();
    const ErrorCode deinitCode = pipeline->DeInit();
    const auto reloadElapsed = reloadFinished - reloadStart;

    EXPECT_TRUE(failed);
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kInvalidState, firstStatus)
        << firstError;
    // The candidate must actually have been pending before the Block timeout;
    // otherwise this test would not exercise the terminal x pendingSwitch race.
    EXPECT_NE(std::string::npos, firstError.find("terminal")) << firstError;
    EXPECT_LT(reloadElapsed, std::chrono::milliseconds(3500));
    EXPECT_FALSE(hasStaleDeadline);
    EXPECT_EQ(GpuModelInferModule::ReloadStatus::kInvalidState, secondStatus)
        << secondError;
    EXPECT_LT(secondElapsed, std::chrono::seconds(1));
    EXPECT_FALSE(secondError.empty());
    EXPECT_EQ(ErrorCode::SUCCESS, deinitCode);
}

} // namespace

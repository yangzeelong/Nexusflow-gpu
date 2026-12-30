#include <nexusflow_gpu/GpuExtension.hpp>

#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuMemoryPool.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/infer/GpuInferModule.hpp"
#include "pipeline/infer/GpuInferTestProbe.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/QueueFullPolicy.hpp>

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

class ResultCaptureSink : public Module {
public:
    explicit ResultCaptureSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<GpuRouteControlSignal>()) {
            const GpuRouteControlSignal* sig = inputMessage.BorrowPtr<GpuRouteControlSignal>();
            if (sig != nullptr) {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_controls.push_back(*sig);
                m_eventLog.push_back(std::string("ctrl:") +
                                     (sig->kind == GpuRouteControlKind::kRouteRemoved ? "rem" : "add") + ":" +
                                     std::to_string(sig->routeId) + ":" + std::to_string(sig->routeEpoch));
                if (sig->kind == GpuRouteControlKind::kRouteAdded) {
                    (void)m_tracker.OnRouteAdded(sig->routeId, sig->routeEpoch);
                } else if (sig->kind == GpuRouteControlKind::kRouteRemoved) {
                    (void)m_tracker.OnRouteRemoved(sig->routeId, sig->routeEpoch);
                }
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
            if (m_filterByTombstone) {
                FrameResultBatch accepted;
                for (std::size_t i = 0; i < batch->size(); ++i) {
                    const FrameResult& fr = (*batch)[i];
                    const RouteEpochVerdict v = m_tracker.EvaluateFrame(fr.routeId, fr.stamp.key.routeEpoch);
                    if (v == RouteEpochVerdict::kDropStale) {
                        ++m_droppedStaleByTombstone;
                        m_eventLog.push_back("drop:" + std::to_string(fr.routeId) + ":" +
                                             std::to_string(fr.stamp.key.routeEpoch) + ":" +
                                             std::to_string(fr.stamp.key.frameIndex));
                    } else {
                        accepted.push_back(fr);
                        m_eventLog.push_back("accept:" + std::to_string(fr.routeId) + ":" +
                                             std::to_string(fr.stamp.key.routeEpoch) + ":" +
                                             std::to_string(fr.stamp.key.frameIndex));
                    }
                }
                if (!accepted.empty()) {
                    m_batches.push_back(std::move(accepted));
                }
            } else {
                m_batches.push_back(*batch);
            }
        }
        m_cv.notify_all();
    }

    void EnableTombstoneFiltering(bool enable) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_filterByTombstone = enable;
    }

    void ReleaseStoredFrameRefs() {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (std::size_t b = 0; b < m_batches.size(); ++b) {
            for (std::size_t i = 0; i < m_batches[b].size(); ++i) {
                m_batches[b][i].ReleaseImageRef();
            }
        }
    }

    bool WaitForBatchCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() { return m_batches.size() >= count; });
    }

    bool WaitForDroppedStaleCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() { return m_droppedStaleByTombstone >= count; });
    }

    bool WaitForControlCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() { return m_controls.size() >= count; });
    }

    std::vector<FrameResultBatch> SnapshotBatches() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

    std::vector<GpuRouteControlSignal> SnapshotControls() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_controls;
    }

    std::vector<std::string> SnapshotEvents() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_eventLog;
    }

    std::size_t DroppedStaleByTombstone() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_droppedStaleByTombstone;
    }

private:
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_cv;
    bool m_filterByTombstone = false;
    RouteEpochTracker m_tracker;
    std::vector<FrameResultBatch> m_batches;
    std::vector<GpuRouteControlSignal> m_controls;
    std::vector<std::string> m_eventLog;
    std::size_t m_droppedStaleByTombstone = 0;
};

Config MakeBaseConfig() {
    Config cfg;
    cfg.Add("backend", std::string("mock"));
    cfg.Add("modelVersion", std::string("v-test"));
    cfg.Add("deviceId", 0);
    cfg.Add("maxBatchSize", 1);
    cfg.Add("numContexts", 1);
    cfg.Add("overflowPolicy", std::string("dropOldest"));
    cfg.Add("maxBufferedFramesPerRoute", 1);
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("pollIntervalMs", 1);
    cfg.Add("blockWaitTimeoutMs", 250);
    cfg.Add("reloadSwitchTimeoutMs", 100);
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

GpuFrame MakeFrame(std::uint32_t routeId,
                   std::uint64_t frameIndex,
                   std::uint64_t routeEpoch = 0,
                   int width = 64,
                   int height = 64,
                   bool attachFrameRef = true) {
    GpuFrame frame;
    frame.width = width;
    frame.height = height;
    frame.pitch = width * 3;
    frame.format = PixelFormat::kRGB8;
    frame.frameId = frameIndex;
    frame.ptsUs = static_cast<std::int64_t>(frameIndex) * 1000;
    frame.streamId = routeId;
    frame.stamp.key.sourceId = routeId;
    frame.stamp.key.frameIndex = frameIndex;
    frame.stamp.key.routeEpoch = routeEpoch;
    frame.stamp.ptsUs = frame.ptsUs;

    const std::size_t bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    frame.buffer = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    if (frame.buffer != nullptr) {
        std::vector<std::uint8_t> pixels(bytes, 96);
        frame.buffer->CopyFromHost(pixels.data(), pixels.size());
    }

    if (attachFrameRef) {
        std::shared_ptr<FrameRecord> record(new FrameRecord());
        record->stamp = frame.EffectiveStamp();
        record->buffer = frame.buffer;
        record->readyEvent = frame.readyEvent;
        record->width = width;
        record->height = height;
        record->pitch = width * 3;
        record->format = PixelFormat::kRGB8;
        frame.frameRef = record;
    }
    return frame;
}

std::uint64_t ReadCounter(const Pipeline& pipeline, const std::string& name) {
    CounterSnapshot snap;
    if (pipeline.GetContext() == nullptr) {
        return 0;
    }
    return pipeline.GetContext()->GetMetrics().GetCounter(name, snap) ? snap.total : 0u;
}

bool ReadSummary(const Pipeline& pipeline, const std::string& name, Summary& out) {
    if (pipeline.GetContext() == nullptr) {
        return false;
    }
    return pipeline.GetContext()->GetMetrics().GetSummary(name, out);
}

bool WaitForGaugeAtLeast(const Pipeline& pipeline,
                         const std::string& name,
                         double minLastValue,
                         std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        Summary s;
        if (ReadSummary(pipeline, name, s) && s.last >= minLastValue) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Summary s;
    return ReadSummary(pipeline, name, s) && s.last >= minLastValue;
}

bool WaitForEdgePopped(const Pipeline& pipeline,
                       const std::string& from,
                       const std::string& to,
                       std::uint64_t expected,
                       std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        const PipelineSnapshot snap = pipeline.GetSnapshot();
        for (std::size_t i = 0; i < snap.edges.size(); ++i) {
            if (snap.edges[i].from == from && snap.edges[i].to == to && snap.edges[i].poppedTotal >= expected) {
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

TEST(GpuInferModuleTest, ConfigureValidatesAndPreservesPreviousValidConfig) {
    auto module = std::make_shared<GpuInferModule>("infer");

    // Numeric widening via ConfigReader (int64/double accepted cleanly).
    Config widened = MakeBaseConfig();
    widened.Add("maxBatchSize", static_cast<std::int64_t>(1));
    widened.Add("preprocess.scale", static_cast<double>(1.0 / 255.0));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(widened));

    Config badBackend = MakeBaseConfig();
    badBackend.Add("backend", std::string("nonexistent-backend"));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badBackend));

    Config missingTrtPath = MakeBaseConfig();
    missingTrtPath.Add("backend", std::string("tensorrt"));
    missingTrtPath.Add("modelPath", std::string(""));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(missingTrtPath));

    Config badPre = MakeBaseConfig();
    badPre.Add("preprocessor", std::string("missing_pre"));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badPre));

    Config badPreSub = MakeBaseConfig();
    badPreSub.Add("preprocess.targetWidth", 0);
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badPreSub));

    Config badPost = MakeBaseConfig();
    badPost.Add("postprocessor", std::string("missing_post"));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badPost));

    Config badPostSub = MakeBaseConfig();
    badPostSub.Add("postprocessor", std::string("yolov8_det"));
    badPostSub.Add("postprocess.nmsBackend", std::string("invalid_nms"));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badPostSub));

    Config badPolicy = MakeBaseConfig();
    badPolicy.Add("overflowPolicy", std::string("dropNewest"));
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badPolicy));

    Config badBatch = MakeBaseConfig();
    badBatch.Add("maxBatchSize", 0);
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badBatch));

    Config badContexts = MakeBaseConfig();
    badContexts.Add("numContexts", 0);
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badContexts));

    Config badTimeout = MakeBaseConfig();
    badTimeout.Add("blockWaitTimeoutMs", 0);
    EXPECT_EQ(ErrorCode::FAILURE, module->Configure(badTimeout));

    // Previous valid config must remain intact and initialize cleanly.
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());
    EXPECT_EQ("v-test", module->GetActiveModelVersion());
    EXPECT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuInferModuleTest, FullFrameClassificationDetectionAndPoseInference) {
    // 1. Classification
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto module = std::make_shared<GpuInferModule>("ClsMod");
        auto sink = std::make_shared<ResultCaptureSink>("sink");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

        PipelineBuilder builder;
        builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 5))));
        ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));

        const auto batches = sink->SnapshotBatches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(1u, batches[0].size());
        const FrameResult& fr = batches[0][0];
        EXPECT_EQ(0u, fr.routeId);
        EXPECT_EQ(5u, fr.stamp.key.frameIndex);
        EXPECT_EQ(64, fr.frameWidth);
        EXPECT_EQ(64, fr.frameHeight);
        EXPECT_NE(nullptr, fr.frameRef);
        EXPECT_TRUE(fr.objects.empty());
        ASSERT_EQ(1u, fr.attrs.size());
        EXPECT_EQ("ClsMod", fr.attrs[0].modelName);
        EXPECT_EQ("v-test", fr.attrs[0].modelVersion);
        EXPECT_EQ(4u, fr.attrs[0].scores.size());

        EXPECT_GE(ReadCounter(*pipeline, "ClsMod.framesInTotal"), 1u);
        EXPECT_GE(ReadCounter(*pipeline, "ClsMod.batchesSubmittedTotal"), 1u);
        EXPECT_GE(ReadCounter(*pipeline, "ClsMod.batchesOutTotal"), 1u);
        EXPECT_GE(ReadCounter(*pipeline, "ClsMod.framesOutTotal"), 1u);

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }

    // 2. Detection (xyxy6_det) with source coordinate mapping
    {
        Config cfg = MakeBaseConfig();
        cfg.Add("postprocessor", std::string("xyxy6_det"));
        cfg.Add("postprocess.scoreThreshold", 0.0f);
        cfg.Add("postprocess.nmsIouThreshold", 0.45f);
        cfg.Add("postprocess.maxDetections", 10);
        cfg.Add("backendOption.mock.output.shape", std::string("-1,1,6"));
        cfg.Add("backendOption.mock.output.fill", std::string("1.0"));

        auto src = std::make_shared<PassiveSource>("src");
        auto module = std::make_shared<GpuInferModule>("DetMod");
        auto sink = std::make_shared<ResultCaptureSink>("sink");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

        PipelineBuilder builder;
        builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(7, 11, 0, 128, 64))));
        ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));

        const auto batches = sink->SnapshotBatches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(1u, batches[0].size());
        const FrameResult& fr = batches[0][0];
        EXPECT_EQ(7u, fr.routeId);
        EXPECT_EQ(11u, fr.stamp.key.frameIndex);
        EXPECT_EQ(128, fr.frameWidth);
        EXPECT_EQ(64, fr.frameHeight);
        ASSERT_EQ(1u, fr.objects.size());
        EXPECT_EQ(-1, fr.objects[0].parentIndex);
        EXPECT_EQ("DetMod", fr.objects[0].modelName);
        EXPECT_EQ("v-test", fr.objects[0].modelVersion);
        EXPECT_FLOAT_EQ(2.0f, fr.objects[0].box.x1);
        EXPECT_FLOAT_EQ(1.0f, fr.objects[0].box.y1);
        EXPECT_FLOAT_EQ(2.0f, fr.objects[0].box.x2);
        EXPECT_FLOAT_EQ(1.0f, fr.objects[0].box.y2);

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }

    // 3. Pose (yolov8_pose)
    {
        Config cfg = MakeBaseConfig();
        cfg.Add("postprocessor", std::string("yolov8_pose"));
        cfg.Add("postprocess.scoreThreshold", 0.25f);
        cfg.Add("postprocess.nmsIouThreshold", 0.45f);
        cfg.Add("postprocess.maxDetections", 5);
        cfg.Add("backendOption.mock.output.shape", std::string("-1,56,10"));
        cfg.Add("backendOption.mock.output.fill", std::string("0.8"));

        auto src = std::make_shared<PassiveSource>("src");
        auto module = std::make_shared<GpuInferModule>("PoseMod");
        auto sink = std::make_shared<ResultCaptureSink>("sink");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

        PipelineBuilder builder;
        builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(3, 19))));
        ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));

        const auto batches = sink->SnapshotBatches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(1u, batches[0].size());
        ASSERT_FALSE(batches[0][0].objects.empty());
        EXPECT_EQ(17u, batches[0][0].objects[0].keypoints.size());
        EXPECT_EQ(-1, batches[0][0].objects[0].parentIndex);

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }
}

TEST(GpuInferModuleTest, AutoCreatesZeroCopyFrameRefAndSkipsNullReadyEvent) {
    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuInferModule>("infer");
    auto sink = std::make_shared<ResultCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuFrame frame = MakeFrame(2, 42, 0, 64, 64, false);
    ASSERT_EQ(nullptr, frame.frameRef);
    ASSERT_EQ(nullptr, frame.readyEvent);
    std::shared_ptr<GpuBuffer> originalBuf = frame.buffer;
    const void* originalPtr = originalBuf->Data();

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));

    const auto batches = sink->SnapshotBatches();
    ASSERT_EQ(1u, batches.size());
    ASSERT_EQ(1u, batches[0].size());
    const FrameResult& fr = batches[0][0];
    ASSERT_NE(nullptr, fr.frameRef);
    ASSERT_NE(nullptr, fr.frameRef->buffer);
    EXPECT_EQ(originalBuf.get(), fr.frameRef->buffer.get());
    EXPECT_EQ(originalPtr, fr.frameRef->buffer->Data());
    EXPECT_GE(originalBuf.use_count(), 2);
    EXPECT_EQ(2u, fr.routeId);
    EXPECT_EQ(42u, fr.stamp.key.frameIndex);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferModuleTest, MultipleContextsEmitInCompletionOrder) {
    Config cfg = MakeBaseConfig();
    cfg.Add("numContexts", 2);
    cfg.Add("maxBufferedFramesPerRoute", 2);

    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuInferModule>("infer");
    auto sink = std::make_shared<ResultCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    const GpuInferTestProbe::RuntimeCounts counts = GpuInferTestProbe::GetRuntimeCounts(*module);
    EXPECT_EQ(1u, counts.activeRuntimes);
    EXPECT_EQ(2u, counts.activeRunners);

    std::shared_ptr<GpuEvent> runner0 = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    std::shared_ptr<GpuEvent> runner1 = GpuInferTestProbe::GetActiveCompletionEvent(*module, 1);
    ASSERT_NE(nullptr, runner0);
    ASSERT_NE(nullptr, runner1);
    ASSERT_NE(runner0, runner1);
    runner0->SetTestStatusOverride(true, GpuEventStatus::kPending);

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(1, 10))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(2, 11))));

    // Frame 10 is held on runner 0; frame 11 completes on runner 1 and must emit first.
    ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));
    auto batches = sink->SnapshotBatches();
    ASSERT_EQ(1u, batches[0].size());
    EXPECT_EQ(11u, batches[0][0].stamp.key.frameIndex);
    EXPECT_EQ(2u, batches[0][0].routeId);

    runner0->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForBatchCount(2, std::chrono::seconds(5)));
    batches = sink->SnapshotBatches();
    ASSERT_EQ(2u, batches.size());
    ASSERT_EQ(1u, batches[1].size());
    EXPECT_EQ(10u, batches[1][0].stamp.key.frameIndex);
    EXPECT_EQ(1u, batches[1][0].routeId);
    EXPECT_FALSE(module->IsFailed());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferModuleTest, FullFrameModelChainingPreservesUpstreamObjectsAndAppendsNewOutputs) {
    Config det1Cfg = MakeBaseConfig();
    det1Cfg.Add("modelVersion", std::string("det1-v1"));
    det1Cfg.Add("postprocessor", std::string("xyxy6_det"));
    det1Cfg.Add("postprocess.scoreThreshold", 0.0f);
    det1Cfg.Add("backendOption.mock.output.shape", std::string("-1,1,6"));
    det1Cfg.Add("backendOption.mock.output.fill", std::string("1.0"));

    Config det2Cfg = MakeBaseConfig();
    det2Cfg.Add("modelVersion", std::string("det2-v2"));
    det2Cfg.Add("cropFromObjects", false);
    det2Cfg.Add("postprocessor", std::string("xyxy6_det"));
    det2Cfg.Add("postprocess.scoreThreshold", 0.0f);
    det2Cfg.Add("backendOption.mock.output.shape", std::string("-1,1,6"));
    det2Cfg.Add("backendOption.mock.output.fill", std::string("2.0"));

    Config clsCfg = MakeBaseConfig();
    clsCfg.Add("modelVersion", std::string("scene-v3"));
    clsCfg.Add("cropFromObjects", false);
    clsCfg.Add("postprocessor", std::string("classification"));

    auto src = std::make_shared<PassiveSource>("src");
    auto det1 = std::make_shared<GpuInferModule>("Det1");
    auto det2 = std::make_shared<GpuInferModule>("Det2");
    auto cls = std::make_shared<GpuInferModule>("SceneCls");
    auto sink = std::make_shared<ResultCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, det1->Configure(det1Cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, det2->Configure(det2Cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, cls->Configure(clsCfg));

    PipelineBuilder builder;
    builder.AddModules(src, det1, det2, cls, sink)
        .Connect(src, det1)
        .Connect(det1, det2)
        .Connect(det2, cls)
        .Connect(cls, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuFrame frame = MakeFrame(4, 99);
    const GpuBuffer* expectedBuf = frame.buffer.get();
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));

    const auto batches = sink->SnapshotBatches();
    ASSERT_EQ(1u, batches.size());
    ASSERT_EQ(1u, batches[0].size());
    const FrameResult& fr = batches[0][0];
    ASSERT_NE(nullptr, fr.frameRef);
    EXPECT_EQ(expectedBuf, fr.frameRef->buffer.get());
    ASSERT_EQ(2u, fr.objects.size());
    EXPECT_EQ("Det1", fr.objects[0].modelName);
    EXPECT_EQ(-1, fr.objects[0].parentIndex);
    EXPECT_EQ("Det2", fr.objects[1].modelName);
    EXPECT_EQ(-1, fr.objects[1].parentIndex);
    ASSERT_EQ(1u, fr.attrs.size());
    EXPECT_EQ("SceneCls", fr.attrs[0].modelName);
    EXPECT_EQ("scene-v3", fr.attrs[0].modelVersion);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferModuleTest, DropOldestAndBlockBackpressureAndTimeout) {
    // 1. dropOldest evicts oldest unbatched frame when full.
    {
        Config cfg = MakeBaseConfig();
        cfg.Add("overflowPolicy", std::string("dropOldest"));
        cfg.Add("maxBufferedFramesPerRoute", 1);

        auto src = std::make_shared<PassiveSource>("src");
        auto module = std::make_shared<GpuInferModule>("dropMod");
        auto sink = std::make_shared<ResultCaptureSink>("sink");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

        PipelineBuilder builder;
        builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        std::shared_ptr<GpuEvent> ev = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
        ASSERT_NE(nullptr, ev);
        ev->SetTestStatusOverride(true, GpuEventStatus::kPending);

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 1))));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 2))));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 3))));
        std::this_thread::sleep_for(std::chrono::milliseconds(40));

        ev->SetTestStatusOverride(false);
        ASSERT_TRUE(sink->WaitForBatchCount(2, std::chrono::seconds(5)));
        EXPECT_GE(ReadCounter(*pipeline, "dropMod.framesDroppedOldestTotal"), 1u);
        EXPECT_FALSE(module->IsFailed());

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }

    // 2. block waits cleanly without dropping when GPU completes before timeout.
    {
        Config cfg = MakeBaseConfig();
        cfg.Add("overflowPolicy", std::string("block"));
        cfg.Add("blockWaitTimeoutMs", 2000);
        cfg.Add("maxBufferedFramesPerRoute", 1);

        auto src = std::make_shared<PassiveSource>("src");
        auto module = std::make_shared<GpuInferModule>("blockOk");
        auto sink = std::make_shared<ResultCaptureSink>("sink");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

        PipelineBuilder builder;
        builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        std::shared_ptr<GpuEvent> ev = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
        ASSERT_NE(nullptr, ev);
        ev->SetTestStatusOverride(true, GpuEventStatus::kPending);

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 20))));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 21))));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 22))));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        EXPECT_EQ(0u, sink->SnapshotBatches().size());

        ev->SetTestStatusOverride(false);
        ASSERT_TRUE(sink->WaitForBatchCount(3, std::chrono::seconds(5)));
        const auto batches = sink->SnapshotBatches();
        ASSERT_EQ(3u, batches.size());
        for (std::size_t i = 0; i < 3u; ++i) {
            EXPECT_EQ(20u + i, batches[i][0].stamp.key.frameIndex);
        }
        EXPECT_FALSE(module->IsFailed());

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }

    // 3. block timeout enters terminal state and rejects ReloadModel.
    {
        Config cfg = MakeBaseConfig();
        cfg.Add("overflowPolicy", std::string("block"));
        cfg.Add("blockWaitTimeoutMs", 30);
        cfg.Add("maxBufferedFramesPerRoute", 1);

        auto module = std::make_shared<GpuInferModule>("blockTimeout");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
        ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

        std::shared_ptr<GpuEvent> ev = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
        ASSERT_NE(nullptr, ev);
        ev->SetTestStatusOverride(true, GpuEventStatus::kPending);

        Message m1 = MakeMessage(MakeFrame(0, 1));
        ASSERT_NO_THROW(module->Process(m1));
        Message m2 = MakeMessage(MakeFrame(0, 2));
        ASSERT_NO_THROW(module->Process(m2));
        Message m3 = MakeMessage(MakeFrame(0, 3));
        EXPECT_THROW(module->Process(m3), std::runtime_error);

        std::string err;
        EXPECT_TRUE(module->IsFailed(&err));
        EXPECT_NE(std::string::npos, err.find("Block wait timeout"));
        EXPECT_EQ(GpuInferModule::ReloadStatus::kInvalidState, module->ReloadModel(ModelEngineConfig()));

        ev->SetTestStatusOverride(false);
        ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
        EXPECT_FALSE(module->IsFailed());
    }
}

TEST(GpuInferModuleTest, UnknownMessageTypeLoggedAndCountedWithoutCrashing) {
    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuInferModule>("infer");
    auto sink = std::make_shared<ResultCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::string("unexpected-payload"))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0, 77))));
    ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));

    EXPECT_EQ(1u, ReadCounter(*pipeline, "infer.unknownMessagesTotal"));
    EXPECT_FALSE(module->IsFailed());
    const auto batches = sink->SnapshotBatches();
    ASSERT_EQ(1u, batches.size());
    EXPECT_EQ(77u, batches[0][0].stamp.key.frameIndex);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferModuleTest, IdleDeadlineAdvancesWhenPartialBatchDueButAllRunnersBusy) {
    Config cfg = MakeBaseConfig();
    cfg.Add("maxBatchSize", 2);
    cfg.Add("numContexts", 1);
    cfg.Add("maxBufferedFramesPerRoute", 4);
    cfg.Add("maxBatchWaitMs", 5);
    cfg.Add("pollIntervalMs", 50);
    cfg.Add("idleWakeMs", 200);

    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    std::shared_ptr<GpuEvent> ev = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    ASSERT_NE(nullptr, ev);
    ev->SetTestStatusOverride(true, GpuEventStatus::kPending);

    Message first = MakeMessage(MakeFrame(0, 1));
    ASSERT_NO_THROW(module->Process(first));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    module->OnIdleTimeout();

    Message second = MakeMessage(MakeFrame(0, 2));
    ASSERT_NO_THROW(module->Process(second));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    module->OnIdleTimeout();

    const auto before = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point deadline;
    ASSERT_TRUE(module->GetNextIdleDeadline(deadline));
    const auto delta = deadline - before;
    EXPECT_GE(delta, std::chrono::milliseconds(20));
    EXPECT_LE(delta, std::chrono::milliseconds(100));
    EXPECT_FALSE(module->IsFailed());

    ev->SetTestStatusOverride(false);
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuInferModuleTest, PreprocessSubmitValidationFailureSyncsBeforeReleasingFrames) {
    Config cfg = MakeBaseConfig();
    cfg.Add("maxBatchSize", 2);
    cfg.Add("maxBufferedFramesPerRoute", 4);
    cfg.Add("maxBatchWaitMs", 20);
    cfg.Add("pollIntervalMs", 5);
    cfg.Add("idleWakeMs", 10);
    cfg.Add("backendOption.mock.output.shape", std::string("2,4"));

    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    Message frame = MakeMessage(MakeFrame(0, 1));
    ASSERT_NO_THROW(module->Process(frame));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    EXPECT_THROW(module->OnIdleTimeout(), std::runtime_error);

    std::string err;
    EXPECT_TRUE(module->IsFailed(&err));
    EXPECT_NE(std::string::npos, err.find("static batch 2"));
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
}

TEST(GpuInferModuleTest, RouteRemovedPurgesBufferedAndStagedRoiWithoutLeak) {
    // 1. Full-frame buffered FrameBatcher purge releases FrameRef immediately.
    {
        Config cfg = MakeBaseConfig();
        cfg.Add("maxBatchSize", 4);
        cfg.Add("maxBufferedFramesPerRoute", 4);
        cfg.Add("maxBatchWaitMs", 60000);

        auto module = std::make_shared<GpuInferModule>("fullPurge");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
        ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

        GpuRouteControlSignal addSig;
        addSig.kind = GpuRouteControlKind::kRouteAdded;
        addSig.routeId = 5;
        addSig.routeEpoch = 1;
        Message addMsg = MakeMessage(addSig);
        module->Process(addMsg);

        std::weak_ptr<const FrameRecord> weakRef;
        {
            GpuFrame f = MakeFrame(5, 100, 1);
            weakRef = f.frameRef;
            Message fMsg = MakeMessage(std::move(f));
            module->Process(fMsg);
        }
        EXPECT_FALSE(weakRef.expired());

        GpuRouteControlSignal remSig;
        remSig.kind = GpuRouteControlKind::kRouteRemoved;
        remSig.routeId = 5;
        remSig.routeEpoch = 1;
        Message remMsg = MakeMessage(remSig);
        module->Process(remMsg);

        EXPECT_TRUE(weakRef.expired());
        ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    }

    // 2. Staged ROI batch (submittedSlices == 0) purge releases FrameRef immediately.
    {
        Config cfg = MakeBaseConfig();
        cfg.Add("cropFromObjects", true);
        cfg.Add("maxBatchSize", 1);
        cfg.Add("numContexts", 1);
        cfg.Add("maxPendingRoiBatches", 4);

        auto module = std::make_shared<GpuInferModule>("roiPurge");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
        ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

        std::shared_ptr<GpuEvent> ev = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
        ASSERT_NE(nullptr, ev);
        ev->SetTestStatusOverride(true, GpuEventStatus::kPending);

        // First ROI batch occupies the only runner (route 1, epoch 1).
        {
            GpuFrame f1 = MakeFrame(1, 1, 1);
            FrameResult fr1;
            fr1.routeId = 1;
            fr1.stamp = f1.EffectiveStamp();
            fr1.frameRef = f1.frameRef;
            fr1.frameWidth = 64;
            fr1.frameHeight = 64;
            ObjectInfo obj;
            obj.box = {4.0f, 4.0f, 32.0f, 32.0f};
            obj.classId = 0;
            fr1.objects.push_back(obj);
            FrameResultBatch b1;
            b1.push_back(std::move(fr1));
            Message m1 = MakeMessage(std::move(b1));
            module->Process(m1);
        }

        // Second ROI batch (route 2, epoch 1) stays staged with submittedSlices == 0.
        std::weak_ptr<const FrameRecord> stagedWeakRef;
        {
            GpuFrame f2 = MakeFrame(2, 2, 1);
            stagedWeakRef = f2.frameRef;
            FrameResult fr2;
            fr2.routeId = 2;
            fr2.stamp = f2.EffectiveStamp();
            fr2.frameRef = f2.frameRef;
            fr2.frameWidth = 64;
            fr2.frameHeight = 64;
            ObjectInfo obj;
            obj.box = {8.0f, 8.0f, 40.0f, 40.0f};
            obj.classId = 0;
            fr2.objects.push_back(obj);
            FrameResultBatch b2;
            b2.push_back(std::move(fr2));
            Message m2 = MakeMessage(std::move(b2));
            module->Process(m2);
        }
        EXPECT_FALSE(stagedWeakRef.expired());

        GpuRouteControlSignal remSig;
        remSig.kind = GpuRouteControlKind::kRouteRemoved;
        remSig.routeId = 2;
        remSig.routeEpoch = 1;
        Message remMsg = MakeMessage(remSig);
        module->Process(remMsg);

        EXPECT_TRUE(stagedWeakRef.expired());

        ev->SetTestStatusOverride(false);
        ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
    }
}

TEST(GpuInferModuleTest, RouteRemovedForwardsImmediatelyAndSinkDropsLateInFlightAndUnsentReadyByTombstone) {
    // 3 contexts + kBlock synchronization deterministically guarantees that at the exact moment
    // kRouteRemoved(7, 1) is processed:
    //   1) f_unsent (route=7, epoch=1) is ALREADY completed and sitting unsent in readyEmissions_
    //      (unsentBatches >= 1), AND
    //   2) f_inflight (route=7, epoch=1) is STILL in-flight on runner 2 (runningBatches >= 1).
    // kRouteRemoved(7, 1) must forward ahead of both; the sink's RouteEpochTracker tombstone drops
    // BOTH late batches, zero route-7 frames are accepted, and all tracked FrameRefs expire cleanly.
    Config cfg = MakeBaseConfig();
    cfg.Add("numContexts", 3);
    cfg.Add("maxBatchSize", 1);
    cfg.Add("overflowPolicy", std::string("block"));
    cfg.Add("maxBufferedFramesPerRoute", 1);
    cfg.Add("blockWaitTimeoutMs", 3000);
    cfg.Add("pollIntervalMs", 2);
    cfg.Add("idleWakeMs", 5);

    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuInferModule>("hotplugInfer");
    auto sink = std::make_shared<ResultCaptureSink>("sink");
    sink->EnableTombstoneFiltering(true);
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::shared_ptr<GpuEvent> runner0 = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    std::shared_ptr<GpuEvent> runner1 = GpuInferTestProbe::GetActiveCompletionEvent(*module, 1);
    std::shared_ptr<GpuEvent> runner2 = GpuInferTestProbe::GetActiveCompletionEvent(*module, 2);
    ASSERT_NE(nullptr, runner0);
    ASSERT_NE(nullptr, runner1);
    ASSERT_NE(nullptr, runner2);

    runner0->SetTestStatusOverride(true, GpuEventStatus::kPending);
    runner1->SetTestStatusOverride(true, GpuEventStatus::kPending);
    runner2->SetTestStatusOverride(true, GpuEventStatus::kPending);

    GpuRouteControlSignal addSig{GpuRouteControlKind::kRouteAdded, 7, 1, 1};
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(addSig)));
    ASSERT_TRUE(sink->WaitForControlCount(1, std::chrono::seconds(5)));

    // Occupy all 3 runners: r0=route 99 (gate), r1=route 7 (will become unsent ready), r2=route 7 (stays in-flight).
    std::weak_ptr<const FrameRecord> weakUnsent;
    std::weak_ptr<const FrameRecord> weakInFlight;
    {
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(99, 1, 0))));
        GpuFrame fUnsent = MakeFrame(7, 201, 1);
        weakUnsent = fUnsent.frameRef;
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fUnsent))));
        GpuFrame fInFlight = MakeFrame(7, 202, 1);
        weakInFlight = fInFlight.frameRef;
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(fInFlight))));
    }
    ASSERT_TRUE(WaitForGaugeAtLeast(*pipeline, "hotplugInfer.runningBatches", 3.0, std::chrono::seconds(5)));

    // Fill route 99's FrameBatcher (capacity=1), then push f_block so the worker parks inside kBlock wait.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(99, 2, 0))));
    ASSERT_TRUE(WaitForGaugeAtLeast(*pipeline, "hotplugInfer.bufferedFrames", 1.0, std::chrono::seconds(5)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(99, 3, 0))));
    ASSERT_TRUE(WaitForEdgePopped(*pipeline, "src", "hotplugInfer", 6u, std::chrono::seconds(5)));
    ASSERT_TRUE(WaitForGaugeAtLeast(*pipeline, "hotplugInfer.bufferedFrames", 2.0, std::chrono::seconds(5)));

    // Queue kRouteRemoved(7, 1) while worker is parked in Process(f_block); it is guaranteed to be
    // the very next message popped by ModuleExecutor right after Process(f_block) returns.
    GpuRouteControlSignal remSig{GpuRouteControlKind::kRouteRemoved, 7, 1, 2};
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(remSig)));

    // Release r0 (route 99) and r1 (route 7 fUnsent) together while keeping r2 (route 7 fInFlight) held:
    // Process(f_block) polls BOTH r0 and r1 into readyEmissions_, emits r0 (leaving fUnsent sitting
    // unsent in readyEmissions_ with unsentBatches == 1), accepts f_block, and returns -> ModuleExecutor
    // immediately pops kRouteRemoved(7, 1) AHEAD of fUnsent!
    runner0->SetTestStatusOverride(false);
    runner1->SetTestStatusOverride(false);

    ASSERT_TRUE(sink->WaitForControlCount(2, std::chrono::seconds(5)));

    // Verify pre-existing unsent readyEmissions_ batch (fUnsent) emits AFTER kRouteRemoved and is
    // dropped by tombstone WHILE r2 (fInFlight) is STILL held pending!
    ASSERT_TRUE(sink->WaitForDroppedStaleCount(1, std::chrono::seconds(5)));
    const auto unsentExpireDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!weakUnsent.expired() && std::chrono::steady_clock::now() < unsentExpireDeadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(weakUnsent.expired());
    EXPECT_FALSE(weakInFlight.expired());

    Summary unsentSummary;
    ASSERT_TRUE(ReadSummary(*pipeline, "hotplugInfer.unsentBatches", unsentSummary));
    EXPECT_GE(unsentSummary.max, 1.0);

    // Now release r2 (fInFlight) -> completes, emits after kRouteRemoved, and is also tombstone-dropped.
    runner2->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForDroppedStaleCount(2, std::chrono::seconds(5)));

    const auto inFlightExpireDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!weakInFlight.expired() && std::chrono::steady_clock::now() < inFlightExpireDeadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(weakUnsent.expired());
    EXPECT_TRUE(weakInFlight.expired());
    EXPECT_EQ(2u, sink->DroppedStaleByTombstone());
    EXPECT_GE(ReadCounter(*pipeline, "hotplugInfer.routeControlsForwardedTotal"), 2u);

    // Confirm ZERO route-7 frames were accepted by the sink.
    const auto acceptedBatches = sink->SnapshotBatches();
    for (std::size_t b = 0; b < acceptedBatches.size(); ++b) {
        for (std::size_t i = 0; i < acceptedBatches[b].size(); ++i) {
            EXPECT_NE(7u, acceptedBatches[b][i].routeId);
        }
    }

    // Verify backlog gauges observed non-zero peaks during execution and return to 0 after DeInit.
    Summary runningSummary;
    Summary bufferedSummary;
    Summary waitingRoiSummary;
    ASSERT_TRUE(ReadSummary(*pipeline, "hotplugInfer.runningBatches", runningSummary));
    ASSERT_TRUE(ReadSummary(*pipeline, "hotplugInfer.bufferedFrames", bufferedSummary));
    ASSERT_TRUE(ReadSummary(*pipeline, "hotplugInfer.waitingRoiBatches", waitingRoiSummary));
    EXPECT_GE(runningSummary.max, 3.0);
    EXPECT_GE(bufferedSummary.max, 2.0);
    EXPECT_GE(unsentSummary.max, 1.0);
    EXPECT_DOUBLE_EQ(0.0, waitingRoiSummary.last);

    const std::shared_ptr<PipelineContext> ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    ASSERT_TRUE(ctx->GetMetrics().GetSummary("hotplugInfer.runningBatches", runningSummary));
    ASSERT_TRUE(ctx->GetMetrics().GetSummary("hotplugInfer.unsentBatches", unsentSummary));
    ASSERT_TRUE(ctx->GetMetrics().GetSummary("hotplugInfer.bufferedFrames", bufferedSummary));
    ASSERT_TRUE(ctx->GetMetrics().GetSummary("hotplugInfer.waitingRoiBatches", waitingRoiSummary));
    EXPECT_DOUBLE_EQ(0.0, runningSummary.last);
    EXPECT_DOUBLE_EQ(0.0, unsentSummary.last);
    EXPECT_DOUBLE_EQ(0.0, bufferedSummary.last);
    EXPECT_DOUBLE_EQ(0.0, waitingRoiSummary.last);
}

TEST(GpuInferModuleTest, RemoveAndImmediateReAddSameRouteNeverCrossTalks) {
    auto src = std::make_shared<PassiveSource>("src");
    auto module = std::make_shared<GpuInferModule>("readdInfer");
    auto sink = std::make_shared<ResultCaptureSink>("sink");
    sink->EnableTombstoneFiltering(true);
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuRouteControlSignal add1{GpuRouteControlKind::kRouteAdded, 3, 1, 1};
    GpuRouteControlSignal rem1{GpuRouteControlKind::kRouteRemoved, 3, 1, 2};
    GpuRouteControlSignal add2{GpuRouteControlKind::kRouteAdded, 3, 2, 3};

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(add1)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(rem1)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(add2)));

    // Stale frame from epoch 1 must be dropped at module entry; epoch 2 frame must pass.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(3, 500, 1))));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(3, 501, 2))));

    ASSERT_TRUE(sink->WaitForBatchCount(1, std::chrono::seconds(5)));
    const auto batches = sink->SnapshotBatches();
    ASSERT_EQ(1u, batches.size());
    ASSERT_EQ(1u, batches[0].size());
    EXPECT_EQ(3u, batches[0][0].routeId);
    EXPECT_EQ(2u, batches[0][0].stamp.key.routeEpoch);
    EXPECT_EQ(501u, batches[0][0].stamp.key.frameIndex);
    EXPECT_GE(ReadCounter(*pipeline, "readdInfer.framesDroppedStaleTotal"), 1u);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferModuleTest, DeInitWaitsForHeldGpuJobAndReleasesAllFrameRefs) {
    auto module = std::make_shared<GpuInferModule>("infer");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(MakeBaseConfig()));
    ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

    std::shared_ptr<GpuEvent> ev = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    ASSERT_NE(nullptr, ev);
    ev->SetTestStatusOverride(true, GpuEventStatus::kPending);

    std::weak_ptr<const FrameRecord> weakRef;
    {
        GpuFrame frame = MakeFrame(0, 9);
        weakRef = frame.frameRef;
        Message msg = MakeMessage(std::move(frame));
        ASSERT_NO_THROW(module->Process(msg));
    }
    EXPECT_FALSE(weakRef.expired());
    EXPECT_EQ(1u, GpuInferTestProbe::GetRuntimeCounts(*module).activeRuntimes);
    EXPECT_EQ(1u, GpuInferTestProbe::GetRuntimeCounts(*module).activeRunners);

    ev->SetTestStatusOverride(false);
    ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());

    const GpuInferTestProbe::RuntimeCounts after = GpuInferTestProbe::GetRuntimeCounts(*module);
    EXPECT_EQ(0u, after.activeRuntimes);
    EXPECT_EQ(0u, after.activeRunners);
    EXPECT_EQ(0u, after.retiringRuntimes);
    EXPECT_EQ(0u, after.retiringRunners);
    EXPECT_TRUE(weakRef.expired());
}

class SyntheticDetContextBackend : public IInferContextBackend {
public:
    InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                           std::vector<GpuTensor>& outputs,
                           GpuStream& stream,
                           GpuMemoryPool& pool,
                           const std::shared_ptr<GpuEvent>& completionEvent,
                           std::string* error) override {
        if (inputs.size() != 1u || inputs[0].shape.empty() || inputs[0].shape[0] <= 0) {
            if (error != nullptr) {
                *error = "invalid synthetic det input";
            }
            return InferStatus::kInvalidInput;
        }
        const std::int64_t batch = inputs[0].shape[0];
        const float kSampleRows[4 * 6] = {
            0.0f,  0.0f,  10.0f, 10.0f, 0.90f, 0.0f,  // kept (class 0)
            1.0f,  1.0f,  10.0f, 10.0f, 0.80f, 0.0f,  // suppressed by class 0 NMS
            1.0f,  1.0f,  10.0f, 10.0f, 0.70f, 1.0f,  // kept (class 1)
            20.0f, 20.0f, 30.0f, 30.0f, 0.10f, 0.0f,  // filtered by threshold
        };
        std::vector<float> host(static_cast<std::size_t>(batch) * 24u);
        for (std::int64_t b = 0; b < batch; ++b) {
            for (std::size_t k = 0; k < 24u; ++k) {
                host[static_cast<std::size_t>(b) * 24u + k] = kSampleRows[k];
            }
        }
        const std::size_t bytes = host.size() * sizeof(float);
        auto outBuf = pool.Acquire(bytes, MemoryType::kDevice);
        if (!outBuf || !outBuf->CopyFromHost(host.data(), bytes, &stream)) {
            return InferStatus::kExecutionError;
        }
        if (completionEvent) {
            outBuf->AttachCompletionEvent(completionEvent);
        }
        GpuTensor out;
        out.name = "dets";
        out.shape = {batch, 4, 6};
        out.dtype = DataType::kFloat32;
        out.buffer = std::move(outBuf);
        outputs.clear();
        outputs.push_back(std::move(out));
        return InferStatus::kOk;
    }
};

class SyntheticDetModelBackend : public IModelBackend {
public:
    std::string BackendName() const override { return "test_synthetic_det"; }
    ErrorCode LoadModel(const ModelEngineConfig& cfg, std::string* /*error*/) override {
        m_deviceId = cfg.deviceId;
        m_maxBatch = cfg.maxBatchSize > 0 ? cfg.maxBatchSize : 1;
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
        spec.shape = {-1, 3, 4, 4};
        spec.isInput = true;
        return {spec};
    }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override {
        TensorBindingSpec spec;
        spec.name = "dets";
        spec.dtype = DataType::kFloat32;
        spec.shape = {-1, 4, 6};
        spec.isInput = false;
        return {spec};
    }
    std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& /*stream*/, std::string* /*error*/) override {
        return std::unique_ptr<IInferContextBackend>(new SyntheticDetContextBackend());
    }

private:
    int m_deviceId = 0;
    int m_maxBatch = 1;
    bool m_loaded = false;
};

struct ScopedInferTestBackend {
    std::string name;
    ScopedInferTestBackend(std::string n, ModelBackendFactory::CreatorFunc fn) : name(std::move(n)) {
        ModelBackendFactory::GetInstance().Register(name, std::move(fn));
    }
    ~ScopedInferTestBackend() { ModelBackendFactory::GetInstance().Unregister(name); }
};

TEST(GpuInferModuleTest, BackpressureDropAndStopReclaimAllPooledBuffers) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuMemoryPool pool(0);
    auto src = std::make_shared<PassiveSource>("src");
    auto infer = std::make_shared<GpuInferModule>("infer_bp");
    Config cfg = MakeBaseConfig();
    cfg.Add("maxBatchSize", 2);
    cfg.Add("overflowPolicy", std::string("dropOldest"));
    cfg.Add("maxBufferedFramesPerRoute", 2);
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
    auto sink = std::make_shared<ResultCaptureSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(2);  // tiny edge capacity to exercise DropOldest
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kDropOldest);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    for (int i = 0; i < 20; ++i) {
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(i + 1);
        frame.streamId = 0u;
        frame.stamp.key = {0u, 1u, frame.frameId, 0u};
        frame.width = 4;
        frame.height = 4;
        frame.pitch = 12;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = pool.Acquire(4u * 4u * 3u, MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        (void)pipeline->Push("src", MakeMessage(std::move(frame)));
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    sink->ReleaseStoredFrameRefs();

    const GpuMemoryPoolStats stats = pool.GetStats();
    EXPECT_EQ(0u, stats.inUseBuffers);
    EXPECT_EQ(0u, stats.inUseBytes);
    EXPECT_GT(stats.allocationsTotal, 0u);
    EXPECT_EQ(stats.allocationsTotal + stats.hitsTotal, stats.recycledTotal + stats.freedTotal);
}

TEST(GpuInferModuleTest, BatchedInferPipelineWithMockBackendAndDeInitReportsDroppedBufferedItems) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // Part A: 5 frames with maxBatchSize=3, maxBatchWaitMs=40 -> 2 batches (3 + 2).
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto infer = std::make_shared<GpuInferModule>("infer_mock_batch");
        Config cfg = MakeBaseConfig();
        cfg.Add("maxBatchSize", 3);
        cfg.Add("maxBufferedFramesPerRoute", 0);
        cfg.Add("maxBatchWaitMs", 40);
        ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
        auto sink = std::make_shared<ResultCaptureSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());
        auto ctx = pipeline->GetContext();
        ASSERT_NE(nullptr, ctx);

        for (std::uint64_t i = 1; i <= 5; ++i) {
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0u, i))));
        }
        ASSERT_TRUE(sink->WaitForBatchCount(2u, std::chrono::seconds(5)));
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        const std::vector<FrameResultBatch> batches = sink->SnapshotBatches();
        ASSERT_EQ(2u, batches.size());
        EXPECT_EQ(3u, batches[0].size());
        EXPECT_EQ(2u, batches[1].size());
        CounterSnapshot framesOut;
        CounterSnapshot batchesOut;
        ASSERT_TRUE(ctx->GetMetrics().GetCounter("infer_mock_batch.framesOutTotal", framesOut));
        ASSERT_TRUE(ctx->GetMetrics().GetCounter("infer_mock_batch.batchesOutTotal", batchesOut));
        EXPECT_EQ(5u, framesOut.total);
        EXPECT_EQ(2u, batchesOut.total);
    }

    // Part B: 1 buffered frame with maxBatchSize=3 and long wait -> DeInit reports framesDroppedStopTotal.
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto infer = std::make_shared<GpuInferModule>("infer_drop_stop");
        Config cfg = MakeBaseConfig();
        cfg.Add("maxBatchSize", 3);
        cfg.Add("maxBufferedFramesPerRoute", 0);
        cfg.Add("maxBatchWaitMs", 10000);
        ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
        auto sink = std::make_shared<ResultCaptureSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());
        auto ctx = pipeline->GetContext();
        ASSERT_NE(nullptr, ctx);

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0u, 1u))));
        const auto waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < waitDeadline &&
               ReadCounter(*pipeline, "infer_drop_stop.framesInTotal") < 1u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_GE(ReadCounter(*pipeline, "infer_drop_stop.framesInTotal"), 1u);

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
        CounterSnapshot droppedStop;
        ASSERT_TRUE(ctx->GetMetrics().GetCounter("infer_drop_stop.framesDroppedStopTotal", droppedStop));
        EXPECT_EQ(1u, droppedStop.total);
        EXPECT_TRUE(sink->SnapshotBatches().empty());
    }
}

TEST(GpuInferModuleTest, FullVisionPipelinePreprocessBatchInferPostprocess) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ScopedInferTestBackend reg("test_synthetic_det",
                               []() { return std::unique_ptr<IModelBackend>(new SyntheticDetModelBackend()); });

    Config cfg;
    cfg.Add("backend", std::string("test_synthetic_det"));
    cfg.Add("maxBatchSize", 2);
    cfg.Add("maxBatchWaitMs", 5);
    cfg.Add("preprocessor", std::string("resize_norm"));
    cfg.Add("preprocess.targetWidth", 4);
    cfg.Add("preprocess.targetHeight", 4);
    cfg.Add("postprocessor", std::string("xyxy6_det"));
    cfg.Add("postprocess.scoreThreshold", 0.5f);
    cfg.Add("postprocess.nmsIouThreshold", 0.45f);
    cfg.Add("postprocess.maxDetections", 10);

    auto src = std::make_shared<PassiveSource>("src");
    auto infer = std::make_shared<GpuInferModule>("vision_infer");
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
    auto sink = std::make_shared<ResultCaptureSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuMemoryPool pool(0);
    for (int f = 1; f <= 2; ++f) {
        std::vector<std::uint8_t> rgb(4u * 4u * 3u, 128u);
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(f);
        frame.streamId = 0u;
        frame.stamp.key = {0u, 1u, static_cast<std::uint64_t>(f), 0u};
        frame.width = 4;
        frame.height = 4;
        frame.pitch = 12;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = pool.Acquire(rgb.size(), MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        ASSERT_TRUE(frame.buffer->CopyFromHost(rgb.data(), rgb.size()));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    }

    ASSERT_TRUE(sink->WaitForBatchCount(1u, std::chrono::seconds(5)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    {
        const std::vector<FrameResultBatch> batches = sink->SnapshotBatches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(2u, batches[0].size());
        for (std::size_t i = 0; i < 2u; ++i) {
            EXPECT_EQ(static_cast<std::uint64_t>(i + 1u), batches[0][i].stamp.key.frameIndex);
            ASSERT_EQ(2u, batches[0][i].objects.size());
            EXPECT_EQ(0, batches[0][i].objects[0].classId);
            EXPECT_FLOAT_EQ(0.90f, batches[0][i].objects[0].score);
            EXPECT_EQ(1, batches[0][i].objects[1].classId);
            EXPECT_FLOAT_EQ(0.70f, batches[0][i].objects[1].score);
        }
    }

    sink->ReleaseStoredFrameRefs();
    EXPECT_EQ(0u, pool.GetStats().inUseBuffers);
}

TEST(GpuInferModuleTest, NonConsecutiveFrameIndexAndRouteIdsPreservedAcrossSingleAndMultiRoute) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::vector<std::uint64_t> kFrameIndices = {0ull, 5ull, 100ull};

    // Case A: Single-route non-consecutive frame indices {0, 5, 100}.
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto infer = std::make_shared<GpuInferModule>("infer_sr_nonconsec");
        Config cfg = MakeBaseConfig();
        cfg.Add("maxBatchSize", 3);
        cfg.Add("maxBufferedFramesPerRoute", 0);
        cfg.Add("maxBatchWaitMs", 50);
        ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
        auto sink = std::make_shared<ResultCaptureSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        for (std::size_t i = 0; i < kFrameIndices.size(); ++i) {
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0u, kFrameIndices[i]))));
        }

        ASSERT_TRUE(sink->WaitForBatchCount(1u, std::chrono::seconds(5)));
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        const std::vector<FrameResultBatch> batches = sink->SnapshotBatches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(3u, batches[0].size());
        for (std::size_t i = 0; i < kFrameIndices.size(); ++i) {
            EXPECT_EQ(0u, batches[0][i].routeId);
            EXPECT_EQ(kFrameIndices[i], batches[0][i].stamp.key.frameIndex);
        }
    }

    // Case B: Multi-route packed batch restores per-slot routeId and non-consecutive frameIndex.
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto infer = std::make_shared<GpuInferModule>("infer_mr_nonconsec");
        Config cfg = MakeBaseConfig();
        cfg.Add("maxBatchSize", 3);
        cfg.Add("maxBufferedFramesPerRoute", 0);
        cfg.Add("maxBatchWaitMs", 50);
        ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
        auto sink = std::make_shared<ResultCaptureSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        const std::uint32_t sendOrder[3] = {2u, 0u, 1u};
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t r = sendOrder[k];
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(r, kFrameIndices[r]))));
        }

        ASSERT_TRUE(sink->WaitForBatchCount(1u, std::chrono::seconds(5)));
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        const std::vector<FrameResultBatch> batches = sink->SnapshotBatches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(3u, batches[0].size());
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t expectedRoute = sendOrder[k];
            EXPECT_EQ(expectedRoute, batches[0][static_cast<std::size_t>(k)].routeId);
            EXPECT_EQ(expectedRoute, batches[0][static_cast<std::size_t>(k)].stamp.key.sourceId);
            EXPECT_EQ(kFrameIndices[expectedRoute], batches[0][static_cast<std::size_t>(k)].stamp.key.frameIndex);
        }
    }
}

TEST(GpuInferModuleTest, SingleRouteIdleTimeoutEmitsTailBatchAndStopIsPrompt) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // Part A: 1 frame with maxBatchSize=4, maxBatchWaitMs=60 auto-emits tail batch on idle timeout.
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto infer = std::make_shared<GpuInferModule>("infer_idle_tail");
        Config cfg = MakeBaseConfig();
        cfg.Add("maxBatchSize", 4);
        cfg.Add("maxBufferedFramesPerRoute", 0);
        cfg.Add("maxBatchWaitMs", 60);
        ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
        auto sink = std::make_shared<ResultCaptureSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        const auto pushTime = std::chrono::steady_clock::now();
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0u, 11u))));

        ASSERT_TRUE(sink->WaitForBatchCount(1u, std::chrono::milliseconds(1500)));
        const auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - pushTime).count();

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        const std::vector<FrameResultBatch> batches = sink->SnapshotBatches();
        ASSERT_EQ(1u, batches.size());
        ASSERT_EQ(1u, batches[0].size());
        EXPECT_EQ(11u, batches[0][0].stamp.key.frameIndex);
        EXPECT_GE(elapsedMs, 35);
        EXPECT_LT(elapsedMs, 1000);
    }

    // Part B: 10s maxBatchWaitMs interrupted promptly by Pipeline::Stop() (< 200ms).
    {
        auto src = std::make_shared<PassiveSource>("src");
        auto infer = std::make_shared<GpuInferModule>("infer_prompt_stop");
        Config cfg = MakeBaseConfig();
        cfg.Add("maxBatchSize", 4);
        cfg.Add("maxBufferedFramesPerRoute", 0);
        cfg.Add("maxBatchWaitMs", 10000);
        cfg.Add("idleWakeMs", 50);
        ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
        auto sink = std::make_shared<ResultCaptureSink>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());
        auto ctx = pipeline->GetContext();
        ASSERT_NE(nullptr, ctx);

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(MakeFrame(0u, 99u))));
        const auto waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < waitDeadline &&
               ReadCounter(*pipeline, "infer_prompt_stop.framesInTotal") < 1u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        const auto stopStart = std::chrono::steady_clock::now();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        const auto stopMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - stopStart).count();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        EXPECT_LT(stopMs, 200) << "Pipeline::Stop() stalled for " << stopMs << " ms";
        EXPECT_TRUE(sink->SnapshotBatches().empty());
        CounterSnapshot droppedStop;
        ASSERT_TRUE(ctx->GetMetrics().GetCounter("infer_prompt_stop.framesDroppedStopTotal", droppedStop));
        EXPECT_EQ(1u, droppedStop.total);
    }
}

}  // namespace

#include <nexusflow/Config.hpp>
#include <nexusflow/Logging.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>
#include <nexusflow_gpu/ops/CascadeTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

struct CascadeSinkTestUnknownPayload {
    int value = 0;
};

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message&) override {}
};

class ResultCapture {
public:
    void Add(const StructuredFrameResult& result) {
        std::lock_guard<std::mutex> lock(m_mutex);
        results.push_back(result);
        m_cv.notify_all();
    }

    bool WaitFor(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return results.size() >= count; });
    }

    std::vector<StructuredFrameResult> Snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return results;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<StructuredFrameResult> results;
};

class WarningCapture : public log::LogSink {
public:
    void Write(const log::LogRecord& record) override {
        if (record.level < log::Level::WARN) {
            return;
        }
        std::lock_guard<std::mutex> lock(m_mutex);
        messages.push_back(record.message);
    }

    bool Contains(const std::string& text) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (std::size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].find(text) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

private:
    mutable std::mutex m_mutex;
    std::vector<std::string> messages;
};

FrameStamp MakeStamp(std::uint32_t route, std::uint64_t frame) {
    FrameStamp stamp;
    stamp.key.sourceId = route;
    stamp.key.epoch = 1u;
    stamp.key.routeEpoch = 1u;
    stamp.key.frameIndex = frame;
    stamp.ptsUs = static_cast<std::int64_t>(frame * 1000u);
    return stamp;
}

FrameRef MakeHostFrame(const FrameStamp& stamp, int width, int height) {
    const std::size_t bytes = static_cast<std::size_t>(width) * 3u * static_cast<std::size_t>(height);
    auto storage = std::make_shared<std::vector<std::uint8_t> >(bytes, 0x40u);
    auto buffer = GpuBuffer::WrapExternal(storage->data(), bytes, 0, MemoryType::kPinnedHost,
                                          [storage](void*) {});
    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    record->buffer = std::move(buffer);
    record->width = width;
    record->height = height;
    record->pitch = width * 3;
    record->format = PixelFormat::kBGR8;
    return record;
}

DetectionAttr MakeAttr(const FrameStamp& stamp, std::uint32_t streamId, std::uint32_t cameraId,
                       FrameRef ref) {
    DetectionAttr attr;
    attr.frameId = stamp.key.frameIndex;
    attr.cameraId = cameraId;
    attr.streamId = streamId;
    attr.stamp = stamp;
    attr.frameRef = std::move(ref);
    attr.primaryModelVersion = "detector-test";
    attr.hasPrimary = true;
    attr.primary.box.x1 = 100.0f;
    attr.primary.box.y1 = 200.0f;
    attr.primary.box.x2 = 400.0f;
    attr.primary.box.y2 = 600.0f;
    attr.primary.classId = 2;
    attr.primary.score = 0.875f;
    attr.hasSecondary = true;
    attr.kind = DetectionAttrKind::kClassification;
    attr.classId = 11;
    attr.score = 0.625f;
    attr.classScores.push_back(0.1f);
    attr.classScores.push_back(0.625f);
    attr.secondaryModelVersion = "classifier-test";
    attr.transform.srcWidth = 1920;
    attr.transform.srcHeight = 1080;
    attr.transform.dstWidth = 640;
    attr.transform.dstHeight = 640;
    attr.transform.scaleX = 3.0f;
    attr.transform.scaleY = 1.6875f;
    attr.transform.offsetX = 100.0f;
    attr.transform.offsetY = 200.0f;
    return attr;
}

DetectionAttrBatch MakeBatch(DetectionAttr attr) {
    DetectionAttrBatch batch;
    batch.push_back(std::move(attr));
    return batch;
}

struct SinkHarness {
    std::shared_ptr<Pipeline> pipeline;
    std::shared_ptr<GpuStructuredOutputModule> sink;
    std::shared_ptr<ResultCapture> capture;
    std::shared_ptr<Module> sourceModule;

    bool Start(const std::string& name, int routeCount,
               const std::string& jsonlPath = std::string()) {
        RegisterBuiltinGpuModules();
        capture = std::make_shared<ResultCapture>();
        Config cfg;
        cfg.Add("routeCount", routeCount);
        cfg.Add("modelWidth", 640);
        cfg.Add("modelHeight", 640);
        if (!jsonlPath.empty()) {
            cfg.Add("metaJsonlPath", jsonlPath);
        }
        auto module = ModuleFactory::GetInstance().CreateModule(
            "GpuStructuredOutputModule", name, cfg);
        sink = std::dynamic_pointer_cast<GpuStructuredOutputModule>(module);
        if (!sink) {
            return false;
        }
        sink->SetCallback([capture = capture](const StructuredFrameResult& result) {
            capture->Add(result);
        });
        sourceModule = std::make_shared<PassiveSource>(name + "_source");
        PipelineBuilder builder;
        builder.AddModules(sourceModule, module).Connect(sourceModule, module);
        pipeline = builder.Build(32);
        if (!pipeline) {
            return false;
        }
        if (pipeline->Init() != ErrorCode::SUCCESS || pipeline->Start() != ErrorCode::SUCCESS) {
            return false;
        }
        return true;
    }

    ~SinkHarness() {
        if (pipeline) {
            pipeline->Stop();
            pipeline->DeInit();
        }
    }
};

TEST(GpuCascadeSinkTest, FinalAttrsDispatchPreservesSourceCoordinatesAndSecondary) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    SinkHarness h;
    ASSERT_TRUE(h.Start("cascade_geometry", 4));
    const FrameStamp stamp = MakeStamp(2, 77);
    DetectionAttr attr = MakeAttr(stamp, 2, 4, MakeHostFrame(stamp, 1920, 1080));
    ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_geometry_source", MakeMessage(MakeBatch(std::move(attr)))));
    ASSERT_TRUE(h.capture->WaitFor(1, std::chrono::seconds(2)));
    const auto results = h.capture->Snapshot();
    ASSERT_EQ(1u, results.size());
    const StructuredFrameResult& r = results[0];
    EXPECT_TRUE(r.cascade);
    EXPECT_EQ(2u, r.routeId);
    EXPECT_EQ(2u, r.streamId);
    EXPECT_EQ(4u, r.cameraId);
    ASSERT_EQ(1u, r.detections.size());
    EXPECT_FLOAT_EQ(100.0f, r.detections[0].box.x1);
    EXPECT_FLOAT_EQ(200.0f, r.detections[0].box.y1);
    EXPECT_FLOAT_EQ(400.0f, r.detections[0].box.x2);
    EXPECT_FLOAT_EQ(600.0f, r.detections[0].box.y2);
    std::vector<DetectionAttr> primaries;
    for (std::size_t i = 0; i < r.detectionAttrs.size(); ++i) {
        if (r.detectionAttrs[i].hasPrimary) {
            primaries.push_back(r.detectionAttrs[i]);
        }
    }
    ASSERT_EQ(1u, primaries.size());
    EXPECT_EQ(DetectionAttrKind::kClassification, primaries[0].kind);
    EXPECT_EQ(11, primaries[0].classId);
    EXPECT_FLOAT_EQ(0.625f, primaries[0].score);
    EXPECT_FLOAT_EQ(100.0f, primaries[0].transform.offsetX);
    EXPECT_FLOAT_EQ(3.0f, primaries[0].transform.scaleX);
}

TEST(GpuCascadeSinkTest, CameraIdIsRouteWhenStreamIdIsZero) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    SinkHarness h;
    ASSERT_TRUE(h.Start("cascade_camera", 8));
    const FrameStamp stamp = MakeStamp(6, 1);
    DetectionAttr attr = MakeAttr(stamp, 0, 6, MakeHostFrame(stamp, 64, 48));
    ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_camera_source", MakeMessage(MakeBatch(std::move(attr)))));
    ASSERT_TRUE(h.capture->WaitFor(1, std::chrono::seconds(2)));
    const auto results = h.capture->Snapshot();
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(6u, results[0].routeId);
    EXPECT_EQ(0u, results[0].streamId);
    EXPECT_EQ(6u, results[0].cameraId);
}

TEST(GpuCascadeSinkTest, PrimaryRemainsWhenSecondarySkippedAndZeroPrimaryMarkerEmits) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    SinkHarness h;
    ASSERT_TRUE(h.Start("cascade_zero_roi", 2));
    FrameStamp stamp = MakeStamp(1, 10);
    DetectionAttr attr = MakeAttr(stamp, 1, 2, MakeHostFrame(stamp, 64, 48));
    attr.hasSecondary = false;
    attr.kind = DetectionAttrKind::kNone;
    ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_zero_roi_source", MakeMessage(MakeBatch(std::move(attr)))));

    stamp = MakeStamp(1, 11);
    DetectionAttr marker;
    marker.frameId = stamp.key.frameIndex;
    marker.streamId = 1;
    marker.cameraId = 2;
    marker.stamp = stamp;
    marker.frameRef = MakeHostFrame(stamp, 64, 48);
    marker.hasPrimary = false;
    marker.hasSecondary = false;
    ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_zero_roi_source", MakeMessage(MakeBatch(std::move(marker)))));
    ASSERT_TRUE(h.capture->WaitFor(2, std::chrono::seconds(2)));
    const auto results = h.capture->Snapshot();
    ASSERT_EQ(2u, results.size());
    EXPECT_TRUE(results[0].cascade);
    EXPECT_EQ(1u, results[0].detections.size());
    EXPECT_EQ("detector-test", results[0].detectionAttrs[0].primaryModelVersion);
    EXPECT_FALSE(results[0].detectionAttrs[0].hasSecondary);
    EXPECT_TRUE(results[1].cascade);
    EXPECT_TRUE(results[1].detections.empty());
    ASSERT_EQ(1u, results[1].detectionAttrs.size());
    EXPECT_FALSE(results[1].detectionAttrs[0].hasPrimary);
}

TEST(GpuCascadeSinkTest, MissingFrameRefDropsAndWarns) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    const auto oldSink = log::GetSink();
    auto warnings = std::make_shared<WarningCapture>();
    log::SetSink(warnings);
    {
        SinkHarness h;
        ASSERT_TRUE(h.Start("cascade_missing_ref", 2));
        FrameStamp missingStamp = MakeStamp(1, 20);
        DetectionAttr missing = MakeAttr(missingStamp, 1, 2, FrameRef());
        ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_missing_ref_source", MakeMessage(MakeBatch(std::move(missing)))));

        FrameStamp goodStamp = MakeStamp(1, 21);
        DetectionAttr good = MakeAttr(goodStamp, 1, 2, MakeHostFrame(goodStamp, 64, 48));
        ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_missing_ref_source", MakeMessage(MakeBatch(std::move(good)))));
        ASSERT_TRUE(h.capture->WaitFor(1, std::chrono::seconds(2)));
        const auto results = h.capture->Snapshot();
        ASSERT_EQ(1u, results.size());
        EXPECT_EQ(21u, results[0].frameId);
        EXPECT_TRUE(warnings->Contains("missing or invalid FrameRef"));
    }
    log::SetSink(oldSink);
}

TEST(GpuCascadeSinkTest, InternalAndUnknownPayloadsWarnAndNeverReachOutput) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    const auto oldSink = log::GetSink();
    auto warnings = std::make_shared<WarningCapture>();
    log::SetSink(warnings);
    {
        SinkHarness h;
        ASSERT_TRUE(h.Start("cascade_raw_dispatch", 2));
        DetectBatchResult raw;
        raw.push_back(DetectResult());
        ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_raw_dispatch_source", MakeMessage(std::move(raw))));
        CascadeSinkTestUnknownPayload unknown;
        ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_raw_dispatch_source", MakeMessage(std::move(unknown))));

        FrameStamp stamp = MakeStamp(1, 30);
        DetectionAttr good = MakeAttr(stamp, 1, 2, MakeHostFrame(stamp, 64, 48));
        ASSERT_EQ(PushResult::kOk, h.pipeline->Push("cascade_raw_dispatch_source", MakeMessage(MakeBatch(std::move(good)))));
        ASSERT_TRUE(h.capture->WaitFor(1, std::chrono::seconds(2)));
        const auto results = h.capture->Snapshot();
        ASSERT_EQ(1u, results.size());
        EXPECT_EQ(30u, results.front().frameId);
        EXPECT_TRUE(warnings->Contains("internal DetectBatchResult"));
        EXPECT_TRUE(warnings->Contains("expected DetectionBatch"));
    }
    log::SetSink(oldSink);
}

TEST(GpuCascadeSinkTest, SameTypeSinkInstancesAreIndependentPerPipeline) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    SinkHarness first;
    SinkHarness second;
    ASSERT_TRUE(first.Start("cascade_sink_a", 2));
    ASSERT_TRUE(second.Start("cascade_sink_b", 2));
    FrameStamp stampA = MakeStamp(1, 40);
    DetectionAttr attrA = MakeAttr(stampA, 1, 2, MakeHostFrame(stampA, 64, 48));
    ASSERT_EQ(PushResult::kOk, first.pipeline->Push("cascade_sink_a_source", MakeMessage(MakeBatch(std::move(attrA)))));
    ASSERT_TRUE(first.capture->WaitFor(1, std::chrono::seconds(2)));
    EXPECT_FALSE(second.capture->WaitFor(1, std::chrono::milliseconds(150)));
    EXPECT_EQ(1u, first.capture->Snapshot().size());
    EXPECT_TRUE(second.capture->Snapshot().empty());

    FrameStamp stampB = MakeStamp(1, 41);
    DetectionAttr attrB = MakeAttr(stampB, 1, 2, MakeHostFrame(stampB, 64, 48));
    ASSERT_EQ(PushResult::kOk, second.pipeline->Push("cascade_sink_b_source", MakeMessage(MakeBatch(std::move(attrB)))));
    ASSERT_TRUE(second.capture->WaitFor(1, std::chrono::seconds(2)));
    EXPECT_EQ(41u, second.capture->Snapshot().front().frameId);
}

TEST(GpuCascadeSinkTest, CascadeGroupSliceNeverBorrowsAnotherFramesReference) {
    FrameStamp firstStamp = MakeStamp(1, 100);
    FrameStamp secondStamp = MakeStamp(1, 101);
    DetectionAttr first = MakeAttr(firstStamp, 1, 2, MakeHostFrame(firstStamp, 64, 48));
    DetectionAttr second = MakeAttr(secondStamp, 1, 2, MakeHostFrame(secondStamp, 32, 24));
    const FrameRef firstRef = first.frameRef;
    const FrameRef secondRef = second.frameRef;
    DetectionAttrBatch batch;
    batch.push_back(std::move(first));
    batch.push_back(std::move(second));

    EXPECT_EQ(firstRef.get(), FirstValidCascadeFrameRef(batch, 0, 1).get());
    EXPECT_EQ(secondRef.get(), FirstValidCascadeFrameRef(batch, 1, 2).get());
    EXPECT_EQ(nullptr, FirstValidCascadeFrameRef(batch, 2, 2).get());
}

TEST(GpuCascadeSinkTest, CascadeJsonlContainsCompleteAttributes) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    const std::string path =
        ::testing::TempDir() + "nexusflow_gpu_cascade_sink_test.jsonl";
    std::remove(path.c_str());
    {
        SinkHarness h;
        ASSERT_TRUE(h.Start("cascade_jsonl", 2, path));
        FrameStamp stamp = MakeStamp(1, 200);
        DetectionAttr attr = MakeAttr(stamp, 1, 2, MakeHostFrame(stamp, 64, 48));
        PoseDetection pose;
        pose.score = 0.5f;
        Keypoint keypoint;
        keypoint.x = 12.0f;
        keypoint.y = 34.0f;
        keypoint.score = 0.25f;
        pose.keypoints.push_back(keypoint);
        attr.poses.push_back(pose);
        Detection subDetection;
        subDetection.box.x1 = 3.0f;
        subDetection.box.y1 = 4.0f;
        subDetection.box.x2 = 5.0f;
        subDetection.box.y2 = 6.0f;
        subDetection.classId = 7;
        subDetection.score = 0.75f;
        attr.subDetections.push_back(subDetection);

        ASSERT_EQ(PushResult::kOk,
                  h.pipeline->Push("cascade_jsonl_source",
                                   MakeMessage(MakeBatch(std::move(attr)))));
        ASSERT_TRUE(h.capture->WaitFor(1, std::chrono::seconds(2)));
        h.pipeline->Stop();
        h.pipeline->DeInit();
        h.pipeline.reset();
    }
    std::ifstream input(path.c_str(), std::ios::binary);
    ASSERT_TRUE(input.good());
    const std::string json((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
    std::remove(path.c_str());
    EXPECT_NE(std::string::npos, json.find("\"attrs\":["));
    EXPECT_NE(std::string::npos, json.find("\"hasSecondary\":true"));
    EXPECT_NE(std::string::npos, json.find("\"primaryIndex\":0"));
    EXPECT_NE(std::string::npos, json.find("\"primaryVersion\":\"detector-test\""));
    EXPECT_NE(std::string::npos, json.find("\"secondaryVersion\":\"classifier-test\""));
    EXPECT_NE(std::string::npos, json.find("\"classScores\":[0.100000,0.625000]"));
    EXPECT_NE(std::string::npos, json.find("\"poses\":[{\"score\":0.500"));
    EXPECT_NE(std::string::npos, json.find("\"keypoints\":[[12.0,34.0,0.250]]"));
    EXPECT_NE(std::string::npos, json.find("\"subDets\":[{\"cls\":7"));
    EXPECT_NE(std::string::npos, json.find("\"transform\":{"));
    EXPECT_NE(std::string::npos, json.find("\"oy\":200.000"));
}

}  // namespace

#include "core/GpuBuffer.hpp"
#include "core/GpuEvent.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/ModelBackendFactory.hpp"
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

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <limits>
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

class CropSource : public Module {
public:
    explicit CropSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class CropCaptureSink : public Module {
public:
    explicit CropCaptureSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        if (!inputMessage.HasType<FrameResultBatch>()) {
            return;
        }
        const FrameResultBatch* batch = inputMessage.BorrowPtr<FrameResultBatch>();
        if (batch == nullptr) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_batches.push_back(*batch);
        }
        m_cv.notify_all();
    }

    bool WaitForCount(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this, count]() { return m_batches.size() >= count; });
    }

    std::vector<FrameResultBatch> Snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

private:
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_cv;
    std::vector<FrameResultBatch> m_batches;
};

Config MakeCropConfig(const std::string& postprocessor,
                      const std::string& modelVersion,
                      int maxBatchSize = 2,
                      const std::vector<int>& filterClassIds = std::vector<int>(),
                      const std::string& filterModelName = std::string()) {
    Config cfg;
    cfg.Add("backend", std::string("mock"));
    cfg.Add("modelVersion", modelVersion);
    cfg.Add("deviceId", 0);
    cfg.Add("maxBatchSize", maxBatchSize);
    cfg.Add("numContexts", 1);
    cfg.Add("overflowPolicy", std::string("dropOldest"));
    cfg.Add("maxBatchWaitMs", 0);
    cfg.Add("pollIntervalMs", 1);
    cfg.Add("blockWaitTimeoutMs", 500);
    cfg.Add("reloadSwitchTimeoutMs", 200);
    cfg.Add("idleWakeMs", 2);
    cfg.Add("cropFromObjects", true);
    if (!filterClassIds.empty()) {
        cfg.Add("filterClassIds", filterClassIds);
    }
    if (!filterModelName.empty()) {
        cfg.Add("filterModelName", filterModelName);
    }
    cfg.Add("maxPendingCropBatches", 4);
    cfg.Add("preprocessor", std::string("resize_norm"));
    cfg.Add("preprocess.targetWidth", 32);
    cfg.Add("preprocess.targetHeight", 32);
    cfg.Add("preprocess.outputName", std::string("input"));
    cfg.Add("postprocessor", postprocessor);
    cfg.Add("backendOption.mock.input.shape", std::string("-1,3,32,32"));
    if (postprocessor == "classification") {
        cfg.Add("backendOption.mock.output.shape", std::string("-1,3"));
        cfg.Add("backendOption.mock.output.fill", std::string("0.75"));
    } else if (postprocessor == "xyxy6_det") {
        cfg.Add("postprocess.scoreThreshold", 0.0f);
        cfg.Add("postprocess.nmsIouThreshold", 0.45f);
        cfg.Add("postprocess.maxDetections", 2);
        cfg.Add("backendOption.mock.output.shape", std::string("-1,1,6"));
        cfg.Add("backendOption.mock.output.fill", std::string("2.0"));
    }
    return cfg;
}

FrameResult MakeUpstreamFrameResult(
    std::uint32_t routeId, std::uint64_t frameIndex, int width = 128, int height = 128, bool validFrameRef = true) {
    FrameResult fr;
    fr.routeId = routeId;
    fr.stamp.key.sourceId = routeId;
    fr.stamp.key.frameIndex = frameIndex;
    fr.stamp.ptsUs = static_cast<std::int64_t>(frameIndex) * 1000;
    fr.frameWidth = width;
    fr.frameHeight = height;

    if (validFrameRef) {
        const std::size_t bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
        std::shared_ptr<GpuBuffer> buf = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
        if (buf != nullptr) {
            std::vector<std::uint8_t> pixels(bytes, 128);
            buf->CopyFromHost(pixels.data(), pixels.size());
        }
        std::shared_ptr<FrameRecord> rec(new FrameRecord());
        rec->stamp = fr.stamp;
        rec->buffer = buf;
        rec->width = width;
        rec->height = height;
        rec->pitch = width * 3;
        rec->format = PixelFormat::kRGB8;
        fr.frameRef = rec;
    }
    return fr;
}

ObjectInfo
MakeObject(float x1, float y1, float x2, float y2, int classId, const std::string& modelName, float score = 0.9f) {
    ObjectInfo obj;
    obj.box = {x1, y1, x2, y2};
    obj.classId = classId;
    obj.score = score;
    obj.modelName = modelName;
    obj.modelVersion = "up-v1";
    obj.parentIndex = -1;
    return obj;
}

std::uint64_t ReadCounter(const Pipeline& pipeline, const std::string& name) {
    CounterSnapshot snap;
    if (pipeline.GetContext() == nullptr) {
        return 0;
    }
    return pipeline.GetContext()->GetMetrics().GetCounter(name, snap) ? snap.total : 0u;
}

TEST(GpuInferCropTest, ExtractsFilteredCropsSlicesAcrossMaxBatchAndWritesAttrs) {
    // Only crop classId == 0 produced by "PersonDet", slicing 3 ROIs across maxBatchSize=2 (2 chunks).
    Config cfg = MakeCropConfig("classification", "helmet-v1", 2, {0}, "PersonDet");

    auto src = std::make_shared<CropSource>("src");
    auto module = std::make_shared<GpuInferModule>("HelmetCls");
    auto sink = std::make_shared<CropCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    FrameResult fr = MakeUpstreamFrameResult(1, 10);
    fr.objects.push_back(MakeObject(10, 10, 40, 40, 0, "PersonDet"));  // idx 0 -> match
    fr.objects.push_back(MakeObject(20, 20, 50, 50, 2, "PersonDet"));  // idx 1 -> wrong class
    fr.objects.push_back(MakeObject(30, 30, 60, 60, 0, "OtherDet"));   // idx 2 -> wrong modelName
    fr.objects.push_back(MakeObject(40, 40, 80, 80, 0, "PersonDet"));  // idx 3 -> match
    fr.objects.push_back(MakeObject(50, 50, 90, 90, 0, "PersonDet"));  // idx 4 -> match

    FrameResultBatch batch;
    batch.push_back(std::move(fr));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const auto outBatches = sink->Snapshot();
    ASSERT_EQ(1u, outBatches.size());
    ASSERT_EQ(1u, outBatches[0].size());
    const FrameResult& out = outBatches[0][0];
    ASSERT_EQ(5u, out.objects.size());

    // Matched indices (0, 3, 4) receive HelmetCls AttrInfo; unmatched (1, 2) stay untouched.
    ASSERT_EQ(1u, out.objects[0].attrs.size());
    EXPECT_EQ("HelmetCls", out.objects[0].attrs[0].modelName);
    EXPECT_EQ("helmet-v1", out.objects[0].attrs[0].modelVersion);
    EXPECT_TRUE(out.objects[1].attrs.empty());
    EXPECT_TRUE(out.objects[2].attrs.empty());
    ASSERT_EQ(1u, out.objects[3].attrs.size());
    ASSERT_EQ(1u, out.objects[4].attrs.size());

    // 3 ROIs sliced across maxBatchSize=2 -> 2 GPU chunks submitted.
    EXPECT_EQ(3u, ReadCounter(*pipeline, "HelmetCls.cropsExtractedTotal"));
    EXPECT_EQ(2u, ReadCounter(*pipeline, "HelmetCls.batchesSubmittedTotal"));
    EXPECT_EQ(0u, ReadCounter(*pipeline, "HelmetCls.zeroCropFastPassTotal"));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferCropTest, WritesChildObjectsWithStableParentIndex) {
    Config cfg = MakeCropConfig("xyxy6_det", "plate-v1", 2, {2}, "CarDet");

    auto src = std::make_shared<CropSource>("src");
    auto module = std::make_shared<GpuInferModule>("PlateDet");
    auto sink = std::make_shared<CropCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    FrameResult fr = MakeUpstreamFrameResult(0, 20);
    fr.objects.push_back(MakeObject(0, 0, 30, 30, 0, "CarDet"));      // idx 0: person (filtered out)
    fr.objects.push_back(MakeObject(20, 20, 100, 100, 2, "CarDet"));  // idx 1: car (matched)

    FrameResultBatch batch;
    batch.push_back(std::move(fr));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const auto outBatches = sink->Snapshot();
    ASSERT_EQ(1u, outBatches.size());
    ASSERT_EQ(1u, outBatches[0].size());
    const FrameResult& out = outBatches[0][0];
    // Original 2 objects stay at indices 0 and 1; child plate appended at index 2 with parentIndex=1.
    ASSERT_EQ(3u, out.objects.size());
    EXPECT_EQ(-1, out.objects[0].parentIndex);
    EXPECT_EQ(-1, out.objects[1].parentIndex);
    EXPECT_EQ(1, out.objects[2].parentIndex);
    EXPECT_EQ("PlateDet", out.objects[2].modelName);
    EXPECT_EQ("plate-v1", out.objects[2].modelVersion);

    // Mock fill=2.0 on ROI [20, 20, 100, 100] (80x80) resized to 32x32 -> scale=2.5,
    // so dst x=2 -> src x = 20 + 2*2.5 = 25.0.
    EXPECT_FLOAT_EQ(25.0f, out.objects[2].box.x1);
    EXPECT_FLOAT_EQ(25.0f, out.objects[2].box.y1);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferCropTest, ZeroDetectionFastPathSkipsGpuAndPreservesUpstreamBatch) {
    Config cfg = MakeCropConfig("classification", "attr-v1", 2, {5});

    auto src = std::make_shared<CropSource>("src");
    auto module = std::make_shared<GpuInferModule>("ZeroFast");
    auto sink = std::make_shared<CropCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Batch 1: 0 objects at all.
    FrameResult fr1 = MakeUpstreamFrameResult(2, 30);
    const GpuBuffer* buf1 = fr1.frameRef->buffer.get();
    FrameResultBatch b1;
    b1.push_back(std::move(fr1));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b1))));

    // Batch 2: 1 object, but classId=1 does not match filterClassIds={5}.
    FrameResult fr2 = MakeUpstreamFrameResult(2, 31);
    fr2.objects.push_back(MakeObject(10, 10, 50, 50, 1, "Det"));
    FrameResultBatch b2;
    b2.push_back(std::move(fr2));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b2))));

    ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
    const auto outBatches = sink->Snapshot();
    ASSERT_EQ(2u, outBatches.size());
    EXPECT_EQ(30u, outBatches[0][0].stamp.key.frameIndex);
    EXPECT_EQ(buf1, outBatches[0][0].frameRef->buffer.get());
    EXPECT_TRUE(outBatches[0][0].objects.empty());

    EXPECT_EQ(31u, outBatches[1][0].stamp.key.frameIndex);
    ASSERT_EQ(1u, outBatches[1][0].objects.size());
    EXPECT_TRUE(outBatches[1][0].objects[0].attrs.empty());

    // Zero GPU batches submitted; both batches took the 0-ROI fast path!
    EXPECT_EQ(0u, ReadCounter(*pipeline, "ZeroFast.batchesSubmittedTotal"));
    EXPECT_EQ(2u, ReadCounter(*pipeline, "ZeroFast.zeroCropFastPassTotal"));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferCropTest, MultiLevelThreeStageCropChainingCarToPlateToOcr) {
    // Lightweight deterministic backend that outputs one fixed xyxy6 box per sample.
    class FixedBoxBackend : public IModelBackend {
    public:
        class Context : public IInferContextBackend {
        public:
            Context(int deviceId, std::vector<float> box) : m_deviceId(deviceId), m_box(std::move(box)) {}

            InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                                   std::vector<GpuTensor>& outputs,
                                   GpuStream& stream,
                                   GpuMemoryPool& pool,
                                   const std::shared_ptr<GpuEvent>& completionEvent,
                                   std::string* error) override {
                if (inputs.empty() || inputs[0].shape.empty() || inputs[0].shape[0] <= 0) {
                    if (error != nullptr) {
                        *error = "invalid input batch";
                    }
                    return InferStatus::kInvalidInput;
                }
                const std::int64_t batch = inputs[0].shape[0];
                const std::size_t elems = static_cast<std::size_t>(batch) * 6u;
                const std::size_t bytes = elems * sizeof(float);
                std::shared_ptr<GpuBuffer> staging = GpuBuffer::Allocate(bytes, m_deviceId, MemoryType::kPinnedHost);
                std::shared_ptr<GpuBuffer> devBuf = pool.Acquire(bytes, MemoryType::kDevice);
                if (!staging || !devBuf) {
                    if (error != nullptr) {
                        *error = "buffer allocation failed";
                    }
                    return InferStatus::kExecutionError;
                }
                float* hostPtr = static_cast<float*>(staging->Data());
                for (std::int64_t b = 0; b < batch; ++b) {
                    for (std::size_t k = 0; k < 6u; ++k) {
                        hostPtr[static_cast<std::size_t>(b) * 6u + k] = m_box[k];
                    }
                }
                if (!devBuf->CopyFromHost(staging->Data(), bytes, &stream)) {
                    if (error != nullptr) {
                        *error = "copy failed";
                    }
                    return InferStatus::kExecutionError;
                }
                if (completionEvent) {
                    staging->AttachCompletionEvent(completionEvent);
                    devBuf->AttachCompletionEvent(completionEvent);
                }
                m_lastStaging = staging;

                GpuTensor out;
                out.buffer = devBuf;
                out.readyEvent = completionEvent;
                out.dtype = DataType::kFloat32;
                out.shape = {batch, 1, 6};
                out.name = "output";
                outputs.clear();
                outputs.push_back(std::move(out));
                return InferStatus::kOk;
            }

        private:
            int m_deviceId = 0;
            std::vector<float> m_box;
            std::shared_ptr<GpuBuffer> m_lastStaging;
        };

        std::string BackendName() const override { return "test_fixed_box"; }

        ErrorCode LoadModel(const ModelEngineConfig& config, std::string* /*error*/) override {
            m_deviceId = config.deviceId;
            m_maxBatch = config.maxBatchSize;
            m_box = {4.0f, 4.0f, 28.0f, 28.0f, 0.95f, 2.0f};
            auto it = config.backendOptions.find("classId");
            if (it != config.backendOptions.end()) {
                m_box[5] = static_cast<float>(std::stoi(it->second));
            }
            m_loaded = true;
            return ErrorCode::SUCCESS;
        }

        bool IsLoaded() const override { return m_loaded; }
        int DeviceId() const override { return m_deviceId; }
        int MaxBatchSize() const override { return m_maxBatch; }

        std::vector<TensorBindingSpec> GetInputSpecs() const override {
            TensorBindingSpec in;
            in.name = "input";
            in.dtype = DataType::kFloat32;
            in.shape = {-1, 3, 32, 32};
            in.isInput = true;
            return {in};
        }

        std::vector<TensorBindingSpec> GetOutputSpecs() const override {
            TensorBindingSpec out;
            out.name = "output";
            out.dtype = DataType::kFloat32;
            out.shape = {-1, 1, 6};
            out.isInput = false;
            return {out};
        }

        int OptimizationProfileCount() const override { return 1; }

        std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& /*stream*/, std::string* /*error*/) override {
            return std::unique_ptr<IInferContextBackend>(new Context(m_deviceId, m_box));
        }

    private:
        bool m_loaded = false;
        int m_deviceId = 0;
        int m_maxBatch = 1;
        std::vector<float> m_box;
    };

    struct ScopedBackendRegistration {
        ScopedBackendRegistration() {
            ModelBackendFactory::GetInstance().Register(
                "test_fixed_box", []() { return std::unique_ptr<IModelBackend>(new FixedBoxBackend()); });
        }
        ~ScopedBackendRegistration() { (void)ModelBackendFactory::GetInstance().Unregister("test_fixed_box"); }
    } regGuard;

    // Stage 1: full-frame CarDet (classId=2)
    Config carCfg;
    carCfg.Add("backend", std::string("test_fixed_box"));
    carCfg.Add("modelVersion", std::string("car-v1"));
    carCfg.Add("maxBatchSize", 1);
    carCfg.Add("numContexts", 1);
    carCfg.Add("maxBatchWaitMs", 0);
    carCfg.Add("pollIntervalMs", 1);
    carCfg.Add("idleWakeMs", 2);
    carCfg.Add("cropFromObjects", false);
    carCfg.Add("preprocessor", std::string("resize_norm"));
    carCfg.Add("preprocess.targetWidth", 32);
    carCfg.Add("preprocess.targetHeight", 32);
    carCfg.Add("postprocessor", std::string("xyxy6_det"));
    carCfg.Add("postprocess.scoreThreshold", 0.5f);
    carCfg.Add("backendOption.classId", std::string("2"));

    // Stage 2: ROI PlateDet cropping CarDet (classId=3, parentIndex=0)
    Config plateCfg = carCfg;
    plateCfg.Add("modelVersion", std::string("plate-v2"));
    plateCfg.Add("cropFromObjects", true);
    plateCfg.Add("filterModelName", std::string("CarDet"));
    plateCfg.Add("backendOption.classId", std::string("3"));

    // Stage 3: ROI PlateOcr cropping PlateDet -> writes AttrInfo onto objects[1].attrs
    Config ocrCfg = MakeCropConfig("classification", "ocr-v3", 2, {3}, "PlateDet");

    auto src = std::make_shared<CropSource>("src");
    auto carDet = std::make_shared<GpuInferModule>("CarDet");
    auto plateDet = std::make_shared<GpuInferModule>("PlateDet");
    auto plateOcr = std::make_shared<GpuInferModule>("PlateOcr");
    auto sink = std::make_shared<CropCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, carDet->Configure(carCfg));
    ASSERT_EQ(ErrorCode::SUCCESS, plateDet->Configure(plateCfg));
    ASSERT_EQ(ErrorCode::SUCCESS, plateOcr->Configure(ocrCfg));

    PipelineBuilder builder;
    builder.AddModules(src, carDet, plateDet, plateOcr, sink)
        .Connect(src, carDet)
        .Connect(carDet, plateDet)
        .Connect(plateDet, plateOcr)
        .Connect(plateOcr, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuFrame frame;
    frame.width = 128;
    frame.height = 128;
    frame.pitch = 128 * 3;
    frame.format = PixelFormat::kRGB8;
    frame.stamp.key.sourceId = 1;
    frame.stamp.key.frameIndex = 88;
    std::vector<std::uint8_t> pixels(128u * 128u * 3u, 64);
    frame.buffer = GpuBuffer::Allocate(pixels.size(), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, frame.buffer);
    ASSERT_TRUE(frame.buffer->CopyFromHost(pixels.data(), pixels.size()));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const auto outBatches = sink->Snapshot();
    ASSERT_EQ(1u, outBatches.size());
    ASSERT_EQ(1u, outBatches[0].size());
    const FrameResult& out = outBatches[0][0];

    // Flat objects: [0] = CarDet (parentIndex=-1), [1] = PlateDet (parentIndex=0) with PlateOcr attr!
    ASSERT_EQ(2u, out.objects.size());
    EXPECT_EQ("CarDet", out.objects[0].modelName);
    EXPECT_EQ(2, out.objects[0].classId);
    EXPECT_EQ(-1, out.objects[0].parentIndex);
    EXPECT_TRUE(out.objects[0].attrs.empty());

    EXPECT_EQ("PlateDet", out.objects[1].modelName);
    EXPECT_EQ("plate-v2", out.objects[1].modelVersion);
    EXPECT_EQ(3, out.objects[1].classId);
    EXPECT_EQ(0, out.objects[1].parentIndex);
    ASSERT_EQ(1u, out.objects[1].attrs.size());
    EXPECT_EQ("PlateOcr", out.objects[1].attrs[0].modelName);
    EXPECT_EQ("ocr-v3", out.objects[1].attrs[0].modelVersion);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferCropTest, InvalidFrameRefAndInvalidBoxesHandledSafely) {
    Config cfg = MakeCropConfig("classification", "safe-v1", 2);

    auto src = std::make_shared<CropSource>("src");
    auto module = std::make_shared<GpuInferModule>("SafeRoi");
    auto sink = std::make_shared<CropCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    FrameResultBatch batch;
    // Frame 0: null FrameRef -> must be dropped & counted without crashing.
    FrameResult badNull = MakeUpstreamFrameResult(0, 1, 128, 128, false);
    badNull.objects.push_back(MakeObject(10, 10, 40, 40, 0, "Det"));
    batch.push_back(std::move(badNull));

    // Frame 1: contradictory FrameRef stamp mismatch -> must be dropped & counted.
    FrameResult badStamp = MakeUpstreamFrameResult(0, 99, 128, 128, true);
    badStamp.stamp.key.frameIndex = 777;  // contradicts badStamp.frameRef->stamp (99)
    badStamp.objects.push_back(MakeObject(10, 10, 40, 40, 0, "Det"));
    batch.push_back(std::move(badStamp));

    // Frame 2: valid FrameRef with 3 bad boxes (NaN, inverted, out-of-bounds) + 1 valid box.
    FrameResult goodFrame = MakeUpstreamFrameResult(0, 2, 128, 128, true);
    goodFrame.objects.push_back(MakeObject(std::numeric_limits<float>::quiet_NaN(), 10.0f, 40.0f, 40.0f, 0, "Det"));
    goodFrame.objects.push_back(MakeObject(50.0f, 50.0f, 20.0f, 20.0f, 0, "Det"));
    goodFrame.objects.push_back(MakeObject(200.0f, 200.0f, 250.0f, 250.0f, 0, "Det"));
    goodFrame.objects.push_back(MakeObject(10.0f, 10.0f, 50.0f, 50.0f, 0, "Det"));
    batch.push_back(std::move(goodFrame));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const auto outBatches = sink->Snapshot();
    ASSERT_EQ(1u, outBatches.size());
    ASSERT_EQ(1u, outBatches[0].size());
    const FrameResult& out = outBatches[0][0];
    EXPECT_EQ(2u, out.stamp.key.frameIndex);
    ASSERT_EQ(4u, out.objects.size());
    EXPECT_TRUE(out.objects[0].attrs.empty());
    EXPECT_TRUE(out.objects[1].attrs.empty());
    EXPECT_TRUE(out.objects[2].attrs.empty());
    ASSERT_EQ(1u, out.objects[3].attrs.size());

    EXPECT_EQ(2u, ReadCounter(*pipeline, "SafeRoi.framesDroppedInvalidTotal"));
    EXPECT_EQ(3u, ReadCounter(*pipeline, "SafeRoi.cropsSkippedInvalidTotal"));
    EXPECT_EQ(1u, ReadCounter(*pipeline, "SafeRoi.cropsExtractedTotal"));
    EXPECT_FALSE(module->IsFailed());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferCropTest, PendingCropBatchCapacityWaitsAndTimesOutExplicitly) {
    // 1. Wait-and-accept when maxPendingCropBatches=1 and GPU completes before timeout.
    {
        Config cfg = MakeCropConfig("classification", "cap-v1", 1);
        cfg.Add("maxPendingCropBatches", 1);
        cfg.Add("blockWaitTimeoutMs", 2000);

        auto src = std::make_shared<CropSource>("src");
        auto module = std::make_shared<GpuInferModule>("RoiCapOk");
        auto sink = std::make_shared<CropCaptureSink>("sink");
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

        FrameResult fr1 = MakeUpstreamFrameResult(0, 1);
        fr1.objects.push_back(MakeObject(8, 8, 48, 48, 0, "Det"));
        FrameResultBatch b1;
        b1.push_back(std::move(fr1));

        FrameResult fr2 = MakeUpstreamFrameResult(0, 2);
        fr2.objects.push_back(MakeObject(12, 12, 52, 52, 0, "Det"));
        FrameResultBatch b2;
        b2.push_back(std::move(fr2));

        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b1))));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b2))));

        // Wait until waitingRoiBatches gauge reflects the pending ROI batch.
        const auto gaugeDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool sawWaiting = false;
        while (std::chrono::steady_clock::now() < gaugeDeadline) {
            Summary waitSummary;
            if (pipeline->GetContext()->GetMetrics().GetSummary("RoiCapOk.waitingCropBatches", waitSummary) &&
                waitSummary.max >= 1.0) {
                sawWaiting = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_TRUE(sawWaiting);
        EXPECT_EQ(0u, sink->Snapshot().size());

        ev->SetTestStatusOverride(false);
        ASSERT_TRUE(sink->WaitForCount(2, std::chrono::seconds(5)));
        const auto out = sink->Snapshot();
        ASSERT_EQ(2u, out.size());
        EXPECT_EQ(1u, out[0][0].stamp.key.frameIndex);
        EXPECT_EQ(2u, out[1][0].stamp.key.frameIndex);
        EXPECT_FALSE(module->IsFailed());

        const std::shared_ptr<PipelineContext> ctx = pipeline->GetContext();
        ASSERT_NE(nullptr, ctx);

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        Summary waitSummary;
        ASSERT_TRUE(ctx->GetMetrics().GetSummary("RoiCapOk.waitingCropBatches", waitSummary));
        EXPECT_GE(waitSummary.max, 1.0);
        EXPECT_DOUBLE_EQ(0.0, waitSummary.last);
    }

    // 2. Explicit timeout enters terminal state when maxPendingCropBatches stays saturated.
    {
        Config cfg = MakeCropConfig("classification", "cap-timeout", 1);
        cfg.Add("maxPendingCropBatches", 1);
        cfg.Add("blockWaitTimeoutMs", 30);

        auto module = std::make_shared<GpuInferModule>("RoiCapTimeout");
        ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));
        ASSERT_EQ(ErrorCode::SUCCESS, module->Init());

        std::shared_ptr<GpuEvent> ev = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
        ASSERT_NE(nullptr, ev);
        ev->SetTestStatusOverride(true, GpuEventStatus::kPending);

        FrameResult fr1 = MakeUpstreamFrameResult(0, 10);
        fr1.objects.push_back(MakeObject(8, 8, 48, 48, 0, "Det"));
        FrameResultBatch b1;
        b1.push_back(std::move(fr1));
        Message m1 = MakeMessage(std::move(b1));
        ASSERT_NO_THROW(module->Process(m1));

        FrameResult fr2 = MakeUpstreamFrameResult(0, 11);
        fr2.objects.push_back(MakeObject(8, 8, 48, 48, 0, "Det"));
        FrameResultBatch b2;
        b2.push_back(std::move(fr2));
        Message m2 = MakeMessage(std::move(b2));
        EXPECT_THROW(module->Process(m2), std::runtime_error);

        std::string err;
        EXPECT_TRUE(module->IsFailed(&err));
        EXPECT_NE(std::string::npos, err.find("Crop pending-batch wait timeout"));

        ev->SetTestStatusOverride(false);
        ASSERT_EQ(ErrorCode::SUCCESS, module->DeInit());
        EXPECT_FALSE(module->IsFailed());
    }
}

TEST(GpuInferCropTest, MultiContextCropChunksAggregateIntoSingleFrameResultBatch) {
    Config cfg = MakeCropConfig("classification", "mc-roi-v1", 1);
    cfg.Add("numContexts", 2);

    auto src = std::make_shared<CropSource>("src");
    auto module = std::make_shared<GpuInferModule>("MultiCtxRoi");
    auto sink = std::make_shared<CropCaptureSink>("sink");
    ASSERT_EQ(ErrorCode::SUCCESS, module->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, module, sink).Connect(src, module).Connect(module, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::shared_ptr<GpuEvent> r0 = GpuInferTestProbe::GetActiveCompletionEvent(*module, 0);
    std::shared_ptr<GpuEvent> r1 = GpuInferTestProbe::GetActiveCompletionEvent(*module, 1);
    ASSERT_NE(nullptr, r0);
    ASSERT_NE(nullptr, r1);
    ASSERT_NE(r0, r1);

    // Hold runner 0 briefly so runner 1 completes chunks out of order relative to runner 0,
    // verifying RoiBatchAggregator aggregates all 4 chunks into ONE single FrameResultBatch!
    r0->SetTestStatusOverride(true, GpuEventStatus::kPending);

    FrameResult fr = MakeUpstreamFrameResult(3, 55);
    fr.objects.push_back(MakeObject(4, 4, 30, 30, 0, "Det"));
    fr.objects.push_back(MakeObject(32, 4, 60, 30, 0, "Det"));
    fr.objects.push_back(MakeObject(4, 32, 30, 60, 0, "Det"));
    fr.objects.push_back(MakeObject(32, 32, 60, 60, 0, "Det"));
    FrameResultBatch batch;
    batch.push_back(std::move(fr));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    // Must not emit a partial batch while runner 0 still holds chunk 0.
    EXPECT_EQ(0u, sink->Snapshot().size());

    r0->SetTestStatusOverride(false);
    ASSERT_TRUE(sink->WaitForCount(1, std::chrono::seconds(5)));

    const auto outBatches = sink->Snapshot();
    ASSERT_EQ(1u, outBatches.size());
    ASSERT_EQ(1u, outBatches[0].size());
    const FrameResult& out = outBatches[0][0];
    ASSERT_EQ(4u, out.objects.size());
    for (std::size_t i = 0; i < 4u; ++i) {
        ASSERT_EQ(1u, out.objects[i].attrs.size());
        EXPECT_EQ("MultiCtxRoi", out.objects[i].attrs[0].modelName);
        EXPECT_EQ("mc-roi-v1", out.objects[i].attrs[0].modelVersion);
    }

    EXPECT_EQ(4u, ReadCounter(*pipeline, "MultiCtxRoi.cropsExtractedTotal"));
    EXPECT_EQ(4u, ReadCounter(*pipeline, "MultiCtxRoi.batchesSubmittedTotal"));
    EXPECT_EQ(1u, ReadCounter(*pipeline, "MultiCtxRoi.batchesOutTotal"));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuInferCropTest, DagForkConcurrencySafetyAndZeroCopyFrameRefSharing) {
    // Upstream fans out to TWO parallel ROI branches running on separate worker threads:
    //   BranchA (AttrBranch): classification -> appends AttrInfo onto objects[0].attrs
    //   BranchB (ChildBranch): xyxy6_det -> appends child ObjectInfo with parentIndex=0
    // Neither branch may mutate the shared upstream message or observe the other branch's writes,
    // and both branches must share the exact same GpuBuffer* zero-copy.
    Config branchACfg = MakeCropConfig("classification", "branchA-v1", 2);
    Config branchBCfg = MakeCropConfig("xyxy6_det", "branchB-v1", 2);

    auto src = std::make_shared<CropSource>("src");
    auto branchA = std::make_shared<GpuInferModule>("BranchA");
    auto branchB = std::make_shared<GpuInferModule>("BranchB");
    auto sinkA = std::make_shared<CropCaptureSink>("sinkA");
    auto sinkB = std::make_shared<CropCaptureSink>("sinkB");
    ASSERT_EQ(ErrorCode::SUCCESS, branchA->Configure(branchACfg));
    ASSERT_EQ(ErrorCode::SUCCESS, branchB->Configure(branchBCfg));

    PipelineBuilder builder;
    builder.AddModules(src, branchA, branchB, sinkA, sinkB)
        .Connect(src, branchA)
        .Connect(src, branchB)
        .Connect(branchA, sinkA)
        .Connect(branchB, sinkB);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    constexpr std::size_t kBatchCount = 16;
    std::vector<const GpuBuffer*> expectedBuffers;
    expectedBuffers.reserve(kBatchCount);

    for (std::size_t i = 0; i < kBatchCount; ++i) {
        FrameResult fr = MakeUpstreamFrameResult(0, 1000u + i);
        fr.objects.push_back(MakeObject(16.0f, 16.0f, 80.0f, 80.0f, 0, "UpDet"));
        expectedBuffers.push_back(fr.frameRef->buffer.get());
        FrameResultBatch batch;
        batch.push_back(std::move(fr));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    }

    ASSERT_TRUE(sinkA->WaitForCount(kBatchCount, std::chrono::seconds(5)));
    ASSERT_TRUE(sinkB->WaitForCount(kBatchCount, std::chrono::seconds(5)));

    const auto batchesA = sinkA->Snapshot();
    const auto batchesB = sinkB->Snapshot();
    ASSERT_EQ(kBatchCount, batchesA.size());
    ASSERT_EQ(kBatchCount, batchesB.size());

    for (std::size_t i = 0; i < kBatchCount; ++i) {
        const FrameResult& frA = batchesA[i][0];
        const FrameResult& frB = batchesB[i][0];

        // Zero-copy GpuBuffer pointer identity shared across both parallel branches!
        ASSERT_NE(nullptr, frA.frameRef);
        ASSERT_NE(nullptr, frB.frameRef);
        EXPECT_EQ(expectedBuffers[i], frA.frameRef->buffer.get());
        EXPECT_EQ(expectedBuffers[i], frB.frameRef->buffer.get());

        // BranchA: still exactly 1 object, with BranchA attr, NO child object from BranchB.
        ASSERT_EQ(1u, frA.objects.size());
        ASSERT_EQ(1u, frA.objects[0].attrs.size());
        EXPECT_EQ("BranchA", frA.objects[0].attrs[0].modelName);

        // BranchB: 2 objects (original + child with parentIndex=0), NO attr from BranchA.
        ASSERT_EQ(2u, frB.objects.size());
        EXPECT_TRUE(frB.objects[0].attrs.empty());
        EXPECT_EQ(0, frB.objects[1].parentIndex);
        EXPECT_EQ("BranchB", frB.objects[1].modelName);
    }

    EXPECT_FALSE(branchA->IsFailed());
    EXPECT_FALSE(branchB->IsFailed());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

}  // namespace

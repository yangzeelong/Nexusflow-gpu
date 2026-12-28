#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#if NF_GPU_HAS_CUDA
#include <nexusflow_gpu/core/GpuStream.hpp>

#include "../src/cuda/GpuKernels.hpp"

#include <cuda_runtime.h>
#endif

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class TensorCaptureSink : public GpuModuleBase {
public:
    TensorCaptureSink(std::string name, std::promise<std::vector<float>>& promise)
        : GpuModuleBase(std::move(name)), m_promise(promise) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        ASSERT_TRUE(WaitInputReady(tensor.readyEvent));
        std::vector<float> host(tensor.ElementCount(), 0.0f);
        ASSERT_TRUE(tensor.buffer->CopyToHost(host.data(), host.size() * sizeof(float), &stream));
        ASSERT_TRUE(stream.Synchronize());
        m_promise.set_value(std::move(host));
    }

private:
    std::promise<std::vector<float>>& m_promise;
};

class FrameDetectionsSink : public Module {
public:
    FrameDetectionsSink(std::string name, std::promise<FrameDetections>& promise)
        : Module(std::move(name)), m_promise(promise) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<FrameDetections>()) {
            m_promise.set_value(inputMessage.Borrow<FrameDetections>());
        }
    }

private:
    std::promise<FrameDetections>& m_promise;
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

void RunPreprocessCase(int srcWidth,
                       int srcHeight,
                       int dstWidth,
                       int dstHeight,
                       PixelFormat format,
                       int channels,
                       bool swapRB,
                       float scale,
                       const float mean[3],
                       const float stdDev[3],
                       int pitchExtraBytes,
                       std::vector<float>& outValues) {
    ASSERT_TRUE(channels == 3 || channels == 4);
    ASSERT_TRUE(format == PixelFormat::kRGB8 || format == PixelFormat::kBGR8 || format == PixelFormat::kRGBA8 ||
                format == PixelFormat::kBGRA8);

    const int pitch = srcWidth * channels + pitchExtraBytes;
    std::vector<std::uint8_t> srcBytes(static_cast<std::size_t>(pitch) * static_cast<std::size_t>(srcHeight), 0xEE);

    const bool storedBgr = (format == PixelFormat::kBGR8 || format == PixelFormat::kBGRA8);
    for (int y = 0; y < srcHeight; ++y) {
        for (int x = 0; x < srcWidth; ++x) {
            const std::uint8_t r = static_cast<std::uint8_t>(10 + x * 10 + y * 20);
            const std::uint8_t g = static_cast<std::uint8_t>(20 + x * 5 + y * 10);
            const std::uint8_t b = static_cast<std::uint8_t>(30 + x * 3 + y * 7);
            std::uint8_t* px = &srcBytes[static_cast<std::size_t>(y) * static_cast<std::size_t>(pitch) +
                                         static_cast<std::size_t>(x) * static_cast<std::size_t>(channels)];
            if (storedBgr) {
                px[0] = b;
                px[1] = g;
                px[2] = r;
            } else {
                px[0] = r;
                px[1] = g;
                px[2] = b;
            }
            if (channels == 4) {
                px[3] = 255;
            }
        }
    }

    Config cfg;
    cfg.Add("targetWidth", dstWidth);
    cfg.Add("targetHeight", dstHeight);
    cfg.Add("swapRB", swapRB);
    cfg.Add("scale", scale);
    cfg.Add("meanR", mean[0]);
    cfg.Add("meanG", mean[1]);
    cfg.Add("meanB", mean[2]);
    cfg.Add("stdR", stdDev[0]);
    cfg.Add("stdG", stdDev[1]);
    cfg.Add("stdB", stdDev[2]);

    std::promise<std::vector<float>> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto pre = std::make_shared<GpuPreprocessModule>("pre");
    ASSERT_EQ(ErrorCode::SUCCESS, pre->Configure(cfg));
    auto sink = std::make_shared<TensorCaptureSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, pre, sink).Connect(src, pre).Connect(pre, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuFrame frame;
    frame.frameId = 7;
    frame.width = srcWidth;
    frame.height = srcHeight;
    frame.pitch = pitch;
    frame.format = format;
    frame.buffer = GpuBuffer::Allocate(srcBytes.size(), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, frame.buffer);
    ASSERT_TRUE(frame.buffer->CopyFromHost(srcBytes.data(), srcBytes.size()));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    outValues = future.get();

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const std::size_t planeSize = static_cast<std::size_t>(dstWidth) * static_cast<std::size_t>(dstHeight);
    ASSERT_EQ(3u * planeSize, outValues.size());

    // Expected output planes follow the documented canonical behavior:
    // swapRB=false -> RGB planes; swapRB=true -> BGR planes.
    for (int dy = 0; dy < dstHeight; ++dy) {
        int sy = (dy * srcHeight) / dstHeight;
        if (sy >= srcHeight) {
            sy = srcHeight - 1;
        }
        for (int dx = 0; dx < dstWidth; ++dx) {
            int sx = (dx * srcWidth) / dstWidth;
            if (sx >= srcWidth) {
                sx = srcWidth - 1;
            }
            const std::uint8_t* px = &srcBytes[static_cast<std::size_t>(sy) * static_cast<std::size_t>(pitch) +
                                               static_cast<std::size_t>(sx) * static_cast<std::size_t>(channels)];
            const float r = static_cast<float>(storedBgr ? px[2] : px[0]);
            const float g = static_cast<float>(px[1]);
            const float b = static_cast<float>(storedBgr ? px[0] : px[2]);
            const float channelsOut[3] = {swapRB ? b : r, g, swapRB ? r : b};
            const std::size_t idx =
                static_cast<std::size_t>(dy) * static_cast<std::size_t>(dstWidth) + static_cast<std::size_t>(dx);
            for (int plane = 0; plane < 3; ++plane) {
                const float expected = (channelsOut[plane] * scale - mean[plane]) / stdDev[plane];
                EXPECT_NEAR(expected, outValues[static_cast<std::size_t>(plane) * planeSize + idx], 1e-4f);
            }
        }
    }
}

void RunXyxy6Postprocess(const std::vector<float>& rows,
                         const std::vector<std::int64_t>& shape,
                         FrameDetections& outDetections,
                         const std::string& nmsBackend = "cpu") {
    Config cfg;
    cfg.Add("format", std::string("xyxy6"));
    cfg.Add("scoreThreshold", 0.5f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 10);
    cfg.Add("nmsBackend", nmsBackend);

    std::promise<FrameDetections> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto post = std::make_shared<GpuPostprocessModule>("post");
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));
    auto sink = std::make_shared<FrameDetectionsSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuTensor tensor;
    tensor.name = "dets";
    tensor.shape = shape;
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = 42;
    tensor.streamId = 3;
    tensor.buffer = GpuBuffer::Allocate(rows.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, tensor.buffer);
    ASSERT_TRUE(tensor.buffer->CopyFromHost(rows.data(), rows.size() * sizeof(float)));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(tensor))));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    outDetections = future.get();

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

void RunYoloV8Postprocess(const std::vector<float>& data,
                          const std::vector<std::int64_t>& shape,
                          DetectionBatch& outBatch,
                          const std::string& nmsBackend = "cpu") {
    Config cfg;
    cfg.Add("format", std::string("yolov8"));
    cfg.Add("scoreThreshold", 0.5f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 10);
    cfg.Add("nmsBackend", nmsBackend);

    std::promise<DetectionBatch> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto post = std::make_shared<GpuPostprocessModule>("post");
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));
    auto sink = std::make_shared<DetectionBatchSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuTensor tensor;
    tensor.name = "yolov8";
    tensor.shape = shape;
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = 100;
    tensor.streamId = 7;
    tensor.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, tensor.buffer);
    ASSERT_TRUE(tensor.buffer->CopyFromHost(data.data(), data.size() * sizeof(float)));

    if (shape.size() == 3 && shape[0] > 1) {
        GpuBatch batch;
        batch.batchId = 1;
        batch.hasRouteIds = false;
        const std::size_t batchSize = static_cast<std::size_t>(shape[0]);
        for (std::size_t b = 0; b < batchSize; ++b) {
            GpuBatchItem item;
            item.kind = GpuBatchItemKind::kTensor;
            item.stamp.key.sourceId = 7;
            item.stamp.key.frameIndex = 100u + static_cast<std::uint64_t>(b);
            batch.items.push_back(std::move(item));
        }
        batch.packedOutputs.push_back(std::move(tensor));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    } else {
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(tensor))));
    }
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    outBatch = future.get();

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

GpuTensor MakeYoloV8Tensor(const std::vector<float>& data,
                           const std::vector<std::int64_t>& shape,
                           std::uint64_t frameId,
                           std::uint32_t streamId) {
    GpuTensor tensor;
    tensor.name = "yolov8";
    tensor.shape = shape;
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = frameId;
    tensor.streamId = streamId;
    tensor.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
    EXPECT_NE(nullptr, tensor.buffer);
    if (tensor.buffer) {
        EXPECT_TRUE(tensor.buffer->CopyFromHost(data.data(), data.size() * sizeof(float)));
    }
    return tensor;
}

void RunYoloV8BatchPostprocess(const std::vector<GpuTensor>& tensors,
                               const std::vector<std::uint32_t>& routeIds,
                               DetectionBatch& outBatch,
                               const std::string& nmsBackend = "cpu",
                               const std::vector<std::uint64_t>& frameIds = std::vector<std::uint64_t>()) {
    Config cfg;
    cfg.Add("format", std::string("yolov8"));
    cfg.Add("scoreThreshold", 0.5f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 10);
    cfg.Add("nmsBackend", nmsBackend);

    std::promise<DetectionBatch> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto post = std::make_shared<GpuPostprocessModule>("post");
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));
    auto sink = std::make_shared<DetectionBatchSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuBatch batch;
    batch.batchId = 77;
    batch.hasRouteIds = !routeIds.empty();
    const bool packed = tensors.size() == 1 && (frameIds.size() > 1 || routeIds.size() > 1);
    if (packed) {
        const std::size_t count = std::max(frameIds.size(), routeIds.size());
        batch.packedOutputs = tensors;
        for (std::size_t k = 0; k < count; ++k) {
            GpuBatchItem item;
            item.kind = GpuBatchItemKind::kTensor;
            item.routeId = (k < routeIds.size()) ? routeIds[k] : 0u;
            item.stamp.key.sourceId = item.routeId;
            item.stamp.key.frameIndex = (k < frameIds.size()) ? frameIds[k] : tensors[0].frameId;
            batch.items.push_back(std::move(item));
        }
    } else {
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            GpuTensor t = tensors[i];
            if (i < frameIds.size()) {
                t.frameId = frameIds[i];
            }
            const std::uint32_t route = (i < routeIds.size()) ? routeIds[i] : t.streamId;
            batch.items.push_back(GpuBatchItem::FromTensor(std::move(t), route));
        }
    }

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(batch))));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    outBatch = future.get();

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuVisionModulesTest, PreprocessKernelMatchesReferenceForResizeAndNormalization) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::vector<float> out;

    // RGBA8 downscale with row padding and non-trivial mean/std.
    {
        const float mean[3] = {0.1f, 0.2f, 0.3f};
        const float stdDev[3] = {2.0f, 0.5f, 4.0f};
        RunPreprocessCase(4, 2, 2, 3, PixelFormat::kRGBA8, 4, false, 0.5f, mean, stdDev, 4, out);
    }

    // BGRA8 upscale with swapRB=true.
    {
        const float mean[3] = {0.0f, 0.0f, 0.0f};
        const float stdDev[3] = {1.0f, 1.0f, 1.0f};
        RunPreprocessCase(3, 3, 4, 2, PixelFormat::kBGRA8, 4, true, 1.0f / 255.0f, mean, stdDev, 0, out);
    }

    // BGR8 with padding, swapRB=false, custom mean/std.
    {
        const float mean[3] = {1.0f, 2.0f, 3.0f};
        const float stdDev[3] = {2.0f, 2.0f, 2.0f};
        RunPreprocessCase(5, 2, 2, 1, PixelFormat::kBGR8, 3, false, 1.0f, mean, stdDev, 8, out);
    }
}

TEST(GpuVisionModulesTest, PostprocessXyxy6UsesShapeAndAppliesClassAwareNms) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::vector<float> rows = {
        0.0f,  0.0f,  10.0f, 10.0f, 0.90f, 0.0f,  // kept (class 0)
        1.0f,  1.0f,  10.0f, 10.0f, 0.80f, 0.0f,  // suppressed by class-0 NMS
        1.0f,  1.0f,  10.0f, 10.0f, 0.70f, 1.0f,  // kept (class 1)
        20.0f, 20.0f, 30.0f, 30.0f, 0.10f, 0.0f,  // filtered by score threshold
    };

    FrameDetections dets;
    RunXyxy6Postprocess(rows, {4, 6}, dets);

    EXPECT_EQ(42u, dets.frameId);
    EXPECT_EQ(3u, dets.streamId);
    ASSERT_EQ(2u, dets.detections.size());
    EXPECT_EQ(0, dets.detections[0].classId);
    EXPECT_FLOAT_EQ(0.90f, dets.detections[0].score);
    EXPECT_FLOAT_EQ(0.0f, dets.detections[0].box.x1);
    EXPECT_FLOAT_EQ(10.0f, dets.detections[0].box.x2);
    EXPECT_EQ(1, dets.detections[1].classId);
    EXPECT_FLOAT_EQ(0.70f, dets.detections[1].score);
}

TEST(GpuVisionModulesTest, PostprocessYoloV8DecodesBatchAndAppliesNms) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::size_t batchSize = 2;
    const std::size_t channels = 6;  // 4 box + 2 classes
    const std::size_t numAnchors = 3;
    std::vector<float> data(batchSize * channels * numAnchors, 0.0f);

    auto setAnchor = [&](std::size_t b, std::size_t a, float cx, float cy, float w, float h, float s0, float s1) {
        float* base = data.data() + b * channels * numAnchors;
        base[0u * numAnchors + a] = cx;
        base[1u * numAnchors + a] = cy;
        base[2u * numAnchors + a] = w;
        base[3u * numAnchors + a] = h;
        base[4u * numAnchors + a] = s0;
        base[5u * numAnchors + a] = s1;
    };

    // Batch 0: anchor 0 and 1 overlap with same class (0), anchor 1 is suppressed;
    // anchor 2 is class 1 and kept.
    setAnchor(0, 0, 10.0f, 10.0f, 4.0f, 4.0f, 0.90f, 0.10f);
    setAnchor(0, 1, 10.5f, 10.5f, 4.0f, 4.0f, 0.80f, 0.10f);
    setAnchor(0, 2, 50.0f, 50.0f, 10.0f, 6.0f, 0.20f, 0.70f);

    // Batch 1: anchor 0 filtered by threshold; anchor 1 class 1 and anchor 2 class 0 kept.
    setAnchor(1, 0, 5.0f, 5.0f, 2.0f, 2.0f, 0.10f, 0.10f);
    setAnchor(1, 1, 20.0f, 20.0f, 4.0f, 8.0f, 0.10f, 0.60f);
    setAnchor(1, 2, 30.0f, 30.0f, 4.0f, 4.0f, 0.95f, 0.00f);

    DetectionBatch batch;
    RunYoloV8Postprocess(data,
                         {static_cast<std::int64_t>(batchSize),
                          static_cast<std::int64_t>(channels),
                          static_cast<std::int64_t>(numAnchors)},
                         batch);

    ASSERT_EQ(2u, batch.items.size());
    EXPECT_EQ(100u, batch.items[0].frameId);
    EXPECT_EQ(7u, batch.items[0].streamId);
    ASSERT_EQ(2u, batch.items[0].detections.size());
    EXPECT_EQ(0, batch.items[0].detections[0].classId);
    EXPECT_FLOAT_EQ(0.90f, batch.items[0].detections[0].score);
    EXPECT_FLOAT_EQ(8.0f, batch.items[0].detections[0].box.x1);
    EXPECT_FLOAT_EQ(8.0f, batch.items[0].detections[0].box.y1);
    EXPECT_FLOAT_EQ(12.0f, batch.items[0].detections[0].box.x2);
    EXPECT_FLOAT_EQ(12.0f, batch.items[0].detections[0].box.y2);
    EXPECT_EQ(1, batch.items[0].detections[1].classId);
    EXPECT_FLOAT_EQ(0.70f, batch.items[0].detections[1].score);
    EXPECT_FLOAT_EQ(45.0f, batch.items[0].detections[1].box.x1);
    EXPECT_FLOAT_EQ(47.0f, batch.items[0].detections[1].box.y1);
    EXPECT_FLOAT_EQ(55.0f, batch.items[0].detections[1].box.x2);
    EXPECT_FLOAT_EQ(53.0f, batch.items[0].detections[1].box.y2);

    EXPECT_EQ(101u, batch.items[1].frameId);
    ASSERT_EQ(2u, batch.items[1].detections.size());
    EXPECT_EQ(0, batch.items[1].detections[0].classId);
    EXPECT_FLOAT_EQ(0.95f, batch.items[1].detections[0].score);
    EXPECT_FLOAT_EQ(28.0f, batch.items[1].detections[0].box.x1);
    EXPECT_FLOAT_EQ(28.0f, batch.items[1].detections[0].box.y1);
    EXPECT_FLOAT_EQ(32.0f, batch.items[1].detections[0].box.x2);
    EXPECT_FLOAT_EQ(32.0f, batch.items[1].detections[0].box.y2);
    EXPECT_EQ(1, batch.items[1].detections[1].classId);
    EXPECT_FLOAT_EQ(0.60f, batch.items[1].detections[1].score);
    EXPECT_FLOAT_EQ(18.0f, batch.items[1].detections[1].box.x1);
    EXPECT_FLOAT_EQ(16.0f, batch.items[1].detections[1].box.y1);
    EXPECT_FLOAT_EQ(22.0f, batch.items[1].detections[1].box.x2);
    EXPECT_FLOAT_EQ(24.0f, batch.items[1].detections[1].box.y2);
}

#if NF_GPU_HAS_CUDA
TEST(GpuVisionModulesTest, GpuNmsMatchesCpuApplyNmsForBatchedCandidates) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::size_t batchSize = 2;
    const std::size_t numRows = 256;
    const std::size_t maxDetections = 32;
    const float scoreThreshold = 0.25f;
    const float iouThreshold = 0.45f;

    std::vector<float> rows(batchSize * numRows * 6u, 0.0f);
    std::vector<std::vector<Detection>> rawPerBatch(batchSize);
    std::uint32_t state = 0x12345678u;
    auto nextFloat = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    };

    for (std::size_t b = 0; b < batchSize; ++b) {
        rawPerBatch[b].reserve(numRows);
        float* base = rows.data() + b * numRows * 6u;
        for (std::size_t i = 0; i < numRows; ++i) {
            const float cx = nextFloat() * 640.0f;
            const float cy = nextFloat() * 640.0f;
            const float w = 24.0f + nextFloat() * 140.0f;
            const float h = 24.0f + nextFloat() * 140.0f;
            const float score = nextFloat();
            const int cls = static_cast<int>(nextFloat() * 5.0f) % 5;

            Detection det;
            det.box.x1 = cx - 0.5f * w;
            det.box.y1 = cy - 0.5f * h;
            det.box.x2 = cx + 0.5f * w;
            det.box.y2 = cy + 0.5f * h;
            det.score = score;
            det.classId = cls;
            rawPerBatch[b].push_back(det);

            float* row = base + i * 6u;
            row[0] = det.box.x1;
            row[1] = det.box.y1;
            row[2] = det.box.x2;
            row[3] = det.box.y2;
            row[4] = score;
            row[5] = static_cast<float>(cls);
        }
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);
    auto candidates = GpuBuffer::Allocate(rows.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, candidates);
    ASSERT_TRUE(candidates->CopyFromHost(rows.data(), rows.size() * sizeof(float)));

    std::vector<unsigned int> hostCounts(batchSize, static_cast<unsigned int>(numRows));
    auto counts = GpuBuffer::Allocate(hostCounts.size() * sizeof(unsigned int), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, counts);
    ASSERT_TRUE(counts->CopyFromHost(hostCounts.data(), hostCounts.size() * sizeof(unsigned int)));

    const std::size_t keptStrideFloats = maxDetections * 6u;
    const std::size_t workspaceBytes = cuda::NmsWorkspaceBytes(batchSize, numRows, maxDetections);
    auto kept = GpuBuffer::Allocate(batchSize * keptStrideFloats * sizeof(float), 0, MemoryType::kDevice);
    auto keptCounts = GpuBuffer::Allocate(batchSize * sizeof(unsigned int), 0, MemoryType::kDevice);
    auto workspace = GpuBuffer::Allocate(workspaceBytes, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, kept);
    ASSERT_NE(nullptr, keptCounts);
    ASSERT_NE(nullptr, workspace);

    cudaStream_t rawStream = static_cast<cudaStream_t>(stream->NativeHandle());
    const cudaError_t err = cuda::LaunchNms(static_cast<const float*>(candidates->Data()),
                                            static_cast<const unsigned int*>(counts->Data()),
                                            numRows * 6u,
                                            batchSize,
                                            numRows,
                                            scoreThreshold,
                                            iouThreshold,
                                            maxDetections,
                                            static_cast<float*>(kept->Data()),
                                            static_cast<unsigned int*>(keptCounts->Data()),
                                            workspace->Data(),
                                            workspaceBytes,
                                            rawStream);
    ASSERT_EQ(cudaSuccess, err) << cudaGetErrorString(err);
    ASSERT_TRUE(stream->Synchronize());

    std::vector<unsigned int> hostKeptCounts(batchSize, 0u);
    std::vector<float> hostKept(batchSize * keptStrideFloats, 0.0f);
    ASSERT_TRUE(
        keptCounts->CopyToHost(hostKeptCounts.data(), hostKeptCounts.size() * sizeof(unsigned int), stream.get()));
    ASSERT_TRUE(kept->CopyToHost(hostKept.data(), hostKept.size() * sizeof(float), stream.get()));
    ASSERT_TRUE(stream->Synchronize());

    for (std::size_t b = 0; b < batchSize; ++b) {
        const auto cpu = GpuPostprocessModule::ApplyNms(rawPerBatch[b], scoreThreshold, iouThreshold, maxDetections);
        ASSERT_EQ(cpu.size(), static_cast<std::size_t>(hostKeptCounts[b])) << "batch " << b;
        const float* base = hostKept.data() + b * keptStrideFloats;
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            const float* row = base + i * 6u;
            EXPECT_EQ(cpu[i].classId, static_cast<int>(std::lround(row[5]))) << "batch " << b << " item " << i;
            EXPECT_FLOAT_EQ(cpu[i].score, row[4]) << "batch " << b << " item " << i;
            EXPECT_FLOAT_EQ(cpu[i].box.x1, row[0]) << "batch " << b << " item " << i;
            EXPECT_FLOAT_EQ(cpu[i].box.y1, row[1]) << "batch " << b << " item " << i;
            EXPECT_FLOAT_EQ(cpu[i].box.x2, row[2]) << "batch " << b << " item " << i;
            EXPECT_FLOAT_EQ(cpu[i].box.y2, row[3]) << "batch " << b << " item " << i;
        }
    }
}
#endif

TEST(GpuVisionModulesTest, PostprocessNmsBackendModesProduceSameDetections) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto sameDetections = [](const std::vector<Detection>& a, const std::vector<Detection>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].classId != b[i].classId || a[i].score != b[i].score || a[i].box.x1 != b[i].box.x1 ||
                a[i].box.y1 != b[i].box.y1 || a[i].box.x2 != b[i].box.x2 || a[i].box.y2 != b[i].box.y2) {
                return false;
            }
        }
        return true;
    };

    const std::vector<float> xyxyRows = {
        0.0f,
        0.0f,
        10.0f,
        10.0f,
        0.90f,
        0.0f,
        1.0f,
        1.0f,
        10.0f,
        10.0f,
        0.80f,
        0.0f,
        20.0f,
        20.0f,
        30.0f,
        30.0f,
        0.70f,
        1.0f,
    };
    FrameDetections xyxyCpu;
    FrameDetections xyxyGpu;
    RunXyxy6Postprocess(xyxyRows, {3, 6}, xyxyCpu, "cpu");
    RunXyxy6Postprocess(xyxyRows, {3, 6}, xyxyGpu, "gpu");
    EXPECT_TRUE(sameDetections(xyxyCpu.detections, xyxyGpu.detections));
    EXPECT_EQ(2u, xyxyCpu.detections.size());

    const std::size_t yoloBatchSize = 2;
    const std::size_t channels = 5;  // 1 class
    const std::size_t numAnchors = 2;
    std::vector<float> yoloData(yoloBatchSize * channels * numAnchors, 0.0f);
    for (std::size_t b = 0; b < yoloBatchSize; ++b) {
        float* base = yoloData.data() + b * channels * numAnchors;
        // Anchor 0: (10, 10, 4, 4) score 0.90; anchor 1 overlaps and is suppressed.
        base[0u * numAnchors + 0u] = 10.0f;
        base[1u * numAnchors + 0u] = 10.0f;
        base[2u * numAnchors + 0u] = 4.0f;
        base[3u * numAnchors + 0u] = 4.0f;
        base[4u * numAnchors + 0u] = 0.90f;
        base[0u * numAnchors + 1u] = 10.5f;
        base[1u * numAnchors + 1u] = 10.5f;
        base[2u * numAnchors + 1u] = 4.0f;
        base[3u * numAnchors + 1u] = 4.0f;
        base[4u * numAnchors + 1u] = 0.80f;
    }

    const std::vector<std::int64_t> yoloShape = {static_cast<std::int64_t>(yoloBatchSize),
                                                 static_cast<std::int64_t>(channels),
                                                 static_cast<std::int64_t>(numAnchors)};
    DetectionBatch yoloCpu;
    DetectionBatch yoloGpu;
    RunYoloV8Postprocess(yoloData, yoloShape, yoloCpu, "cpu");
    RunYoloV8Postprocess(yoloData, yoloShape, yoloGpu, "gpu");
    ASSERT_EQ(yoloBatchSize, yoloCpu.items.size());
    ASSERT_EQ(yoloBatchSize, yoloGpu.items.size());
    for (std::size_t b = 0; b < yoloBatchSize; ++b) {
        EXPECT_TRUE(sameDetections(yoloCpu.items[b].detections, yoloGpu.items[b].detections));
        ASSERT_EQ(1u, yoloCpu.items[b].detections.size());
    }
}

TEST(GpuVisionModulesTest, PostprocessYoloV8GpuAndCpuMatchOnLargeTensor) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // batchSize must be > 1 so the module emits DetectionBatch (batch == 1
    // emits FrameDetections).
    const std::size_t batchSize = 2;
    const std::size_t channels = 20;  // 4 box + 16 classes
    const std::size_t numAnchors = 25000;
    std::vector<float> data(batchSize * channels * numAnchors, 0.0f);

    auto setAnchor =
        [&](std::size_t b, std::size_t a, std::size_t cls, float cx, float cy, float w, float h, float score) {
            float* base = data.data() + b * channels * numAnchors;
            base[0u * numAnchors + a] = cx;
            base[1u * numAnchors + a] = cy;
            base[2u * numAnchors + a] = w;
            base[3u * numAnchors + a] = h;
            base[(4u + cls) * numAnchors + a] = score;
        };

    // Each batch: anchor 0 (class 0) wins; anchor 1 overlaps with class 0 and is
    // suppressed; anchor 2 is the same box as anchor 1 but class 1 and is kept;
    // the last anchor is a distant class-15 detection.
    setAnchor(0u, 0u, 0u, 10.0f, 10.0f, 4.0f, 4.0f, 0.90f);
    setAnchor(0u, 1u, 0u, 10.5f, 10.5f, 4.0f, 4.0f, 0.80f);
    setAnchor(0u, 2u, 1u, 10.5f, 10.5f, 4.0f, 4.0f, 0.85f);
    setAnchor(0u, numAnchors - 1u, 15u, 100.0f, 100.0f, 20.0f, 10.0f, 0.70f);

    setAnchor(1u, 0u, 0u, 30.0f, 30.0f, 6.0f, 6.0f, 0.95f);
    setAnchor(1u, 1u, 0u, 30.5f, 30.5f, 6.0f, 6.0f, 0.85f);
    setAnchor(1u, 2u, 1u, 30.5f, 30.5f, 6.0f, 6.0f, 0.80f);
    setAnchor(1u, numAnchors - 1u, 15u, 200.0f, 200.0f, 10.0f, 20.0f, 0.75f);

    const std::vector<std::int64_t> shape = {static_cast<std::int64_t>(batchSize),
                                             static_cast<std::int64_t>(channels),
                                             static_cast<std::int64_t>(numAnchors)};
    DetectionBatch cpuBatch;
    DetectionBatch gpuBatch;
    RunYoloV8Postprocess(data, shape, cpuBatch, "cpu");
    RunYoloV8Postprocess(data, shape, gpuBatch, "gpu");

    ASSERT_EQ(batchSize, cpuBatch.items.size());
    ASSERT_EQ(batchSize, gpuBatch.items.size());
    for (std::size_t b = 0; b < batchSize; ++b) {
        EXPECT_EQ(100u + b, cpuBatch.items[b].frameId);
        EXPECT_EQ(100u + b, gpuBatch.items[b].frameId);
        ASSERT_EQ(3u, cpuBatch.items[b].detections.size());
        ASSERT_EQ(cpuBatch.items[b].detections.size(), gpuBatch.items[b].detections.size());
        for (std::size_t i = 0; i < cpuBatch.items[b].detections.size(); ++i) {
            const Detection& cpuDet = cpuBatch.items[b].detections[i];
            const Detection& gpuDet = gpuBatch.items[b].detections[i];
            EXPECT_EQ(cpuDet.classId, gpuDet.classId);
            EXPECT_FLOAT_EQ(cpuDet.score, gpuDet.score);
            EXPECT_FLOAT_EQ(cpuDet.box.x1, gpuDet.box.x1);
            EXPECT_FLOAT_EQ(cpuDet.box.y1, gpuDet.box.y1);
            EXPECT_FLOAT_EQ(cpuDet.box.x2, gpuDet.box.x2);
            EXPECT_FLOAT_EQ(cpuDet.box.y2, gpuDet.box.y2);
        }
    }

    // Batch 0 expected detections (NMS-suppressed anchor omitted).
    ASSERT_EQ(3u, cpuBatch.items[0].detections.size());
    EXPECT_EQ(0, cpuBatch.items[0].detections[0].classId);
    EXPECT_FLOAT_EQ(0.90f, cpuBatch.items[0].detections[0].score);
    EXPECT_FLOAT_EQ(8.0f, cpuBatch.items[0].detections[0].box.x1);
    EXPECT_FLOAT_EQ(8.0f, cpuBatch.items[0].detections[0].box.y1);
    EXPECT_FLOAT_EQ(12.0f, cpuBatch.items[0].detections[0].box.x2);
    EXPECT_FLOAT_EQ(12.0f, cpuBatch.items[0].detections[0].box.y2);
    EXPECT_EQ(1, cpuBatch.items[0].detections[1].classId);
    EXPECT_FLOAT_EQ(0.85f, cpuBatch.items[0].detections[1].score);
    EXPECT_FLOAT_EQ(8.5f, cpuBatch.items[0].detections[1].box.x1);
    EXPECT_FLOAT_EQ(12.5f, cpuBatch.items[0].detections[1].box.x2);
    EXPECT_EQ(15, cpuBatch.items[0].detections[2].classId);
    EXPECT_FLOAT_EQ(0.70f, cpuBatch.items[0].detections[2].score);
    EXPECT_FLOAT_EQ(90.0f, cpuBatch.items[0].detections[2].box.x1);
    EXPECT_FLOAT_EQ(95.0f, cpuBatch.items[0].detections[2].box.y1);
    EXPECT_FLOAT_EQ(110.0f, cpuBatch.items[0].detections[2].box.x2);
    EXPECT_FLOAT_EQ(105.0f, cpuBatch.items[0].detections[2].box.y2);

    // Batch 1 expected detections.
    ASSERT_EQ(3u, cpuBatch.items[1].detections.size());
    EXPECT_EQ(0, cpuBatch.items[1].detections[0].classId);
    EXPECT_FLOAT_EQ(0.95f, cpuBatch.items[1].detections[0].score);
    EXPECT_FLOAT_EQ(27.0f, cpuBatch.items[1].detections[0].box.x1);
    EXPECT_FLOAT_EQ(27.0f, cpuBatch.items[1].detections[0].box.y1);
    EXPECT_FLOAT_EQ(33.0f, cpuBatch.items[1].detections[0].box.x2);
    EXPECT_FLOAT_EQ(33.0f, cpuBatch.items[1].detections[0].box.y2);
    EXPECT_EQ(1, cpuBatch.items[1].detections[1].classId);
    EXPECT_FLOAT_EQ(0.80f, cpuBatch.items[1].detections[1].score);
    EXPECT_FLOAT_EQ(27.5f, cpuBatch.items[1].detections[1].box.x1);
    EXPECT_FLOAT_EQ(33.5f, cpuBatch.items[1].detections[1].box.x2);
    EXPECT_EQ(15, cpuBatch.items[1].detections[2].classId);
    EXPECT_FLOAT_EQ(0.75f, cpuBatch.items[1].detections[2].score);
    EXPECT_FLOAT_EQ(195.0f, cpuBatch.items[1].detections[2].box.x1);
    EXPECT_FLOAT_EQ(190.0f, cpuBatch.items[1].detections[2].box.y1);
    EXPECT_FLOAT_EQ(205.0f, cpuBatch.items[1].detections[2].box.x2);
    EXPECT_FLOAT_EQ(210.0f, cpuBatch.items[1].detections[2].box.y2);
}

TEST(GpuVisionModulesTest, PostprocessRejectsUnsupportedNmsBackend) {
    // No pipeline / GPU device needed: Configure() validates the config directly.
    auto configureWith = [](const std::string& backend) {
        Config cfg;
        cfg.Add("nmsBackend", backend);
        GpuPostprocessModule post("post_nms_backend");
        return post.Configure(cfg);
    };

    EXPECT_EQ(ErrorCode::FAILURE, configureWith("auto"));
    EXPECT_EQ(ErrorCode::FAILURE, configureWith("bogus"));
    EXPECT_EQ(ErrorCode::SUCCESS, configureWith("cpu"));
    EXPECT_EQ(ErrorCode::SUCCESS, configureWith("gpu"));
}

TEST(GpuVisionModulesTest, SupportsMaxBatchSizeAliasAndMixedBatchSize) {
    Config batcherCfg;
    batcherCfg.Add("maxBatchSize", 3);
    GpuBatcherModule batcher("batcher");
    EXPECT_EQ(ErrorCode::SUCCESS, batcher.Configure(batcherCfg));
    EXPECT_EQ(3u, batcher.GetMaxBatchSize());

    Config badBatcherCfg;
    badBatcherCfg.Add("maxBatchSize", 0);
    GpuBatcherModule badBatcher("bad_batcher");
    EXPECT_EQ(ErrorCode::FAILURE, badBatcher.Configure(badBatcherCfg));

    Config aliasBatcherCfg;
    aliasBatcherCfg.Add("batchSize", 5);
    GpuBatcherModule aliasBatcher("alias_batcher");
    EXPECT_EQ(ErrorCode::SUCCESS, aliasBatcher.Configure(aliasBatcherCfg));
    EXPECT_EQ(5u, aliasBatcher.GetMaxBatchSize());

    Config inferCfg;
    inferCfg.Add("backend", std::string("mock"));
    inferCfg.Add("maxBatchSize", 2);
    GpuInferModule infer("infer");
    EXPECT_EQ(ErrorCode::SUCCESS, infer.Configure(inferCfg));

    Config badInferCfg;
    badInferCfg.Add("maxBatchSize", 0);
    GpuInferModule badInfer("bad_infer");
    EXPECT_EQ(ErrorCode::FAILURE, badInfer.Configure(badInferCfg));

    GpuBatch mixed;
    for (int i = 0; i < 2; ++i) {
        GpuBatchItem fi;
        fi.kind = GpuBatchItemKind::kFrame;
        mixed.items.push_back(std::move(fi));
    }
    for (int i = 0; i < 3; ++i) {
        GpuBatchItem ti;
        ti.kind = GpuBatchItemKind::kTensor;
        mixed.items.push_back(std::move(ti));
    }
    EXPECT_EQ(5u, mixed.Size());
    EXPECT_FALSE(mixed.Empty());
}

TEST(GpuVisionModulesTest, PostprocessPropagatesRouteIdsFromBatch) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // One single-frame yolov8 tensor per route: [1, 5, 2] (4 box + 1 class).
    const std::size_t channels = 5;
    const std::size_t numAnchors = 2;
    std::vector<float> data(channels * numAnchors, 0.0f);
    // Anchor 0: (10, 10, 4, 4) score 0.90; anchor 1 overlaps and is suppressed.
    data[0u * numAnchors + 0u] = 10.0f;
    data[1u * numAnchors + 0u] = 10.0f;
    data[2u * numAnchors + 0u] = 4.0f;
    data[3u * numAnchors + 0u] = 4.0f;
    data[4u * numAnchors + 0u] = 0.90f;
    data[0u * numAnchors + 1u] = 10.5f;
    data[1u * numAnchors + 1u] = 10.5f;
    data[2u * numAnchors + 1u] = 4.0f;
    data[3u * numAnchors + 1u] = 4.0f;
    data[4u * numAnchors + 1u] = 0.80f;

    const std::vector<std::int64_t> shape = {1, 5, 2};

    std::vector<GpuTensor> tensors;
    tensors.push_back(MakeYoloV8Tensor(data, shape, 200, 0));
    tensors.push_back(MakeYoloV8Tensor(data, shape, 201, 1));

    DetectionBatch batch;
    RunYoloV8BatchPostprocess(tensors, {0u, 1u}, batch);

    ASSERT_EQ(2u, batch.items.size());
    ASSERT_EQ(2u, batch.routeIds.size());
    EXPECT_EQ(0u, batch.routeIds[0]);
    EXPECT_EQ(1u, batch.routeIds[1]);
    EXPECT_EQ(200u, batch.items[0].frameId);
    EXPECT_EQ(201u, batch.items[1].frameId);
    EXPECT_EQ(0u, batch.items[0].streamId);
    EXPECT_EQ(1u, batch.items[1].streamId);
    ASSERT_EQ(1u, batch.items[0].detections.size());
    ASSERT_EQ(1u, batch.items[1].detections.size());

    // Single-route compatibility: a batch without route ids keeps them empty.
    DetectionBatch singleRouteBatch;
    RunYoloV8BatchPostprocess(tensors, {}, singleRouteBatch);

    ASSERT_EQ(2u, singleRouteBatch.items.size());
    EXPECT_TRUE(singleRouteBatch.routeIds.empty());
}

TEST(GpuVisionModulesTest, PostprocessRestoresPackedBatchFrameIds) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // Packed layout: the engine consumed N inputs as one batch and produced a
    // single output tensor, so tensors.size()==1 while frameIds/routeIds hold N
    // entries. This is the layout the multi-route demo actually runs, and the
    // engine only reports the first input's frameId on the output tensor.
    const std::size_t batchSize = 2;
    const std::size_t channels = 5;  // 4 box + 1 class
    const std::size_t numAnchors = 2;
    std::vector<float> data(batchSize * channels * numAnchors, 0.0f);

    auto setAnchor = [&](std::size_t b, std::size_t a, float cx, float cy, float w, float h, float score) {
        float* base = data.data() + b * channels * numAnchors;
        base[0u * numAnchors + a] = cx;
        base[1u * numAnchors + a] = cy;
        base[2u * numAnchors + a] = w;
        base[3u * numAnchors + a] = h;
        base[4u * numAnchors + a] = score;
    };
    setAnchor(0u, 0u, 10.0f, 10.0f, 4.0f, 4.0f, 0.90f);
    setAnchor(1u, 0u, 50.0f, 50.0f, 8.0f, 8.0f, 0.80f);

    const std::vector<std::int64_t> shape = {static_cast<std::int64_t>(batchSize),
                                             static_cast<std::int64_t>(channels),
                                             static_cast<std::int64_t>(numAnchors)};
    std::vector<GpuTensor> tensors;
    tensors.push_back(MakeYoloV8Tensor(data, shape, 1, 0));

    DetectionBatch batch;
    RunYoloV8BatchPostprocess(tensors, {0u, 1u}, batch, "cpu", {100ull, 200ull});

    ASSERT_EQ(2u, batch.items.size());
    ASSERT_EQ(2u, batch.routeIds.size());
    EXPECT_EQ(0u, batch.routeIds[0]);
    EXPECT_EQ(1u, batch.routeIds[1]);
    EXPECT_EQ(100u, batch.items[0].frameId);
    EXPECT_EQ(200u, batch.items[1].frameId);
    ASSERT_EQ(1u, batch.items[0].detections.size());
    ASSERT_EQ(1u, batch.items[1].detections.size());
    EXPECT_FLOAT_EQ(0.90f, batch.items[0].detections[0].score);
    EXPECT_FLOAT_EQ(0.80f, batch.items[1].detections[0].score);
}

}  // namespace

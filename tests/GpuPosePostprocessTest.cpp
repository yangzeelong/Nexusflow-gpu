#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/InferContext.hpp>
#include <nexusflow_gpu/inference/ModelEngine.hpp>
#include <nexusflow_gpu/modules/GpuModuleSchema.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/ops/PostprocessOp.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

constexpr std::size_t kChannels = 56;   // 4 box + 1 person score + 17 * 3 keypoints
constexpr std::size_t kAnchors = 8400;
constexpr std::size_t kKeypoints = 17;

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class FramePosesSink : public Module {
public:
    FramePosesSink(std::string name, std::promise<FramePoses>& promise)
        : Module(std::move(name)), m_promise(promise) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<FramePoses>()) {
            m_promise.set_value(inputMessage.Borrow<FramePoses>());
        }
    }

private:
    std::promise<FramePoses>& m_promise;
};

/// Writes one anchor of a channel-major [C, A] YOLOv8-pose tensor.
void SetAnchor(std::vector<float>& data,
               std::size_t anchor,
               float cx,
               float cy,
               float w,
               float h,
               float score,
               float keypointX0,
               float keypointY0,
               float keypointScore0) {
    data[0u * kAnchors + anchor] = cx;
    data[1u * kAnchors + anchor] = cy;
    data[2u * kAnchors + anchor] = w;
    data[3u * kAnchors + anchor] = h;
    data[4u * kAnchors + anchor] = score;
    for (std::size_t k = 0; k < kKeypoints; ++k) {
        const std::size_t base = 5u + 3u * k;
        data[base * kAnchors + anchor] = keypointX0 + static_cast<float>(k);
        data[(base + 1u) * kAnchors + anchor] = keypointY0 + 2.0f * static_cast<float>(k);
        data[(base + 2u) * kAnchors + anchor] = keypointScore0 + 0.01f * static_cast<float>(k);
    }
}

FramePoses RunPosePostprocessFromTensor(GpuTensor tensor,
                                       float scoreThreshold = 0.25f,
                                       float nmsIouThreshold = 0.45f,
                                       int maxDetections = 100) {
    Config cfg;
    cfg.Add("scoreThreshold", scoreThreshold);
    cfg.Add("nmsIouThreshold", nmsIouThreshold);
    cfg.Add("maxDetections", maxDetections);

    std::promise<FramePoses> promise;
    auto future = promise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto post = std::make_shared<GpuPosePostprocessModule>("pose_post");
    EXPECT_EQ(ErrorCode::SUCCESS, post->Configure(cfg));
    auto sink = std::make_shared<FramePosesSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
    auto pipeline = builder.Build(8);
    EXPECT_NE(nullptr, pipeline);
    if (!pipeline) {
        return FramePoses();
    }
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    EXPECT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(tensor))));

    FramePoses out;
    if (future.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
        out = future.get();
    }

    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    EXPECT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    return out;
}

FramePoses RunPosePostprocess(const std::vector<float>& data,
                              const std::vector<std::int64_t>& shape,
                              float scoreThreshold = 0.25f,
                              float nmsIouThreshold = 0.45f,
                              int maxDetections = 100) {
    GpuTensor tensor;
    tensor.name = "pose";
    tensor.shape = shape;
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = 55;
    tensor.streamId = 2;
    tensor.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
    EXPECT_NE(nullptr, tensor.buffer);
    if (tensor.buffer) {
        EXPECT_TRUE(tensor.buffer->CopyFromHost(data.data(), data.size() * sizeof(float)));
    }
    return RunPosePostprocessFromTensor(std::move(tensor), scoreThreshold, nmsIouThreshold,
                                        maxDetections);
}

TEST(GpuPosePostprocessTest, DecodesHighScorePoseAndFiltersLowScorePose) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::vector<float> data(kChannels * kAnchors, 0.0f);
    // Anchor 0: person box (cx=100, cy=120, w=40, h=60) with score 0.90.
    SetAnchor(data, 0, 100.0f, 120.0f, 40.0f, 60.0f, 0.90f, 100.0f, 120.0f, 0.50f);
    // Anchor 1: score 0.10 -> below scoreThreshold and must be filtered out.
    SetAnchor(data, 1, 300.0f, 300.0f, 20.0f, 20.0f, 0.10f, 300.0f, 300.0f, 0.10f);

    const FramePoses poses = RunPosePostprocess(data, {1, 56, 8400});

    ASSERT_EQ(1u, poses.poses.size());
    EXPECT_EQ(55u, poses.frameId);
    EXPECT_EQ(2u, poses.streamId);

    const PoseDetection& pose = poses.poses[0];
    EXPECT_FLOAT_EQ(0.90f, pose.score);
    EXPECT_FLOAT_EQ(80.0f, pose.box.x1);
    EXPECT_FLOAT_EQ(90.0f, pose.box.y1);
    EXPECT_FLOAT_EQ(120.0f, pose.box.x2);
    EXPECT_FLOAT_EQ(150.0f, pose.box.y2);

    ASSERT_EQ(kKeypoints, pose.keypoints.size());
    EXPECT_FLOAT_EQ(100.0f, pose.keypoints[0].x);
    EXPECT_FLOAT_EQ(120.0f, pose.keypoints[0].y);
    EXPECT_FLOAT_EQ(0.50f, pose.keypoints[0].score);
    EXPECT_FLOAT_EQ(116.0f, pose.keypoints[16].x);
    EXPECT_FLOAT_EQ(152.0f, pose.keypoints[16].y);
    EXPECT_NEAR(0.66f, pose.keypoints[16].score, 1e-5f);
}

TEST(GpuPosePostprocessTest, NmsSuppressesOverlappingPosesAndKeepsTheirKeypoints) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::vector<float> data(kChannels * kAnchors, 0.0f);
    // Anchor 0 and 1 overlap heavily (IoU ~0.82) -> anchor 1 is suppressed.
    SetAnchor(data, 0, 100.0f, 100.0f, 40.0f, 40.0f, 0.90f, 100.0f, 100.0f, 0.90f);
    SetAnchor(data, 1, 102.0f, 102.0f, 40.0f, 40.0f, 0.80f, 200.0f, 200.0f, 0.80f);
    // Anchor 2 is far away -> kept.
    SetAnchor(data, 2, 500.0f, 500.0f, 40.0f, 40.0f, 0.70f, 500.0f, 500.0f, 0.70f);

    const FramePoses poses = RunPosePostprocess(data, {1, 56, 8400});

    ASSERT_EQ(2u, poses.poses.size());
    EXPECT_FLOAT_EQ(0.90f, poses.poses[0].score);
    ASSERT_EQ(kKeypoints, poses.poses[0].keypoints.size());
    EXPECT_FLOAT_EQ(100.0f, poses.poses[0].keypoints[0].x);
    EXPECT_FLOAT_EQ(100.0f, poses.poses[0].keypoints[0].y);

    EXPECT_FLOAT_EQ(0.70f, poses.poses[1].score);
    ASSERT_EQ(kKeypoints, poses.poses[1].keypoints.size());
    EXPECT_FLOAT_EQ(500.0f, poses.poses[1].keypoints[0].x);
    EXPECT_FLOAT_EQ(500.0f, poses.poses[1].keypoints[0].y);
}

TEST(GpuPosePostprocessTest, ModuleIsRegisteredInModuleFactory) {
    RegisterBuiltinGpuModules();

    Config cfg;
    cfg.Add("scoreThreshold", 0.3f);
    cfg.Add("nmsIouThreshold", 0.5f);
    cfg.Add("maxDetections", 20);
    auto module = ModuleFactory::GetInstance().CreateModule("GpuPosePostprocessModule", "pose_post", cfg);
    ASSERT_NE(nullptr, module);
    EXPECT_EQ("pose_post", module->GetModuleName());
}

TEST(GpuPosePostprocessTest, LegacyModuleRejectsBatchTensorAndCountsMetric) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<PassiveSource>("src");
    auto posePost = std::make_shared<GpuPosePostprocessModule>("pose_batch_reject");
    PipelineBuilder builder;
    builder.AddModules(src, posePost).Connect(src, posePost);
    auto pipeline = builder.Build(4);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    GpuTensor tensor;
    tensor.name = "pose";
    tensor.shape = {2, static_cast<std::int64_t>(kChannels),
                    static_cast<std::int64_t>(kAnchors)};
    tensor.dtype = DataType::kFloat32;
    const std::size_t elements = 2u * kChannels * kAnchors;
    tensor.buffer = GpuBuffer::Allocate(elements * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, tensor.buffer);

    Message msg = MakeMessage(std::move(tensor));
    EXPECT_THROW(posePost->Process(msg), std::runtime_error);

    CounterSnapshot unsupported;
    ASSERT_TRUE(
        ctx->GetMetrics().GetCounter("pose_batch_reject.unsupportedBatchTotal", unsupported));
    EXPECT_EQ(1u, unsupported.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

const ParamSchema* FindSchemaParam(const ModuleSchema& schema, const std::string& name) {
    for (const ParamSchema& param : schema.params) {
        if (param.name == name) {
            return &param;
        }
    }
    return nullptr;
}

void ExpectSchemaParam(const ModuleSchema& schema,
                       const std::string& name,
                       ParamType type,
                       const std::string& defaultValue) {
    SCOPED_TRACE(name);
    const ParamSchema* param = FindSchemaParam(schema, name);
    ASSERT_NE(nullptr, param) << "missing schema parameter in " << schema.typeName;
    EXPECT_EQ(static_cast<int>(type), static_cast<int>(param->type));
    EXPECT_EQ(defaultValue, param->defaultValue);
    EXPECT_FALSE(param->required);
}

TEST(GpuPosePostprocessTest, ExtensionVersionUsesBuildVersionMacro) {
    EXPECT_STREQ(NF_GPU_VERSION, ExtensionVersion());
    EXPECT_STREQ("0.3.0", ExtensionVersion());
}

TEST(GpuPosePostprocessTest, BuiltinSchemasCoverV030ModulesAndCascadeOptions) {
    RegisterBuiltinGpuModules();
    const GpuModuleSchemaRegistry& registry = GpuModuleSchemaRegistry::GetInstance();

    ModuleSchema modelSchema;
    ASSERT_TRUE(registry.Find("GpuModelInferModule", modelSchema));
    ExpectSchemaParam(modelSchema, "backend", ParamType::kString, "tensorrt");
    ExpectSchemaParam(modelSchema, "maxBatchSize", ParamType::kInt, "1");
    ExpectSchemaParam(modelSchema, "numContexts", ParamType::kInt, "1");
    ExpectSchemaParam(modelSchema, "postprocessKind", ParamType::kString, "detection");
    ExpectSchemaParam(modelSchema, "cascadeRole", ParamType::kString, "standalone");
    ExpectSchemaParam(modelSchema, "maxPendingCascadeBatches", ParamType::kInt, "4");

    ModuleSchema poseSchema;
    ASSERT_TRUE(registry.Find("GpuPosePostprocessModule", poseSchema));
    ExpectSchemaParam(poseSchema, "scoreThreshold", ParamType::kFloat, "0.25");
    ExpectSchemaParam(poseSchema, "nmsIouThreshold", ParamType::kFloat, "0.45");
    ExpectSchemaParam(poseSchema, "maxDetections", ParamType::kInt, "100");
    ExpectSchemaParam(poseSchema, "deviceId", ParamType::kInt, "0");
    ExpectSchemaParam(poseSchema, "enableGpuTiming", ParamType::kBool, "false");

    ModuleSchema postSchema;
    ASSERT_TRUE(registry.Find("GpuPostprocessModule", postSchema));
    ExpectSchemaParam(postSchema, "format", ParamType::kString, "xyxy6");
    ExpectSchemaParam(postSchema, "nmsBackend", ParamType::kString, "cpu");
    ExpectSchemaParam(postSchema, "scoreThreshold", ParamType::kFloat, "0.25");

    ModuleSchema preSchema;
    ASSERT_TRUE(registry.Find("GpuPreprocessModule", preSchema));
    ExpectSchemaParam(preSchema, "targetWidth", ParamType::kInt, "640");
    ExpectSchemaParam(preSchema, "targetHeight", ParamType::kInt, "640");
    ExpectSchemaParam(preSchema, "swapRB", ParamType::kBool, "false");
    ExpectSchemaParam(preSchema, "outputName", ParamType::kString, "input");

    ModuleSchema legacySchema;
    ASSERT_TRUE(registry.Find("ByteTrackModule", legacySchema));
    EXPECT_FALSE(legacySchema.params.empty());
}

TEST(GpuPosePostprocessTest, PoseOpDecodesBatchWithPerFrameIdentityAndValues) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    constexpr std::size_t kBatch = 3;
    std::vector<std::vector<float>> frames(
        kBatch, std::vector<float>(kChannels * kAnchors, 0.0f));
    const float expectedScores[kBatch] = {0.90f, 0.80f, 0.70f};
    for (std::size_t b = 0; b < kBatch; ++b) {
        const float shift = 100.0f * static_cast<float>(b);
        SetAnchor(frames[b], 0,
                  100.0f + shift, 120.0f + shift, 40.0f - 10.0f * static_cast<float>(b),
                  60.0f - 10.0f * static_cast<float>(b), expectedScores[b],
                  100.0f + shift, 125.0f + shift, 0.50f + 0.10f * static_cast<float>(b));
    }

    std::vector<float> data;
    data.reserve(kBatch * kChannels * kAnchors);
    for (const std::vector<float>& frame : frames) {
        data.insert(data.end(), frame.begin(), frame.end());
    }

    GpuTensor tensor;
    tensor.name = "pose_batch";
    tensor.shape = {static_cast<std::int64_t>(kBatch),
                    static_cast<std::int64_t>(kChannels),
                    static_cast<std::int64_t>(kAnchors)};
    tensor.dtype = DataType::kFloat32;
    tensor.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, tensor.buffer);
    ASSERT_TRUE(tensor.buffer->CopyFromHost(data.data(), data.size() * sizeof(float)));

    PostprocessInput input;
    input.tensor = tensor;
    std::vector<FrameStamp> stamps;
    std::vector<FrameRef> frameRefs;
    for (std::size_t b = 0; b < kBatch; ++b) {
        FrameStamp stamp;
        stamp.key.sourceId = 21u + static_cast<std::uint32_t>(b);
        stamp.key.epoch = 3u;
        stamp.key.frameIndex = 100u + b;
        stamp.key.routeEpoch = 2u;
        stamp.ptsUs = 1000 + static_cast<std::int64_t>(b);

        auto record = std::make_shared<FrameRecord>();
        record->stamp = stamp;
        FrameRef frameRef = record;

        PostprocessItem item;
        item.stamp = stamp;
        item.frameRef = frameRef;
        input.items.push_back(item);
        stamps.push_back(stamp);
        frameRefs.push_back(frameRef);
    }
    input.hasRouteIds = false;

    PostprocessConfig config;
    config.kind = PostprocessKind::kPose;
    config.scoreThreshold = 0.25f;
    config.nmsIouThreshold = 0.45f;
    config.maxDetections = 100;
    PostprocessOp op(config);

    const std::shared_ptr<GpuStream> stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);
    GpuMemoryPool pool(0);
    const std::shared_ptr<PostprocessJob> job = op.Submit(input, *stream, pool);
    ASSERT_NE(nullptr, job);
    PostprocessOutput output = op.WaitAndComplete(*job);
    ASSERT_EQ(PostprocessKind::kPose, output.kind);
    ASSERT_EQ(kBatch, output.poses.size());

    for (std::size_t b = 0; b < kBatch; ++b) {
        SCOPED_TRACE(b);
        const PoseResult& result = output.poses[b];
        EXPECT_EQ(stamps[b].key.frameIndex, result.frameId);
        EXPECT_EQ(stamps[b].key.sourceId, result.streamId);
        EXPECT_EQ(stamps[b], result.stamp);
        EXPECT_EQ(frameRefs[b].get(), result.frameRef.get());
        EXPECT_EQ(0, result.transform.srcWidth);
        EXPECT_EQ(0, result.transform.srcHeight);
        EXPECT_FLOAT_EQ(1.0f, result.transform.scaleX);
        EXPECT_FLOAT_EQ(1.0f, result.transform.scaleY);
        EXPECT_FLOAT_EQ(0.0f, result.transform.offsetX);
        EXPECT_FLOAT_EQ(0.0f, result.transform.offsetY);

        ASSERT_EQ(1u, result.poses.size());
        const PoseDetection& pose = result.poses[0];
        const float shift = 100.0f * static_cast<float>(b);
        EXPECT_NEAR(expectedScores[b], pose.score, 1e-5f);
        const float halfShrink = 5.0f * static_cast<float>(b);
        EXPECT_NEAR(80.0f + shift + halfShrink, pose.box.x1, 1e-4f);
        EXPECT_NEAR(90.0f + shift + halfShrink, pose.box.y1, 1e-4f);
        EXPECT_NEAR(120.0f + shift - halfShrink, pose.box.x2, 1e-4f);
        EXPECT_NEAR(150.0f + shift - halfShrink, pose.box.y2, 1e-4f);
        ASSERT_EQ(kKeypoints, pose.keypoints.size());
        EXPECT_NEAR(100.0f + shift, pose.keypoints[0].x, 1e-4f);
        EXPECT_NEAR(125.0f + shift, pose.keypoints[0].y, 1e-4f);
        EXPECT_NEAR(0.50f + 0.10f * static_cast<float>(b), pose.keypoints[0].score, 1e-5f);
        EXPECT_NEAR(116.0f + shift, pose.keypoints[16].x, 1e-4f);
        EXPECT_NEAR(157.0f + shift, pose.keypoints[16].y, 1e-4f);
        EXPECT_NEAR(0.66f + 0.10f * static_cast<float>(b), pose.keypoints[16].score, 1e-5f);
    }
}

#if NF_GPU_HAS_TENSORRT

constexpr std::size_t kPoseImageSize = 640;
constexpr std::size_t kPoseImagePlane = kPoseImageSize * kPoseImageSize;
constexpr std::size_t kPoseImageBytes = kPoseImagePlane * 3;
constexpr std::size_t kPoseInputElements = 3 * kPoseImagePlane;

std::string GetEnvString(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

bool FileExists(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return file.good();
}

std::string LocatePoseAsset(const std::vector<const char*>& envNames,
                            const std::string& relativePath) {
    for (const char* envName : envNames) {
        const std::string value = GetEnvString(envName);
        if (!value.empty()) {
            return value;
        }
    }
    const std::array<std::string, 4> prefixes = {"", "../", "../../", "../../../"};
    for (const std::string& prefix : prefixes) {
        const std::string candidate = prefix + relativePath;
        if (FileExists(candidate)) {
            return candidate;
        }
    }
    return std::string();
}

std::vector<unsigned char> ReadBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.good()) {
        return std::vector<unsigned char>();
    }
    const std::streamoff size = static_cast<std::streamoff>(file.tellg());
    if (size <= 0) {
        return std::vector<unsigned char>();
    }
    file.seekg(0, std::ios::beg);
    std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
    if (!file.read(reinterpret_cast<char*>(bytes.data()),
                   static_cast<std::streamsize>(size))) {
        return std::vector<unsigned char>();
    }
    return bytes;
}

std::vector<float> PoseTestImageNchw(const std::vector<unsigned char>& rgb, bool mirror) {
    std::vector<float> nchw(kPoseInputElements, 0.0f);
    for (std::size_t y = 0; y < kPoseImageSize; ++y) {
        for (std::size_t x = 0; x < kPoseImageSize; ++x) {
            const std::size_t srcX = mirror ? (kPoseImageSize - 1u - x) : x;
            const std::size_t pixel = (y * kPoseImageSize + srcX) * 3u;
            const std::size_t offset = y * kPoseImageSize + x;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                nchw[channel * kPoseImagePlane + offset] =
                    static_cast<float>(rgb[pixel + channel]) * (1.0f / 255.0f);
            }
        }
    }
    return nchw;
}

FrameStamp MakePoseStamp(std::uint64_t frameIndex, std::uint32_t sourceId) {
    FrameStamp stamp;
    stamp.key.sourceId = sourceId;
    stamp.key.epoch = 7u;
    stamp.key.frameIndex = frameIndex;
    stamp.key.routeEpoch = 5u;
    stamp.ptsUs = 1000000 + static_cast<std::int64_t>(frameIndex) * 33333;
    return stamp;
}

FrameRef MakePoseFrameRef(const FrameStamp& stamp) {
    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    return record;
}

PostprocessConfig PoseGoldenConfig() {
    PostprocessConfig config;
    config.kind = PostprocessKind::kPose;
    config.scoreThreshold = 0.5f;
    config.nmsIouThreshold = 0.45f;
    config.maxDetections = 100;
    return config;
}

void ValidatePoseEngineIo(const ModelEngine& engine, bool dynamicBatch) {
    const std::vector<TensorBindingSpec> inputs = engine.GetInputSpecs();
    const std::vector<TensorBindingSpec> outputs = engine.GetOutputSpecs();
    ASSERT_EQ(1u, inputs.size());
    ASSERT_EQ(1u, outputs.size());
    ASSERT_EQ(4u, inputs[0].shape.size());
    ASSERT_EQ(3u, outputs[0].shape.size());
    EXPECT_EQ(DataType::kFloat32, inputs[0].dtype);
    EXPECT_EQ(DataType::kFloat32, outputs[0].dtype);
    EXPECT_EQ(3, inputs[0].shape[1]);
    EXPECT_EQ(kChannels, static_cast<std::size_t>(outputs[0].shape[1]));
    if (dynamicBatch) {
        EXPECT_EQ(-1, inputs[0].shape[0]);
        // Ultralytics dynamic export also marks H/W and the output anchor
        // dimension dynamic. TensorRT still pins the execution profile to
        // 640x640, which RunPoseInference exercises with concrete shapes.
        EXPECT_TRUE(inputs[0].shape[2] == static_cast<std::int64_t>(kPoseImageSize) ||
                    inputs[0].shape[2] == -1);
        EXPECT_TRUE(inputs[0].shape[3] == static_cast<std::int64_t>(kPoseImageSize) ||
                    inputs[0].shape[3] == -1);
        EXPECT_TRUE(outputs[0].shape[2] == static_cast<std::int64_t>(kAnchors) ||
                    outputs[0].shape[2] == -1);
    } else {
        EXPECT_EQ(1, inputs[0].shape[0]);
        EXPECT_EQ(static_cast<std::int64_t>(kPoseImageSize), inputs[0].shape[2]);
        EXPECT_EQ(static_cast<std::int64_t>(kPoseImageSize), inputs[0].shape[3]);
        EXPECT_EQ(static_cast<std::int64_t>(kAnchors), outputs[0].shape[2]);
    }
}

ErrorCode RunPoseInference(ModelEngine& engine,
                           InferContext& context,
                           const std::vector<const std::vector<float>*>& frames,
                           GpuTensor& output,
                           std::string& error) {
    const std::vector<TensorBindingSpec> specs = engine.GetInputSpecs();
    if (specs.size() != 1u || specs[0].shape.size() != 4u ||
        specs[0].shape[1] != 3 ||
        (specs[0].shape[2] != static_cast<std::int64_t>(kPoseImageSize) &&
         specs[0].shape[2] != -1) ||
        (specs[0].shape[3] != static_cast<std::int64_t>(kPoseImageSize) &&
         specs[0].shape[3] != -1)) {
        error = "pose engine does not expose a single NCHW 3x640x640 float input";
        return ErrorCode::FAILURE;
    }
    if (frames.empty()) {
        error = "pose inference called with an empty batch";
        return ErrorCode::FAILURE;
    }

    const std::size_t batch = frames.size();
    if (batch > static_cast<std::size_t>(engine.MaxBatchSize())) {
        error = "pose inference batch exceeds ModelEngine::MaxBatchSize()";
        return ErrorCode::FAILURE;
    }
    std::vector<float> host(batch * kPoseInputElements, 0.0f);
    for (std::size_t b = 0; b < batch; ++b) {
        if (frames[b] == nullptr || frames[b]->size() != kPoseInputElements) {
            error = "pose inference received an invalid host input";
            return ErrorCode::FAILURE;
        }
        std::copy(frames[b]->begin(), frames[b]->end(),
                  host.begin() + static_cast<std::ptrdiff_t>(b * kPoseInputElements));
    }

    GpuTensor input;
    input.name = specs[0].name;
    input.shape = {static_cast<std::int64_t>(batch), 3,
                   static_cast<std::int64_t>(kPoseImageSize),
                   static_cast<std::int64_t>(kPoseImageSize)};
    input.dtype = DataType::kFloat32;
    input.buffer =
        GpuBuffer::Allocate(host.size() * sizeof(float), 0, MemoryType::kDevice);
    if (!input.buffer) {
        error = "failed to allocate pose input buffer";
        return ErrorCode::FAILURE;
    }
    if (!input.buffer->CopyFromHost(host.data(), host.size() * sizeof(float))) {
        error = "failed to copy pose input to device";
        return ErrorCode::FAILURE;
    }

    std::vector<GpuTensor> inputs(1, input);
    std::vector<GpuTensor> outputs;
    ErrorCode result = context.Submit(inputs, outputs);
    if (result != ErrorCode::SUCCESS) {
        error = "InferContext::Submit failed: " + context.GetLastError();
        return result;
    }
    result = context.Wait();
    if (result != ErrorCode::SUCCESS) {
        error = "InferContext::Wait failed: " + context.GetLastError();
        return result;
    }
    if (outputs.size() != 1u || !outputs[0].buffer) {
        error = "pose inference did not return one output tensor";
        return ErrorCode::FAILURE;
    }
    output = outputs[0];
    if (output.dtype != DataType::kFloat32 || output.shape.size() != 3u ||
        output.shape[0] != static_cast<std::int64_t>(batch) ||
        output.shape[1] != static_cast<std::int64_t>(kChannels) ||
        output.shape[2] != static_cast<std::int64_t>(kAnchors)) {
        error = "pose inference returned an unexpected output shape or dtype";
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

PoseBatchResult DecodePoseBatch(const GpuTensor& output,
                                const std::vector<FrameStamp>& stamps,
                                const std::vector<FrameRef>& frameRefs,
                                GpuStream& stream,
                                GpuMemoryPool& pool,
                                const PostprocessConfig& config) {
    PostprocessInput input;
    input.tensor = output;
    input.hasRouteIds = false;
    input.items.resize(stamps.size());
    for (std::size_t i = 0; i < stamps.size(); ++i) {
        input.items[i].stamp = stamps[i];
        input.items[i].frameRef = frameRefs[i];
    }

    PostprocessOp op(config);
    const std::shared_ptr<PostprocessJob> job = op.Submit(input, stream, pool);
    if (!job) {
        return PoseBatchResult();
    }
    return op.WaitAndComplete(*job).poses;
}

void ExpectPoseResultIdentity(const PoseResult& result,
                              const FrameStamp& stamp,
                              const FrameRef& frameRef) {
    EXPECT_EQ(stamp.key.frameIndex, result.frameId);
    EXPECT_EQ(stamp.key.sourceId, result.streamId);
    EXPECT_EQ(stamp, result.stamp);
    EXPECT_EQ(frameRef.get(), result.frameRef.get());
}

void ExpectPosesNear(const std::vector<PoseDetection>& actual,
                     const std::vector<PoseDetection>& expected,
                     float boxTolerance,
                     float keypointTolerance,
                     float scoreTolerance) {
    ASSERT_EQ(expected.size(), actual.size()) << "pose count differs";
    for (std::size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(i);
        const PoseDetection& a = actual[i];
        const PoseDetection& e = expected[i];
        EXPECT_NEAR(e.score, a.score, scoreTolerance);
        EXPECT_NEAR(e.box.x1, a.box.x1, boxTolerance);
        EXPECT_NEAR(e.box.y1, a.box.y1, boxTolerance);
        EXPECT_NEAR(e.box.x2, a.box.x2, boxTolerance);
        EXPECT_NEAR(e.box.y2, a.box.y2, boxTolerance);
        ASSERT_EQ(e.keypoints.size(), a.keypoints.size());
        for (std::size_t k = 0; k < e.keypoints.size(); ++k) {
            EXPECT_NEAR(e.keypoints[k].x, a.keypoints[k].x, keypointTolerance);
            EXPECT_NEAR(e.keypoints[k].y, a.keypoints[k].y, keypointTolerance);
            EXPECT_NEAR(e.keypoints[k].score, a.keypoints[k].score, scoreTolerance);
        }
    }
}

TEST(GpuPosePostprocessTest, DynamicPoseGoldenBatchesMatchB1) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    const std::string enginePath = LocatePoseAsset(
        {"NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE"}, "third_party/yolov8n-pose_dynamic.engine");
    if (enginePath.empty()) {
        GTEST_SKIP() << "No dynamic pose engine available; set "
                        "NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE or export it to "
                        "third_party/yolov8n-pose_dynamic.engine";
    }
    const std::string imagePath = LocatePoseAsset(
        {"NF_GPU_TENSORRT_POSE_TEST_IMAGE"}, "third_party/bus_640x640.rgb");
    if (imagePath.empty()) {
        GTEST_SKIP() << "No pose golden fixture image found; set NF_GPU_TENSORRT_POSE_TEST_IMAGE";
    }

    const std::vector<unsigned char> rgb = ReadBinaryFile(imagePath);
    ASSERT_EQ(kPoseImageBytes, rgb.size());
    const std::vector<std::vector<float>> frames = {
        PoseTestImageNchw(rgb, false),
        PoseTestImageNchw(rgb, true),
    };

    ModelEngine model;
    ModelEngineConfig config;
    config.backend = "tensorrt";
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 32;
    ASSERT_EQ(ErrorCode::SUCCESS, model.Load(config)) << model.GetLastError();
    ValidatePoseEngineIo(model, true);
    std::unique_ptr<InferContext> context = model.CreateContext();
    ASSERT_NE(nullptr, context) << model.GetLastError();

    const PostprocessConfig postConfig = PoseGoldenConfig();
    std::vector<PoseBatchResult> references;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const FrameStamp stamp = MakePoseStamp(100 + i, 200u + static_cast<std::uint32_t>(i));
        const FrameRef frameRef = MakePoseFrameRef(stamp);
        GpuTensor output;
        std::string error;
        ASSERT_EQ(ErrorCode::SUCCESS,
                  RunPoseInference(model, *context, {&frames[i]}, output, error))
            << error;
        const PoseBatchResult decoded =
            DecodePoseBatch(output, {stamp}, {frameRef}, context->GetStream(),
                            context->GetMemoryPool(), postConfig);
        ASSERT_EQ(1u, decoded.size());
        ExpectPoseResultIdentity(decoded[0], stamp, frameRef);
        references.push_back(decoded);
    }
    ASSERT_FALSE(references[0].empty())
        << "bus fixture should produce high-confidence poses";

    const std::array<std::size_t, 4> batchSizes = {1u, 2u, 8u, 32u};
    for (std::size_t batch : batchSizes) {
        std::vector<const std::vector<float>*> batchFrames;
        std::vector<FrameStamp> stamps;
        std::vector<FrameRef> frameRefs;
        batchFrames.reserve(batch);
        stamps.reserve(batch);
        frameRefs.reserve(batch);
        for (std::size_t b = 0; b < batch; ++b) {
            batchFrames.push_back(&frames[b % frames.size()]);
            const FrameStamp stamp =
                MakePoseStamp(1000 + b, 3000u + static_cast<std::uint32_t>(b));
            stamps.push_back(stamp);
            frameRefs.push_back(MakePoseFrameRef(stamp));
        }

        GpuTensor output;
        std::string error;
        ASSERT_EQ(ErrorCode::SUCCESS,
                  RunPoseInference(model, *context, batchFrames, output, error))
            << "batch " << batch << ": " << error;
        const PoseBatchResult decoded =
            DecodePoseBatch(output, stamps, frameRefs, context->GetStream(),
                            context->GetMemoryPool(), postConfig);
        ASSERT_EQ(batch, decoded.size()) << "batch " << batch;
        for (std::size_t b = 0; b < batch; ++b) {
            SCOPED_TRACE(batch);
            SCOPED_TRACE(b);
            ExpectPoseResultIdentity(decoded[b], stamps[b], frameRefs[b]);
            ExpectPosesNear(decoded[b].poses, references[b % frames.size()][0].poses,
                            0.5f, 0.5f, 0.01f);
        }
    }
}

TEST(GpuPosePostprocessTest, DynamicPoseB1MatchesLegacySingleFrameModule) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    const std::string dynamicEnginePath = LocatePoseAsset(
        {"NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE"}, "third_party/yolov8n-pose_dynamic.engine");
    if (dynamicEnginePath.empty()) {
        GTEST_SKIP() << "No dynamic pose engine available; set "
                        "NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE or export it to "
                        "third_party/yolov8n-pose_dynamic.engine";
    }
    const std::string staticEnginePath = LocatePoseAsset(
        {"NF_GPU_TENSORRT_POSE_STATIC_ENGINE"}, "third_party/yolov8n-pose.engine");
    if (staticEnginePath.empty()) {
        GTEST_SKIP() << "No static pose engine available; set "
                        "NF_GPU_TENSORRT_POSE_STATIC_ENGINE or place it at "
                        "third_party/yolov8n-pose.engine";
    }
    const std::string imagePath = LocatePoseAsset(
        {"NF_GPU_TENSORRT_POSE_TEST_IMAGE"}, "third_party/bus_640x640.rgb");
    if (imagePath.empty()) {
        GTEST_SKIP() << "No pose golden fixture image found; set NF_GPU_TENSORRT_POSE_TEST_IMAGE";
    }

    const std::vector<unsigned char> rgb = ReadBinaryFile(imagePath);
    ASSERT_EQ(kPoseImageBytes, rgb.size());
    const std::vector<float> frame = PoseTestImageNchw(rgb, false);

    ModelEngine dynamicModel;
    ModelEngineConfig dynamicConfig;
    dynamicConfig.backend = "tensorrt";
    dynamicConfig.modelPath = dynamicEnginePath;
    dynamicConfig.deviceId = 0;
    dynamicConfig.maxBatchSize = 32;
    ASSERT_EQ(ErrorCode::SUCCESS, dynamicModel.Load(dynamicConfig))
        << dynamicModel.GetLastError();
    ValidatePoseEngineIo(dynamicModel, true);
    std::unique_ptr<InferContext> dynamicContext = dynamicModel.CreateContext();
    ASSERT_NE(nullptr, dynamicContext) << dynamicModel.GetLastError();

    ModelEngine staticModel;
    ModelEngineConfig staticConfig;
    staticConfig.backend = "tensorrt";
    staticConfig.modelPath = staticEnginePath;
    staticConfig.deviceId = 0;
    staticConfig.maxBatchSize = 1;
    ASSERT_EQ(ErrorCode::SUCCESS, staticModel.Load(staticConfig))
        << staticModel.GetLastError();
    ValidatePoseEngineIo(staticModel, false);
    std::unique_ptr<InferContext> staticContext = staticModel.CreateContext();
    ASSERT_NE(nullptr, staticContext) << staticModel.GetLastError();

    const FrameStamp stamp = MakePoseStamp(77, 3);
    const FrameRef frameRef = MakePoseFrameRef(stamp);

    GpuTensor dynamicOutput;
    std::string error;
    ASSERT_EQ(ErrorCode::SUCCESS,
              RunPoseInference(dynamicModel, *dynamicContext, {&frame}, dynamicOutput, error))
        << error;
    const PoseBatchResult dynamicDecoded =
        DecodePoseBatch(dynamicOutput, {stamp}, {frameRef}, dynamicContext->GetStream(),
                        dynamicContext->GetMemoryPool(), PoseGoldenConfig());
    ASSERT_EQ(1u, dynamicDecoded.size());
    ExpectPoseResultIdentity(dynamicDecoded[0], stamp, frameRef);
    ASSERT_FALSE(dynamicDecoded[0].poses.empty())
        << "bus fixture should produce high-confidence poses";

    GpuTensor staticOutput;
    ASSERT_EQ(ErrorCode::SUCCESS,
              RunPoseInference(staticModel, *staticContext, {&frame}, staticOutput, error))
        << error;
    staticOutput.frameId = stamp.key.frameIndex;
    staticOutput.streamId = stamp.key.sourceId;
    staticOutput.stamp = stamp;
    staticOutput.frameRef = frameRef;
    const FramePoses legacy =
        RunPosePostprocessFromTensor(staticOutput, 0.5f, 0.45f, 100);
    EXPECT_EQ(stamp.key.frameIndex, legacy.frameId);
    EXPECT_EQ(stamp.key.sourceId, legacy.streamId);
    EXPECT_EQ(stamp, legacy.stamp);
    EXPECT_EQ(frameRef.get(), legacy.frameRef.get());
    ASSERT_FALSE(legacy.poses.empty())
        << "bus fixture should produce high-confidence poses";

    ExpectPosesNear(dynamicDecoded[0].poses, legacy.poses, 1.0f, 1.0f, 0.02f);
}

#endif

} // namespace

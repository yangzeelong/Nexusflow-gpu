#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/inference/TensorRtInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#if NF_GPU_HAS_TENSORRT

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

std::string GetEnginePathFromEnv(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
}

GpuTensor MakeTensor(std::vector<std::int64_t> shape, const std::vector<float>& values, std::uint64_t frameId) {
    GpuTensor tensor;
    tensor.name = "input";
    tensor.shape = std::move(shape);
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = frameId;
    tensor.buffer = GpuBuffer::Allocate(values.size() * sizeof(float), 0, MemoryType::kDevice);
    if (tensor.buffer) {
        tensor.buffer->CopyFromHost(values.data(), values.size() * sizeof(float));
    }
    return tensor;
}

std::vector<float> CopyTensorToHost(const GpuTensor& tensor, GpuStream& stream) {
    std::vector<float> host(tensor.buffer->SizeBytes() / sizeof(float), 0.0f);
    EXPECT_TRUE(tensor.buffer->CopyToHost(host.data(), host.size() * sizeof(float), &stream));
    EXPECT_TRUE(stream.Synchronize());
    return host;
}

/// Pre-populates the caller's output vector so a rejected InferAsync call can be
/// verified to leave it untouched.
GpuTensor MakeSentinelTensor() {
    GpuTensor sentinel;
    sentinel.name = "sentinel";
    sentinel.shape = {1};
    sentinel.dtype = DataType::kFloat32;
    sentinel.buffer = GpuBuffer::Allocate(sizeof(float), 0, MemoryType::kDevice);
    return sentinel;
}

class TensorCaptureSink : public GpuModuleBase {
public:
    TensorCaptureSink(std::string name, std::promise<std::vector<float>>& promise)
        : GpuModuleBase(std::move(name)), m_promise(promise) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        ASSERT_TRUE(WaitInputReady(tensor.readyEvent));
        std::vector<float> host(tensor.buffer->SizeBytes() / sizeof(float), 0.0f);
        ASSERT_TRUE(tensor.buffer->CopyToHost(host.data(), host.size() * sizeof(float), &stream));
        ASSERT_TRUE(stream.Synchronize());
        m_promise.set_value(std::move(host));
    }

private:
    std::promise<std::vector<float>>& m_promise;
};

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

TEST(GpuTensorRtTest, StaticEngineRunsAsyncInference) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 1;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));
    ASSERT_TRUE(engine.IsLoaded());

    const auto inputSpecs = engine.GetInputSpecs();
    const auto outputSpecs = engine.GetOutputSpecs();
    ASSERT_EQ(1u, inputSpecs.size());
    ASSERT_EQ(1u, outputSpecs.size());
    EXPECT_EQ("input", inputSpecs[0].name);
    EXPECT_EQ(DataType::kFloat32, inputSpecs[0].dtype);
    EXPECT_EQ((std::vector<std::int64_t>{1, 3, 4, 4}), inputSpecs[0].shape);
    EXPECT_EQ("mul_out", outputSpecs[0].name);

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    std::vector<float> inputValues(48);
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        inputValues[i] = static_cast<float>(i) * 0.5f - 3.0f;
    }
    GpuTensor input = MakeTensor({1, 3, 4, 4}, inputValues, 5);
    ASSERT_NE(nullptr, input.buffer);

    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.InferAsync({input}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    ASSERT_TRUE(outputs[0].IsValid());
    EXPECT_EQ((std::vector<std::int64_t>{1, 3, 4, 4}), outputs[0].shape);

    const std::vector<float> hostOut = CopyTensorToHost(outputs[0], *stream);
    ASSERT_EQ(inputValues.size(), hostOut.size());
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        EXPECT_NEAR(inputValues[i] * 2.0f, hostOut[i], 1e-4f) << "index " << i;
    }

    engine.Unload();
    EXPECT_FALSE(engine.IsLoaded());
}

TEST(GpuTensorRtTest, DynamicBatchEnginePacksInputs) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    std::vector<float> valuesA(48, 1.0f);
    std::vector<float> valuesB(48, 2.0f);
    GpuTensor inputA = MakeTensor({1, 3, 4, 4}, valuesA, 11);
    GpuTensor inputB = MakeTensor({1, 3, 4, 4}, valuesB, 12);
    ASSERT_NE(nullptr, inputA.buffer);
    ASSERT_NE(nullptr, inputB.buffer);

    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.InferAsync({inputA, inputB}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    ASSERT_TRUE(outputs[0].IsValid());
    ASSERT_EQ(4u, outputs[0].shape.size());
    EXPECT_EQ(2, outputs[0].shape[0]);
    EXPECT_EQ(3, outputs[0].shape[1]);
    EXPECT_EQ(4, outputs[0].shape[2]);
    EXPECT_EQ(4, outputs[0].shape[3]);

    const std::vector<float> hostOut = CopyTensorToHost(outputs[0], *stream);
    ASSERT_EQ(2u * 48u, hostOut.size());
    for (std::size_t i = 0; i < 48u; ++i) {
        EXPECT_NEAR(2.0f, hostOut[i], 1e-4f) << "batch 0 index " << i;
        EXPECT_NEAR(4.0f, hostOut[48u + i], 1e-4f) << "batch 1 index " << i;
    }
}

TEST(GpuTensorRtTest, RejectsInputShapeBufferMismatch) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    // Shape declares 1x3x4x4 (48 floats) while the buffer only holds 24 floats.
    std::vector<float> shortValues(24, 1.0f);
    GpuTensor mismatched = MakeTensor({1, 3, 4, 4}, shortValues, 41);
    ASSERT_NE(nullptr, mismatched.buffer);
    ASSERT_EQ(24u * sizeof(float), mismatched.buffer->SizeBytes());

    auto makeSentinel = []() {
        GpuTensor sentinel;
        sentinel.name = "sentinel";
        sentinel.shape = {1};
        sentinel.dtype = DataType::kFloat32;
        sentinel.buffer = GpuBuffer::Allocate(sizeof(float), 0, MemoryType::kDevice);
        return sentinel;
    };

    std::vector<GpuTensor> outputs;
    outputs.push_back(makeSentinel());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync({mismatched}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // Batched packing mode must reject an undersized item as well.
    std::vector<float> fullValues(48, 2.0f);
    GpuTensor valid = MakeTensor({1, 3, 4, 4}, fullValues, 42);
    ASSERT_NE(nullptr, valid.buffer);
    outputs.clear();
    outputs.push_back(makeSentinel());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync({valid, mismatched}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);
}

TEST(GpuTensorRtTest, RejectsBatchedItemWithMultipleFrames) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    // Batched items must be single frames. Both items declare shape[0] == 2, so
    // they agree on ExpectedBytes and own large enough buffers; the batch-dim
    // check is the only validation that can reject this batch.
    std::vector<float> firstValues(96, 1.0f);
    GpuTensor firstMultiFrame = MakeTensor({2, 3, 4, 4}, firstValues, 61);
    ASSERT_NE(nullptr, firstMultiFrame.buffer);
    ASSERT_EQ(96u * sizeof(float), firstMultiFrame.buffer->SizeBytes());

    std::vector<float> secondValues(96, 2.0f);
    GpuTensor secondMultiFrame = MakeTensor({2, 3, 4, 4}, secondValues, 62);
    ASSERT_NE(nullptr, secondMultiFrame.buffer);
    ASSERT_EQ(96u * sizeof(float), secondMultiFrame.buffer->SizeBytes());

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync({firstMultiFrame, secondMultiFrame}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);
}

TEST(GpuTensorRtTest, RejectsBatchedItemsWithMismatchedExpectedBytes) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    // Second item declares a smaller shape (12 floats) but owns an oversized
    // 96-float buffer, so the failure must come from the per-item expected-bytes
    // mismatch rather than from the undersized-buffer branch.
    std::vector<float> validValues(48, 1.0f);
    GpuTensor valid = MakeTensor({1, 3, 4, 4}, validValues, 71);
    ASSERT_NE(nullptr, valid.buffer);

    std::vector<float> oversizedValues(96, 2.0f);
    GpuTensor smallerShape = MakeTensor({1, 3, 2, 2}, oversizedValues, 72);
    ASSERT_NE(nullptr, smallerShape.buffer);
    ASSERT_EQ(96u * sizeof(float), smallerShape.buffer->SizeBytes());
    ASSERT_EQ(12u * sizeof(float), smallerShape.ExpectedBytes());

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync({valid, smallerShape}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);
}

TEST(GpuTensorRtTest, RejectsUnshapedInputWithMismatchedDtype) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 1;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    // Non-batched path with an empty shape: byte counts are not inferred for
    // dynamic dims, but the dtype must still match the engine binding.
    std::vector<float> values(48, 1.0f);
    GpuTensor unshaped = MakeTensor({}, values, 81);
    ASSERT_NE(nullptr, unshaped.buffer);
    ASSERT_TRUE(unshaped.shape.empty());
    unshaped.dtype = DataType::kFloat16;

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync({unshaped}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);
}

TEST(GpuTensorRtTest, MultiOutputEngineProducesNamedTensors) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_MULTI_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_MULTI_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 1;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));
    EXPECT_EQ(2u, engine.GetOutputSpecs().size());

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);
    std::vector<float> inputValues(48);
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        inputValues[i] = static_cast<float>(i);
    }
    GpuTensor input = MakeTensor({1, 3, 4, 4}, inputValues, 21);
    ASSERT_NE(nullptr, input.buffer);

    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.InferAsync({input}, outputs, *stream));
    ASSERT_EQ(2u, outputs.size());
    std::string name0 = outputs[0].name;
    std::string name1 = outputs[1].name;
    EXPECT_TRUE((name0 == "mul_out" && name1 == "add_out") || (name0 == "add_out" && name1 == "mul_out"));

    for (std::size_t o = 0; o < outputs.size(); ++o) {
        const std::vector<float> hostOut = CopyTensorToHost(outputs[o], *stream);
        ASSERT_EQ(inputValues.size(), hostOut.size());
        const bool isMul = outputs[o].name == "mul_out";
        for (std::size_t i = 0; i < inputValues.size(); ++i) {
            const float expected = isMul ? inputValues[i] * 2.0f : inputValues[i] + 1.0f;
            EXPECT_NEAR(expected, hostOut[i], 1e-4f) << outputs[o].name << " index " << i;
        }
    }
}

TEST(GpuTensorRtTest, GpuInferModulePipelineWithTensorRtBackend) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();
    ASSERT_TRUE(InferenceEngineFactory::GetInstance().HasBackend("tensorrt"));

    Config cfg;
    cfg.Add("backend", std::string("tensorrt"));
    cfg.Add("modelPath", enginePath);
    cfg.Add("maxBatchSize", 1);

    auto src = std::make_shared<PassiveSource>("src");
    auto infer = std::make_shared<GpuInferModule>("trt_infer");
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(cfg));
    EXPECT_EQ("tensorrt", infer->GetBackendName());

    std::promise<std::vector<float>> promise;
    auto future = promise.get_future();
    auto sink = std::make_shared<TensorCaptureSink>("sink", promise);

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    std::vector<float> inputValues(48);
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        inputValues[i] = static_cast<float>(i) * 0.25f;
    }
    GpuTensor input = MakeTensor({1, 3, 4, 4}, inputValues, 31);
    ASSERT_NE(nullptr, input.buffer);
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(input))));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(10)));

    const std::vector<float> outputValues = future.get();
    ASSERT_EQ(inputValues.size(), outputValues.size());
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        EXPECT_NEAR(inputValues[i] * 2.0f, outputValues[i], 1e-4f) << "index " << i;
    }

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuTensorRtTest, RejectsDynamicBatchItemsWithMismatchedShapes) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    TensorRtInferenceEngine engine;
    InferenceEngineConfig config;
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config));

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    // Both items are single-frame FP32 tensors with identical ExpectedBytes (48 floats)
    // and identical buffer sizes, differing only in spatial shape ({1,3,4,4} vs {1,3,2,8}).
    std::vector<float> valuesA(48, 1.0f);
    std::vector<float> valuesB(48, 2.0f);
    GpuTensor itemA = MakeTensor({1, 3, 4, 4}, valuesA, 91);
    GpuTensor itemB = MakeTensor({1, 3, 2, 8}, valuesB, 92);
    ASSERT_NE(nullptr, itemA.buffer);
    ASSERT_NE(nullptr, itemB.buffer);
    ASSERT_EQ(itemA.ExpectedBytes(), itemB.ExpectedBytes());
    ASSERT_EQ(itemA.buffer->SizeBytes(), itemB.buffer->SizeBytes());
    ASSERT_NE(itemA.shape, itemB.shape);

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync({itemA, itemB}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);
}

TEST(GpuTensorRtTest, RejectsBatchExceedingProfileMaxBatchWithoutClobberingOutputs) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // tiny_dynamic.engine optimization profile has kMAX batch == 4.
    TensorRtInferenceEngine engine;
    InferenceEngineConfig overConfig;
    overConfig.modelPath = enginePath;
    overConfig.deviceId = 0;
    overConfig.maxBatchSize = 5;
    EXPECT_EQ(ErrorCode::FAILURE, engine.Load(overConfig));
    EXPECT_FALSE(engine.IsLoaded());

    InferenceEngineConfig validConfig;
    validConfig.modelPath = enginePath;
    validConfig.deviceId = 0;
    validConfig.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(validConfig));
    ASSERT_TRUE(engine.IsLoaded());

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    // 1. Batched packing mode with 5 single-frame items exceeds maxBatchSize (4).
    std::vector<GpuTensor> fiveInputs;
    std::vector<float> singleValues(48, 1.5f);
    for (int i = 0; i < 5; ++i) {
        GpuTensor t = MakeTensor({1, 3, 4, 4}, singleValues, static_cast<std::uint64_t>(101 + i));
        ASSERT_NE(nullptr, t.buffer);
        fiveInputs.push_back(std::move(t));
    }

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync(fiveInputs, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // 2. Single pre-batched tensor with batch dim 5 exceeds profile/configured maxBatchSize (4).
    std::vector<float> fiveBatchValues(5u * 48u, 2.0f);
    GpuTensor oversizedBatch = MakeTensor({5, 3, 4, 4}, fiveBatchValues, 110);
    ASSERT_NE(nullptr, oversizedBatch.buffer);
    outputs.clear();
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer);
    EXPECT_EQ(ErrorCode::FAILURE, engine.InferAsync({oversizedBatch}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // 3. Verify valid inference still succeeds after rejected calls.
    outputs.clear();
    ASSERT_EQ(ErrorCode::SUCCESS, engine.InferAsync({fiveInputs[0]}, outputs, *stream));
    ASSERT_EQ(1u, outputs.size());
    const std::vector<float> hostOut = CopyTensorToHost(outputs[0], *stream);
    ASSERT_EQ(48u, hostOut.size());
    EXPECT_NEAR(3.0f, hostOut[0], 1e-4f);
}

}  // namespace

#endif  // NF_GPU_HAS_TENSORRT

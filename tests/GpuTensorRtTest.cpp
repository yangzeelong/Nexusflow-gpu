#include <nexusflow_gpu/GpuExtension.hpp>

#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuStream.hpp"
#include "inference/InferContext.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "inference/ModelEngine.hpp"
#include "ops/IPostprocessor.hpp"
#include "ops/PostprocessorFactory.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/infer/GpuInferModule.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

std::string GetEnginePathFromEnv(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
}

GpuTensor MakeTensor(std::vector<std::int64_t> shape,
                     const std::vector<float>& values,
                     std::uint64_t frameId,
                     const std::string& name = "input") {
    GpuTensor tensor;
    tensor.name = name;
    tensor.shape = std::move(shape);
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = frameId;
    tensor.buffer = GpuBuffer::Allocate(values.size() * sizeof(float), 0, MemoryType::kDevice);
    if (tensor.buffer) {
        EXPECT_TRUE(tensor.buffer->CopyFromHost(values.data(), values.size() * sizeof(float)));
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

ModelEngineConfig MakeTrtConfig(const std::string& enginePath, int maxBatchSize) {
    ModelEngineConfig config;
    config.backend = "tensorrt";
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = maxBatchSize;
    return config;
}

TEST(GpuTensorRtTest, StaticEngineRunsAsyncInference) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 1))) << engine.GetLastError();
    ASSERT_TRUE(engine.IsLoaded());
    EXPECT_EQ("tensorrt", engine.BackendName());

    const std::vector<TensorBindingSpec> inputSpecs = engine.GetInputSpecs();
    const std::vector<TensorBindingSpec> outputSpecs = engine.GetOutputSpecs();
    ASSERT_EQ(1u, inputSpecs.size());
    ASSERT_EQ(1u, outputSpecs.size());
    EXPECT_EQ("input", inputSpecs[0].name);
    EXPECT_EQ(DataType::kFloat32, inputSpecs[0].dtype);
    EXPECT_EQ((std::vector<std::int64_t>{1, 3, 4, 4}), inputSpecs[0].shape);
    EXPECT_EQ("mul_out", outputSpecs[0].name);

    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get()) << engine.GetLastError();

    std::vector<float> inputValues(48u);
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        inputValues[i] = static_cast<float>(i) * 0.5f - 3.0f;
    }
    GpuTensor input = MakeTensor({1, 3, 4, 4}, inputValues, 5u);
    ASSERT_NE(nullptr, input.buffer.get());

    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({input}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
    ASSERT_EQ(1u, outputs.size());
    ASSERT_TRUE(outputs[0].IsValid());
    EXPECT_EQ((std::vector<std::int64_t>{1, 3, 4, 4}), outputs[0].shape);

    const std::vector<float> hostOut = CopyTensorToHost(outputs[0], context->GetStream());
    ASSERT_EQ(inputValues.size(), hostOut.size());
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        EXPECT_NEAR(inputValues[i] * 2.0f, hostOut[i], 1e-4f) << "index " << i;
    }
}

TEST(GpuTensorRtTest, DynamicBatchEngineRunsBatchesOneToFour) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 4))) << engine.GetLastError();
    const std::vector<TensorBindingSpec> inputSpecs = engine.GetInputSpecs();
    ASSERT_EQ(1u, inputSpecs.size());
    EXPECT_EQ((std::vector<std::int64_t>{1, 3, 4, 4}), inputSpecs[0].minShape);
    EXPECT_EQ((std::vector<std::int64_t>{4, 3, 4, 4}), inputSpecs[0].maxShape);

    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get()) << engine.GetLastError();

    // Run batch 2 with distinct values per batch slice (slice 0 = 1.0, slice 1 = 2.0).
    std::vector<float> batch2Values(2u * 48u, 1.0f);
    for (std::size_t i = 48u; i < batch2Values.size(); ++i) {
        batch2Values[i] = 2.0f;
    }
    GpuTensor inputB2 = MakeTensor({2, 3, 4, 4}, batch2Values, 11u);
    ASSERT_NE(nullptr, inputB2.buffer.get());

    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({inputB2}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    ASSERT_TRUE(outputs[0].IsValid());
    EXPECT_EQ((std::vector<std::int64_t>{2, 3, 4, 4}), outputs[0].shape);

    const std::vector<float> hostOutB2 = CopyTensorToHost(outputs[0], context->GetStream());
    ASSERT_EQ(2u * 48u, hostOutB2.size());
    for (std::size_t i = 0; i < 48u; ++i) {
        EXPECT_NEAR(2.0f, hostOutB2[i], 1e-4f) << "batch 0 index " << i;
        EXPECT_NEAR(4.0f, hostOutB2[48u + i], 1e-4f) << "batch 1 index " << i;
    }

    // Also verify batch 1 and max batch 4 on the same context.
    std::vector<float> batch1Values(48u, 3.0f);
    GpuTensor inputB1 = MakeTensor({1, 3, 4, 4}, batch1Values, 12u);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({inputB1}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    EXPECT_EQ((std::vector<std::int64_t>{1, 3, 4, 4}), outputs[0].shape);
    const std::vector<float> hostOutB1 = CopyTensorToHost(outputs[0], context->GetStream());
    ASSERT_EQ(48u, hostOutB1.size());
    EXPECT_NEAR(6.0f, hostOutB1[0], 1e-4f);

    std::vector<float> batch4Values(4u * 48u, 0.5f);
    GpuTensor inputB4 = MakeTensor({4, 3, 4, 4}, batch4Values, 13u);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({inputB4}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    EXPECT_EQ((std::vector<std::int64_t>{4, 3, 4, 4}), outputs[0].shape);
    const std::vector<float> hostOutB4 = CopyTensorToHost(outputs[0], context->GetStream());
    ASSERT_EQ(4u * 48u, hostOutB4.size());
    EXPECT_NEAR(1.0f, hostOutB4[0], 1e-4f);
    EXPECT_NEAR(1.0f, hostOutB4[4u * 48u - 1u], 1e-4f);
}

TEST(GpuTensorRtTest, RejectsInputShapeBufferMismatchWithoutPoisoningContext) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 4))) << engine.GetLastError();
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    // Shape declares 1x3x4x4 (48 floats) while the buffer only holds 24 floats.
    std::vector<float> shortValues(24u, 1.0f);
    GpuTensor mismatched = MakeTensor({1, 3, 4, 4}, shortValues, 41u);
    ASSERT_NE(nullptr, mismatched.buffer.get());
    ASSERT_EQ(24u * sizeof(float), mismatched.buffer->SizeBytes());

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer.get());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({mismatched}, outputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // A valid submission still succeeds after the rejected parameter error.
    std::vector<float> validValues(48u, 2.0f);
    GpuTensor valid = MakeTensor({1, 3, 4, 4}, validValues, 42u);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({valid}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    const std::vector<float> hostOut = CopyTensorToHost(outputs[0], context->GetStream());
    ASSERT_EQ(48u, hostOut.size());
    EXPECT_NEAR(4.0f, hostOut[0], 1e-4f);
}

TEST(GpuTensorRtTest, RejectsWrongInputCountAndWrongTensorName) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 4))) << engine.GetLastError();
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    std::vector<float> values(48u, 1.0f);
    GpuTensor validA = MakeTensor({1, 3, 4, 4}, values, 61u);
    GpuTensor validB = MakeTensor({1, 3, 4, 4}, values, 62u);

    // Passing two tensors to a single-input engine must fail without poisoning.
    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({validA, validB}, outputs));
    EXPECT_FALSE(context->IsFailed());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // Passing wrong tensor name must fail without poisoning.
    GpuTensor wrongName = MakeTensor({1, 3, 4, 4}, values, 63u, "wrong_input_name");
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongName}, outputs));
    EXPECT_FALSE(context->IsFailed());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);
}

TEST(GpuTensorRtTest, RejectsSpatialShapeMismatchEvenWithOversizedBuffer) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 4))) << engine.GetLastError();
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    // Declares {1,3,2,2} (12 floats) on an oversized 96-float buffer.
    std::vector<float> oversizedValues(96u, 2.0f);
    GpuTensor smallerShape = MakeTensor({1, 3, 2, 2}, oversizedValues, 72u);
    ASSERT_NE(nullptr, smallerShape.buffer.get());
    ASSERT_EQ(96u * sizeof(float), smallerShape.buffer->SizeBytes());

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({smallerShape}, outputs));
    EXPECT_FALSE(context->IsFailed());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // Same element count (48 floats) but wrong spatial dimensions ({1,3,2,8} vs {-1,3,4,4}).
    std::vector<float> sameByteValues(48u, 1.0f);
    GpuTensor reshaped = MakeTensor({1, 3, 2, 8}, sameByteValues, 91u);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({reshaped}, outputs));
    EXPECT_FALSE(context->IsFailed());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);
}

TEST(GpuTensorRtTest, RejectsEmptyShapeAndMismatchedDtypeWithoutPoisoning) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 1))) << engine.GetLastError();
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    std::vector<float> values(48u, 1.0f);
    GpuTensor unshaped = MakeTensor({}, values, 81u);
    unshaped.dtype = DataType::kFloat16;

    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({unshaped}, outputs));
    EXPECT_FALSE(context->IsFailed());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    GpuTensor wrongDtype = MakeTensor({1, 3, 4, 4}, values, 82u);
    wrongDtype.dtype = DataType::kFloat16;
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongDtype}, outputs));
    EXPECT_FALSE(context->IsFailed());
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

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 1))) << engine.GetLastError();
    EXPECT_EQ(2u, engine.GetOutputSpecs().size());

    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    std::vector<float> inputValues(48u);
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        inputValues[i] = static_cast<float>(i);
    }
    GpuTensor input = MakeTensor({1, 3, 4, 4}, inputValues, 21u);
    ASSERT_NE(nullptr, input.buffer.get());

    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({input}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(2u, outputs.size());
    const std::string name0 = outputs[0].name;
    const std::string name1 = outputs[1].name;
    EXPECT_TRUE((name0 == "mul_out" && name1 == "add_out") || (name0 == "add_out" && name1 == "mul_out"));

    for (std::size_t o = 0; o < outputs.size(); ++o) {
        const std::vector<float> hostOut = CopyTensorToHost(outputs[o], context->GetStream());
        ASSERT_EQ(inputValues.size(), hostOut.size());
        const bool isMul = outputs[o].name == "mul_out";
        for (std::size_t i = 0; i < inputValues.size(); ++i) {
            const float expected = isMul ? inputValues[i] * 2.0f : inputValues[i] + 1.0f;
            EXPECT_NEAR(expected, hostOut[i], 1e-4f) << outputs[o].name << " index " << i;
        }
    }
}

// Verify ModelBackendFactory self-registration and cross-stream readyEvent
// chaining end-to-end with real TensorRT.
TEST(GpuTensorRtTest, TensorRtBackendSelfRegisteredAndChainsCrossStreamEvents) {
    const std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_ENGINE");
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ASSERT_TRUE(ModelBackendFactory::GetInstance().HasBackend("tensorrt"));

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 1))) << engine.GetLastError();
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    std::shared_ptr<GpuStream> producerStream = GpuStream::Create(0);
    std::shared_ptr<GpuStream> consumerStream = GpuStream::Create(0);
    std::shared_ptr<GpuEvent> inputReady = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, producerStream.get());
    ASSERT_NE(nullptr, consumerStream.get());
    ASSERT_NE(nullptr, inputReady.get());

    std::vector<float> inputValues(48u);
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        inputValues[i] = static_cast<float>(i) * 0.25f;
    }
    GpuTensor input;
    input.name = "input";
    input.shape = {1, 3, 4, 4};
    input.dtype = DataType::kFloat32;
    input.frameId = 31u;
    input.buffer = GpuBuffer::Allocate(inputValues.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, input.buffer.get());
    ASSERT_TRUE(
        input.buffer->CopyFromHost(inputValues.data(), inputValues.size() * sizeof(float), producerStream.get()));
    ASSERT_TRUE(inputReady->Record(*producerStream));
    input.readyEvent = inputReady;

    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({input}, outputs)) << context->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    ASSERT_NE(nullptr, outputs[0].readyEvent.get());

    // Consumer stream waits on the inference completion event without host Wait().
    ASSERT_TRUE(consumerStream->WaitEvent(*outputs[0].readyEvent));
    std::vector<float> hostOut(inputValues.size(), 0.0f);
    ASSERT_TRUE(outputs[0].buffer->CopyToHost(hostOut.data(), hostOut.size() * sizeof(float), consumerStream.get()));
    ASSERT_TRUE(consumerStream->Synchronize());
    for (std::size_t i = 0; i < inputValues.size(); ++i) {
        EXPECT_NEAR(inputValues[i] * 2.0f, hostOut[i], 1e-4f) << "index " << i;
    }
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
    ModelEngine overEngine;
    EXPECT_EQ(ErrorCode::FAILURE, overEngine.LoadModel(MakeTrtConfig(enginePath, 5)));
    EXPECT_FALSE(overEngine.IsLoaded());
    EXPECT_NE(std::string::npos, overEngine.GetLastError().find("kMAX"));

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeTrtConfig(enginePath, 4))) << engine.GetLastError();
    ASSERT_TRUE(engine.IsLoaded());
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    // 1. Pre-batched tensor with batch dim 5 exceeds profile/configured maxBatchSize (4).
    std::vector<float> fiveBatchValues(5u * 48u, 2.0f);
    GpuTensor oversizedBatch = MakeTensor({5, 3, 4, 4}, fiveBatchValues, 110u);
    ASSERT_NE(nullptr, oversizedBatch.buffer.get());
    std::vector<GpuTensor> outputs;
    outputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, outputs.back().buffer.get());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({oversizedBatch}, outputs));
    EXPECT_FALSE(context->IsFailed());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // 2. Batch dim 0 is rejected without poisoning.
    std::vector<float> singleValues(48u, 1.5f);
    GpuTensor zeroBatch = MakeTensor({0, 3, 4, 4}, singleValues, 111u);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({zeroBatch}, outputs));
    EXPECT_FALSE(context->IsFailed());
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("sentinel", outputs[0].name);

    // 3. Valid inference still succeeds after rejected calls.
    GpuTensor validSingle = MakeTensor({1, 3, 4, 4}, singleValues, 112u);
    outputs.clear();
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({validSingle}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    const std::vector<float> hostOut = CopyTensorToHost(outputs[0], context->GetStream());
    ASSERT_EQ(48u, hostOut.size());
    EXPECT_NEAR(3.0f, hostOut[0], 1e-4f);
}

class TrtPassiveSource : public Module {
public:
    explicit TrtPassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class TrtResultCollector : public Module {
public:
    explicit TrtResultCollector(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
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

    bool WaitForFrames(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_results.size() >= count; });
    }

    std::vector<FrameResult> Results() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_results;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<FrameResult> m_results;
};

/// Custom IPostprocessor for tiny_static/tiny_dynamic 4D [B, 3, 4, 4] float
/// outputs: records peak value and full flattened scores into AttrInfo.
class TrtPeakPostprocessor : public IPostprocessor {
public:
    std::string Name() const override { return "trt_peak_post"; }
    ErrorCode Configure(const Config& /*config*/, std::string* /*error*/) override { return ErrorCode::SUCCESS; }

protected:
    ErrorCode DecodeSampleOnHost(std::size_t /*sampleIndex*/,
                                 const std::vector<HostTensorSlice>& sampleSlices,
                                 const CoordTransform& /*transform*/,
                                 PostprocessSample& outSample,
                                 std::string* error) const override {
        if (sampleSlices.empty() || sampleSlices[0].dtype != DataType::kFloat32 || sampleSlices[0].data == nullptr) {
            if (error != nullptr) {
                *error = "trt_peak_post: expected non-empty float32 slice";
            }
            return ErrorCode::FAILURE;
        }
        const HostTensorSlice& slice = sampleSlices[0];
        const std::size_t count = slice.sizeBytes / sizeof(float);
        const float* vals = static_cast<const float*>(slice.data);
        if (count == 0u) {
            if (error != nullptr) {
                *error = "trt_peak_post: empty float32 slice";
            }
            return ErrorCode::FAILURE;
        }

        AttrInfo attr;
        attr.scores.assign(vals, vals + count);
        std::size_t bestIdx = 0;
        float bestVal = vals[0];
        for (std::size_t i = 1; i < count; ++i) {
            if (vals[i] > bestVal) {
                bestVal = vals[i];
                bestIdx = i;
            }
        }
        attr.classId = static_cast<int>(bestIdx);
        attr.score = bestVal;
        outSample.attrs.push_back(std::move(attr));
        return ErrorCode::SUCCESS;
    }
};

TEST(GpuTensorRtTest, GpuInferModulePipelineWithRealTensorRtEngine) {
    std::string enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    bool isDynamic = !enginePath.empty();
    if (!isDynamic) {
        enginePath = GetEnginePathFromEnv("NF_GPU_TENSORRT_ENGINE");
    }
    if (enginePath.empty()) {
        GTEST_SKIP() << "Neither NF_GPU_TENSORRT_DYNAMIC_ENGINE nor NF_GPU_TENSORRT_ENGINE is set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();
    PostprocessorFactory::GetInstance().Register(
        "trt_peak_post", []() { return std::unique_ptr<IPostprocessor>(new TrtPeakPostprocessor()); });
    struct PostUnregGuard {
        ~PostUnregGuard() { PostprocessorFactory::GetInstance().Unregister("trt_peak_post"); }
    } postUnreg;

    const int maxBatch = isDynamic ? 2 : 1;
    const std::size_t totalFrames = isDynamic ? 2u : 1u;

    Config inferCfg;
    inferCfg.Add("backend", std::string("tensorrt"));
    inferCfg.Add("modelPath", enginePath);
    inferCfg.Add("modelVersion", std::string("trt-e2e-v1"));
    inferCfg.Add("deviceId", 0);
    inferCfg.Add("maxBatchSize", maxBatch);
    inferCfg.Add("numContexts", 1);
    inferCfg.Add("maxBatchWaitMs", 5);
    inferCfg.Add("preprocessor", std::string("resize_norm"));
    inferCfg.Add("preprocess.targetWidth", 4);
    inferCfg.Add("preprocess.targetHeight", 4);
    inferCfg.Add("preprocess.swapRB", false);
    inferCfg.Add("preprocess.scale", 1.0f);
    inferCfg.Add("preprocess.outputName", std::string("input"));
    inferCfg.Add("postprocessor", std::string("trt_peak_post"));

    auto src = std::make_shared<TrtPassiveSource>("src");
    auto infer = ModuleFactory::GetInstance().CreateModule("GpuInferModule", "trt_infer", inferCfg);
    ASSERT_NE(nullptr, infer);
    auto sink = std::make_shared<TrtResultCollector>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    for (std::size_t f = 0; f < totalFrames; ++f) {
        // RGB8 4x4 frame: R=20, G=50, B=(80 + f*20).
        // tiny engine multiplies input by 2.0 -> plane 2 values are 160.0f / 200.0f (highest).
        std::vector<std::uint8_t> rgb(4u * 4u * 3u, 0u);
        for (std::size_t p = 0; p < 16u; ++p) {
            rgb[p * 3u + 0u] = 20u;
            rgb[p * 3u + 1u] = 50u;
            rgb[p * 3u + 2u] = static_cast<std::uint8_t>(80u + f * 20u);
        }
        GpuFrame frame;
        frame.frameId = 100u + static_cast<std::uint64_t>(f);
        frame.streamId = static_cast<std::uint32_t>(f);
        frame.stamp.key = {static_cast<std::uint32_t>(f), 1u, 100u + static_cast<std::uint64_t>(f), 0u};
        frame.width = 4;
        frame.height = 4;
        frame.pitch = 12;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = GpuBuffer::Allocate(rgb.size(), 0, MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        ASSERT_TRUE(frame.buffer->CopyFromHost(rgb.data(), rgb.size()));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    }

    ASSERT_TRUE(sink->WaitForFrames(totalFrames, std::chrono::seconds(5)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    const std::vector<FrameResult> results = sink->Results();
    ASSERT_EQ(totalFrames, results.size());
    for (std::size_t f = 0; f < totalFrames; ++f) {
        EXPECT_EQ(100u + static_cast<std::uint64_t>(f), results[f].stamp.key.frameIndex);
        EXPECT_EQ(static_cast<std::uint32_t>(f), results[f].routeId);
        ASSERT_NE(nullptr, results[f].frameRef);
        ASSERT_EQ(1u, results[f].attrs.size());
        EXPECT_EQ("trt_infer", results[f].attrs[0].modelName);
        EXPECT_EQ("trt-e2e-v1", results[f].attrs[0].modelVersion);
        const float expectedPeak = static_cast<float>((80u + f * 20u) * 2u);
        EXPECT_NEAR(expectedPeak, results[f].attrs[0].score, 1e-3f);
        EXPECT_EQ(48u, results[f].attrs[0].scores.size());
    }
}

}  // namespace

#endif  // NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA

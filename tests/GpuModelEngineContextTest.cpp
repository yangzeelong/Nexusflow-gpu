#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuStream.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/InferContext.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "inference/ModelEngine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

using TensorShape = std::vector<std::int64_t>;

constexpr std::size_t kDefaultInputElements = 1u * 3u * 8u * 8u;

ModelEngineConfig MakeMockConfig(int maxBatchSize, const std::string& version = "mock-v1") {
    ModelEngineConfig config;
    config.backend = "mock";
    config.deviceId = 0;
    config.maxBatchSize = maxBatchSize;
    config.modelVersion = version;
    return config;
}

std::size_t ElementCount(const TensorShape& shape) {
    if (shape.empty()) {
        return 0;
    }
    std::size_t count = 1;
    for (std::int64_t dim : shape) {
        if (dim <= 0) {
            return 0;
        }
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

std::vector<float> PatternValues(std::size_t count, float base) {
    std::vector<float> values(count, 0.0f);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = base + static_cast<float>(i) * 0.25f;
    }
    return values;
}

GpuTensor MakeInputTensor(const std::string& name, const TensorShape& shape, float base, int allocationBatch = -1) {
    GpuTensor tensor;
    tensor.name = name;
    tensor.shape = shape;
    tensor.dtype = DataType::kFloat32;

    TensorShape allocationShape = shape;
    if (allocationBatch > 0 && !allocationShape.empty()) {
        allocationShape[0] = allocationBatch;
    }
    const std::size_t elements = ElementCount(allocationShape);
    const std::size_t bytes = elements * sizeof(float);
    tensor.buffer = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    if (tensor.buffer) {
        const std::vector<float> values = PatternValues(elements, base);
        EXPECT_TRUE(tensor.buffer->CopyFromHost(values.data(), bytes));
    }
    return tensor;
}

std::vector<float> ReadTensorFloats(const GpuTensor& tensor) {
    if (!tensor.buffer) {
        return std::vector<float>();
    }
    std::vector<float> host(tensor.buffer->SizeBytes() / sizeof(float), 0.0f);
    if (!tensor.buffer->CopyToHost(host.data(), host.size() * sizeof(float))) {
        return std::vector<float>();
    }
    return host;
}

void ExpectValuesEqual(const std::vector<float>& expected, const std::vector<float>& actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], actual[i]) << "index " << i;
    }
}

GpuTensor MakeSentinelTensor() {
    GpuTensor sentinel;
    sentinel.name = "sentinel";
    sentinel.shape = {1};
    sentinel.dtype = DataType::kFloat32;
    sentinel.buffer = GpuBuffer::Allocate(sizeof(float), 0, MemoryType::kDevice);
    return sentinel;
}

bool ExpectMockOutput(InferContext& context,
                      int batchSize,
                      const std::vector<float>& expected,
                      const float* fillValue = nullptr) {
    const std::vector<GpuTensor>& outputs = context.Outputs();
    if (outputs.size() != 1 || !outputs[0].IsValid()) {
        return false;
    }
    if (outputs[0].name != "output" || outputs[0].dtype != DataType::kFloat32) {
        return false;
    }
    const TensorShape expectedShape = {static_cast<std::int64_t>(batchSize), 3, 8, 8};
    if (outputs[0].shape != expectedShape) {
        return false;
    }
    if (outputs[0].readyEvent.get() != context.GetCompletionEvent().get()) {
        return false;
    }
    const std::vector<float> actual = ReadTensorFloats(outputs[0]);
    if (fillValue != nullptr) {
        if (actual.size() != expected.size()) {
            return false;
        }
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != *fillValue) {
                return false;
            }
        }
        return true;
    }
    if (actual.size() != expected.size()) {
        return false;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

TEST(GpuModelEngineContextTest, UnloadedAndFailedEngineCannotCreateContext) {
    ModelEngine engine;
    EXPECT_FALSE(engine.IsLoaded());
    EXPECT_EQ("", engine.BackendName());
    EXPECT_EQ(0, engine.MaxBatchSize());
    EXPECT_TRUE(engine.GetInputSpecs().empty());
    EXPECT_TRUE(engine.GetOutputSpecs().empty());
    EXPECT_EQ(0u, engine.ContextCount());

    std::unique_ptr<InferContext> context = engine.CreateContext();
    EXPECT_EQ(nullptr, context.get());
    EXPECT_FALSE(engine.GetLastError().empty());

    ModelEngineConfig invalidBackend = MakeMockConfig(2);
    invalidBackend.backend = "not-a-backend";
    EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(invalidBackend));
    EXPECT_FALSE(engine.IsLoaded());
    EXPECT_FALSE(engine.GetLastError().empty());
    EXPECT_EQ(nullptr, engine.CreateContext().get());

    ModelEngineConfig missingTrtEngine;
    missingTrtEngine.backend = "tensorrt";
    missingTrtEngine.modelPath = "nexusflow_missing_tensorrt_engine_7f3c.engine";
    missingTrtEngine.deviceId = 0;
    missingTrtEngine.maxBatchSize = 1;
    EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(missingTrtEngine));
    EXPECT_FALSE(engine.IsLoaded());
    EXPECT_FALSE(engine.GetLastError().empty());
    EXPECT_EQ(nullptr, engine.CreateContext().get());

    // A failed load leaves the engine unloaded, so a subsequent valid Load may retry.
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(2, "retry-v1")));
    EXPECT_TRUE(engine.IsLoaded());
    EXPECT_TRUE(engine.GetLastError().empty());
    context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());
    EXPECT_EQ(1u, engine.ContextCount());
    EXPECT_TRUE(engine.GetLastError().empty());

    // A second Load is rejected and must preserve both the loaded model and its specs.
    ModelEngineConfig replacement = MakeMockConfig(4, "retry-v2");
    replacement.backendOptions["mock.output.fill"] = "9.0";
    EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(replacement));
    EXPECT_TRUE(engine.IsLoaded());
    EXPECT_EQ("mock", engine.BackendName());
    EXPECT_EQ("retry-v1", engine.ModelVersion());
    EXPECT_EQ(2, engine.MaxBatchSize());
    EXPECT_FALSE(engine.GetLastError().empty());
    const std::vector<TensorBindingSpec> inputSpecs = engine.GetInputSpecs();
    ASSERT_EQ(1u, inputSpecs.size());
    EXPECT_EQ("input", inputSpecs[0].name);
    EXPECT_EQ(DataType::kFloat32, inputSpecs[0].dtype);
    EXPECT_EQ((TensorShape{-1, 3, 8, 8}), inputSpecs[0].shape);
    const std::vector<TensorBindingSpec> outputSpecs = engine.GetOutputSpecs();
    ASSERT_EQ(1u, outputSpecs.size());
    EXPECT_EQ("output", outputSpecs[0].name);
    EXPECT_EQ((TensorShape{-1, 3, 8, 8}), outputSpecs[0].shape);

    std::unique_ptr<InferContext> secondContext = engine.CreateContext();
    ASSERT_NE(nullptr, secondContext.get());
    EXPECT_EQ(2u, engine.ContextCount());
    secondContext.reset();
    EXPECT_EQ(1u, engine.ContextCount());
    context.reset();
    EXPECT_EQ(0u, engine.ContextCount());
    EXPECT_TRUE(engine.IsLoaded());
}

TEST(GpuModelEngineContextTest, MockLoadValidatesOptions) {
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.input.shape"] = "-1,3,not-a-dim";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.fill"] = "not-a-float";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
    {
        // In copy mode output bytes must match the (one) input bytes.
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.shape"] = "-1,3,8,4";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(0);
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
}

TEST(GpuModelEngineContextTest, MockStaticBatchShapesMustMatchMaxBatchSize) {
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(1);
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("static mock input batch"));
        EXPECT_EQ(0u, engine.ContextCount());
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(3);
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("static mock input batch"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        config.backendOptions["mock.output.shape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("batches differ"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.shape"] = "3,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("static mock output batch"));
    }
    {
        // A static output batch below maxBatchSize is selectable by concrete
        // input batch, so it remains valid (unlike a static input batch).
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.shape"] = "1,3,8,8";
        ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();
        ASSERT_EQ(1u, engine.GetOutputSpecs().size());
        EXPECT_EQ((TensorShape{1, 3, 8, 8}), engine.GetOutputSpecs()[0].shape);
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2, "static-batch-v1");
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();
        ASSERT_EQ(1u, engine.GetInputSpecs().size());
        EXPECT_EQ((TensorShape{2, 3, 8, 8}), engine.GetInputSpecs()[0].shape);
        std::unique_ptr<InferContext> context = engine.CreateContext();
        ASSERT_NE(nullptr, context.get());
        GpuTensor input = MakeInputTensor("input", {2, 3, 8, 8}, 11.0f);
        std::vector<GpuTensor> outputs;
        ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({input}, outputs)) << context->GetLastError();
        ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
        ASSERT_TRUE(ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 11.0f)));
    }
}

TEST(GpuModelEngineContextTest, MockProfileOptionsValidateAtLoad) {
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.input.profile.minShape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("must be provided together"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.input.profile.minShape"] = "2,3,8,8";
        config.backendOptions["mock.input.profile.maxShape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("min shape must not exceed max shape"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(1);
        config.backendOptions["mock.input.profile.minShape"] = "2,3,8,8";
        config.backendOptions["mock.input.profile.maxShape"] = "4,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("below the profile kMIN batch"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(3);
        config.backendOptions["mock.input.profile.minShape"] = "1,3,8,8";
        config.backendOptions["mock.input.profile.maxShape"] = "2,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("exceeds the profile kMAX batch"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(1);
        config.backendOptions["mock.input.shape"] = "1,3,8,8";
        config.backendOptions["mock.input.profile.minShape"] = "1,3,7,8";
        config.backendOptions["mock.input.profile.maxShape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.LoadModel(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("profile range for static input dimension"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2, "profile-valid-v1");
        config.backendOptions["mock.input.shape"] = "-1,3,-1,8";
        config.backendOptions["mock.output.shape"] = "-1,3,2,8";
        config.backendOptions["mock.output.fill"] = "4.0";
        config.backendOptions["mock.input.profile.minShape"] = "1,3,2,8";
        config.backendOptions["mock.input.profile.maxShape"] = "2,3,5,8";
        ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();
        ASSERT_EQ(1u, engine.GetInputSpecs().size());
        EXPECT_EQ((TensorShape{-1, 3, -1, 8}), engine.GetInputSpecs()[0].shape);
        ASSERT_EQ(1u, engine.GetOutputSpecs().size());
        EXPECT_EQ((TensorShape{-1, 3, 2, 8}), engine.GetOutputSpecs()[0].shape);
    }
}

TEST(GpuModelEngineContextTest, MockProfileBoundsRejectInputsWithoutFailingContext) {
    ModelEngine engine;
    ModelEngineConfig config = MakeMockConfig(4, "profile-bounds-v1");
    config.backendOptions["mock.input.shape"] = "-1,3,-1,8";
    config.backendOptions["mock.output.shape"] = "-1,3,2,8";
    config.backendOptions["mock.output.fill"] = "7.5";
    config.backendOptions["mock.input.profile.minShape"] = "2,3,2,8";
    config.backendOptions["mock.input.profile.maxShape"] = "4,3,5,8";
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();

    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    GpuTensor firstInput = MakeInputTensor("input", {2, 3, 2, 8}, 25.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({firstInput}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    ASSERT_EQ((TensorShape{2, 3, 2, 8}), outputs[0].shape);
    ASSERT_NE(nullptr, context->Outputs()[0].buffer.get());
    const std::shared_ptr<GpuBuffer> completedBuffer = context->Outputs()[0].buffer;
    ExpectValuesEqual(std::vector<float>(96u, 7.5f), ReadTensorFloats(outputs[0]));

    std::vector<GpuTensor> rejectedOutputs;
    rejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;
    ASSERT_NE(nullptr, sentinelBuffer.get());

    const auto expectRejectedWithoutFailure = [&]() {
        EXPECT_FALSE(context->IsFailed());
        EXPECT_FALSE(context->IsInFlight());
        EXPECT_FALSE(context->GetLastError().empty());
        EXPECT_NE(std::string::npos, context->GetLastError().find("profile range"));
        EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
        ASSERT_EQ(1u, rejectedOutputs.size());
        EXPECT_EQ("sentinel", rejectedOutputs[0].name);
        EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
        ASSERT_EQ(1u, context->Outputs().size());
        EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());
        ExpectValuesEqual(std::vector<float>(96u, 7.5f), ReadTensorFloats(context->Outputs()[0]));
    };

    GpuTensor batchBelowMin = MakeInputTensor("input", {1, 3, 2, 8}, 26.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({batchBelowMin}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor dimBelowMin = MakeInputTensor("input", {2, 3, 1, 8}, 27.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({dimBelowMin}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor dimAboveMax = MakeInputTensor("input", {2, 3, 6, 8}, 28.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({dimAboveMax}, rejectedOutputs));
    expectRejectedWithoutFailure();

    // The maximum non-batch dimension and the maximum batch remain valid
    // after profile errors, and the error does not poison the context's last
    // completed outputs.
    GpuTensor validAtMaxDim = MakeInputTensor("input", {2, 3, 5, 8}, 29.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({validAtMaxDim}, rejectedOutputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ((TensorShape{2, 3, 2, 8}), rejectedOutputs[0].shape);
    ExpectValuesEqual(std::vector<float>(96u, 7.5f), ReadTensorFloats(rejectedOutputs[0]));

    GpuTensor validAtMaxBatch = MakeInputTensor("input", {4, 3, 2, 8}, 30.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({validAtMaxBatch}, rejectedOutputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ((TensorShape{4, 3, 2, 8}), context->Outputs()[0].shape);
    ExpectValuesEqual(std::vector<float>(192u, 7.5f), ReadTensorFloats(context->Outputs()[0]));
}

TEST(GpuModelEngineContextTest, MockFillAndShapeOptionsDriveOutputs) {
    ModelEngine engine;
    ModelEngineConfig config = MakeMockConfig(3, "fill-v1");
    config.backendOptions["mock.input.shape"] = "-1,1,2,2";
    config.backendOptions["mock.output.shape"] = "-1,2,2";
    config.backendOptions["mock.output.fill"] = "3.25";
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();

    const std::vector<TensorBindingSpec> inputSpecs = engine.GetInputSpecs();
    const std::vector<TensorBindingSpec> outputSpecs = engine.GetOutputSpecs();
    ASSERT_EQ(1u, inputSpecs.size());
    ASSERT_EQ(1u, outputSpecs.size());
    EXPECT_EQ((TensorShape{-1, 1, 2, 2}), inputSpecs[0].shape);
    EXPECT_EQ((TensorShape{-1, 2, 2}), outputSpecs[0].shape);

    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    GpuTensor batch2 = MakeInputTensor("input", {2, 1, 2, 2}, 7.0f);
    ASSERT_TRUE(batch2.IsValid());
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({batch2}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    ASSERT_TRUE(outputs[0].IsValid());
    EXPECT_EQ((TensorShape{2, 2, 2}), outputs[0].shape);
    EXPECT_EQ(8u * sizeof(float), outputs[0].buffer->SizeBytes());
    EXPECT_EQ(outputs[0].readyEvent.get(), context->GetCompletionEvent().get());
    const float fill = 3.25f;
    ExpectValuesEqual(std::vector<float>(8u, fill), ReadTensorFloats(outputs[0]));

    GpuTensor batch3 = MakeInputTensor("input", {3, 1, 2, 2}, 9.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({batch3}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    EXPECT_EQ((TensorShape{3, 2, 2}), outputs[0].shape);
    ExpectValuesEqual(std::vector<float>(12u, fill), ReadTensorFloats(outputs[0]));
}

TEST(GpuModelEngineContextTest, FourContextsSubmitConcurrentlyWithDistinctOutputs) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(4, "n4-v1")));

    const std::size_t contextCount = 4u;
    const std::vector<float> bases = {100.0f, 200.0f, 300.0f, 400.0f};
    std::vector<std::unique_ptr<InferContext>> contexts;
    std::vector<GpuTensor> inputs;
    contexts.reserve(contextCount);
    inputs.reserve(contextCount);

    for (std::size_t i = 0; i < contextCount; ++i) {
        contexts.push_back(engine.CreateContext());
        ASSERT_NE(nullptr, contexts.back().get());
        inputs.push_back(MakeInputTensor("input", {1, 3, 8, 8}, bases[i]));
        ASSERT_TRUE(inputs.back().IsValid());
        std::vector<GpuTensor> outputs;
        ASSERT_EQ(ErrorCode::SUCCESS, contexts.back()->InferAsync({inputs.back()}, outputs))
            << contexts.back()->GetLastError();
        ASSERT_EQ(1u, outputs.size());
        ASSERT_TRUE(outputs[0].IsValid());
        EXPECT_TRUE(contexts.back()->IsInFlight());
        EXPECT_FALSE(contexts.back()->IsFailed());
        EXPECT_EQ(outputs[0].readyEvent.get(), contexts.back()->GetCompletionEvent().get());
    }

    EXPECT_EQ(contextCount, engine.ContextCount());
    std::set<const void*> outputBuffers;
    for (std::size_t i = 0; i < contextCount; ++i) {
        EXPECT_TRUE(contexts[i]->IsInFlight());
        ASSERT_EQ(1u, contexts[i]->Outputs().size());
        outputBuffers.insert(contexts[i]->Outputs()[0].buffer.get());
    }
    EXPECT_EQ(contextCount, outputBuffers.size());

    for (std::size_t i = 0; i < contextCount; ++i) {
        ASSERT_EQ(ErrorCode::SUCCESS, contexts[i]->Wait()) << "context " << i << ": " << contexts[i]->GetLastError();
        EXPECT_FALSE(contexts[i]->IsInFlight());
        EXPECT_FALSE(contexts[i]->IsFailed());
        EXPECT_EQ(GpuEventStatus::kReady, contexts[i]->QueryStatus());
        EXPECT_TRUE(ExpectMockOutput(*contexts[i], 1, PatternValues(kDefaultInputElements, bases[i])));
        EXPECT_EQ(1u, contexts[i]->Outputs().size());
    }
    std::set<const void*> completedOutputBuffers;
    for (std::size_t i = 0; i < contextCount; ++i) {
        completedOutputBuffers.insert(contexts[i]->Outputs()[0].buffer.get());
    }
    EXPECT_EQ(contextCount, completedOutputBuffers.size());
}

TEST(GpuModelEngineContextTest, BatchBoundsAndBusySubmitPreserveInFlightJob) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(4, "batch-v1")));
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    // Batch 1.
    GpuTensor inputB1 = MakeInputTensor("input", {1, 3, 8, 8}, 10.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({inputB1}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 1, PatternValues(kDefaultInputElements, 10.0f)));

    // Batch maxBatchSize.
    GpuTensor inputB4 = MakeInputTensor("input", {4, 3, 8, 8}, 20.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({inputB4}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 4, PatternValues(4u * kDefaultInputElements, 20.0f)));
    const std::shared_ptr<GpuBuffer> completedBuffer = context->Outputs()[0].buffer;
    ASSERT_NE(nullptr, completedBuffer.get());

    // Batch 0 is rejected as a parameter error and leaves the completed output alone.
    GpuTensor inputB0 = MakeInputTensor("input", {0, 3, 8, 8}, 0.0f, 1);
    ASSERT_TRUE(inputB0.IsValid());
    std::vector<GpuTensor> rejectedOutputs;
    rejectedOutputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, rejectedOutputs[0].buffer.get());
    const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({inputB0}, rejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
    EXPECT_FALSE(context->GetLastError().empty());
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ("sentinel", rejectedOutputs[0].name);
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());

    // Batch > maxBatchSize is rejected the same way.
    GpuTensor inputB5 = MakeInputTensor("input", {5, 3, 8, 8}, 0.0f);
    ASSERT_TRUE(inputB5.IsValid());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({inputB5}, rejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_FALSE(context->GetLastError().empty());
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ("sentinel", rejectedOutputs[0].name);
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());

    // Start a job and keep its completion event deterministically pending.
    std::shared_ptr<GpuEvent> completionEvent = context->GetCompletionEvent();
    ASSERT_NE(nullptr, completionEvent.get());
    completionEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);

    GpuTensor inFlightInputB2 = MakeInputTensor("input", {2, 3, 8, 8}, 30.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({inFlightInputB2}, outputs)) << context->GetLastError();
    ASSERT_TRUE(context->IsInFlight());
    const std::shared_ptr<GpuBuffer> inFlightOutputBuffer = context->Outputs()[0].buffer;
    const GpuEvent* inFlightEvent = context->GetCompletionEvent().get();

    // A second Submit while busy is rejected without replacing outputs or event.
    GpuTensor busyProbeInput = MakeInputTensor("input", {1, 3, 8, 8}, 35.0f);
    rejectedOutputs.clear();
    rejectedOutputs.push_back(MakeSentinelTensor());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({busyProbeInput}, rejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_TRUE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kPending, context->QueryStatus());
    EXPECT_TRUE(context->IsInFlight());
    EXPECT_FALSE(context->GetLastError().empty());
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ("sentinel", rejectedOutputs[0].name);
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ(inFlightOutputBuffer.get(), context->Outputs()[0].buffer.get());
    EXPECT_EQ(inFlightEvent, context->GetCompletionEvent().get());

    completionEvent->SetTestStatusOverride(false);
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_FALSE(context->IsFailed());
    ASSERT_TRUE(ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 30.0f)));

    // After Wait the same context can submit and complete another job.
    GpuTensor resumedInputB3 = MakeInputTensor("input", {3, 3, 8, 8}, 40.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({resumedInputB3}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 3, PatternValues(3u * kDefaultInputElements, 40.0f)));
}

TEST(GpuModelEngineContextTest, ParameterErrorsLeaveCompletedOutputsUsable) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(4, "params-v1")));
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    GpuTensor initialInput = MakeInputTensor("input", {1, 3, 8, 8}, 50.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({initialInput}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    const std::shared_ptr<GpuBuffer> completedBuffer = context->Outputs()[0].buffer;
    ASSERT_NE(nullptr, completedBuffer.get());

    std::vector<GpuTensor> rejectedOutputs;
    rejectedOutputs.push_back(MakeSentinelTensor());
    ASSERT_NE(nullptr, rejectedOutputs[0].buffer.get());
    const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;

    const auto expectRejectedWithoutFailure = [&]() {
        EXPECT_FALSE(context->IsFailed());
        EXPECT_FALSE(context->IsInFlight());
        EXPECT_FALSE(context->GetLastError().empty());
        EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
        ASSERT_EQ(1u, rejectedOutputs.size());
        EXPECT_EQ("sentinel", rejectedOutputs[0].name);
        EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
        ASSERT_EQ(1u, context->Outputs().size());
        EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());
    };

    const std::vector<GpuTensor> noInputs;
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync(noInputs, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor validInput = MakeInputTensor("input", {1, 3, 8, 8}, 51.0f);
    GpuTensor secondValidInput = MakeInputTensor("input", {1, 3, 8, 8}, 52.0f);
    std::vector<GpuTensor> twoInputs;
    twoInputs.push_back(validInput);
    twoInputs.push_back(secondValidInput);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync(twoInputs, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongName = MakeInputTensor("images", {1, 3, 8, 8}, 53.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongName}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongDtype = MakeInputTensor("input", {1, 3, 8, 8}, 54.0f);
    wrongDtype.dtype = DataType::kFloat16;
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongDtype}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongRank = MakeInputTensor("input", {1, 3, 8}, 55.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongRank}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongStaticDim = MakeInputTensor("input", {1, 3, 8, 7}, 56.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongStaticDim}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor undersized = MakeInputTensor("input", {1, 3, 8, 8}, 57.0f);
    undersized.buffer = GpuBuffer::Allocate(sizeof(float), 0, MemoryType::kDevice);
    ASSERT_TRUE(undersized.IsValid());
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({undersized}, rejectedOutputs));
    expectRejectedWithoutFailure();

    std::vector<GpuTensor> finalOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({validInput}, finalOutputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 1, PatternValues(kDefaultInputElements, 51.0f)));

    // A mock output whose concrete batch cannot be resolved for the requested
    // input batch is a parameter error too: no failure state, and the last
    // completed job remains usable for a valid submission.
    ModelEngine shapeEngine;
    ModelEngineConfig shapeConfig = MakeMockConfig(2, "params-shape-v1");
    shapeConfig.backendOptions["mock.output.shape"] = "1,3,8,8";
    ASSERT_EQ(ErrorCode::SUCCESS, shapeEngine.LoadModel(shapeConfig)) << shapeEngine.GetLastError();
    std::unique_ptr<InferContext> shapeContext = shapeEngine.CreateContext();
    ASSERT_NE(nullptr, shapeContext.get());
    std::vector<GpuTensor> shapeOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->InferAsync({validInput}, shapeOutputs)) << shapeContext->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->Wait()) << shapeContext->GetLastError();
    const std::shared_ptr<GpuBuffer> shapeCompletedBuffer = shapeContext->Outputs()[0].buffer;
    ASSERT_NE(nullptr, shapeCompletedBuffer.get());
    GpuTensor batch2Input = MakeInputTensor("input", {2, 3, 8, 8}, 58.0f);
    std::vector<GpuTensor> shapeRejectedOutputs;
    shapeRejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> shapeSentinelBuffer = shapeRejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, shapeContext->InferAsync({batch2Input}, shapeRejectedOutputs));
    EXPECT_FALSE(shapeContext->IsFailed());
    EXPECT_FALSE(shapeContext->IsInFlight());
    EXPECT_FALSE(shapeContext->GetLastError().empty());
    ASSERT_EQ(1u, shapeRejectedOutputs.size());
    EXPECT_EQ("sentinel", shapeRejectedOutputs[0].name);
    EXPECT_EQ(shapeSentinelBuffer.get(), shapeRejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, shapeContext->Outputs().size());
    EXPECT_EQ(shapeCompletedBuffer.get(), shapeContext->Outputs()[0].buffer.get());
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->InferAsync({validInput}, shapeOutputs)) << shapeContext->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->Wait()) << shapeContext->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*shapeContext, 1, PatternValues(kDefaultInputElements, 51.0f)));
}

TEST(GpuModelEngineContextTest, StaticOutputBatchMismatchIsParameterError) {
    ModelEngine engine;
    ModelEngineConfig config = MakeMockConfig(4, "static-output-batch-v1");
    config.backendOptions["mock.output.shape"] = "2,3,8,8";
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    // The input is dynamic at batch 3, but the static output batch is 2.
    // This must be a plain parameter error before any stream work.
    GpuTensor wrongBatchInput = MakeInputTensor("input", {3, 3, 8, 8}, 70.0f);
    std::vector<GpuTensor> rejectedOutputs;
    rejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongBatchInput}, rejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
    EXPECT_NE(std::string::npos, context->GetLastError().find("static batch"));
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ("sentinel", rejectedOutputs[0].name);
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
    EXPECT_TRUE(context->Outputs().empty());

    // The matching batch still succeeds; then a rejected batch must not
    // replace the previously completed output.
    GpuTensor validBatchInput = MakeInputTensor("input", {2, 3, 8, 8}, 71.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({validBatchInput}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 71.0f)));
    const std::shared_ptr<GpuBuffer> completedBuffer = context->Outputs()[0].buffer;

    std::vector<GpuTensor> laterRejectedOutputs;
    laterRejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> laterSentinelBuffer = laterRejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, context->InferAsync({wrongBatchInput}, laterRejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
    EXPECT_NE(std::string::npos, context->GetLastError().find("static batch"));
    ASSERT_EQ(1u, laterRejectedOutputs.size());
    EXPECT_EQ("sentinel", laterRejectedOutputs[0].name);
    EXPECT_EQ(laterSentinelBuffer.get(), laterRejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());
    ASSERT_TRUE(ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 71.0f)));

    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({validBatchInput}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 71.0f)));
}

TEST(GpuModelEngineContextTest, CompletionEventErrorsAreIsolatedPerContext) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(4, "errors-v1")));
    std::unique_ptr<InferContext> statusContext = engine.CreateContext();
    std::unique_ptr<InferContext> waitContext = engine.CreateContext();
    std::unique_ptr<InferContext> healthyContext = engine.CreateContext();
    ASSERT_NE(nullptr, statusContext.get());
    ASSERT_NE(nullptr, waitContext.get());
    ASSERT_NE(nullptr, healthyContext.get());
    EXPECT_EQ(3u, engine.ContextCount());

    GpuTensor statusInput = MakeInputTensor("input", {1, 3, 8, 8}, 60.0f);
    GpuTensor waitInput = MakeInputTensor("input", {1, 3, 8, 8}, 70.0f);
    GpuTensor healthyInput = MakeInputTensor("input", {1, 3, 8, 8}, 80.0f);
    std::vector<GpuTensor> statusOutputs;
    std::vector<GpuTensor> waitOutputs;
    std::vector<GpuTensor> healthyOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, statusContext->InferAsync({statusInput}, statusOutputs));
    ASSERT_EQ(ErrorCode::SUCCESS, waitContext->InferAsync({waitInput}, waitOutputs));
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->InferAsync({healthyInput}, healthyOutputs));
    ASSERT_TRUE(statusContext->IsInFlight());
    ASSERT_TRUE(waitContext->IsInFlight());
    ASSERT_TRUE(healthyContext->IsInFlight());

    std::shared_ptr<GpuEvent> statusEvent = statusContext->GetCompletionEvent();
    std::shared_ptr<GpuEvent> waitEvent = waitContext->GetCompletionEvent();
    std::shared_ptr<GpuEvent> healthyEvent = healthyContext->GetCompletionEvent();
    ASSERT_NE(nullptr, statusEvent.get());
    ASSERT_NE(nullptr, waitEvent.get());
    ASSERT_NE(nullptr, healthyEvent.get());
    EXPECT_NE(statusEvent.get(), waitEvent.get());
    EXPECT_NE(statusEvent.get(), healthyEvent.get());
    EXPECT_NE(waitEvent.get(), healthyEvent.get());
    const std::shared_ptr<GpuBuffer> statusBuffer = statusContext->Outputs()[0].buffer;
    const std::shared_ptr<GpuBuffer> waitBuffer = waitContext->Outputs()[0].buffer;

    statusEvent->SetTestStatusOverride(true, GpuEventStatus::kError);
    waitEvent->SetTestStatusOverride(true, GpuEventStatus::kError);

    // Status() discovers the event error and marks only that context failed.
    EXPECT_EQ(GpuEventStatus::kError, statusContext->QueryStatus());
    EXPECT_TRUE(statusContext->IsFailed());
    EXPECT_FALSE(statusContext->IsInFlight());
    EXPECT_FALSE(statusContext->GetLastError().empty());
    EXPECT_EQ(GpuEventStatus::kError, statusContext->QueryStatus());
    EXPECT_TRUE(statusContext->IsFailed());
    const std::string statusError = statusContext->GetLastError();

    // Wait() failure also enters the failed state; the Context 2 event error
    // must not have affected the healthy context.
    EXPECT_EQ(ErrorCode::FAILURE, waitContext->Wait());
    EXPECT_TRUE(waitContext->IsFailed());
    EXPECT_FALSE(waitContext->IsInFlight());
    EXPECT_FALSE(waitContext->GetLastError().empty());
    const std::string waitError = waitContext->GetLastError();
    EXPECT_FALSE(healthyContext->IsFailed());

    const auto expectRejected = [&](InferContext& failedContext,
                                    const GpuTensor& input,
                                    const std::shared_ptr<GpuBuffer>& lastBuffer,
                                    const std::string& expectedError) {
        std::vector<GpuTensor> rejectedOutputs;
        rejectedOutputs.push_back(MakeSentinelTensor());
        const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;
        EXPECT_EQ(ErrorCode::FAILURE, failedContext.InferAsync({input}, rejectedOutputs));
        EXPECT_TRUE(failedContext.IsFailed());
        EXPECT_FALSE(failedContext.IsInFlight());
        EXPECT_EQ(expectedError, failedContext.GetLastError());
        ASSERT_EQ(1u, rejectedOutputs.size());
        EXPECT_EQ("sentinel", rejectedOutputs[0].name);
        EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
        ASSERT_EQ(1u, failedContext.Outputs().size());
        EXPECT_EQ(lastBuffer.get(), failedContext.Outputs()[0].buffer.get());
    };
    expectRejected(*statusContext, statusInput, statusBuffer, statusError);
    expectRejected(*waitContext, waitInput, waitBuffer, waitError);

    // The healthy context is unaffected by the two failed contexts.
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->Wait()) << healthyContext->GetLastError();
    EXPECT_FALSE(healthyContext->IsFailed());
    EXPECT_EQ(GpuEventStatus::kReady, healthyContext->QueryStatus());
    ASSERT_TRUE(ExpectMockOutput(*healthyContext, 1, PatternValues(kDefaultInputElements, 80.0f)));

    GpuTensor healthySecondInput = MakeInputTensor("input", {1, 3, 8, 8}, 81.0f);
    std::vector<GpuTensor> healthySecondOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->InferAsync({healthySecondInput}, healthySecondOutputs))
        << healthyContext->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->Wait()) << healthyContext->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*healthyContext, 1, PatternValues(kDefaultInputElements, 81.0f)));

    statusEvent->SetTestStatusOverride(false);
    waitEvent->SetTestStatusOverride(false);
}

TEST(GpuModelEngineContextTest, InputReadyEventsAreAwaitedByContext) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(2, "ready-v1")));
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    std::shared_ptr<GpuStream> producerStream = GpuStream::Create(0);
    std::shared_ptr<GpuEvent> inputReadyEvent = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, producerStream.get());
    ASSERT_NE(nullptr, inputReadyEvent.get());
    ASSERT_TRUE(inputReadyEvent->Record(*producerStream));
    ASSERT_TRUE(producerStream->Synchronize());

    GpuTensor input = MakeInputTensor("input", {1, 3, 8, 8}, 90.0f);
    input.readyEvent = inputReadyEvent;
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({input}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 1, PatternValues(kDefaultInputElements, 90.0f)));

    // A failing input-ready wait marks this context failed and does not populate outputs.
    std::unique_ptr<InferContext> failingContext = engine.CreateContext();
    ASSERT_NE(nullptr, failingContext.get());
    std::shared_ptr<GpuEvent> badReadyEvent = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, badReadyEvent.get());
    badReadyEvent->SetTestStatusOverride(true, GpuEventStatus::kError);
    GpuTensor failingInput = MakeInputTensor("input", {1, 3, 8, 8}, 91.0f);
    failingInput.readyEvent = badReadyEvent;
    std::vector<GpuTensor> rejectedOutputs;
    rejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, failingContext->InferAsync({failingInput}, rejectedOutputs));
    EXPECT_TRUE(failingContext->IsFailed());
    EXPECT_FALSE(failingContext->IsInFlight());
    EXPECT_FALSE(failingContext->GetLastError().empty());
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ("sentinel", rejectedOutputs[0].name);
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
    badReadyEvent->SetTestStatusOverride(false);
}

TEST(GpuModelEngineContextTest, OutputsStayIndependentAcrossContextsAndSubmissions) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(2, "outputs-v1")));
    std::unique_ptr<InferContext> contextA = engine.CreateContext();
    std::unique_ptr<InferContext> contextB = engine.CreateContext();
    ASSERT_NE(nullptr, contextA.get());
    ASSERT_NE(nullptr, contextB.get());

    GpuTensor inputA1 = MakeInputTensor("input", {1, 3, 8, 8}, 100.0f);
    std::vector<GpuTensor> outputsA;
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->InferAsync({inputA1}, outputsA)) << contextA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Wait()) << contextA->GetLastError();
    // Hold the old output handle while the context runs a later job.
    GpuTensor oldOutputA = contextA->Outputs()[0];
    ASSERT_TRUE(oldOutputA.IsValid());

    GpuTensor inputB1 = MakeInputTensor("input", {1, 3, 8, 8}, 200.0f);
    std::vector<GpuTensor> outputsB;
    ASSERT_EQ(ErrorCode::SUCCESS, contextB->InferAsync({inputB1}, outputsB)) << contextB->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextB->Wait()) << contextB->GetLastError();
    ASSERT_EQ(1u, contextB->Outputs().size());
    const GpuTensor outputB = contextB->Outputs()[0];
    ASSERT_TRUE(outputB.IsValid());
    EXPECT_NE(oldOutputA.buffer.get(), outputB.buffer.get());

    const std::vector<float> expectedA1 = PatternValues(kDefaultInputElements, 100.0f);
    const std::vector<float> expectedB1 = PatternValues(kDefaultInputElements, 200.0f);
    ExpectValuesEqual(expectedA1, ReadTensorFloats(oldOutputA));
    ExpectValuesEqual(expectedB1, ReadTensorFloats(outputB));

    // Writing to A's output must not change B's output buffer.
    const std::vector<float> overwritten(kDefaultInputElements, -777.0f);
    ASSERT_TRUE(oldOutputA.buffer->CopyFromHost(overwritten.data(), overwritten.size() * sizeof(float)));
    ExpectValuesEqual(overwritten, ReadTensorFloats(oldOutputA));
    ExpectValuesEqual(expectedB1, ReadTensorFloats(outputB));

    // Submitting again on A allocates a fresh output buffer; the still-held old
    // output keeps its contents instead of being reused/overwritten in place.
    GpuTensor inputA2 = MakeInputTensor("input", {1, 3, 8, 8}, 300.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->InferAsync({inputA2}, outputsA)) << contextA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Wait()) << contextA->GetLastError();
    ASSERT_EQ(1u, contextA->Outputs().size());
    const GpuTensor newOutputA = contextA->Outputs()[0];
    ASSERT_TRUE(newOutputA.IsValid());
    EXPECT_NE(oldOutputA.buffer.get(), newOutputA.buffer.get());
    ExpectValuesEqual(overwritten, ReadTensorFloats(oldOutputA));
    ExpectValuesEqual(PatternValues(kDefaultInputElements, 300.0f), ReadTensorFloats(newOutputA));
    ExpectValuesEqual(expectedB1, ReadTensorFloats(outputB));
}

TEST(GpuModelEngineContextTest, SharedModelImplAndContextCountStructure) {
    static_assert(!std::is_copy_constructible<ModelEngine>::value, "ModelEngine must not copy model weights");
    static_assert(!std::is_copy_assignable<ModelEngine>::value, "ModelEngine must not copy model weights");
    static_assert(std::is_move_constructible<ModelEngine>::value, "ModelEngine handles must be movable");
    static_assert(std::is_move_assignable<ModelEngine>::value, "ModelEngine handles must be move-assignable");

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(2, "shared-v1")));
    std::unique_ptr<InferContext> first = engine.CreateContext();
    std::unique_ptr<InferContext> second = engine.CreateContext();
    ASSERT_NE(nullptr, first.get());
    ASSERT_NE(nullptr, second.get());
    EXPECT_EQ(2u, engine.ContextCount());
    EXPECT_NE(first->ContextId(), second->ContextId());
    EXPECT_NE(&first->GetStream(), &second->GetStream());
    EXPECT_NE(&first->GetMemoryPool(), &second->GetMemoryPool());
    EXPECT_NE(first->GetCompletionEvent().get(), second->GetCompletionEvent().get());
    EXPECT_EQ(0, first->DeviceId());
    EXPECT_EQ(0, second->DeviceId());
    ASSERT_EQ(1u, engine.GetInputSpecs().size());
    EXPECT_EQ((TensorShape{-1, 3, 8, 8}), engine.GetInputSpecs()[0].shape);

    // Moving the handle must not recreate the model; live contexts and the live
    // count remain attached to the same shared implementation.
    ModelEngine moved(std::move(engine));
    EXPECT_FALSE(engine.IsLoaded());
    EXPECT_EQ(0u, engine.ContextCount());
    EXPECT_TRUE(moved.IsLoaded());
    EXPECT_EQ(2u, moved.ContextCount());
    EXPECT_EQ("shared-v1", moved.ModelVersion());

    GpuTensor input1 = MakeInputTensor("input", {1, 3, 8, 8}, 110.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, first->InferAsync({input1}, outputs)) << first->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, first->Wait()) << first->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*first, 1, PatternValues(kDefaultInputElements, 110.0f)));

    std::unique_ptr<InferContext> third = moved.CreateContext();
    ASSERT_NE(nullptr, third.get());
    EXPECT_EQ(3u, moved.ContextCount());
    third.reset();
    EXPECT_EQ(2u, moved.ContextCount());

    ModelEngine assigned;
    assigned = std::move(moved);
    EXPECT_FALSE(moved.IsLoaded());
    EXPECT_EQ(0u, moved.ContextCount());
    EXPECT_TRUE(assigned.IsLoaded());
    EXPECT_EQ(2u, assigned.ContextCount());

    GpuTensor input2 = MakeInputTensor("input", {1, 3, 8, 8}, 120.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, second->InferAsync({input2}, outputs)) << second->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, second->Wait()) << second->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*second, 1, PatternValues(kDefaultInputElements, 120.0f)));

    first.reset();
    second.reset();
    EXPECT_EQ(0u, assigned.ContextCount());
    EXPECT_TRUE(assigned.IsLoaded());

    // Contexts were released before the model; the model still creates new contexts.
    std::unique_ptr<InferContext> fresh = assigned.CreateContext();
    ASSERT_NE(nullptr, fresh.get());
    EXPECT_EQ(1u, assigned.ContextCount());
    GpuTensor input3 = MakeInputTensor("input", {2, 3, 8, 8}, 130.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, fresh->InferAsync({input3}, outputs)) << fresh->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, fresh->Wait()) << fresh->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*fresh, 2, PatternValues(2u * kDefaultInputElements, 130.0f)));
    fresh.reset();
    EXPECT_EQ(0u, assigned.ContextCount());
}

TEST(GpuModelEngineContextTest, ContextsSurviveDestroyedModelEngineHandle) {
    std::unique_ptr<ModelEngine> engine(new ModelEngine());
    ASSERT_EQ(ErrorCode::SUCCESS, engine->LoadModel(MakeMockConfig(2, "lifetime-v1")));
    std::unique_ptr<InferContext> first = engine->CreateContext();
    std::unique_ptr<InferContext> second = engine->CreateContext();
    ASSERT_NE(nullptr, first.get());
    ASSERT_NE(nullptr, second.get());
    EXPECT_EQ(2u, engine->ContextCount());

    // Destroy the ModelEngine handle while both contexts are still alive.
    engine.reset();

    GpuTensor firstInput = MakeInputTensor("input", {1, 3, 8, 8}, 140.0f);
    GpuTensor secondInput = MakeInputTensor("input", {1, 3, 8, 8}, 150.0f);
    std::vector<GpuTensor> firstOutputs;
    std::vector<GpuTensor> secondOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, first->InferAsync({firstInput}, firstOutputs)) << first->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, second->InferAsync({secondInput}, secondOutputs)) << second->GetLastError();
    EXPECT_TRUE(first->IsInFlight());
    EXPECT_TRUE(second->IsInFlight());
    ASSERT_EQ(ErrorCode::SUCCESS, first->Wait()) << first->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, second->Wait()) << second->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*first, 1, PatternValues(kDefaultInputElements, 140.0f)));
    ASSERT_TRUE(ExpectMockOutput(*second, 1, PatternValues(kDefaultInputElements, 150.0f)));
    EXPECT_FALSE(first->IsFailed());
    EXPECT_FALSE(second->IsFailed());
}

TEST(GpuModelEngineContextTest, ContextDestroyedWhileInFlightDrainsItsStream) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(MakeMockConfig(2, "inflight-v1")));
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());
    EXPECT_EQ(1u, engine.ContextCount());

    GpuTensor input = MakeInputTensor("input", {1, 3, 8, 8}, 160.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({input}, outputs)) << context->GetLastError();
    ASSERT_TRUE(context->IsInFlight());
    // Keep a handle to the in-flight output and make the job deterministically pending.
    GpuTensor savedOutput = context->Outputs()[0];
    ASSERT_TRUE(savedOutput.IsValid());
    std::shared_ptr<GpuEvent> completionEvent = context->GetCompletionEvent();
    ASSERT_NE(nullptr, completionEvent.get());
    completionEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);

    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    // The context destructor synchronizes its stream before releasing its pool,
    // execution context and engine reference, so an in-flight job must not make
    // destruction hang or let the output buffer be recycled prematurely.
    context.reset();
    const std::chrono::milliseconds elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    EXPECT_LT(elapsed.count(), 10000);
    EXPECT_EQ(0u, engine.ContextCount());
    EXPECT_TRUE(engine.IsLoaded());

    completionEvent->SetTestStatusOverride(false);
    const std::vector<float> expected = PatternValues(kDefaultInputElements, 160.0f);
    ExpectValuesEqual(expected, ReadTensorFloats(savedOutput));
}

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
TEST(GpuModelEngineContextTest, RealTensorRtEngineSharedByTwoContexts) {
    const char* rawEnginePath = std::getenv("NF_GPU_TENSORRT_ENGINE");
    if (rawEnginePath == nullptr || rawEnginePath[0] == '\0') {
        GTEST_SKIP() << "NF_GPU_TENSORRT_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    const std::string enginePath(rawEnginePath);

    ModelEngineConfig config;
    config.backend = "tensorrt";
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.modelVersion = "trt-env-v1";
    // Prefer two-wide batches; fall back to batch 1 for static-batch-1 engines.
    config.maxBatchSize = 2;
    std::unique_ptr<ModelEngine> engine(new ModelEngine());
    if (engine->LoadModel(config) != ErrorCode::SUCCESS) {
        engine.reset(new ModelEngine());
        config.maxBatchSize = 1;
        ASSERT_EQ(ErrorCode::SUCCESS, engine->LoadModel(config)) << engine->GetLastError();
    }
    ASSERT_TRUE(engine->IsLoaded());

    std::vector<TensorBindingSpec> inputSpecs = engine->GetInputSpecs();
    std::vector<TensorBindingSpec> outputSpecs = engine->GetOutputSpecs();
    ASSERT_FALSE(inputSpecs.empty());
    ASSERT_FALSE(outputSpecs.empty());

    int requiredStaticBatch = 0;
    for (std::size_t i = 0; i < inputSpecs.size(); ++i) {
        const TensorBindingSpec& spec = inputSpecs[i];
        ASSERT_FALSE(spec.shape.empty());
        for (std::size_t d = 1; d < spec.shape.size(); ++d) {
            if (spec.shape[d] <= 0) {
                GTEST_SKIP() << "Engine has non-batch dynamic input dimension for '" << spec.name << "'";
            }
        }
        if (spec.shape[0] > 0) {
            if (requiredStaticBatch == 0) {
                requiredStaticBatch = static_cast<int>(spec.shape[0]);
            } else if (requiredStaticBatch != static_cast<int>(spec.shape[0])) {
                GTEST_SKIP() << "Engine input tensors have differing static batch sizes";
            }
        }
        ASSERT_GT(DataTypeSizeBytes(spec.dtype), 0u);
    }
    bool dynamicBatch = false;
    for (std::size_t i = 0; i < inputSpecs.size(); ++i) {
        if (inputSpecs[i].shape[0] == -1) {
            dynamicBatch = true;
        }
    }
    const int preferredDynamicBatch = engine->MaxBatchSize() >= 2 ? 2 : 1;
    const int requestedBatch = dynamicBatch ? preferredDynamicBatch : requiredStaticBatch;
    if (requestedBatch > engine->MaxBatchSize()) {
        engine.reset(new ModelEngine());
        config.maxBatchSize = requestedBatch;
        ASSERT_EQ(ErrorCode::SUCCESS, engine->LoadModel(config)) << engine->GetLastError();
    }
    ASSERT_LE(requestedBatch, engine->MaxBatchSize());
    const int batch = requestedBatch > 0 ? requestedBatch : 1;
    inputSpecs = engine->GetInputSpecs();
    outputSpecs = engine->GetOutputSpecs();
    for (std::size_t i = 0; i < inputSpecs.size(); ++i) {
        if (inputSpecs[i].shape[0] > 0) {
            ASSERT_EQ(batch, static_cast<int>(inputSpecs[i].shape[0]));
        }
    }
    for (std::size_t i = 0; i < outputSpecs.size(); ++i) {
        const TensorBindingSpec& spec = outputSpecs[i];
        ASSERT_GT(DataTypeSizeBytes(spec.dtype), 0u);
        ASSERT_FALSE(spec.shape.empty());
    }

    std::unique_ptr<InferContext> contextA = engine->CreateContext();
    std::unique_ptr<InferContext> contextB = engine->CreateContext();
    ASSERT_NE(nullptr, contextA.get());
    ASSERT_NE(nullptr, contextB.get());
    EXPECT_EQ(2u, engine->ContextCount());
    EXPECT_NE(contextA->ContextId(), contextB->ContextId());
    EXPECT_NE(&contextA->GetStream(), &contextB->GetStream());
    EXPECT_NE(&contextA->GetMemoryPool(), &contextB->GetMemoryPool());
    EXPECT_NE(contextA->GetCompletionEvent().get(), contextB->GetCompletionEvent().get());

    const auto makeRealInputs = [&](std::uint64_t frameIdBase) {
        std::vector<GpuTensor> tensors;
        for (std::size_t i = 0; i < inputSpecs.size(); ++i) {
            const TensorBindingSpec& spec = inputSpecs[i];
            GpuTensor tensor;
            tensor.name = spec.name;
            tensor.shape = spec.shape;
            tensor.dtype = spec.dtype;
            if (tensor.shape[0] == -1) {
                tensor.shape[0] = batch;
            }
            tensor.frameId = frameIdBase + static_cast<std::uint64_t>(i);
            const std::size_t elements = ElementCount(tensor.shape);
            const std::size_t bytes = elements * DataTypeSizeBytes(spec.dtype);
            tensor.buffer = GpuBuffer::Allocate(bytes, config.deviceId, MemoryType::kDevice);
            if (tensor.buffer) {
                const std::vector<unsigned char> zeros(bytes, 0u);
                EXPECT_TRUE(tensor.buffer->CopyFromHost(zeros.data(), bytes));
            }
            tensors.push_back(tensor);
        }
        return tensors;
    };
    std::vector<GpuTensor> inputsA = makeRealInputs(1000u);
    std::vector<GpuTensor> inputsB = makeRealInputs(2000u);
    for (std::size_t i = 0; i < inputsA.size(); ++i) {
        ASSERT_TRUE(inputsA[i].IsValid());
        ASSERT_TRUE(inputsB[i].IsValid());
    }

    std::vector<GpuTensor> outputsA;
    std::vector<GpuTensor> outputsB;
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->InferAsync(inputsA, outputsA)) << contextA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextB->InferAsync(inputsB, outputsB)) << contextB->GetLastError();
    EXPECT_TRUE(contextA->IsInFlight());
    EXPECT_TRUE(contextB->IsInFlight());
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Wait()) << contextA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextB->Wait()) << contextB->GetLastError();
    EXPECT_FALSE(contextA->IsInFlight());
    EXPECT_FALSE(contextB->IsInFlight());
    EXPECT_FALSE(contextA->IsFailed());
    EXPECT_FALSE(contextB->IsFailed());
    EXPECT_EQ(GpuEventStatus::kReady, contextA->QueryStatus());
    EXPECT_EQ(GpuEventStatus::kReady, contextB->QueryStatus());

    EXPECT_EQ(outputSpecs.size(), outputsA.size());
    EXPECT_EQ(outputSpecs.size(), outputsB.size());
    std::set<const void*> outputBuffers;
    for (int contextIndex = 0; contextIndex < 2; ++contextIndex) {
        InferContext& context = contextIndex == 0 ? *contextA : *contextB;
        const std::vector<GpuTensor>& contextOutputs = context.Outputs();
        ASSERT_EQ(outputSpecs.size(), contextOutputs.size());
        for (std::size_t i = 0; i < contextOutputs.size(); ++i) {
            const GpuTensor& output = contextOutputs[i];
            const TensorBindingSpec& spec = outputSpecs[i];
            ASSERT_TRUE(output.IsValid());
            EXPECT_EQ(spec.name, output.name);
            EXPECT_EQ(spec.dtype, output.dtype);
            EXPECT_EQ(context.GetCompletionEvent().get(), output.readyEvent.get());
            ASSERT_EQ(spec.shape.size(), output.shape.size());
            for (std::size_t d = 0; d < spec.shape.size(); ++d) {
                if (spec.shape[d] > 0) {
                    EXPECT_EQ(spec.shape[d], output.shape[d]);
                } else if (d == 0) {
                    EXPECT_EQ(static_cast<std::int64_t>(batch), output.shape[d]);
                }
            }
            const std::size_t elements = ElementCount(output.shape);
            const std::size_t bytes = elements * DataTypeSizeBytes(spec.dtype);
            ASSERT_GT(bytes, 0u);
            EXPECT_EQ(bytes, output.buffer->SizeBytes());
            std::vector<unsigned char> hostOutput(bytes, 0u);
            EXPECT_TRUE(output.buffer->CopyToHost(hostOutput.data(), bytes));
            outputBuffers.insert(output.buffer.get());
        }
    }
    EXPECT_EQ(outputSpecs.size() * 2u, outputBuffers.size());
}

TEST(GpuModelEngineContextTest, RealTensorRtStaticBatchRequiresMatchingMaxBatchSize) {
    const char* rawEnginePath = std::getenv("NF_GPU_TENSORRT_ENGINE");
    if (rawEnginePath == nullptr || rawEnginePath[0] == '\0') {
        GTEST_SKIP() << "NF_GPU_TENSORRT_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngineConfig config;
    config.backend = "tensorrt";
    config.modelPath = rawEnginePath;
    config.deviceId = 0;
    config.modelVersion = "trt-static-negative-v1";
    std::unique_ptr<ModelEngine> loaded;
    int matchedMaxBatch = 0;
    for (int candidate = 1; candidate <= 16; ++candidate) {
        std::unique_ptr<ModelEngine> candidateEngine(new ModelEngine());
        config.maxBatchSize = candidate;
        if (candidateEngine->LoadModel(config) == ErrorCode::SUCCESS) {
            loaded = std::move(candidateEngine);
            matchedMaxBatch = candidate;
            break;
        }
    }
    ASSERT_NE(nullptr, loaded.get()) << "NF_GPU_TENSORRT_ENGINE did not load with maxBatchSize in 1..16";

    const std::vector<TensorBindingSpec> inputSpecs = loaded->GetInputSpecs();
    ASSERT_FALSE(inputSpecs.empty());
    bool hasStaticBatch = false;
    for (std::size_t i = 0; i < inputSpecs.size(); ++i) {
        ASSERT_FALSE(inputSpecs[i].shape.empty());
        if (inputSpecs[i].shape[0] == -1) {
            GTEST_SKIP() << "Engine '" << rawEnginePath
                         << "' has a dynamic batch; real TRT static-batch mismatch "
                            "is not applicable. Mock profile/static checks cover it.";
        }
        hasStaticBatch = true;
        EXPECT_EQ(static_cast<std::int64_t>(matchedMaxBatch), inputSpecs[i].shape[0]);
    }
    ASSERT_TRUE(hasStaticBatch);

    {
        ModelEngine tooLarge;
        config.maxBatchSize = matchedMaxBatch + 1;
        EXPECT_EQ(ErrorCode::FAILURE, tooLarge.LoadModel(config));
        EXPECT_FALSE(tooLarge.IsLoaded());
        EXPECT_EQ(0u, tooLarge.ContextCount());
        EXPECT_NE(std::string::npos, tooLarge.GetLastError().find("static"));
    }
    if (matchedMaxBatch > 1) {
        ModelEngine tooSmall;
        config.maxBatchSize = matchedMaxBatch - 1;
        EXPECT_EQ(ErrorCode::FAILURE, tooSmall.LoadModel(config));
        EXPECT_FALSE(tooSmall.IsLoaded());
        EXPECT_EQ(0u, tooSmall.ContextCount());
        EXPECT_NE(std::string::npos, tooSmall.GetLastError().find("static"));
    }
}
#endif

struct ScopedBackendUnregister {
    explicit ScopedBackendUnregister(std::string backendName) : name(std::move(backendName)) {}
    ~ScopedBackendUnregister() { ModelBackendFactory::GetInstance().Unregister(name); }
    std::string name;
};

struct CustomStatusControl {
    std::atomic<int> nextStatus{static_cast<int>(InferStatus::kOk)};
    std::atomic<int> callCount{0};
    float outputValue = 1.0f;
};

class CustomStatusContextBackend : public IInferContextBackend {
public:
    CustomStatusContextBackend(int deviceId, std::shared_ptr<CustomStatusControl> control)
        : m_deviceId(deviceId), m_control(std::move(control)) {}

    InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                           std::vector<GpuTensor>& outputs,
                           GpuStream& stream,
                           GpuMemoryPool& pool,
                           const std::shared_ptr<GpuEvent>& completionEvent,
                           std::string* error) override {
        m_control->callCount.fetch_add(1, std::memory_order_relaxed);
        const InferStatus mode = static_cast<InferStatus>(m_control->nextStatus.load(std::memory_order_acquire));
        if (mode == InferStatus::kInvalidInput) {
            if (error != nullptr) {
                *error = "custom backend rejected invalid input";
            }
            return InferStatus::kInvalidInput;
        }
        if (mode == InferStatus::kExecutionError) {
            if (error != nullptr) {
                *error = "custom backend simulated device execution error";
            }
            return InferStatus::kExecutionError;
        }

        const std::int64_t batch = inputs[0].shape[0];
        const std::size_t elements = static_cast<std::size_t>(batch) * 4u;
        const std::size_t bytes = elements * sizeof(float);
        std::shared_ptr<GpuBuffer> buffer = pool.Acquire(bytes, MemoryType::kDevice);
        if (!buffer || !buffer->IsValid()) {
            if (error != nullptr) {
                *error = "failed to acquire output buffer";
            }
            return InferStatus::kExecutionError;
        }
        const std::vector<float> values(elements, m_control->outputValue);
        if (!buffer->CopyFromHost(values.data(), bytes, &stream)) {
            if (error != nullptr) {
                *error = "failed to copy custom output";
            }
            return InferStatus::kExecutionError;
        }
        if (completionEvent) {
            buffer->AttachCompletionEvent(completionEvent);
        }

        GpuTensor out;
        out.name = "custom_out";
        out.dtype = DataType::kFloat32;
        out.shape = {batch, 4};
        out.buffer = buffer;
        out.readyEvent = completionEvent;
        out.frameId = inputs[0].frameId;
        outputs.clear();
        outputs.push_back(std::move(out));
        return InferStatus::kOk;
    }

private:
    int m_deviceId = 0;
    std::shared_ptr<CustomStatusControl> m_control;
};

class CustomStatusModelBackend : public IModelBackend {
public:
    CustomStatusModelBackend(std::string name, std::shared_ptr<CustomStatusControl> control)
        : m_name(std::move(name)), m_control(std::move(control)) {}

    std::string BackendName() const override { return m_name; }

    ErrorCode LoadModel(const ModelEngineConfig& config, std::string* /*error*/) override {
        m_deviceId = config.deviceId;
        m_maxBatchSize = config.maxBatchSize;
        TensorBindingSpec inSpec;
        inSpec.name = "custom_in";
        inSpec.dtype = DataType::kFloat32;
        inSpec.shape = {-1, 4};
        inSpec.isInput = true;
        TensorBindingSpec outSpec;
        outSpec.name = "custom_out";
        outSpec.dtype = DataType::kFloat32;
        outSpec.shape = {-1, 4};
        outSpec.isInput = false;
        m_inputs = {inSpec};
        m_outputs = {outSpec};
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    bool IsLoaded() const override { return m_loaded; }
    int DeviceId() const override { return m_deviceId; }
    int MaxBatchSize() const override { return m_maxBatchSize; }
    std::vector<TensorBindingSpec> GetInputSpecs() const override { return m_inputs; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return m_outputs; }
    int OptimizationProfileCount() const override { return 3; }

    std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& /*stream*/, std::string* /*error*/) override {
        return std::unique_ptr<IInferContextBackend>(new CustomStatusContextBackend(m_deviceId, m_control));
    }

private:
    std::string m_name;
    std::shared_ptr<CustomStatusControl> m_control;
    bool m_loaded = false;
    int m_deviceId = 0;
    int m_maxBatchSize = 1;
    std::vector<TensorBindingSpec> m_inputs;
    std::vector<TensorBindingSpec> m_outputs;
};

TEST(GpuModelEngineContextTest, NewFacadeLoadModelInferAsyncQueryStatusWait) {
    ModelEngine engine;
    ModelEngineConfig config = MakeMockConfig(4, "facade-v040");
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();
    EXPECT_TRUE(engine.IsLoaded());
    EXPECT_EQ("mock", engine.BackendName());
    EXPECT_EQ("facade-v040", engine.ModelVersion());
    EXPECT_EQ(4, engine.MaxBatchSize());
    EXPECT_EQ(1, engine.OptimizationProfileCount());

    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());
    EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_FALSE(context->IsFailed());

    GpuTensor input = MakeInputTensor("input", {2, 3, 8, 8}, 12.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->InferAsync({input}, outputs)) << context->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    EXPECT_EQ(GpuEventStatus::kReady, context->QueryStatus());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_FALSE(context->IsFailed());
    ASSERT_TRUE(ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 12.0f)));
}

TEST(GpuModelEngineContextTest, ModelBackendFactorySelfRegistersBuiltinsAndCustomBackends) {
    // Built-in backends must be available without calling RegisterBuiltinGpuModules().
    ModelBackendFactory& factory = ModelBackendFactory::GetInstance();
    EXPECT_TRUE(factory.HasBackend("mock"));
    EXPECT_TRUE(factory.HasBackend("tensorrt"));

    const std::vector<std::string> listed = factory.ListBackends();
    EXPECT_NE(listed.end(), std::find(listed.begin(), listed.end(), "mock"));
    EXPECT_NE(listed.end(), std::find(listed.begin(), listed.end(), "tensorrt"));

    const std::string customName = "test_custom_npu_backend_1b";
    std::shared_ptr<CustomStatusControl> control(new CustomStatusControl());
    control->outputValue = 42.5f;
    factory.Register(customName, [customName, control]() {
        return std::unique_ptr<IModelBackend>(new CustomStatusModelBackend(customName, control));
    });
    ScopedBackendUnregister guard(customName);
    ASSERT_TRUE(factory.HasBackend(customName));

    ModelEngine engine;
    ModelEngineConfig cfg;
    cfg.backend = customName;
    cfg.deviceId = 0;
    cfg.maxBatchSize = 2;
    cfg.modelVersion = "npu-v1";
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(cfg)) << engine.GetLastError();
    EXPECT_EQ(customName, engine.BackendName());
    EXPECT_EQ(3, engine.OptimizationProfileCount());

    std::unique_ptr<InferContext> ctx = engine.CreateContext();
    ASSERT_NE(nullptr, ctx.get());
    GpuTensor input = MakeInputTensor("custom_in", {2, 4}, 1.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, ctx->InferAsync({input}, outputs)) << ctx->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctx->Wait()) << ctx->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ("custom_out", outputs[0].name);
    EXPECT_EQ((TensorShape{2, 4}), outputs[0].shape);
    ExpectValuesEqual(std::vector<float>(8u, 42.5f), ReadTensorFloats(outputs[0]));
    EXPECT_EQ(1, control->callCount.load());
}

TEST(GpuModelEngineContextTest, InferStatusSeparatesInvalidInputFromExecutionError) {
    const std::string customName = "test_infer_status_backend_1b";
    std::shared_ptr<CustomStatusControl> control(new CustomStatusControl());
    control->outputValue = 5.5f;
    ModelBackendFactory::GetInstance().Register(customName, [customName, control]() {
        return std::unique_ptr<IModelBackend>(new CustomStatusModelBackend(customName, control));
    });
    ScopedBackendUnregister guard(customName);

    ModelEngine engine;
    ModelEngineConfig cfg;
    cfg.backend = customName;
    cfg.deviceId = 0;
    cfg.maxBatchSize = 2;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(cfg)) << engine.GetLastError();

    std::unique_ptr<InferContext> ctx = engine.CreateContext();
    ASSERT_NE(nullptr, ctx.get());

    // 1. Initial successful submission establishes completed Outputs().
    GpuTensor input = MakeInputTensor("custom_in", {1, 4}, 1.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, ctx->InferAsync({input}, outputs)) << ctx->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctx->Wait()) << ctx->GetLastError();
    ASSERT_EQ(1u, ctx->Outputs().size());
    const std::shared_ptr<GpuBuffer> priorBuffer = ctx->Outputs()[0].buffer;
    ExpectValuesEqual(std::vector<float>(4u, 5.5f), ReadTensorFloats(ctx->Outputs()[0]));

    // 2. Backend returns InferStatus::kInvalidInput: returns FAILURE, preserves
    //    prior Outputs() and caller's outputs, and MUST NOT poison InferContext.
    control->nextStatus.store(static_cast<int>(InferStatus::kInvalidInput), std::memory_order_release);
    std::vector<GpuTensor> rejectedOutputs;
    rejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, ctx->InferAsync({input}, rejectedOutputs));
    EXPECT_FALSE(ctx->IsFailed());
    EXPECT_FALSE(ctx->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kReady, ctx->QueryStatus());
    EXPECT_NE(std::string::npos, ctx->GetLastError().find("custom backend rejected invalid input"));
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, ctx->Outputs().size());
    EXPECT_EQ(priorBuffer.get(), ctx->Outputs()[0].buffer.get());
    ExpectValuesEqual(std::vector<float>(4u, 5.5f), ReadTensorFloats(ctx->Outputs()[0]));

    // 3. Subsequent valid call succeeds on the unpoisoned context.
    control->outputValue = 9.25f;
    control->nextStatus.store(static_cast<int>(InferStatus::kOk), std::memory_order_release);
    ASSERT_EQ(ErrorCode::SUCCESS, ctx->InferAsync({input}, outputs)) << ctx->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctx->Wait()) << ctx->GetLastError();
    ExpectValuesEqual(std::vector<float>(4u, 9.25f), ReadTensorFloats(ctx->Outputs()[0]));

    // 4. Backend returns InferStatus::kExecutionError: marks context permanently failed.
    control->nextStatus.store(static_cast<int>(InferStatus::kExecutionError), std::memory_order_release);
    EXPECT_EQ(ErrorCode::FAILURE, ctx->InferAsync({input}, rejectedOutputs));
    EXPECT_TRUE(ctx->IsFailed());
    EXPECT_FALSE(ctx->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kError, ctx->QueryStatus());
    EXPECT_NE(std::string::npos, ctx->GetLastError().find("simulated device execution error"));
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());

    // 5. Poisoned context rejects all subsequent InferAsync calls without invoking backend.
    const int callsBeforePoisonedSubmit = control->callCount.load();
    control->nextStatus.store(static_cast<int>(InferStatus::kOk), std::memory_order_release);
    EXPECT_EQ(ErrorCode::FAILURE, ctx->InferAsync({input}, rejectedOutputs));
    EXPECT_TRUE(ctx->IsFailed());
    EXPECT_EQ(callsBeforePoisonedSubmit, control->callCount.load());
}

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
TEST(GpuModelEngineContextTest, RealTensorRtSingleProfileDynamicEngineFailsFastOnSecondContext) {
    const char* rawEnginePath = std::getenv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    if (rawEnginePath == nullptr || rawEnginePath[0] == '\0') {
        GTEST_SKIP() << "NF_GPU_TENSORRT_DYNAMIC_ENGINE not set";
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    ModelEngine engine;
    ModelEngineConfig config;
    config.backend = "tensorrt";
    config.modelPath = rawEnginePath;
    config.deviceId = 0;
    config.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();
    EXPECT_EQ(1, engine.OptimizationProfileCount());

    const std::vector<TensorBindingSpec> inputSpecs = engine.GetInputSpecs();
    ASSERT_EQ(1u, inputSpecs.size());
    EXPECT_EQ((TensorShape{1, 3, 4, 4}), inputSpecs[0].minShape);
    EXPECT_EQ((TensorShape{4, 3, 4, 4}), inputSpecs[0].maxShape);
    ASSERT_EQ(1u, inputSpecs[0].profileRanges.size());
    EXPECT_EQ((TensorShape{1, 3, 4, 4}), inputSpecs[0].profileRanges[0].minShape);
    EXPECT_EQ((TensorShape{4, 3, 4, 4}), inputSpecs[0].profileRanges[0].maxShape);

    std::unique_ptr<InferContext> ctx1 = engine.CreateContext();
    ASSERT_NE(nullptr, ctx1.get()) << engine.GetLastError();
    EXPECT_EQ(1u, engine.ContextCount());

    // Single-profile dynamic TRT engine must fail fast on a 2nd concurrent context.
    std::unique_ptr<InferContext> ctx2 = engine.CreateContext();
    EXPECT_EQ(nullptr, ctx2.get());
    EXPECT_EQ(1u, engine.ContextCount());
    EXPECT_NE(std::string::npos, engine.GetLastError().find("optimization profile"));

    // Run inference on ctx1.
    GpuTensor input = MakeInputTensor("input", {2, 3, 4, 4}, 1.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, ctx1->InferAsync({input}, outputs)) << ctx1->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctx1->Wait()) << ctx1->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    EXPECT_EQ((TensorShape{2, 3, 4, 4}), outputs[0].shape);

    // Destroying ctx1 releases profile 0 so a new context can be created.
    ctx1.reset();
    EXPECT_EQ(0u, engine.ContextCount());

    std::unique_ptr<InferContext> ctx3 = engine.CreateContext();
    ASSERT_NE(nullptr, ctx3.get()) << engine.GetLastError();
    EXPECT_EQ(1u, engine.ContextCount());
    ASSERT_EQ(ErrorCode::SUCCESS, ctx3->InferAsync({input}, outputs)) << ctx3->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctx3->Wait()) << ctx3->GetLastError();
}

TEST(GpuModelEngineContextTest, RealTensorRtMultiProfileDynamicEngineSupportsConcurrentContexts) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    std::string enginePath;
    const char* rawEnvPath = std::getenv("NF_GPU_TENSORRT_MULTIPROFILE_ENGINE");
    if (rawEnvPath != nullptr && rawEnvPath[0] != '\0') {
        enginePath = rawEnvPath;
    } else {
        const std::string defaultFixture = "third_party/tiny_dynamic_2profiles.engine";
        std::ifstream probe(defaultFixture, std::ios::binary);
        if (probe.is_open()) {
            enginePath = defaultFixture;
        }
    }
    if (enginePath.empty()) {
        GTEST_SKIP() << "NF_GPU_TENSORRT_MULTIPROFILE_ENGINE not set and third_party/tiny_dynamic_2profiles.engine "
                        "not found";
    }

    ModelEngine engine;
    ModelEngineConfig config;
    config.backend = "tensorrt";
    config.modelPath = enginePath;
    config.deviceId = 0;
    config.maxBatchSize = 4;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.LoadModel(config)) << engine.GetLastError();
    ASSERT_GE(engine.OptimizationProfileCount(), 2);

    const std::vector<TensorBindingSpec> inputSpecs = engine.GetInputSpecs();
    ASSERT_EQ(1u, inputSpecs.size());
    ASSERT_GE(static_cast<int>(inputSpecs[0].profileRanges.size()), 2);

    std::unique_ptr<InferContext> ctxA = engine.CreateContext();
    std::unique_ptr<InferContext> ctxB = engine.CreateContext();
    ASSERT_NE(nullptr, ctxA.get()) << engine.GetLastError();
    ASSERT_NE(nullptr, ctxB.get()) << engine.GetLastError();
    EXPECT_EQ(2u, engine.ContextCount());
    EXPECT_NE(&ctxA->GetStream(), &ctxB->GetStream());

    if (engine.OptimizationProfileCount() == 2) {
        std::unique_ptr<InferContext> ctxOver = engine.CreateContext();
        EXPECT_EQ(nullptr, ctxOver.get());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("optimization profile"));
        EXPECT_EQ(2u, engine.ContextCount());
    }

    const std::vector<float> valsA(48u, 1.5f);
    const std::vector<float> valsB(3u * 48u, 2.5f);
    GpuTensor inputA;
    inputA.name = "input";
    inputA.shape = {1, 3, 4, 4};
    inputA.dtype = DataType::kFloat32;
    inputA.buffer = GpuBuffer::Allocate(valsA.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, inputA.buffer.get());
    ASSERT_TRUE(inputA.buffer->CopyFromHost(valsA.data(), valsA.size() * sizeof(float)));

    GpuTensor inputB;
    inputB.name = "input";
    inputB.shape = {3, 3, 4, 4};
    inputB.dtype = DataType::kFloat32;
    inputB.buffer = GpuBuffer::Allocate(valsB.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, inputB.buffer.get());
    ASSERT_TRUE(inputB.buffer->CopyFromHost(valsB.data(), valsB.size() * sizeof(float)));

    std::vector<GpuTensor> outputsA;
    std::vector<GpuTensor> outputsB;
    ASSERT_EQ(ErrorCode::SUCCESS, ctxA->InferAsync({inputA}, outputsA)) << ctxA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctxB->InferAsync({inputB}, outputsB)) << ctxB->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctxA->Wait()) << ctxA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctxB->Wait()) << ctxB->GetLastError();

    ASSERT_EQ(1u, outputsA.size());
    ASSERT_EQ(1u, outputsB.size());
    EXPECT_NE(outputsA[0].buffer.get(), outputsB[0].buffer.get());
    EXPECT_EQ((TensorShape{1, 3, 4, 4}), outputsA[0].shape);
    EXPECT_EQ((TensorShape{3, 3, 4, 4}), outputsB[0].shape);

    const std::vector<float> hostA = ReadTensorFloats(outputsA[0]);
    const std::vector<float> hostB = ReadTensorFloats(outputsB[0]);
    ASSERT_EQ(valsA.size(), hostA.size());
    ASSERT_EQ(valsB.size(), hostB.size());
    for (std::size_t i = 0; i < hostA.size(); ++i) {
        EXPECT_NEAR(3.0f, hostA[i], 1e-4f) << "ctxA index " << i;
    }
    for (std::size_t i = 0; i < hostB.size(); ++i) {
        EXPECT_NEAR(5.0f, hostB[i], 1e-4f) << "ctxB index " << i;
    }

    // Releasing ctxA returns its profile slot so a replacement context can be created.
    ctxA.reset();
    EXPECT_EQ(1u, engine.ContextCount());
    std::unique_ptr<InferContext> ctxC = engine.CreateContext();
    ASSERT_NE(nullptr, ctxC.get()) << engine.GetLastError();
    EXPECT_EQ(2u, engine.ContextCount());
    std::vector<GpuTensor> outputsC;
    ASSERT_EQ(ErrorCode::SUCCESS, ctxC->InferAsync({inputA}, outputsC)) << ctxC->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, ctxC->Wait()) << ctxC->GetLastError();
    const std::vector<float> hostC = ReadTensorFloats(outputsC[0]);
    ASSERT_EQ(valsA.size(), hostC.size());
    EXPECT_NEAR(3.0f, hostC[0], 1e-4f);
}
#endif

}  // namespace

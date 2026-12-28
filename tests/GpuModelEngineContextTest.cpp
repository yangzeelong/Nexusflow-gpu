#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/InferContext.hpp>
#include <nexusflow_gpu/inference/ModelEngine.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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

GpuTensor MakeInputTensor(const std::string& name,
                          const TensorShape& shape,
                          float base,
                          int allocationBatch = -1) {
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
    const TensorShape expectedShape = {
        static_cast<std::int64_t>(batchSize), 3, 8, 8};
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
    EXPECT_EQ(ErrorCode::FAILURE, engine.Load(invalidBackend));
    EXPECT_FALSE(engine.IsLoaded());
    EXPECT_FALSE(engine.GetLastError().empty());
    EXPECT_EQ(nullptr, engine.CreateContext().get());

    ModelEngineConfig missingTrtEngine;
    missingTrtEngine.backend = "tensorrt";
    missingTrtEngine.modelPath = "nexusflow_missing_tensorrt_engine_7f3c.engine";
    missingTrtEngine.deviceId = 0;
    missingTrtEngine.maxBatchSize = 1;
    EXPECT_EQ(ErrorCode::FAILURE, engine.Load(missingTrtEngine));
    EXPECT_FALSE(engine.IsLoaded());
    EXPECT_FALSE(engine.GetLastError().empty());
    EXPECT_EQ(nullptr, engine.CreateContext().get());

    // A failed load leaves the engine unloaded, so a subsequent valid Load may retry.
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(2, "retry-v1")));
    EXPECT_TRUE(engine.IsLoaded());
    EXPECT_TRUE(engine.GetLastError().empty());
    context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());
    EXPECT_EQ(1u, engine.ContextCount());
    EXPECT_TRUE(engine.GetLastError().empty());

    // A second Load is rejected and must preserve both the loaded model and its specs.
    ModelEngineConfig replacement = MakeMockConfig(4, "retry-v2");
    replacement.backendOptions["mock.output.fill"] = "9.0";
    EXPECT_EQ(ErrorCode::FAILURE, engine.Load(replacement));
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
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.fill"] = "not-a-float";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
    {
        // In copy mode output bytes must match the (one) input bytes.
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.shape"] = "-1,3,8,4";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(0);
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
    }
}

TEST(GpuModelEngineContextTest, MockStaticBatchShapesMustMatchMaxBatchSize) {
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(1);
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("static mock input batch"));
        EXPECT_EQ(0u, engine.ContextCount());
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(3);
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("static mock input batch"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        config.backendOptions["mock.output.shape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos, engine.GetLastError().find("batches differ"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.shape"] = "3,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos,
                  engine.GetLastError().find("static mock output batch"));
    }
    {
        // A static output batch below maxBatchSize is selectable by concrete
        // input batch, so it remains valid (unlike a static input batch).
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.output.shape"] = "1,3,8,8";
        ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config)) << engine.GetLastError();
        ASSERT_EQ(1u, engine.GetOutputSpecs().size());
        EXPECT_EQ((TensorShape{1, 3, 8, 8}), engine.GetOutputSpecs()[0].shape);
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2, "static-batch-v1");
        config.backendOptions["mock.input.shape"] = "2,3,8,8";
        ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config)) << engine.GetLastError();
        ASSERT_EQ(1u, engine.GetInputSpecs().size());
        EXPECT_EQ((TensorShape{2, 3, 8, 8}), engine.GetInputSpecs()[0].shape);
        std::unique_ptr<InferContext> context = engine.CreateContext();
        ASSERT_NE(nullptr, context.get());
        GpuTensor input = MakeInputTensor("input", {2, 3, 8, 8}, 11.0f);
        std::vector<GpuTensor> outputs;
        ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({input}, outputs))
            << context->GetLastError();
        ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
        ASSERT_TRUE(ExpectMockOutput(*context, 2,
                                     PatternValues(2u * kDefaultInputElements, 11.0f)));
    }
}

TEST(GpuModelEngineContextTest, MockProfileOptionsValidateAtLoad) {
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.input.profile.minShape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos,
                  engine.GetLastError().find("must be provided together"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2);
        config.backendOptions["mock.input.profile.minShape"] = "2,3,8,8";
        config.backendOptions["mock.input.profile.maxShape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos,
                  engine.GetLastError().find("min shape must not exceed max shape"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(1);
        config.backendOptions["mock.input.profile.minShape"] = "2,3,8,8";
        config.backendOptions["mock.input.profile.maxShape"] = "4,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos,
                  engine.GetLastError().find("below the profile kMIN batch"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(3);
        config.backendOptions["mock.input.profile.minShape"] = "1,3,8,8";
        config.backendOptions["mock.input.profile.maxShape"] = "2,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos,
                  engine.GetLastError().find("exceeds the profile kMAX batch"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(1);
        config.backendOptions["mock.input.shape"] = "1,3,8,8";
        config.backendOptions["mock.input.profile.minShape"] = "1,3,7,8";
        config.backendOptions["mock.input.profile.maxShape"] = "1,3,8,8";
        EXPECT_EQ(ErrorCode::FAILURE, engine.Load(config));
        EXPECT_FALSE(engine.IsLoaded());
        EXPECT_NE(std::string::npos,
                  engine.GetLastError().find("profile range for static input dimension"));
    }
    {
        ModelEngine engine;
        ModelEngineConfig config = MakeMockConfig(2, "profile-valid-v1");
        config.backendOptions["mock.input.shape"] = "-1,3,-1,8";
        config.backendOptions["mock.output.shape"] = "-1,3,2,8";
        config.backendOptions["mock.output.fill"] = "4.0";
        config.backendOptions["mock.input.profile.minShape"] = "1,3,2,8";
        config.backendOptions["mock.input.profile.maxShape"] = "2,3,5,8";
        ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config)) << engine.GetLastError();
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
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config)) << engine.GetLastError();

    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    GpuTensor firstInput = MakeInputTensor("input", {2, 3, 2, 8}, 25.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({firstInput}, outputs))
        << context->GetLastError();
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
        EXPECT_EQ(GpuEventStatus::kReady, context->Status());
        ASSERT_EQ(1u, rejectedOutputs.size());
        EXPECT_EQ("sentinel", rejectedOutputs[0].name);
        EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
        ASSERT_EQ(1u, context->Outputs().size());
        EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());
        ExpectValuesEqual(std::vector<float>(96u, 7.5f),
                          ReadTensorFloats(context->Outputs()[0]));
    };

    GpuTensor batchBelowMin = MakeInputTensor("input", {1, 3, 2, 8}, 26.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({batchBelowMin}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor dimBelowMin = MakeInputTensor("input", {2, 3, 1, 8}, 27.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({dimBelowMin}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor dimAboveMax = MakeInputTensor("input", {2, 3, 6, 8}, 28.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({dimAboveMax}, rejectedOutputs));
    expectRejectedWithoutFailure();

    // The maximum non-batch dimension and the maximum batch remain valid
    // after profile errors, and the error does not poison the context's last
    // completed outputs.
    GpuTensor validAtMaxDim = MakeInputTensor("input", {2, 3, 5, 8}, 29.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({validAtMaxDim}, rejectedOutputs))
        << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ((TensorShape{2, 3, 2, 8}), rejectedOutputs[0].shape);
    ExpectValuesEqual(std::vector<float>(96u, 7.5f), ReadTensorFloats(rejectedOutputs[0]));

    GpuTensor validAtMaxBatch = MakeInputTensor("input", {4, 3, 2, 8}, 30.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({validAtMaxBatch}, rejectedOutputs))
        << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ((TensorShape{4, 3, 2, 8}), context->Outputs()[0].shape);
    ExpectValuesEqual(std::vector<float>(192u, 7.5f),
                      ReadTensorFloats(context->Outputs()[0]));
}

TEST(GpuModelEngineContextTest, MockFillAndShapeOptionsDriveOutputs) {
    ModelEngine engine;
    ModelEngineConfig config = MakeMockConfig(3, "fill-v1");
    config.backendOptions["mock.input.shape"] = "-1,1,2,2";
    config.backendOptions["mock.output.shape"] = "-1,2,2";
    config.backendOptions["mock.output.fill"] = "3.25";
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config)) << engine.GetLastError();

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
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({batch2}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_EQ(1u, outputs.size());
    ASSERT_TRUE(outputs[0].IsValid());
    EXPECT_EQ((TensorShape{2, 2, 2}), outputs[0].shape);
    EXPECT_EQ(8u * sizeof(float), outputs[0].buffer->SizeBytes());
    EXPECT_EQ(outputs[0].readyEvent.get(), context->GetCompletionEvent().get());
    const float fill = 3.25f;
    ExpectValuesEqual(std::vector<float>(8u, fill), ReadTensorFloats(outputs[0]));

    GpuTensor batch3 = MakeInputTensor("input", {3, 1, 2, 2}, 9.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({batch3}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    EXPECT_EQ((TensorShape{3, 2, 2}), outputs[0].shape);
    ExpectValuesEqual(std::vector<float>(12u, fill), ReadTensorFloats(outputs[0]));
}

TEST(GpuModelEngineContextTest, FourContextsSubmitConcurrentlyWithDistinctOutputs) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(4, "n4-v1")));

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
        ASSERT_EQ(ErrorCode::SUCCESS, contexts.back()->Submit({inputs.back()}, outputs))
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
        ASSERT_EQ(ErrorCode::SUCCESS, contexts[i]->Wait())
            << "context " << i << ": " << contexts[i]->GetLastError();
        EXPECT_FALSE(contexts[i]->IsInFlight());
        EXPECT_FALSE(contexts[i]->IsFailed());
        EXPECT_EQ(GpuEventStatus::kReady, contexts[i]->Status());
        EXPECT_TRUE(ExpectMockOutput(
            *contexts[i], 1, PatternValues(kDefaultInputElements, bases[i])));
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
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(4, "batch-v1")));
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    // Batch 1.
    GpuTensor inputB1 = MakeInputTensor("input", {1, 3, 8, 8}, 10.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({inputB1}, outputs)) << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(ExpectMockOutput(*context, 1, PatternValues(kDefaultInputElements, 10.0f)));

    // Batch maxBatchSize.
    GpuTensor inputB4 = MakeInputTensor("input", {4, 3, 8, 8}, 20.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({inputB4}, outputs)) << context->GetLastError();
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
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({inputB0}, rejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kReady, context->Status());
    EXPECT_FALSE(context->GetLastError().empty());
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ("sentinel", rejectedOutputs[0].name);
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());

    // Batch > maxBatchSize is rejected the same way.
    GpuTensor inputB5 = MakeInputTensor("input", {5, 3, 8, 8}, 0.0f);
    ASSERT_TRUE(inputB5.IsValid());
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({inputB5}, rejectedOutputs));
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
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({inFlightInputB2}, outputs))
        << context->GetLastError();
    ASSERT_TRUE(context->IsInFlight());
    const std::shared_ptr<GpuBuffer> inFlightOutputBuffer = context->Outputs()[0].buffer;
    const GpuEvent* inFlightEvent = context->GetCompletionEvent().get();

    // A second Submit while busy is rejected without replacing outputs or event.
    GpuTensor busyProbeInput = MakeInputTensor("input", {1, 3, 8, 8}, 35.0f);
    rejectedOutputs.clear();
    rejectedOutputs.push_back(MakeSentinelTensor());
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({busyProbeInput}, rejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_TRUE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kPending, context->Status());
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
    ASSERT_TRUE(
        ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 30.0f)));

    // After Wait the same context can submit and complete another job.
    GpuTensor resumedInputB3 = MakeInputTensor("input", {3, 3, 8, 8}, 40.0f);
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({resumedInputB3}, outputs))
        << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(
        ExpectMockOutput(*context, 3, PatternValues(3u * kDefaultInputElements, 40.0f)));
}

TEST(GpuModelEngineContextTest, ParameterErrorsLeaveCompletedOutputsUsable) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(4, "params-v1")));
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    GpuTensor initialInput = MakeInputTensor("input", {1, 3, 8, 8}, 50.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({initialInput}, outputs))
        << context->GetLastError();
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
        EXPECT_EQ(GpuEventStatus::kReady, context->Status());
        ASSERT_EQ(1u, rejectedOutputs.size());
        EXPECT_EQ("sentinel", rejectedOutputs[0].name);
        EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
        ASSERT_EQ(1u, context->Outputs().size());
        EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());
    };

    const std::vector<GpuTensor> noInputs;
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit(noInputs, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor validInput = MakeInputTensor("input", {1, 3, 8, 8}, 51.0f);
    GpuTensor secondValidInput = MakeInputTensor("input", {1, 3, 8, 8}, 52.0f);
    std::vector<GpuTensor> twoInputs;
    twoInputs.push_back(validInput);
    twoInputs.push_back(secondValidInput);
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit(twoInputs, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongName = MakeInputTensor("images", {1, 3, 8, 8}, 53.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({wrongName}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongDtype = MakeInputTensor("input", {1, 3, 8, 8}, 54.0f);
    wrongDtype.dtype = DataType::kFloat16;
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({wrongDtype}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongRank = MakeInputTensor("input", {1, 3, 8}, 55.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({wrongRank}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor wrongStaticDim = MakeInputTensor("input", {1, 3, 8, 7}, 56.0f);
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({wrongStaticDim}, rejectedOutputs));
    expectRejectedWithoutFailure();

    GpuTensor undersized = MakeInputTensor("input", {1, 3, 8, 8}, 57.0f);
    undersized.buffer = GpuBuffer::Allocate(sizeof(float), 0, MemoryType::kDevice);
    ASSERT_TRUE(undersized.IsValid());
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({undersized}, rejectedOutputs));
    expectRejectedWithoutFailure();

    std::vector<GpuTensor> finalOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({validInput}, finalOutputs))
        << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(
        ExpectMockOutput(*context, 1, PatternValues(kDefaultInputElements, 51.0f)));

    // A mock output whose concrete batch cannot be resolved for the requested
    // input batch is a parameter error too: no failure state, and the last
    // completed job remains usable for a valid submission.
    ModelEngine shapeEngine;
    ModelEngineConfig shapeConfig = MakeMockConfig(2, "params-shape-v1");
    shapeConfig.backendOptions["mock.output.shape"] = "1,3,8,8";
    ASSERT_EQ(ErrorCode::SUCCESS, shapeEngine.Load(shapeConfig))
        << shapeEngine.GetLastError();
    std::unique_ptr<InferContext> shapeContext = shapeEngine.CreateContext();
    ASSERT_NE(nullptr, shapeContext.get());
    std::vector<GpuTensor> shapeOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->Submit({validInput}, shapeOutputs))
        << shapeContext->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->Wait()) << shapeContext->GetLastError();
    const std::shared_ptr<GpuBuffer> shapeCompletedBuffer = shapeContext->Outputs()[0].buffer;
    ASSERT_NE(nullptr, shapeCompletedBuffer.get());
    GpuTensor batch2Input = MakeInputTensor("input", {2, 3, 8, 8}, 58.0f);
    std::vector<GpuTensor> shapeRejectedOutputs;
    shapeRejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> shapeSentinelBuffer = shapeRejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE,
              shapeContext->Submit({batch2Input}, shapeRejectedOutputs));
    EXPECT_FALSE(shapeContext->IsFailed());
    EXPECT_FALSE(shapeContext->IsInFlight());
    EXPECT_FALSE(shapeContext->GetLastError().empty());
    ASSERT_EQ(1u, shapeRejectedOutputs.size());
    EXPECT_EQ("sentinel", shapeRejectedOutputs[0].name);
    EXPECT_EQ(shapeSentinelBuffer.get(), shapeRejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, shapeContext->Outputs().size());
    EXPECT_EQ(shapeCompletedBuffer.get(), shapeContext->Outputs()[0].buffer.get());
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->Submit({validInput}, shapeOutputs))
        << shapeContext->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, shapeContext->Wait()) << shapeContext->GetLastError();
    ASSERT_TRUE(
        ExpectMockOutput(*shapeContext, 1, PatternValues(kDefaultInputElements, 51.0f)));
}

TEST(GpuModelEngineContextTest, StaticOutputBatchMismatchIsParameterError) {
    ModelEngine engine;
    ModelEngineConfig config = MakeMockConfig(4, "static-output-batch-v1");
    config.backendOptions["mock.output.shape"] = "2,3,8,8";
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(config)) << engine.GetLastError();
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());

    // The input is dynamic at batch 3, but the static output batch is 2.
    // This must be a plain parameter error before any stream work.
    GpuTensor wrongBatchInput = MakeInputTensor("input", {3, 3, 8, 8}, 70.0f);
    std::vector<GpuTensor> rejectedOutputs;
    rejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> sentinelBuffer = rejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({wrongBatchInput}, rejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kReady, context->Status());
    EXPECT_NE(std::string::npos, context->GetLastError().find("static batch"));
    ASSERT_EQ(1u, rejectedOutputs.size());
    EXPECT_EQ("sentinel", rejectedOutputs[0].name);
    EXPECT_EQ(sentinelBuffer.get(), rejectedOutputs[0].buffer.get());
    EXPECT_TRUE(context->Outputs().empty());

    // The matching batch still succeeds; then a rejected batch must not
    // replace the previously completed output.
    GpuTensor validBatchInput = MakeInputTensor("input", {2, 3, 8, 8}, 71.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({validBatchInput}, outputs))
        << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(
        ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 71.0f)));
    const std::shared_ptr<GpuBuffer> completedBuffer = context->Outputs()[0].buffer;

    std::vector<GpuTensor> laterRejectedOutputs;
    laterRejectedOutputs.push_back(MakeSentinelTensor());
    const std::shared_ptr<GpuBuffer> laterSentinelBuffer = laterRejectedOutputs[0].buffer;
    EXPECT_EQ(ErrorCode::FAILURE, context->Submit({wrongBatchInput}, laterRejectedOutputs));
    EXPECT_FALSE(context->IsFailed());
    EXPECT_FALSE(context->IsInFlight());
    EXPECT_EQ(GpuEventStatus::kReady, context->Status());
    EXPECT_NE(std::string::npos, context->GetLastError().find("static batch"));
    ASSERT_EQ(1u, laterRejectedOutputs.size());
    EXPECT_EQ("sentinel", laterRejectedOutputs[0].name);
    EXPECT_EQ(laterSentinelBuffer.get(), laterRejectedOutputs[0].buffer.get());
    ASSERT_EQ(1u, context->Outputs().size());
    EXPECT_EQ(completedBuffer.get(), context->Outputs()[0].buffer.get());
    ASSERT_TRUE(
        ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 71.0f)));

    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({validBatchInput}, outputs))
        << context->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, context->Wait()) << context->GetLastError();
    ASSERT_TRUE(
        ExpectMockOutput(*context, 2, PatternValues(2u * kDefaultInputElements, 71.0f)));
}

TEST(GpuModelEngineContextTest, CompletionEventErrorsAreIsolatedPerContext) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(4, "errors-v1")));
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
    ASSERT_EQ(ErrorCode::SUCCESS, statusContext->Submit({statusInput}, statusOutputs));
    ASSERT_EQ(ErrorCode::SUCCESS, waitContext->Submit({waitInput}, waitOutputs));
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->Submit({healthyInput}, healthyOutputs));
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
    EXPECT_EQ(GpuEventStatus::kError, statusContext->Status());
    EXPECT_TRUE(statusContext->IsFailed());
    EXPECT_FALSE(statusContext->IsInFlight());
    EXPECT_FALSE(statusContext->GetLastError().empty());
    EXPECT_EQ(GpuEventStatus::kError, statusContext->Status());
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
        EXPECT_EQ(ErrorCode::FAILURE, failedContext.Submit({input}, rejectedOutputs));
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
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->Wait())
        << healthyContext->GetLastError();
    EXPECT_FALSE(healthyContext->IsFailed());
    EXPECT_EQ(GpuEventStatus::kReady, healthyContext->Status());
    ASSERT_TRUE(
        ExpectMockOutput(*healthyContext, 1, PatternValues(kDefaultInputElements, 80.0f)));

    GpuTensor healthySecondInput = MakeInputTensor("input", {1, 3, 8, 8}, 81.0f);
    std::vector<GpuTensor> healthySecondOutputs;
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->Submit({healthySecondInput}, healthySecondOutputs))
        << healthyContext->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, healthyContext->Wait()) << healthyContext->GetLastError();
    ASSERT_TRUE(
        ExpectMockOutput(*healthyContext, 1, PatternValues(kDefaultInputElements, 81.0f)));

    statusEvent->SetTestStatusOverride(false);
    waitEvent->SetTestStatusOverride(false);
}

TEST(GpuModelEngineContextTest, InputReadyEventsAreAwaitedByContext) {
    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(2, "ready-v1")));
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
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({input}, outputs))
        << context->GetLastError();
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
    EXPECT_EQ(ErrorCode::FAILURE, failingContext->Submit({failingInput}, rejectedOutputs));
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
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(2, "outputs-v1")));
    std::unique_ptr<InferContext> contextA = engine.CreateContext();
    std::unique_ptr<InferContext> contextB = engine.CreateContext();
    ASSERT_NE(nullptr, contextA.get());
    ASSERT_NE(nullptr, contextB.get());

    GpuTensor inputA1 = MakeInputTensor("input", {1, 3, 8, 8}, 100.0f);
    std::vector<GpuTensor> outputsA;
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Submit({inputA1}, outputsA))
        << contextA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Wait()) << contextA->GetLastError();
    // Hold the old output handle while the context runs a later job.
    GpuTensor oldOutputA = contextA->Outputs()[0];
    ASSERT_TRUE(oldOutputA.IsValid());

    GpuTensor inputB1 = MakeInputTensor("input", {1, 3, 8, 8}, 200.0f);
    std::vector<GpuTensor> outputsB;
    ASSERT_EQ(ErrorCode::SUCCESS, contextB->Submit({inputB1}, outputsB))
        << contextB->GetLastError();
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
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Submit({inputA2}, outputsA))
        << contextA->GetLastError();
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
    static_assert(!std::is_copy_constructible<ModelEngine>::value,
                  "ModelEngine must not copy model weights");
    static_assert(!std::is_copy_assignable<ModelEngine>::value,
                  "ModelEngine must not copy model weights");
    static_assert(std::is_move_constructible<ModelEngine>::value,
                  "ModelEngine handles must be movable");
    static_assert(std::is_move_assignable<ModelEngine>::value,
                  "ModelEngine handles must be move-assignable");

    ModelEngine engine;
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(2, "shared-v1")));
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
    ASSERT_EQ(ErrorCode::SUCCESS, first->Submit({input1}, outputs)) << first->GetLastError();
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
    ASSERT_EQ(ErrorCode::SUCCESS, second->Submit({input2}, outputs)) << second->GetLastError();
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
    ASSERT_EQ(ErrorCode::SUCCESS, fresh->Submit({input3}, outputs)) << fresh->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, fresh->Wait()) << fresh->GetLastError();
    ASSERT_TRUE(
        ExpectMockOutput(*fresh, 2, PatternValues(2u * kDefaultInputElements, 130.0f)));
    fresh.reset();
    EXPECT_EQ(0u, assigned.ContextCount());
}

TEST(GpuModelEngineContextTest, ContextsSurviveDestroyedModelEngineHandle) {
    std::unique_ptr<ModelEngine> engine(new ModelEngine());
    ASSERT_EQ(ErrorCode::SUCCESS, engine->Load(MakeMockConfig(2, "lifetime-v1")));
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
    ASSERT_EQ(ErrorCode::SUCCESS, first->Submit({firstInput}, firstOutputs))
        << first->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, second->Submit({secondInput}, secondOutputs))
        << second->GetLastError();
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
    ASSERT_EQ(ErrorCode::SUCCESS, engine.Load(MakeMockConfig(2, "inflight-v1")));
    std::unique_ptr<InferContext> context = engine.CreateContext();
    ASSERT_NE(nullptr, context.get());
    EXPECT_EQ(1u, engine.ContextCount());

    GpuTensor input = MakeInputTensor("input", {1, 3, 8, 8}, 160.0f);
    std::vector<GpuTensor> outputs;
    ASSERT_EQ(ErrorCode::SUCCESS, context->Submit({input}, outputs)) << context->GetLastError();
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
    const std::chrono::milliseconds elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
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
    if (engine->Load(config) != ErrorCode::SUCCESS) {
        engine.reset(new ModelEngine());
        config.maxBatchSize = 1;
        ASSERT_EQ(ErrorCode::SUCCESS, engine->Load(config)) << engine->GetLastError();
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
                GTEST_SKIP() << "Engine has non-batch dynamic input dimension for '"
                             << spec.name << "'";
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
        ASSERT_EQ(ErrorCode::SUCCESS, engine->Load(config)) << engine->GetLastError();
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
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Submit(inputsA, outputsA))
        << contextA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextB->Submit(inputsB, outputsB))
        << contextB->GetLastError();
    EXPECT_TRUE(contextA->IsInFlight());
    EXPECT_TRUE(contextB->IsInFlight());
    ASSERT_EQ(ErrorCode::SUCCESS, contextA->Wait()) << contextA->GetLastError();
    ASSERT_EQ(ErrorCode::SUCCESS, contextB->Wait()) << contextB->GetLastError();
    EXPECT_FALSE(contextA->IsInFlight());
    EXPECT_FALSE(contextB->IsInFlight());
    EXPECT_FALSE(contextA->IsFailed());
    EXPECT_FALSE(contextB->IsFailed());
    EXPECT_EQ(GpuEventStatus::kReady, contextA->Status());
    EXPECT_EQ(GpuEventStatus::kReady, contextB->Status());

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
        if (candidateEngine->Load(config) == ErrorCode::SUCCESS) {
            loaded = std::move(candidateEngine);
            matchedMaxBatch = candidate;
            break;
        }
    }
    ASSERT_NE(nullptr, loaded.get())
        << "NF_GPU_TENSORRT_ENGINE did not load with maxBatchSize in 1..16";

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
        EXPECT_EQ(ErrorCode::FAILURE, tooLarge.Load(config));
        EXPECT_FALSE(tooLarge.IsLoaded());
        EXPECT_EQ(0u, tooLarge.ContextCount());
        EXPECT_NE(std::string::npos, tooLarge.GetLastError().find("static"));
    }
    if (matchedMaxBatch > 1) {
        ModelEngine tooSmall;
        config.maxBatchSize = matchedMaxBatch - 1;
        EXPECT_EQ(ErrorCode::FAILURE, tooSmall.Load(config));
        EXPECT_FALSE(tooSmall.IsLoaded());
        EXPECT_EQ(0u, tooSmall.ContextCount());
        EXPECT_NE(std::string::npos, tooSmall.GetLastError().find("static"));
    }
}
#endif

} // namespace

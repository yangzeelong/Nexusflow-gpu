#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

/// Example custom accelerator/NPU backend that multiplies float32 tensors by 2.0f.
/// Demonstrates how any future NPU runtime (Ascend/RKNN/QNN/etc.) integrates
/// purely through IInferenceEngine + InferenceEngineFactory.
class FakeNpuScaleEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "fake_npu"; }

    ErrorCode Load(const InferenceEngineConfig& config) override {
        m_deviceId = config.deviceId;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    void Unload() override { m_loaded = false; }
    bool IsLoaded() const override { return m_loaded; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override { return {}; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return {}; }

    ErrorCode InferAsync(const std::vector<GpuTensor>& inputs,
                         std::vector<GpuTensor>& outputs,
                         GpuStream& stream) override {
        if (!m_loaded || inputs.empty()) {
            return ErrorCode::FAILURE;
        }
        outputs.clear();
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& in = inputs[i];
            std::size_t count = in.buffer->SizeBytes() / sizeof(float);
            std::vector<float> host(count, 0.0f);
            if (!in.buffer->CopyToHost(host.data(), in.buffer->SizeBytes(), &stream)) {
                return ErrorCode::FAILURE;
            }
            stream.Synchronize();
            for (std::size_t j = 0; j < count; ++j) {
                host[j] *= 2.0f;
            }

            GpuTensor out;
            out.name = "npu_out";
            out.shape = in.shape;
            out.dtype = DataType::kFloat32;
            out.frameId = in.frameId;
            out.buffer = GpuBuffer::Allocate(in.buffer->SizeBytes(), m_deviceId, MemoryType::kDevice);
            if (!out.buffer || !out.buffer->CopyFromHost(host.data(), in.buffer->SizeBytes(), &stream)) {
                return ErrorCode::FAILURE;
            }
            stream.Synchronize();
            outputs.push_back(std::move(out));
        }
        return ErrorCode::SUCCESS;
    }

private:
    int m_deviceId = 0;
    bool m_loaded = false;
};

class BatchTensorVerifySink : public GpuModuleBase {
public:
    BatchTensorVerifySink(std::string name, std::size_t expectedBatches, std::promise<void>& done)
        : GpuModuleBase(std::move(name)), m_expectedBatches(expectedBatches), m_done(done) {}

    std::vector<float> GetFirstValues() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_firstValues;
    }

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const auto& batch = inputMessage.Borrow<GpuBatch>();
        ASSERT_TRUE(WaitInputReady(batch.readyEvent));

        bool finished = false;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            for (std::size_t i = 0; i < batch.tensors.size(); ++i) {
                float firstVal = 0.0f;
                ASSERT_TRUE(batch.tensors[i].buffer->CopyToHost(&firstVal, sizeof(float), &stream));
                ASSERT_TRUE(stream.Synchronize());
                m_firstValues.push_back(firstVal);
            }
            m_batchesReceived += 1;
            if (m_batchesReceived == m_expectedBatches) {
                finished = true;
            }
        }
        if (finished) {
            m_done.set_value();
        }
    }

private:
    std::size_t m_expectedBatches = 0;
    std::size_t m_batchesReceived = 0;
    std::promise<void>& m_done;
    mutable std::mutex m_mutex;
    std::vector<float> m_firstValues;
};

class BatchCountingSink : public GpuModuleBase {
public:
    explicit BatchCountingSink(std::string name) : GpuModuleBase(std::move(name)) {}

    std::size_t BatchCount() const { return m_batches.load(); }

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) override {
        if (inputMessage.HasType<GpuBatch>()) {
            m_batches.fetch_add(1);
        }
    }

private:
    std::atomic<std::size_t> m_batches{0};
};

/// Records the per-item metadata of every GpuBatch it receives, so multi-route
/// aggregation can be verified (routeIds, per-item streamId/frameId ordering).
class RouteBatchRecordingSink : public GpuModuleBase {
public:
    struct RecordedBatch {
        std::uint64_t batchId = 0;
        std::vector<std::uint32_t> routeIds;
        std::vector<std::uint32_t> streamIds;
        std::vector<std::uint64_t> frameIds;
    };

    RouteBatchRecordingSink(std::string name, std::size_t expectedBatches, std::promise<void>& done)
        : GpuModuleBase(std::move(name)), m_expectedBatches(expectedBatches), m_done(done) {}

    std::vector<RecordedBatch> GetBatches() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) override {
        if (!inputMessage.HasType<GpuBatch>()) {
            return;
        }
        const auto& batch = inputMessage.Borrow<GpuBatch>();
        bool finished = false;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            RecordedBatch record;
            record.batchId = batch.batchId;
            record.routeIds = batch.routeIds;
            for (const auto& tensor : batch.tensors) {
                record.streamIds.push_back(tensor.streamId);
                record.frameIds.push_back(tensor.frameId);
            }
            m_batches.push_back(std::move(record));
            if (m_batches.size() == m_expectedBatches) {
                finished = true;
            }
        }
        if (finished) {
            m_done.set_value();
        }
    }

private:
    std::size_t m_expectedBatches = 0;
    std::vector<RecordedBatch> m_batches;
    std::promise<void>& m_done;
    mutable std::mutex m_mutex;
};

class SingleTensorSink : public GpuModuleBase {
public:
    SingleTensorSink(std::string name, std::promise<float>& resultPromise)
        : GpuModuleBase(std::move(name)), m_resultPromise(resultPromise) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        ASSERT_TRUE(WaitInputReady(tensor.readyEvent));
        float val = 0.0f;
        ASSERT_TRUE(tensor.buffer->CopyToHost(&val, sizeof(float), &stream));
        ASSERT_TRUE(stream.Synchronize());
        m_resultPromise.set_value(val);
    }

private:
    std::promise<float>& m_resultPromise;
};

TEST(GpuPhase3Test, FactoryRegistersAndCreatesCustomNpuBackend) {
    RegisterBuiltinGpuModules();
    auto& factory = InferenceEngineFactory::GetInstance();

    EXPECT_TRUE(factory.HasBackend("mock"));
    EXPECT_FALSE(factory.HasBackend("nonexistent_npu"));
    EXPECT_EQ(nullptr, factory.Create("nonexistent_npu"));

    factory.Register("fake_npu", []() {
        return std::unique_ptr<IInferenceEngine>(new FakeNpuScaleEngine());
    });
    EXPECT_TRUE(factory.HasBackend("fake_npu"));

    auto npuEngine = factory.Create("fake_npu");
    ASSERT_NE(nullptr, npuEngine);
    EXPECT_EQ("fake_npu", npuEngine->BackendName());
}

TEST(GpuPhase3Test, BatchedInferPipelineWithMockBackend) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    Config batchCfg;
    batchCfg.Add("batchSize", 3);
    auto batcher = ModuleFactory::GetInstance().CreateModule("GpuBatcherModule", "batcher", batchCfg);
    ASSERT_NE(nullptr, batcher);

    Config inferCfg;
    inferCfg.Add("backend", std::string("mock"));
    inferCfg.Add("batchSize", 3);
    auto infer = ModuleFactory::GetInstance().CreateModule("GpuInferModule", "infer", inferCfg);
    ASSERT_NE(nullptr, infer);

    std::promise<void> done;
    auto future = done.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto sink = std::make_shared<BatchTensorVerifySink>("sink", 2, done);

    PipelineBuilder builder;
    builder.AddModules(src, batcher, infer, sink)
        .Connect(src, batcher)
        .Connect(batcher, infer)
        .Connect(infer, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuMemoryPool pool(0);
    for (int i = 1; i <= 5; ++i) {
        GpuTensor t;
        t.name = "input";
        t.shape = {1, 4};
        t.dtype = DataType::kFloat32;
        t.frameId = static_cast<std::uint64_t>(i);
        t.buffer = pool.Acquire(4 * sizeof(float), MemoryType::kDevice);
        ASSERT_NE(nullptr, t.buffer);
        std::vector<float> vals(4, static_cast<float>(i * 10));
        ASSERT_TRUE(t.buffer->CopyFromHost(vals.data(), vals.size() * sizeof(float)));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));
    }
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{1})));

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());

    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    CounterSnapshot inferCalls;
    CounterSnapshot inferItems;
    Summary inferMs;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("infer.inferCallsTotal", inferCalls));
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("infer.inferItemsTotal", inferItems));
    ASSERT_TRUE(ctx->GetMetrics().GetSummary("infer.inferMs", inferMs));
    EXPECT_EQ(2u, inferCalls.total);
    EXPECT_EQ(5u, inferItems.total);
    EXPECT_EQ(5u, inferMs.itemsTotal);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    auto values = sink->GetFirstValues();
    ASSERT_EQ(5u, values.size());
    for (int i = 0; i < 5; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>((i + 1) * 10), values[i]);
    }

    auto poolStats = pool.GetStats();
    EXPECT_EQ(0u, poolStats.inUseBuffers);
}

TEST(GpuPhase3Test, DeInitReportsDroppedBufferedItems) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    Config batchCfg;
    batchCfg.Add("batchSize", 3);
    auto batcher = ModuleFactory::GetInstance().CreateModule("GpuBatcherModule", "batcher", batchCfg);
    ASSERT_NE(nullptr, batcher);

    auto src = std::make_shared<PassiveSource>("src");
    auto sink = std::make_shared<BatchCountingSink>("sink");

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink)
        .Connect(src, batcher)
        .Connect(batcher, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    GpuMemoryPool pool(0);
    GpuTensor t;
    t.name = "input";
    t.shape = {1, 4};
    t.dtype = DataType::kFloat32;
    t.frameId = 1;
    t.buffer = pool.Acquire(4 * sizeof(float), MemoryType::kDevice);
    ASSERT_NE(nullptr, t.buffer);
    std::vector<float> vals(4, 1.0f);
    ASSERT_TRUE(t.buffer->CopyFromHost(vals.data(), vals.size() * sizeof(float)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));

    // No GpuFlushSignal is sent and batchSize is 3, so the batcher produces no
    // output. Poll its process counter until the single message has been
    // consumed into the pending buffer before stopping.
    bool processed = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        CounterSnapshot processCount;
        if (ctx->GetMetrics().GetCounter("batcher.gpuProcessTotal", processCount) &&
            processCount.total >= 1) {
            processed = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(processed);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    CounterSnapshot dropped;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher.droppedItemsTotal", dropped));
    EXPECT_EQ(1u, dropped.total);
    EXPECT_EQ(0u, sink->BatchCount());
}

TEST(GpuPhase3Test, GpuBatcherModuleAggregatesMultipleRoutes) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    const std::uint32_t routeCount = 3;

    Config batchCfg;
    batchCfg.Add("routeCount", static_cast<int>(routeCount));
    batchCfg.Add("maxBatchSize", 2);
    auto batcher = ModuleFactory::GetInstance().CreateModule("GpuBatcherModule", "batcher", batchCfg);
    ASSERT_NE(nullptr, batcher);

    std::promise<void> done;
    auto future = done.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto sink = std::make_shared<RouteBatchRecordingSink>("sink", 2, done);

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    GpuMemoryPool pool(0);
    // Two rounds; each round pushes one frame per route, so a batch can only be
    // emitted once the last route of that round has arrived.
    for (std::uint64_t round = 1; round <= 2; ++round) {
        for (std::uint32_t route = 0; route < routeCount; ++route) {
            GpuTensor t;
            t.name = "input";
            t.shape = {1, 4};
            t.dtype = DataType::kFloat32;
            t.streamId = route;
            t.frameId = static_cast<std::uint64_t>(route) * 10 + round;
            t.buffer = pool.Acquire(4 * sizeof(float), MemoryType::kDevice);
            ASSERT_NE(nullptr, t.buffer);
            std::vector<float> vals(4, static_cast<float>(t.frameId));
            ASSERT_TRUE(t.buffer->CopyFromHost(vals.data(), vals.size() * sizeof(float)));
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));
        }
    }

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    auto batches = sink->GetBatches();
    ASSERT_EQ(2u, batches.size());
    for (std::size_t b = 0; b < batches.size(); ++b) {
        const auto& batch = batches[b];
        EXPECT_EQ(static_cast<std::uint64_t>(b + 1), batch.batchId);
        ASSERT_EQ(static_cast<std::size_t>(routeCount), batch.routeIds.size());
        EXPECT_EQ((std::vector<std::uint32_t>{0, 1, 2}), batch.routeIds);
        ASSERT_EQ(static_cast<std::size_t>(routeCount), batch.streamIds.size());
        ASSERT_EQ(static_cast<std::size_t>(routeCount), batch.frameIds.size());
        for (std::uint32_t route = 0; route < routeCount; ++route) {
            EXPECT_EQ(route, batch.streamIds[route]);
            EXPECT_EQ(static_cast<std::uint64_t>(route) * 10 + (b + 1), batch.frameIds[route]);
        }
    }

    // A streamId outside [0, routeCount) must be dropped without emitting a batch.
    GpuTensor stray;
    stray.name = "input";
    stray.shape = {1, 4};
    stray.dtype = DataType::kFloat32;
    stray.streamId = routeCount;
    stray.frameId = 99;
    stray.buffer = pool.Acquire(4 * sizeof(float), MemoryType::kDevice);
    ASSERT_NE(nullptr, stray.buffer);
    std::vector<float> strayVals(4, 1.0f);
    ASSERT_TRUE(stray.buffer->CopyFromHost(strayVals.data(), strayVals.size() * sizeof(float)));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(stray))));

    // Wait until the batcher has consumed the stray message (6 + 1 = 7 calls).
    bool processed = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        CounterSnapshot processCount;
        if (ctx->GetMetrics().GetCounter("batcher.gpuProcessTotal", processCount) &&
            processCount.total >= 7) {
            processed = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(processed);

    EXPECT_EQ(2u, sink->GetBatches().size());

    CounterSnapshot dropped;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher.droppedItemsTotal", dropped));
    EXPECT_EQ(1u, dropped.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuPhase3Test, CustomNpuEnginePlugsIntoGpuInferModule) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    std::promise<float> resultPromise;
    auto resultFuture = resultPromise.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto infer = std::make_shared<GpuInferModule>("npu_infer");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new FakeNpuScaleEngine()));
    auto sink = std::make_shared<SingleTensorSink>("sink", resultPromise);

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuTensor t;
    t.shape = {1, 2};
    t.dtype = DataType::kFloat32;
    t.buffer = GpuBuffer::Allocate(2 * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, t.buffer);
    float inputData[2] = {3.5f, 7.0f};
    ASSERT_TRUE(t.buffer->CopyFromHost(inputData, sizeof(inputData)));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));
    ASSERT_EQ(std::future_status::ready, resultFuture.wait_for(std::chrono::seconds(5)));
    EXPECT_FLOAT_EQ(7.0f, resultFuture.get());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

} // namespace

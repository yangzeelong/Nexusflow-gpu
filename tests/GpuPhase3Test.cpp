#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuImageOps.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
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
        std::vector<std::uint64_t> batchFrameIds;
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
            record.batchFrameIds = batch.frameIds;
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

class DetectionBatchRecordingSink : public GpuModuleBase {
public:
    DetectionBatchRecordingSink(std::string name, std::size_t expectedBatches, std::promise<void>& done)
        : GpuModuleBase(std::move(name)), m_expectedBatches(expectedBatches), m_done(done) {}

    std::vector<DetectionBatch> GetBatches() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) override {
        if (!inputMessage.HasType<DetectionBatch>()) {
            return;
        }
        bool finished = false;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_batches.push_back(inputMessage.Borrow<DetectionBatch>());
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
    std::vector<DetectionBatch> m_batches;
    std::promise<void>& m_done;
    mutable std::mutex m_mutex;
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

TEST(GpuPhase3Test, GpuBatcherModule16RoutesOutOfOrderOverflowAndOrderPreservation) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    const std::uint32_t routeCount = 16;

    Config batchCfg;
    batchCfg.Add("routeCount", static_cast<int>(routeCount));
    // RouteQueueCapacity() is max(maxBatchSize, 4) == 4.
    batchCfg.Add("maxBatchSize", 4);
    auto batcher = ModuleFactory::GetInstance().CreateModule("GpuBatcherModule", "batcher16", batchCfg);
    ASSERT_NE(nullptr, batcher);

    std::promise<void> done;
    auto future = done.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto sink = std::make_shared<RouteBatchRecordingSink>("sink", 2, done);

    PipelineBuilder builder;
    builder.AddModules(src, batcher, sink).Connect(src, batcher).Connect(batcher, sink);
    auto pipeline = builder.Build(128);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    GpuMemoryPool pool(0);
    auto pushTensor = [&](std::uint32_t route, std::uint64_t frameId) {
        GpuTensor t;
        t.name = "input";
        t.shape = {1, 4};
        t.dtype = DataType::kFloat32;
        t.streamId = route;
        t.frameId = frameId;
        t.buffer = pool.Acquire(4 * sizeof(float), MemoryType::kDevice);
        ASSERT_NE(nullptr, t.buffer);
        std::vector<float> vals(4, static_cast<float>(frameId));
        ASSERT_TRUE(t.buffer->CopyFromHost(vals.data(), vals.size() * sizeof(float)));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));
    };

    // Route 0 floods 6 frames while route 15 is withheld. With queue capacity 4,
    // frames 1001 and 1002 are evicted (2 drops), leaving [1003, 1004, 1005, 1006].
    for (std::uint64_t seq = 1; seq <= 6; ++seq) {
        pushTensor(0u, 1000u + seq);
    }

    // Routes 1..14 arrive out of order: round 1 in descending order, round 2 in
    // odd-then-even interleaved order.
    for (std::uint32_t route = routeCount - 2; route >= 1; --route) {
        pushTensor(route, static_cast<std::uint64_t>(route) * 100u + 1u);
    }
    for (std::uint32_t route = 1; route < routeCount - 1; route += 2) {
        pushTensor(route, static_cast<std::uint64_t>(route) * 100u + 2u);
    }
    for (std::uint32_t route = 2; route < routeCount - 1; route += 2) {
        pushTensor(route, static_cast<std::uint64_t>(route) * 100u + 2u);
    }

    // Finally deliver 2 frames for route 15 so exactly 2 full 16-route batches emit.
    pushTensor(routeCount - 1, 1501u);
    pushTensor(routeCount - 1, 1502u);

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    auto batches = sink->GetBatches();
    ASSERT_EQ(2u, batches.size());
    for (std::size_t b = 0; b < batches.size(); ++b) {
        const auto& batch = batches[b];
        EXPECT_EQ(static_cast<std::uint64_t>(b + 1), batch.batchId);
        ASSERT_EQ(static_cast<std::size_t>(routeCount), batch.routeIds.size());
        ASSERT_EQ(static_cast<std::size_t>(routeCount), batch.batchFrameIds.size());
        ASSERT_EQ(static_cast<std::size_t>(routeCount), batch.streamIds.size());
        ASSERT_EQ(static_cast<std::size_t>(routeCount), batch.frameIds.size());

        for (std::uint32_t route = 0; route < routeCount; ++route) {
            EXPECT_EQ(route, batch.routeIds[route]);
            EXPECT_EQ(route, batch.streamIds[route]);
            const std::uint64_t expectedFrameId =
                (route == 0u) ? (1003u + static_cast<std::uint64_t>(b))
                              : (static_cast<std::uint64_t>(route) * 100u + static_cast<std::uint64_t>(b + 1));
            EXPECT_EQ(expectedFrameId, batch.batchFrameIds[route]);
            EXPECT_EQ(expectedFrameId, batch.frameIds[route]);
        }
    }

    CounterSnapshot droppedBeforeDeinit;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher16.droppedItemsTotal", droppedBeforeDeinit));
    EXPECT_EQ(2u, droppedBeforeDeinit.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    // Route 0 still had 2 unconsumed frames (1005, 1006) flushed on DeInit.
    CounterSnapshot droppedAfterDeinit;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher16.droppedItemsTotal", droppedAfterDeinit));
    EXPECT_EQ(4u, droppedAfterDeinit.total);
}

TEST(GpuPhase3Test, PostprocessGpuNmsRestoresPackedBatch16Identity) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::size_t batchSize = 16;
    const std::size_t channels = 20; // 4 box coords + 16 classes
    const std::size_t numAnchors = 8;
    std::vector<float> data(batchSize * channels * numAnchors, 0.0f);

    auto setAnchor = [&](std::size_t b, std::size_t a, std::size_t cls,
                         float cx, float cy, float w, float h, float score) {
        float* base = data.data() + b * channels * numAnchors;
        base[0u * numAnchors + a] = cx;
        base[1u * numAnchors + a] = cy;
        base[2u * numAnchors + a] = w;
        base[3u * numAnchors + a] = h;
        base[(4u + cls) * numAnchors + a] = score;
    };

    std::vector<std::uint32_t> expectedRouteIds(batchSize);
    std::vector<std::uint64_t> expectedFrameIds(batchSize);
    for (std::size_t b = 0; b < batchSize; ++b) {
        expectedRouteIds[b] = static_cast<std::uint32_t>(batchSize - 1u - b);
        expectedFrameIds[b] = 1000u + static_cast<std::uint64_t>(b) * 37u + 13u;

        const float cx = 20.0f + static_cast<float>(b) * 10.0f;
        const float cy = 30.0f + static_cast<float>(b) * 5.0f;
        const float topScore = 0.90f - static_cast<float>(b) * 0.01f;
        // Anchor 0 wins; anchor 1 overlaps on the same class and must be suppressed by NMS;
        // anchor 2 is below scoreThreshold and must be filtered out.
        setAnchor(b, 0u, b, cx, cy, 8.0f, 8.0f, topScore);
        setAnchor(b, 1u, b, cx + 0.5f, cy + 0.5f, 8.0f, 8.0f, topScore - 0.15f);
        setAnchor(b, 2u, b, cx + 50.0f, cy + 50.0f, 8.0f, 8.0f, 0.10f);
    }

    auto makePackedTensor = [&]() {
        GpuTensor tensor;
        tensor.name = "output0";
        tensor.shape = {
            static_cast<std::int64_t>(batchSize),
            static_cast<std::int64_t>(channels),
            static_cast<std::int64_t>(numAnchors)};
        tensor.dtype = DataType::kFloat32;
        // Simulate TensorRT reporting only the first slot's metadata on the packed output.
        tensor.frameId = 1u;
        tensor.streamId = 0u;
        tensor.buffer = GpuBuffer::Allocate(data.size() * sizeof(float), 0, MemoryType::kDevice);
        EXPECT_NE(nullptr, tensor.buffer);
        if (tensor.buffer) {
            EXPECT_TRUE(tensor.buffer->CopyFromHost(data.data(), data.size() * sizeof(float)));
        }
        return tensor;
    };

    Config postCfg;
    postCfg.Add("format", std::string("yolov8"));
    postCfg.Add("scoreThreshold", 0.25f);
    postCfg.Add("nmsIouThreshold", 0.45f);
    postCfg.Add("maxDetections", 16);
    postCfg.Add("nmsBackend", std::string("gpu"));

    auto src = std::make_shared<PassiveSource>("src");
    auto post = std::make_shared<GpuPostprocessModule>("post_packed16");
    ASSERT_EQ(ErrorCode::SUCCESS, post->Configure(postCfg));

    std::promise<void> done;
    auto future = done.get_future();
    auto sink = std::make_shared<DetectionBatchRecordingSink>("sink", 2, done);

    PipelineBuilder builder;
    builder.AddModules(src, post, sink).Connect(src, post).Connect(post, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Batch 1: packed batchSize=16 with both routeIds and frameIds populated.
    GpuBatch packedWithRoutes;
    packedWithRoutes.batchId = 42u;
    packedWithRoutes.tensors.push_back(makePackedTensor());
    packedWithRoutes.routeIds = expectedRouteIds;
    packedWithRoutes.frameIds = expectedFrameIds;
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(packedWithRoutes))));

    // Batch 2: packed batchSize=16 with frameIds populated but routeIds empty,
    // verifying hasFrameIds works independently of routeIds.
    GpuBatch packedFrameIdsOnly;
    packedFrameIdsOnly.batchId = 43u;
    packedFrameIdsOnly.tensors.push_back(makePackedTensor());
    packedFrameIdsOnly.frameIds = expectedFrameIds;
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(packedFrameIdsOnly))));

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    auto batches = sink->GetBatches();
    ASSERT_EQ(2u, batches.size());

    const auto& out1 = batches[0];
    EXPECT_EQ(42u, out1.batchId);
    ASSERT_EQ(batchSize, out1.items.size());
    ASSERT_EQ(expectedRouteIds, out1.routeIds);
    for (std::size_t b = 0; b < batchSize; ++b) {
        EXPECT_EQ(expectedFrameIds[b], out1.items[b].frameId) << "slot " << b;
        EXPECT_EQ(expectedRouteIds[b], out1.items[b].streamId) << "slot " << b;
        ASSERT_EQ(1u, out1.items[b].detections.size()) << "slot " << b;
        EXPECT_EQ(static_cast<int>(b), out1.items[b].detections[0].classId);
        EXPECT_NEAR(0.90f - static_cast<float>(b) * 0.01f, out1.items[b].detections[0].score, 1e-4f);
    }

    const auto& out2 = batches[1];
    EXPECT_EQ(43u, out2.batchId);
    ASSERT_EQ(batchSize, out2.items.size());
    EXPECT_TRUE(out2.routeIds.empty());
    for (std::size_t b = 0; b < batchSize; ++b) {
        EXPECT_EQ(expectedFrameIds[b], out2.items[b].frameId) << "slot " << b;
        EXPECT_EQ(0u, out2.items[b].streamId) << "slot " << b;
        ASSERT_EQ(1u, out2.items[b].detections.size()) << "slot " << b;
        EXPECT_EQ(static_cast<int>(b), out2.items[b].detections[0].classId);
    }
}

TEST(GpuPhase3Test, GpuBatcherModuleMultiRoutePartialBatchOnTimeout) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();

    // Reject negative maxWaitMs in Configure().
    {
        GpuBatcherModule invalidBatcher("invalid_wait");
        Config badCfg;
        badCfg.Add("routeCount", 4);
        badCfg.Add("maxWaitMs", -1);
        EXPECT_EQ(ErrorCode::FAILURE, invalidBatcher.Configure(badCfg));
    }

    Config batchCfg;
    batchCfg.Add("routeCount", 4);
    batchCfg.Add("maxBatchSize", 4);
    batchCfg.Add("maxWaitMs", 80);
    auto batcher = ModuleFactory::GetInstance().CreateModule("GpuBatcherModule", "batcher_partial", batchCfg);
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
    auto pushTensor = [&](std::uint32_t route, std::uint64_t frameId) {
        GpuTensor t;
        t.name = "input";
        t.shape = {1, 4};
        t.dtype = DataType::kFloat32;
        t.streamId = route;
        t.frameId = frameId;
        t.buffer = pool.Acquire(4 * sizeof(float), MemoryType::kDevice);
        ASSERT_NE(nullptr, t.buffer);
        std::vector<float> vals(4, static_cast<float>(frameId));
        ASSERT_TRUE(t.buffer->CopyFromHost(vals.data(), vals.size() * sizeof(float)));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(t))));
    };

    // Push only routes 0, 1, 3 (omitting route 2).
    pushTensor(0u, 101u);
    pushTensor(1u, 201u);
    pushTensor(3u, 401u);

    // Wait until all 3 inputs have been processed by the batcher, then exceed maxWaitMs (80ms).
    bool threeProcessed = false;
    const auto waitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < waitDeadline) {
        CounterSnapshot processCount;
        if (ctx->GetMetrics().GetCounter("batcher_partial.gpuProcessTotal", processCount) &&
            processCount.total >= 3) {
            threeProcessed = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(threeProcessed);
    std::this_thread::sleep_for(std::chrono::milliseconds(140));

    // Next arrival after timeout triggers partial emission of {0, 1, 3} with their front frames.
    pushTensor(0u, 102u);

    // Flush signal with maxWaitMs > 0 emits the remaining partial item {0: 102}.
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{1})));

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));

    auto batches = sink->GetBatches();
    ASSERT_EQ(2u, batches.size());

    EXPECT_EQ((std::vector<std::uint32_t>{0u, 1u, 3u}), batches[0].routeIds);
    EXPECT_EQ((std::vector<std::uint64_t>{101u, 201u, 401u}), batches[0].batchFrameIds);
    EXPECT_EQ((std::vector<std::uint32_t>{0u, 1u, 3u}), batches[0].streamIds);
    EXPECT_EQ((std::vector<std::uint64_t>{101u, 201u, 401u}), batches[0].frameIds);

    EXPECT_EQ((std::vector<std::uint32_t>{0u}), batches[1].routeIds);
    EXPECT_EQ((std::vector<std::uint64_t>{102u}), batches[1].batchFrameIds);
    EXPECT_EQ((std::vector<std::uint32_t>{0u}), batches[1].streamIds);
    EXPECT_EQ((std::vector<std::uint64_t>{102u}), batches[1].frameIds);

    CounterSnapshot partialCount;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher_partial.partialBatchesTotal", partialCount));
    EXPECT_GE(partialCount.total, 1u);
    EXPECT_EQ(2u, partialCount.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

TEST(GpuPhase3Test, GpuImageOpsResizeBlitBgr24TilesIntoCanvas) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    const int tileW = 8;
    const int tileH = 6;
    const int canvasW = tileW * 2;
    const int canvasH = tileH * 2;
    const std::size_t canvasPitch = static_cast<std::size_t>(canvasW) * 3u;
    const std::size_t canvasBytes = canvasPitch * static_cast<std::size_t>(canvasH);

    auto runTilingCheck = [&](MemoryType memType) {
        auto canvas = GpuBuffer::Allocate(canvasBytes, 0, memType);
        ASSERT_NE(nullptr, canvas);
        ASSERT_TRUE(ClearBufferZero(*canvas, *stream));

        struct TileSpec {
            int srcW;
            int srcH;
            std::size_t srcPitch;
            int dstX;
            int dstY;
            std::uint8_t b;
            std::uint8_t g;
            std::uint8_t r;
        };
        const TileSpec specs[4] = {
            {4, 4, 4u * 3u, 0, 0, 10, 20, 230},        // upscale
            {16, 12, 16u * 3u, tileW, 0, 20, 210, 30}, // downscale
            {10, 6, 36u, 0, tileH, 220, 40, 50},       // padded pitch (> 10*3)
            {8, 6, 8u * 3u, tileW, tileH, 180, 170, 60}, // 1:1
        };

        std::vector<std::shared_ptr<GpuBuffer>> srcBuffers;
        srcBuffers.reserve(4);
        for (int i = 0; i < 4; ++i) {
            const TileSpec& s = specs[i];
            const std::size_t srcBytes = s.srcPitch * static_cast<std::size_t>(s.srcH);
            std::vector<std::uint8_t> hostSrc(srcBytes, 0xFF);
            for (int y = 0; y < s.srcH; ++y) {
                for (int x = 0; x < s.srcW; ++x) {
                    const std::size_t off = static_cast<std::size_t>(y) * s.srcPitch +
                                            static_cast<std::size_t>(x) * 3u;
                    hostSrc[off + 0] = s.b;
                    hostSrc[off + 1] = s.g;
                    hostSrc[off + 2] = s.r;
                }
            }
            auto srcBuf = GpuBuffer::Allocate(srcBytes, 0, memType);
            ASSERT_NE(nullptr, srcBuf);
            ASSERT_TRUE(srcBuf->CopyFromHost(hostSrc.data(), srcBytes, stream.get()));
            ASSERT_TRUE(ResizeBlitBgr24(*srcBuf,
                                        s.srcW,
                                        s.srcH,
                                        s.srcPitch,
                                        *canvas,
                                        canvasW,
                                        canvasH,
                                        canvasPitch,
                                        s.dstX,
                                        s.dstY,
                                        tileW,
                                        tileH,
                                        *stream));
            srcBuffers.push_back(std::move(srcBuf));
        }

        std::vector<std::uint8_t> hostCanvas(canvasBytes, 0);
        ASSERT_TRUE(canvas->CopyToHost(hostCanvas.data(), canvasBytes, stream.get()));
        ASSERT_TRUE(stream->Synchronize());

        for (int i = 0; i < 4; ++i) {
            const TileSpec& s = specs[i];
            for (int ty = 0; ty < tileH; ++ty) {
                for (int tx = 0; tx < tileW; ++tx) {
                    const std::size_t off =
                        static_cast<std::size_t>(s.dstY + ty) * canvasPitch +
                        static_cast<std::size_t>(s.dstX + tx) * 3u;
                    EXPECT_EQ(s.b, hostCanvas[off + 0]) << "tile " << i << " (" << tx << "," << ty << ") B";
                    EXPECT_EQ(s.g, hostCanvas[off + 1]) << "tile " << i << " (" << tx << "," << ty << ") G";
                    EXPECT_EQ(s.r, hostCanvas[off + 2]) << "tile " << i << " (" << tx << "," << ty << ") R";
                }
            }
        }

        // Verify invalid parameter rejections.
        const auto& src0 = *srcBuffers[0];
        // Out-of-bounds right / bottom
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch,
                                     canvasW - 4, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch,
                                     0, canvasH - 2, 8, 6, *stream));
        // Negative dstX / dstY
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch,
                                     -1, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch,
                                     0, -1, 8, 6, *stream));
        // Pitch smaller than row bytes
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 11u, *canvas, canvasW, canvasH, canvasPitch,
                                     0, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch - 1u,
                                     0, 0, 8, 6, *stream));
        // Undersized source buffer for declared geometry
        EXPECT_FALSE(ResizeBlitBgr24(src0, 8, 8, 24u, *canvas, canvasW, canvasH, canvasPitch,
                                     0, 0, 8, 6, *stream));
        // Non-positive dimensions
        EXPECT_FALSE(ResizeBlitBgr24(src0, 0, 4, 12u, *canvas, canvasW, canvasH, canvasPitch,
                                     0, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch,
                                     0, 0, 0, 6, *stream));
    };

    // Exercises CUDA device kernel when NF_GPU_HAS_CUDA=1 (or mock buffer otherwise).
    runTilingCheck(MemoryType::kDevice);
    // Exercises CPU fallback path even in CUDA builds.
    runTilingCheck(MemoryType::kPinnedHost);

    // Non-uniform 2x2 -> 4x4 bilinear interpolation exact value check + Device vs CPU parity.
    // Four corners have exact-integer bilinear interpolation at 1/4, 3/4 weights:
    //   (0,0)=(0,40,200), (1,0)=(160,40,40), (0,1)=(0,200,40), (1,1)=(160,200,200)
    {
        const std::vector<std::uint8_t> src2x2 = {
            0,   40,  200,  160, 40,  40,
            0,   200, 40,   160, 200, 200,
        };
        const int dstW = 4;
        const int dstH = 4;
        const std::size_t dstPitch = static_cast<std::size_t>(dstW) * 3u;
        const std::size_t dstBytes = dstPitch * static_cast<std::size_t>(dstH);

        auto runBilinear2x2To4x4 = [&](MemoryType memType) {
            auto srcBuf = GpuBuffer::Allocate(src2x2.size(), 0, memType);
            auto dstBuf = GpuBuffer::Allocate(dstBytes, 0, memType);
            EXPECT_NE(nullptr, srcBuf);
            EXPECT_NE(nullptr, dstBuf);
            EXPECT_TRUE(ClearBufferZero(*dstBuf, *stream));
            EXPECT_TRUE(srcBuf->CopyFromHost(src2x2.data(), src2x2.size(), stream.get()));
            EXPECT_TRUE(ResizeBlitBgr24(*srcBuf, 2, 2, 2u * 3u,
                                        *dstBuf, dstW, dstH, dstPitch,
                                        0, 0, dstW, dstH, *stream));
            std::vector<std::uint8_t> out(dstBytes, 0);
            EXPECT_TRUE(dstBuf->CopyToHost(out.data(), dstBytes, stream.get()));
            EXPECT_TRUE(stream->Synchronize());
            return out;
        };

        const std::vector<std::uint8_t> devOut = runBilinear2x2To4x4(MemoryType::kDevice);
        const std::vector<std::uint8_t> cpuOut = runBilinear2x2To4x4(MemoryType::kPinnedHost);
        ASSERT_EQ(dstBytes, devOut.size());
        ASSERT_EQ(dstBytes, cpuOut.size());

        const std::uint8_t expectedB[4] = {0, 40, 120, 160};
        const std::uint8_t expectedG[4] = {40, 80, 160, 200};
        const std::uint8_t expectedR[4][4] = {
            {200, 160, 80,  40},
            {160, 140, 100, 80},
            {80,  100, 140, 160},
            {40,  80,  160, 200},
        };
        for (int ty = 0; ty < dstH; ++ty) {
            for (int tx = 0; tx < dstW; ++tx) {
                const std::size_t off = static_cast<std::size_t>(ty) * dstPitch +
                                        static_cast<std::size_t>(tx) * 3u;
                EXPECT_NEAR(expectedB[tx], devOut[off + 0], 1) << "dev (" << tx << "," << ty << ") B";
                EXPECT_NEAR(expectedG[ty], devOut[off + 1], 1) << "dev (" << tx << "," << ty << ") G";
                EXPECT_NEAR(expectedR[ty][tx], devOut[off + 2], 1) << "dev (" << tx << "," << ty << ") R";

                EXPECT_NEAR(expectedB[tx], cpuOut[off + 0], 1) << "cpu (" << tx << "," << ty << ") B";
                EXPECT_NEAR(expectedG[ty], cpuOut[off + 1], 1) << "cpu (" << tx << "," << ty << ") G";
                EXPECT_NEAR(expectedR[ty][tx], cpuOut[off + 2], 1) << "cpu (" << tx << "," << ty << ") R";

                for (int c = 0; c < 3; ++c) {
                    const int diff = std::abs(static_cast<int>(devOut[off + c]) -
                                              static_cast<int>(cpuOut[off + c]));
                    EXPECT_LE(diff, 1) << "dev vs cpu (" << tx << "," << ty << ") ch=" << c;
                }
            }
        }
    }

    // Boundary cases: 1x1 -> 4x4 (pixel replication) and 4x4 -> 1x1 (center 2x2 average).
    {
        auto runBoundary = [&](MemoryType memType) {
            // 1x1 -> 4x4
            const std::uint8_t px1[3] = {33, 144, 255};
            auto src1 = GpuBuffer::Allocate(3u, 0, memType);
            auto dst4 = GpuBuffer::Allocate(4u * 4u * 3u, 0, memType);
            ASSERT_NE(nullptr, src1);
            ASSERT_NE(nullptr, dst4);
            ASSERT_TRUE(ClearBufferZero(*dst4, *stream));
            ASSERT_TRUE(src1->CopyFromHost(px1, 3u, stream.get()));
            ASSERT_TRUE(ResizeBlitBgr24(*src1, 1, 1, 3u,
                                        *dst4, 4, 4, 4u * 3u,
                                        0, 0, 4, 4, *stream));
            std::vector<std::uint8_t> out4(4u * 4u * 3u, 0);
            ASSERT_TRUE(dst4->CopyToHost(out4.data(), out4.size(), stream.get()));
            ASSERT_TRUE(stream->Synchronize());
            for (int i = 0; i < 16; ++i) {
                EXPECT_EQ(33u, out4[static_cast<std::size_t>(i) * 3u + 0u]);
                EXPECT_EQ(144u, out4[static_cast<std::size_t>(i) * 3u + 1u]);
                EXPECT_EQ(255u, out4[static_cast<std::size_t>(i) * 3u + 2u]);
            }

            // 4x4 -> 1x1: center samples (1,1),(2,1),(1,2),(2,2) equally (0.25 each).
            std::vector<std::uint8_t> src4Data(4u * 4u * 3u, 0);
            auto setPx = [&](int x, int y, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
                const std::size_t off = (static_cast<std::size_t>(y) * 4u + static_cast<std::size_t>(x)) * 3u;
                src4Data[off + 0] = b;
                src4Data[off + 1] = g;
                src4Data[off + 2] = r;
            };
            setPx(1, 1, 20, 40, 60);
            setPx(2, 1, 60, 80, 100);
            setPx(1, 2, 100, 120, 140);
            setPx(2, 2, 140, 160, 180);

            auto src4 = GpuBuffer::Allocate(src4Data.size(), 0, memType);
            auto dst1 = GpuBuffer::Allocate(3u, 0, memType);
            ASSERT_NE(nullptr, src4);
            ASSERT_NE(nullptr, dst1);
            ASSERT_TRUE(ClearBufferZero(*dst1, *stream));
            ASSERT_TRUE(src4->CopyFromHost(src4Data.data(), src4Data.size(), stream.get()));
            ASSERT_TRUE(ResizeBlitBgr24(*src4, 4, 4, 4u * 3u,
                                        *dst1, 1, 1, 3u,
                                        0, 0, 1, 1, *stream));
            std::uint8_t out1[3] = {0, 0, 0};
            ASSERT_TRUE(dst1->CopyToHost(out1, 3u, stream.get()));
            ASSERT_TRUE(stream->Synchronize());
            EXPECT_NEAR(80, out1[0], 1);
            EXPECT_NEAR(100, out1[1], 1);
            EXPECT_NEAR(120, out1[2], 1);
        };

        runBoundary(MemoryType::kDevice);
        runBoundary(MemoryType::kPinnedHost);
    }
}

} // namespace

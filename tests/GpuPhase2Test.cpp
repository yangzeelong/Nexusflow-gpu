#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuModuleBase.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/QueueFullPolicy.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class PassiveSource : public Module {
public:
    explicit PassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class BatchCollectorSink : public GpuModuleBase {
public:
    BatchCollectorSink(std::string name, std::size_t expectedBatches, std::promise<void>& done)
        : GpuModuleBase(std::move(name)), m_expectedBatches(expectedBatches), m_done(done) {}

    std::vector<std::size_t> GetBatchSizes() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batchSizes;
    }

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) override {
        const auto& batch = inputMessage.Borrow<GpuBatch>();
        ASSERT_TRUE(WaitInputReady(batch.readyEvent));

        bool finished = false;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_batchSizes.push_back(batch.Size());
            if (m_batchSizes.size() == m_expectedBatches) {
                finished = true;
            }
        }
        if (finished) {
            m_done.set_value();
        }
    }

private:
    std::size_t m_expectedBatches = 0;
    std::promise<void>& m_done;
    mutable std::mutex m_mutex;
    std::vector<std::size_t> m_batchSizes;
};

class PoolAllocatingProducer : public GpuModuleBase {
public:
    PoolAllocatingProducer(std::string name, GpuMemoryPool& pool, std::size_t bytesPerFrame)
        : GpuModuleBase(std::move(name)), m_pool(pool), m_bytesPerFrame(bytesPerFrame) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) override {
        int id = inputMessage.Borrow<int>();
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(id);
        frame.buffer = m_pool.Acquire(m_bytesPerFrame, MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        frame.readyEvent = RecordOutputReady();
        Broadcast(MakeMessage(std::move(frame), GetModuleName()));
    }

private:
    GpuMemoryPool& m_pool;
    std::size_t m_bytesPerFrame = 0;
};

class SlowFrameConsumer : public GpuModuleBase {
public:
    SlowFrameConsumer(std::string name, std::atomic<int>& consumed)
        : GpuModuleBase(std::move(name)), m_consumed(consumed) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) override {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        ASSERT_TRUE(WaitInputReady(frame.readyEvent));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        m_consumed.fetch_add(1, std::memory_order_relaxed);
    }

private:
    std::atomic<int>& m_consumed;
};

TEST(GpuPhase2Test, MemoryPoolReuseCapTrimAndOutlivingBuffer) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuMemoryPool pool(0, 1024);  // cap cache at 1024 bytes
    void* firstPtr = nullptr;

    {
        auto b1 = pool.Acquire(300, MemoryType::kDevice);  // rounds up to 512 bucket
        ASSERT_NE(nullptr, b1);
        EXPECT_EQ(300u, b1->SizeBytes());
        firstPtr = b1->Data();

        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.missesTotal);
        EXPECT_EQ(0u, stats.hitsTotal);
        EXPECT_EQ(1u, stats.inUseBuffers);
    }

    // Returned to pool; next acquire of same bucket reuses exact pointer.
    {
        auto b2 = pool.Acquire(400, MemoryType::kDevice);  // also rounds up to 512 bucket
        ASSERT_NE(nullptr, b2);
        EXPECT_EQ(firstPtr, b2->Data());

        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.missesTotal);
        EXPECT_EQ(1u, stats.hitsTotal);
        EXPECT_EQ(1u, stats.recycledTotal);
        EXPECT_EQ(1u, stats.inUseBuffers);
        EXPECT_EQ(0u, stats.cachedBuffers);
    }

    // Cache cap enforcement: 3 concurrent 512-byte buffers -> 2 cached (1024 B), 1 freed.
    {
        auto a = pool.Acquire(512, MemoryType::kDevice);
        auto b = pool.Acquire(512, MemoryType::kDevice);
        auto c = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, a);
        ASSERT_NE(nullptr, b);
        ASSERT_NE(nullptr, c);
    }
    auto capStats = pool.GetStats();
    EXPECT_EQ(0u, capStats.inUseBuffers);
    EXPECT_EQ(2u, capStats.cachedBuffers);
    EXPECT_EQ(1024u, capStats.cachedBytes);
    EXPECT_GE(capStats.freedTotal, 1u);

    pool.Trim();
    auto trimStats = pool.GetStats();
    EXPECT_EQ(0u, trimStats.cachedBuffers);
    EXPECT_EQ(0u, trimStats.cachedBytes);

    // Buffer outliving GpuMemoryPool releases safely without crashing.
    std::shared_ptr<GpuBuffer> survivor;
    {
        GpuMemoryPool shortLivedPool(0);
        survivor = shortLivedPool.Acquire(256, MemoryType::kDevice);
        ASSERT_NE(nullptr, survivor);
    }
    EXPECT_TRUE(survivor->IsValid());
    survivor.reset();
}

TEST(GpuPhase2Test, BatcherAggregatesFramesAndFlushesPartialBatch) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();
    Config factoryCfg;
    factoryCfg.Add("batchSize", 4);
    auto factoryBatcher = ModuleFactory::GetInstance().CreateModule("GpuBatcherModule", "batcher", factoryCfg);
    ASSERT_NE(nullptr, factoryBatcher);

    std::promise<void> done;
    auto future = done.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto sink = std::make_shared<BatchCollectorSink>("sink", 3, done);

    PipelineBuilder builder;
    builder.AddModules(src, factoryBatcher, sink).Connect(src, factoryBatcher).Connect(factoryBatcher, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuMemoryPool pool(0);
    for (int i = 0; i < 10; ++i) {
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(i);
        frame.buffer = pool.Acquire(256, MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    }
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(GpuFlushSignal{1})));

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());

    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);
    CounterSnapshot batchesCounter;
    CounterSnapshot itemsCounter;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher.batchesEmittedTotal", batchesCounter));
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("batcher.batchedItemsTotal", itemsCounter));
    EXPECT_EQ(3u, batchesCounter.total);
    EXPECT_EQ(10u, itemsCounter.total);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    auto sizes = sink->GetBatchSizes();
    ASSERT_EQ(3u, sizes.size());
    EXPECT_EQ(4u, sizes[0]);
    EXPECT_EQ(4u, sizes[1]);
    EXPECT_EQ(2u, sizes[2]);

    // All pooled buffers must be returned after Stop + DeInit.
    auto poolStats = pool.GetStats();
    EXPECT_EQ(0u, poolStats.inUseBuffers);
    EXPECT_EQ(0u, poolStats.inUseBytes);
}

TEST(GpuPhase2Test, BackpressureDropAndStopReclaimAllPooledBuffers) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuMemoryPool pool(0);
    std::atomic<int> consumed{0};

    auto src = std::make_shared<PassiveSource>("src");
    auto producer = std::make_shared<PoolAllocatingProducer>("producer", pool, 1024);
    auto consumer = std::make_shared<SlowFrameConsumer>("consumer", consumed);

    PipelineBuilder builder;
    builder.AddModules(src, producer, consumer).Connect(src, producer).Connect(producer, consumer);
    auto pipeline = builder.Build(2);  // intentionally tiny capacity to trigger drops
    ASSERT_NE(nullptr, pipeline);
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kDropOldest);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    for (int i = 0; i < 20; ++i) {
        pipeline->Push("src", MakeMessage(i));
    }

    // Wait briefly so some frames enter the pipeline, then issue immediate Stop().
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    // Every single buffer (processed, dropped by kDropOldest, or discarded by Stop)
    // must be recycled with zero leaks.
    auto stats = pool.GetStats();
    EXPECT_EQ(0u, stats.inUseBuffers);
    EXPECT_EQ(0u, stats.inUseBytes);
    EXPECT_GT(stats.allocationsTotal, 0u);
    EXPECT_EQ(stats.allocationsTotal + stats.hitsTotal, stats.recycledTotal + stats.freedTotal);
}

}  // namespace

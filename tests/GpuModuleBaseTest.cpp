#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "payload/GpuPayload.hpp"
#include "pipeline/framework/GpuModuleBase.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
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

class GpuProducerStage : public GpuModuleBase {
public:
    explicit GpuProducerStage(std::string name) : GpuModuleBase(std::move(name)) {}

    bool InitHookCalled() const { return m_initCalled; }
    bool DeInitHookCalled() const { return m_deInitCalled; }

protected:
    ErrorCode OnGpuInit() override {
        m_initCalled = true;
        return ErrorCode::SUCCESS;
    }

    ErrorCode OnGpuDeInit() override {
        m_deInitCalled = true;
        return ErrorCode::SUCCESS;
    }

    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const int value = inputMessage.Borrow<int>();
        std::vector<std::uint8_t> payload(64, static_cast<std::uint8_t>(value & 0xFF));

        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(value);
        frame.width = 8;
        frame.height = 8;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = GpuBuffer::Allocate(payload.size(), GetDeviceId(), MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        ASSERT_TRUE(frame.buffer->CopyFromHost(payload.data(), payload.size(), &stream));
        frame.readyEvent = RecordOutputReady();

        Broadcast(MakeMessage(std::move(frame), GetModuleName()));
    }

private:
    bool m_initCalled = false;
    bool m_deInitCalled = false;
};

class GpuConsumerStage : public GpuModuleBase {
public:
    GpuConsumerStage(std::string name, std::atomic<int>& verifiedCount, int expectedCount, std::promise<void>& done)
        : GpuModuleBase(std::move(name)),
          m_verifiedCount(verifiedCount),
          m_expectedCount(expectedCount),
          m_done(done) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        ASSERT_TRUE(WaitInputReady(frame.readyEvent));

        std::vector<std::uint8_t> hostData(frame.buffer->SizeBytes(), 0);
        ASSERT_TRUE(frame.buffer->CopyToHost(hostData.data(), hostData.size(), &stream));
        ASSERT_TRUE(stream.Synchronize());

        std::uint8_t expectedByte = static_cast<std::uint8_t>(frame.frameId & 0xFF);
        bool allMatch = true;
        for (std::size_t i = 0; i < hostData.size(); ++i) {
            if (hostData[i] != expectedByte) {
                allMatch = false;
                break;
            }
        }
        if (allMatch) {
            int count = m_verifiedCount.fetch_add(1, std::memory_order_relaxed) + 1;
            if (count == m_expectedCount) {
                m_done.set_value();
            }
        }
    }

private:
    std::atomic<int>& m_verifiedCount;
    int m_expectedCount = 0;
    std::promise<void>& m_done;
};

TEST(GpuModuleBaseTest, AsyncEventHandoffAndMetricsReporting) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const int kFrames = 5;
    std::atomic<int> verified{0};
    std::promise<void> done;
    auto future = done.get_future();

    auto src = std::make_shared<PassiveSource>("src");
    auto producer = std::make_shared<GpuProducerStage>("gpu_producer");
    auto consumer = std::make_shared<GpuConsumerStage>("gpu_consumer", verified, kFrames, done);

    Config producerCfg;
    producerCfg.Add("deviceId", 0);
    producerCfg.Add("enableGpuTiming", true);
    ASSERT_EQ(ErrorCode::SUCCESS, producer->Configure(producerCfg));

    PipelineBuilder builder;
    builder.AddModules(src, producer, consumer).Connect(src, producer).Connect(producer, consumer);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    EXPECT_TRUE(producer->InitHookCalled());

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    for (int i = 1; i <= kFrames; ++i) {
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(i)));
    }

    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());

    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    CounterSnapshot producerCount;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("gpu_producer.gpuProcessTotal", producerCount));
    EXPECT_EQ(static_cast<std::uint64_t>(kFrames), producerCount.total);

    Summary producerHostMs;
    ASSERT_TRUE(ctx->GetMetrics().GetSummary("gpu_producer.gpuProcessMs", producerHostMs));
    EXPECT_EQ(static_cast<std::uint64_t>(kFrames), producerHostMs.itemsTotal);

    Summary producerKernelMs;
    ASSERT_TRUE(ctx->GetMetrics().GetSummary("gpu_producer.gpuKernelMs", producerKernelMs));
    EXPECT_EQ(static_cast<std::uint64_t>(kFrames), producerKernelMs.itemsTotal);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    EXPECT_TRUE(producer->DeInitHookCalled());
    EXPECT_EQ(kFrames, verified.load());
}

TEST(GpuModuleBaseTest, RejectsInvalidDeviceId) {
    auto stage = std::make_shared<GpuProducerStage>("bad_dev");
    Config cfg;
    cfg.Add("deviceId", -1);
    EXPECT_EQ(ErrorCode::FAILURE, stage->Configure(cfg));

    Config highCfg;
    highCfg.Add("deviceId", 9999);
    EXPECT_EQ(ErrorCode::SUCCESS, stage->Configure(highCfg));
    EXPECT_EQ(ErrorCode::FAILURE, stage->Init());
}

class TestableGpuStage : public GpuModuleBase {
public:
    explicit TestableGpuStage(std::string name) : GpuModuleBase(std::move(name)) {}

    void SetNextInputEvent(std::shared_ptr<GpuEvent> ev) { m_nextInputEvent = std::move(ev); }
    void SetNextRetained(std::shared_ptr<GpuBuffer> buf, std::shared_ptr<GpuEvent> ev) {
        m_nextRetainBuf = std::move(buf);
        m_nextRetainEvent = std::move(ev);
    }

    std::size_t GetRetainedCount() const { return RetainedInputCount(); }

protected:
    void ProcessGpu(Message& /*inputMessage*/, GpuStream& /*stream*/) override {
        if (m_nextInputEvent) {
            auto ev = m_nextInputEvent;
            m_nextInputEvent.reset();
            RequireInputReady(ev);
        }
        if (m_nextRetainBuf && m_nextRetainEvent) {
            RetainInputUntil(m_nextRetainBuf, m_nextRetainEvent);
            m_nextRetainBuf.reset();
            m_nextRetainEvent.reset();
        }
    }

private:
    std::shared_ptr<GpuEvent> m_nextInputEvent;
    std::shared_ptr<GpuBuffer> m_nextRetainBuf;
    std::shared_ptr<GpuEvent> m_nextRetainEvent;
};

TEST(GpuModuleBaseTest, ErrorPropagationAndNoPermanentBreakOnReap) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<PassiveSource>("src");
    auto stage = std::make_shared<TestableGpuStage>("err_stage");
    PipelineBuilder builder;
    builder.AddModules(src, stage).Connect(src, stage);
    auto pipeline = builder.Build(4);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    auto ctx = pipeline->GetContext();
    ASSERT_NE(nullptr, ctx);

    // 1. RequireInputReady throws and increments gpuSyncErrorsTotal on kError event.
    auto badInEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, badInEv);
    badInEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    stage->SetNextInputEvent(badInEv);
    Message dummy = MakeMessage(1);
    EXPECT_THROW(stage->Process(dummy), std::runtime_error);

    CounterSnapshot syncErrors;
    ASSERT_TRUE(ctx->GetMetrics().GetCounter("err_stage.gpuSyncErrorsTotal", syncErrors));
    EXPECT_EQ(1u, syncErrors.total);

    // 2. RetainInputUntil with an event that flips to kError throws on next Process()
    //    entry AND removes the failed entry (no permanent break / wedge).
    auto buf1 = GpuBuffer::Allocate(64, 0, MemoryType::kDevice);
    auto ev1 = GpuEvent::Create(0, false);
    ev1->SetTestStatusOverride(true, GpuEventStatus::kPending);
    stage->SetNextRetained(buf1, ev1);
    EXPECT_NO_THROW(stage->Process(dummy));
    EXPECT_EQ(1u, stage->GetRetainedCount());

    ev1->SetTestStatusOverride(true, GpuEventStatus::kError);
    EXPECT_THROW(stage->Process(dummy), std::runtime_error);
    EXPECT_EQ(0u, stage->GetRetainedCount());

    ASSERT_TRUE(ctx->GetMetrics().GetCounter("err_stage.gpuSyncErrorsTotal", syncErrors));
    EXPECT_EQ(2u, syncErrors.total);

    // Subsequent Process() succeeds because the failed entry was drained.
    EXPECT_NO_THROW(stage->Process(dummy));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

}  // namespace

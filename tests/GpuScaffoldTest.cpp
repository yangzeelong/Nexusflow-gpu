#include <nexusflow_gpu/GpuExtension.hpp>

#include <nexusflow/Message.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <string>

#include <gtest/gtest.h>

namespace {

class PassiveSourceModule : public nexusflow::Module {
public:
    explicit PassiveSourceModule(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(nexusflow::Message& /*inputMessage*/) override {}
};

class CountingSinkModule : public nexusflow::Module {
public:
    explicit CountingSinkModule(std::string name, std::atomic<int>& counter, std::promise<void>& done)
        : Module(std::move(name)), m_counter(counter), m_done(done) {}

    void Process(nexusflow::Message& inputMessage) override {
        if (inputMessage.HasType<int>()) {
            m_counter.fetch_add(inputMessage.Borrow<int>(), std::memory_order_relaxed);
            m_done.set_value();
        }
    }

private:
    std::atomic<int>& m_counter;
    std::promise<void>& m_done;
};

TEST(GpuScaffoldTest, ReportsVersionAndLinksCore) {
    EXPECT_STREQ(NF_GPU_VERSION, nexusflow::gpu::ExtensionVersion());
    EXPECT_FALSE(nexusflow::gpu::CoreReleaseVersion().empty());
#if NF_GPU_HAS_CUDA
    EXPECT_TRUE(nexusflow::gpu::HasCudaSupport());
#else
    EXPECT_FALSE(nexusflow::gpu::HasCudaSupport());
#endif
}

TEST(GpuScaffoldTest, RunsMinimalPipelineThroughGpuTarget) {
    std::atomic<int> sum{0};
    std::promise<void> done;
    auto future = done.get_future();

    auto src = std::make_shared<PassiveSourceModule>("src");
    auto sink = std::make_shared<CountingSinkModule>("sink", sum, done);

    nexusflow::PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(nexusflow::ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(nexusflow::ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(nexusflow::PushResult::kOk, pipeline->Push("src", nexusflow::MakeMessage(42)));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(nexusflow::ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(nexusflow::ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_EQ(42, sum.load());
}

}  // namespace

#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow::gpu;

TEST(GpuCoreTest, DeviceDiscoveryAndScopedGuard) {
    int count = GpuDevice::GetDeviceCount();
    if (count == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    EXPECT_GE(count, 1);

    auto info = GpuDevice::GetDeviceInfo(0);
    EXPECT_EQ(0, info.deviceId);
    EXPECT_FALSE(info.name.empty());
    EXPECT_GT(info.totalMemoryBytes, 0u);

    {
        ScopedDeviceGuard guard(0);
        EXPECT_TRUE(guard.IsValid());
        EXPECT_EQ(0, GpuDevice::GetCurrentDevice());
    }
}

TEST(GpuCoreTest, StreamAndEventLifecycle) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto producerStream = GpuStream::Create(0);
    auto consumerStream = GpuStream::Create(0);
    ASSERT_NE(nullptr, producerStream);
    ASSERT_NE(nullptr, consumerStream);

    auto startEvent = GpuEvent::Create(0, true);
    auto endEvent = GpuEvent::Create(0, true);
    ASSERT_NE(nullptr, startEvent);
    ASSERT_NE(nullptr, endEvent);

    EXPECT_TRUE(startEvent->Record(*producerStream));
    EXPECT_TRUE(endEvent->Record(*producerStream));
    EXPECT_TRUE(consumerStream->WaitEvent(*endEvent));
    EXPECT_TRUE(consumerStream->Synchronize());
    EXPECT_TRUE(endEvent->Synchronize());
    EXPECT_TRUE(endEvent->Query());

    float elapsed = GpuEvent::ElapsedMs(*startEvent, *endEvent);
    EXPECT_GE(elapsed, 0.0f);
}

TEST(GpuCoreTest, BufferCopyCloneAndExternalDeleter) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    const std::size_t kSize = 256;
    std::vector<std::uint8_t> hostIn(kSize);
    for (std::size_t i = 0; i < kSize; ++i) {
        hostIn[i] = static_cast<std::uint8_t>(i & 0xFF);
    }

    auto buf = GpuBuffer::Allocate(kSize, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, buf);
    EXPECT_TRUE(buf->IsValid());
    EXPECT_EQ(kSize, buf->SizeBytes());
    EXPECT_TRUE(buf->CopyFromHost(hostIn.data(), kSize, stream.get()));
    EXPECT_TRUE(stream->Synchronize());

    std::vector<std::uint8_t> hostOut(kSize, 0);
    EXPECT_TRUE(buf->CopyToHost(hostOut.data(), kSize, stream.get()));
    EXPECT_TRUE(stream->Synchronize());
    EXPECT_EQ(hostIn, hostOut);

    // Clone produces an independent allocation with identical contents.
    auto cloned = buf->Clone(stream.get());
    ASSERT_NE(nullptr, cloned);
    EXPECT_TRUE(stream->Synchronize());
    EXPECT_NE(buf->Id(), cloned->Id());
    EXPECT_NE(buf->Data(), cloned->Data());

    std::vector<std::uint8_t> modified(kSize, 0xAB);
    EXPECT_TRUE(cloned->CopyFromHost(modified.data(), kSize, stream.get()));
    EXPECT_TRUE(stream->Synchronize());

    std::vector<std::uint8_t> origCheck(kSize, 0);
    std::vector<std::uint8_t> cloneCheck(kSize, 0);
    EXPECT_TRUE(buf->CopyToHost(origCheck.data(), kSize));
    EXPECT_TRUE(cloned->CopyToHost(cloneCheck.data(), kSize));
    EXPECT_EQ(hostIn, origCheck);
    EXPECT_EQ(modified, cloneCheck);

    // Custom deleter for external / memory-pool wrapped buffers.
    bool deleterCalled = false;
    std::uint8_t dummyStorage[16] = {};
    {
        auto wrapped = GpuBuffer::WrapExternal(
            dummyStorage, sizeof(dummyStorage), 0, MemoryType::kPinnedHost, [&deleterCalled](void* /*ptr*/) {
                deleterCalled = true;
            });
        ASSERT_NE(nullptr, wrapped);
        EXPECT_FALSE(deleterCalled);
    }
    EXPECT_TRUE(deleterCalled);
}

}  // namespace

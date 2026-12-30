#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuMemoryPool.hpp"
#include "core/GpuStream.hpp"
#include "core/StreamSignal.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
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

TEST(GpuCoreTest, MemoryPoolReuseCapTrimAndOutlivingBuffer) {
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

TEST(GpuCoreTest, MemoryPoolDefersPendingRecyclesOnceAndPoisonsError) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuMemoryPool pool(0, 0);

    auto pendingEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, pendingEv);
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kPending);
    EXPECT_EQ(GpuEventStatus::kPending, pendingEv->QueryStatus());
    EXPECT_FALSE(pendingEv->Query());

    void* ptr1 = nullptr;
    {
        auto b1 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b1);
        ptr1 = b1->Data();
        b1->AttachCompletionEvent(pendingEv);
        EXPECT_EQ(1u, b1->CompletionEventCount());
    }

    // Last shared_ptr dropped while event is kPending: must NOT be recycled yet.
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(0u, stats.inUseBuffers);
        EXPECT_EQ(0u, stats.cachedBuffers);
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.recycledTotal);
        EXPECT_EQ(0u, stats.poisonedBuffersTotal);
    }

    // Acquiring same bucket while still kPending must allocate a fresh buffer (no reuse of ptr1).
    auto b2 = pool.Acquire(512, MemoryType::kDevice);
    ASSERT_NE(nullptr, b2);
    EXPECT_NE(ptr1, b2->Data());
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(0u, stats.hitsTotal);
        EXPECT_EQ(2u, stats.missesTotal);
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.recycledTotal);
    }

    // Mark event kReady: next Acquire reaps ptr1 once and reuses it.
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kReady);
    EXPECT_EQ(GpuEventStatus::kReady, pendingEv->QueryStatus());
    EXPECT_TRUE(pendingEv->Query());

    {
        auto b3 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b3);
        EXPECT_EQ(ptr1, b3->Data());

        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.hitsTotal);
        EXPECT_EQ(1u, stats.recycledTotal);
        EXPECT_EQ(0u, stats.retiringBuffers);
    }
    b2.reset();

    pool.Trim();
    auto statsAfterTrim = pool.GetStats();
    EXPECT_EQ(0u, statsAfterTrim.cachedBuffers);
    EXPECT_EQ(0u, statsAfterTrim.retiringBuffers);

    // Direct kError on retire -> poisoned immediately, never enters freeLists.
    auto errEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, errEv);
    errEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    EXPECT_EQ(GpuEventStatus::kError, errEv->QueryStatus());
    EXPECT_FALSE(errEv->Query());

    {
        auto b4 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b4);
        b4->AttachCompletionEvent(errEv);
    }
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
        EXPECT_EQ(0u, stats.retiringBuffers);
    }

    // Pending -> later flips to kError -> poisoned on Trim/Acquire, never returns to freeLists.
    auto delayedErrEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, delayedErrEv);
    delayedErrEv->SetTestStatusOverride(true, GpuEventStatus::kPending);
    {
        auto b5 = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, b5);
        b5->AttachCompletionEvent(delayedErrEv);
    }
    EXPECT_EQ(1u, pool.GetStats().retiringBuffers);

    delayedErrEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    pool.Trim();
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(2u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
        EXPECT_EQ(0u, stats.retiringBuffers);
    }
}

TEST(GpuCoreTest, MemoryPoolMixedErrorAndPendingWaitsBeforePoison) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuMemoryPool pool(0, 0);
    auto errEv = GpuEvent::Create(0, false);
    auto pendingEv = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, errEv);
    ASSERT_NE(nullptr, pendingEv);
    errEv->SetTestStatusOverride(true, GpuEventStatus::kError);
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kPending);

    {
        auto buf = pool.Acquire(512, MemoryType::kDevice);
        ASSERT_NE(nullptr, buf);
        // Attach kError FIRST, kPending SECOND to catch early-return bugs.
        buf->AttachCompletionEvent(errEv);
        buf->AttachCompletionEvent(pendingEv);
    }

    // While pendingEv is still kPending, buffer MUST remain retiring (NOT freed/poisoned).
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
    }

    // Reap via Acquire while pendingEv is still kPending: still must stay retiring.
    auto other = pool.Acquire(512, MemoryType::kDevice);
    ASSERT_NE(nullptr, other);
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(1u, stats.retiringBuffers);
        EXPECT_EQ(0u, stats.poisonedBuffersTotal);
    }
    other.reset();

    // Once pendingEv completes, Reap/Trim must poison the buffer (never recycle it).
    pendingEv->SetTestStatusOverride(true, GpuEventStatus::kReady);
    pool.Trim();
    {
        auto stats = pool.GetStats();
        EXPECT_EQ(0u, stats.retiringBuffers);
        EXPECT_EQ(1u, stats.poisonedBuffersTotal);
        EXPECT_EQ(0u, stats.cachedBuffers);
    }
}

TEST(GpuCoreTest, StreamSignalNotifyOnCompleteAndWaitUntil) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    StreamSignal signal;
    const std::uint64_t t0 = signal.CurrentToken();
    EXPECT_FALSE(signal.WaitUntil(t0, std::chrono::steady_clock::now() + std::chrono::milliseconds(10)));

    signal.NotifyOnComplete(*stream);
    EXPECT_TRUE(signal.WaitUntil(t0, std::chrono::steady_clock::now() + std::chrono::seconds(2)));
    EXPECT_GT(signal.CurrentToken(), t0);
}

}  // namespace

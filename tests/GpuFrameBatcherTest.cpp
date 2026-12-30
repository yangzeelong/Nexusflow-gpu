#include "processing/FrameBatcher.hpp"

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

FrameBatcherConfig MakeConfig(std::size_t maxBatchSize,
                              std::size_t maxBufferedFramesPerCamera = 0,
                              FrameBatcherOverflowPolicy overflowPolicy = FrameBatcherOverflowPolicy::kDropOldest) {
    FrameBatcherConfig config;
    config.maxBatchSize = maxBatchSize;
    config.maxBufferedFramesPerCamera = maxBufferedFramesPerCamera;
    config.overflowPolicy = overflowPolicy;
    return config;
}

// Builds a CPU-only GpuFrame fixture. The batcher never touches the GPU, so no
// device buffer/event is needed; all value fields and the FrameRef handle are
// enough to verify identity preservation and shared ownership.
GpuFrame MakeFrame(std::uint64_t frameId, std::uint32_t streamId = 77) {
    GpuFrame frame;
    frame.frameId = frameId;
    frame.ptsUs = static_cast<std::int64_t>(frameId) * 1000;
    frame.streamId = streamId;
    frame.width = 64;
    frame.height = 48;
    frame.pitch = 64;
    frame.format = PixelFormat::kNV12;
    auto record = std::make_shared<FrameRecord>();
    record->stamp = frame.EffectiveStamp();
    record->width = frame.width;
    record->height = frame.height;
    record->pitch = frame.pitch;
    record->format = frame.format;
    frame.frameRef = record;
    return frame;
}

std::vector<std::uint32_t> CameraIds(const std::vector<BatchedFrame>& batch) {
    std::vector<std::uint32_t> ids;
    ids.reserve(batch.size());
    for (const auto& item : batch) {
        ids.push_back(item.cameraId);
    }
    return ids;
}

std::vector<std::uint64_t> FrameIds(const std::vector<BatchedFrame>& batch) {
    std::vector<std::uint64_t> ids;
    ids.reserve(batch.size());
    for (const auto& item : batch) {
        ids.push_back(item.frame.frameId);
    }
    return ids;
}

TEST(GpuFrameBatcherTest, DefaultsAndConfigurationValidation) {
    FrameBatcher batcher;
    EXPECT_EQ(4u, batcher.GetConfig().maxBatchSize);
    EXPECT_EQ(0u, batcher.GetConfig().maxBufferedFramesPerCamera);
    EXPECT_EQ(FrameBatcherOverflowPolicy::kDropOldest, batcher.GetConfig().overflowPolicy);
    EXPECT_EQ(4u, batcher.PerCameraCapacity());
    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.CameraCount());
    EXPECT_FALSE(batcher.HasFullBatch());
    EXPECT_TRUE(batcher.TakeBatch().empty());
    EXPECT_TRUE(batcher.TakeBatch(true).empty());
    EXPECT_EQ(0u, batcher.Clear());

    FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(0u, stats.pushedTotal);
    EXPECT_EQ(0u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(0u, stats.maxBufferedFrames);

    // maxBatchSize == 0 is rejected without changing the current config.
    EXPECT_EQ(ErrorCode::FAILURE, batcher.Configure(MakeConfig(0)));
    EXPECT_EQ(4u, batcher.GetConfig().maxBatchSize);
    EXPECT_EQ(4u, batcher.PerCameraCapacity());

    // Unknown policy values are rejected without changing the current config.
    FrameBatcherConfig invalidPolicy = MakeConfig(2, 0, static_cast<FrameBatcherOverflowPolicy>(99));
    EXPECT_EQ(ErrorCode::FAILURE, batcher.Configure(invalidPolicy));
    EXPECT_EQ(4u, batcher.GetConfig().maxBatchSize);
    EXPECT_EQ(FrameBatcherOverflowPolicy::kDropOldest, batcher.GetConfig().overflowPolicy);

    EXPECT_EQ(ErrorCode::SUCCESS, batcher.Configure(MakeConfig(8, 12, FrameBatcherOverflowPolicy::kBlock)));
    EXPECT_EQ(8u, batcher.GetConfig().maxBatchSize);
    EXPECT_EQ(12u, batcher.GetConfig().maxBufferedFramesPerCamera);
    EXPECT_EQ(FrameBatcherOverflowPolicy::kBlock, batcher.GetConfig().overflowPolicy);
    EXPECT_EQ(12u, batcher.PerCameraCapacity());

    // Zero per-camera capacity selects maxBatchSize.
    EXPECT_EQ(ErrorCode::SUCCESS, batcher.Configure(MakeConfig(6, 0)));
    EXPECT_EQ(6u, batcher.PerCameraCapacity());
    EXPECT_EQ(0u, batcher.GetConfig().maxBufferedFramesPerCamera);

    // An invalid constructor config leaves the default-valid configuration.
    FrameBatcher invalidConstructed(MakeConfig(0));
    EXPECT_EQ(4u, invalidConstructed.GetConfig().maxBatchSize);
    EXPECT_EQ(4u, invalidConstructed.PerCameraCapacity());
    EXPECT_EQ(ErrorCode::SUCCESS, invalidConstructed.Configure(MakeConfig(2, 0)));
}

TEST(GpuFrameBatcherTest, PerCameraFifoAndFrameIdentityArePreserved) {
    FrameBatcher batcher(MakeConfig(2, 4));
    const std::uint32_t cameraId = 100;

    auto sharedRecord = std::make_shared<FrameRecord>();
    GpuFrame first = MakeFrame(1);
    first.frameRef = sharedRecord;

    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraId, first));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraId, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraId, MakeFrame(3)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraId, MakeFrame(4)));
    EXPECT_EQ(4u, batcher.PendingFrames());
    EXPECT_EQ(4u, batcher.PendingFramesForCamera(cameraId));
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(999));
    EXPECT_EQ(1u, batcher.CameraCount());
    EXPECT_TRUE(batcher.HasFullBatch());

    const std::vector<BatchedFrame> batch1 = batcher.TakeBatch();
    ASSERT_EQ(2u, batch1.size());
    EXPECT_EQ((std::vector<std::uint32_t>{100u, 100u}), CameraIds(batch1));
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 2u}), FrameIds(batch1));

    // cameraId is explicit identity, independent of GpuFrame fields.
    EXPECT_EQ(cameraId, batch1[0].cameraId);
    EXPECT_EQ(77u, batch1[0].frame.streamId);
    EXPECT_EQ(1u, batch1[0].frame.frameId);
    EXPECT_EQ(1000, batch1[0].frame.ptsUs);
    EXPECT_EQ(64, batch1[0].frame.width);
    EXPECT_EQ(48, batch1[0].frame.height);
    EXPECT_EQ(PixelFormat::kNV12, batch1[0].frame.format);
    // No deep copy: the FrameRef handle is shared with the producer's frame.
    EXPECT_EQ(sharedRecord.get(), batch1[0].frame.frameRef.get());
    EXPECT_EQ(sharedRecord.get(), first.frameRef.get());

    // Remaining frames of the same camera continue FIFO in the next batch.
    EXPECT_EQ(2u, batcher.PendingFrames());
    EXPECT_EQ(1u, batcher.CameraCount());
    const std::vector<BatchedFrame> batch2 = batcher.TakeBatch();
    ASSERT_EQ(2u, batch2.size());
    EXPECT_EQ((std::vector<std::uint32_t>{100u, 100u}), CameraIds(batch2));
    EXPECT_EQ((std::vector<std::uint64_t>{3u, 4u}), FrameIds(batch2));

    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.CameraCount());
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(cameraId));
    EXPECT_FALSE(batcher.HasFullBatch());

    const FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(4u, stats.pushedTotal);
    EXPECT_EQ(4u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(4u, stats.maxBufferedFrames);
}

TEST(GpuFrameBatcherTest, RoundRobinDrainsOneFramePerCameraPerPass) {
    FrameBatcher batcher(MakeConfig(4, 0));
    const std::uint32_t cameraA = 100;
    const std::uint32_t cameraB = 200;
    const std::uint32_t cameraC = 300;

    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(3)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(11)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(12)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraC, MakeFrame(21)));

    EXPECT_EQ(6u, batcher.PendingFrames());
    EXPECT_EQ(3u, batcher.CameraCount());
    EXPECT_TRUE(batcher.HasFullBatch());

    const std::vector<BatchedFrame> batch1 = batcher.TakeBatch();
    ASSERT_EQ(4u, batch1.size());
    // A, B, C first pass, then A again for the fourth slot.
    EXPECT_EQ((std::vector<std::uint32_t>{cameraA, cameraB, cameraC, cameraA}), CameraIds(batch1));
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 11u, 21u, 2u}), FrameIds(batch1));
    EXPECT_EQ(2u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    // Not enough frames for a full batch: normal TakeBatch leaves state untouched.
    EXPECT_TRUE(batcher.TakeBatch().empty());
    EXPECT_EQ(2u, batcher.PendingFrames());
    EXPECT_EQ(4u, batcher.GetStats().takenTotal);

    // Rotation continues after A: B gets its second turn before A gets its third.
    const std::vector<BatchedFrame> batch2 = batcher.TakeBatch(true);
    ASSERT_EQ(2u, batch2.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraB, cameraA}), CameraIds(batch2));
    EXPECT_EQ((std::vector<std::uint64_t>{12u, 3u}), FrameIds(batch2));

    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.CameraCount());
    const FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(6u, stats.pushedTotal);
    EXPECT_EQ(6u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(6u, stats.maxBufferedFrames);
}

TEST(GpuFrameBatcherTest, EmptyCamerasAreErasedAndNewCamerasJoinAtTheBack) {
    FrameBatcher batcher(MakeConfig(2, 0));
    const std::uint32_t cameraA = 1;
    const std::uint32_t cameraB = 2;

    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(10)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(11)));
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    const std::vector<BatchedFrame> batch1 = batcher.TakeBatch();
    ASSERT_EQ(2u, batch1.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraA, cameraB}), CameraIds(batch1));
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 10u}), FrameIds(batch1));
    // Camera A is fully drained and must be gone from both map and order.
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(1u, batcher.PendingFramesForCamera(cameraB));
    EXPECT_EQ(1u, batcher.CameraCount());
    EXPECT_EQ(1u, batcher.PendingFrames());

    // Re-activating camera A appends it behind camera B, which is still pending.
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(2)));
    EXPECT_EQ(2u, batcher.CameraCount());
    const std::vector<BatchedFrame> batch2 = batcher.TakeBatch();
    ASSERT_EQ(2u, batch2.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraB, cameraA}), CameraIds(batch2));
    EXPECT_EQ((std::vector<std::uint64_t>{11u, 2u}), FrameIds(batch2));

    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.CameraCount());
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(cameraB));
}

TEST(GpuFrameBatcherTest, DropOldestEvictsOnlyTheTargetCamerasOldestFrame) {
    FrameBatcher batcher(MakeConfig(3, 2, FrameBatcherOverflowPolicy::kDropOldest));
    const std::uint32_t cameraA = 10;
    const std::uint32_t cameraB = 20;

    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(10)));

    // Camera A is at capacity 2; camera B (1 frame) is untouched by A's overflow.
    EXPECT_EQ(FrameBatchPushResult::kDroppedOldestAccepted, batcher.Push(cameraA, MakeFrame(3)));
    EXPECT_EQ(2u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(1u, batcher.PendingFramesForCamera(cameraB));
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(4u, stats.pushedTotal);
    EXPECT_EQ(0u, stats.takenTotal);
    EXPECT_EQ(1u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(3u, stats.bufferedFrames);
    EXPECT_EQ(2u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);

    // A1 was the only evicted frame: A2, B1, A3 are all still deliverable.
    const std::vector<BatchedFrame> batch = batcher.TakeBatch();
    ASSERT_EQ(3u, batch.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraA, cameraB, cameraA}), CameraIds(batch));
    EXPECT_EQ((std::vector<std::uint64_t>{2u, 10u, 3u}), FrameIds(batch));
    EXPECT_EQ(0u, batcher.PendingFrames());

    // Repeated overflow on one camera keeps evicting only its own oldest frame.
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(4)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(5)));
    EXPECT_EQ(FrameBatchPushResult::kDroppedOldestAccepted, batcher.Push(cameraA, MakeFrame(6)));
    EXPECT_EQ(FrameBatchPushResult::kDroppedOldestAccepted, batcher.Push(cameraA, MakeFrame(7)));
    EXPECT_EQ(2u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(1u, batcher.CameraCount());

    stats = batcher.GetStats();
    EXPECT_EQ(8u, stats.pushedTotal);
    EXPECT_EQ(3u, stats.takenTotal);
    EXPECT_EQ(3u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(2u, stats.bufferedFrames);
    EXPECT_EQ(1u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);
    // Accepted frames are fully accounted for: 8 = 3 taken + 3 dropped + 2 buffered.
    EXPECT_EQ(stats.pushedTotal, stats.takenTotal + stats.droppedOldestTotal + stats.bufferedFrames);

    const std::vector<BatchedFrame> tail = batcher.TakeBatch(true);
    ASSERT_EQ(2u, tail.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraA, cameraA}), CameraIds(tail));
    EXPECT_EQ((std::vector<std::uint64_t>{6u, 7u}), FrameIds(tail));
    EXPECT_EQ(5u, batcher.GetStats().takenTotal);
    EXPECT_EQ(0u, batcher.PendingFrames());
}

TEST(GpuFrameBatcherTest, ExplicitCapacityBelowBatchSizeIsHonored) {
    FrameBatcher batcher(MakeConfig(4, 2, FrameBatcherOverflowPolicy::kDropOldest));
    const std::uint32_t cameraId = 7;
    EXPECT_EQ(2u, batcher.PerCameraCapacity());

    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraId, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraId, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kDroppedOldestAccepted, batcher.Push(cameraId, MakeFrame(3)));
    EXPECT_EQ(2u, batcher.PendingFramesForCamera(cameraId));
    EXPECT_FALSE(batcher.HasFullBatch());
    // One camera cannot reach maxBatchSize=4 while capped at 2 frames.
    EXPECT_TRUE(batcher.TakeBatch().empty());
    EXPECT_EQ(2u, batcher.PendingFrames());

    // The partial tail is still deliverable through force=true.
    const std::vector<BatchedFrame> tail = batcher.TakeBatch(true);
    ASSERT_EQ(2u, tail.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraId, cameraId}), CameraIds(tail));
    EXPECT_EQ((std::vector<std::uint64_t>{2u, 3u}), FrameIds(tail));
    EXPECT_EQ(0u, batcher.PendingFrames());

    const FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(3u, stats.pushedTotal);
    EXPECT_EQ(2u, stats.takenTotal);
    EXPECT_EQ(1u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
}

TEST(GpuFrameBatcherTest, BlockReturnsFullWithoutMutationAndAcceptsRetry) {
    FrameBatcher batcher(MakeConfig(2, 2, FrameBatcherOverflowPolicy::kBlock));
    const std::uint32_t cameraA = 10;
    const std::uint32_t cameraB = 20;

    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(10)));
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    // Camera A is full: the new frame is not stored and no buffered state moves.
    EXPECT_EQ(FrameBatchPushResult::kFull, batcher.Push(cameraA, MakeFrame(3)));
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());
    EXPECT_EQ(2u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(1u, batcher.PendingFramesForCamera(cameraB));

    FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(3u, stats.pushedTotal);
    EXPECT_EQ(0u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(1u, stats.rejectedFullTotal);
    EXPECT_EQ(3u, stats.bufferedFrames);
    EXPECT_EQ(2u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);

    // The round-robin order is unchanged: A is served before B, and A2 remains.
    const std::vector<BatchedFrame> batch1 = batcher.TakeBatch();
    ASSERT_EQ(2u, batch1.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraA, cameraB}), CameraIds(batch1));
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 10u}), FrameIds(batch1));
    EXPECT_EQ(1u, batcher.PendingFrames());
    EXPECT_EQ(1u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(cameraB));

    // The same rejected frame can be retried now that A has room.
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(3)));
    EXPECT_EQ(2u, batcher.PendingFrames());
    const std::vector<BatchedFrame> batch2 = batcher.TakeBatch();
    ASSERT_EQ(2u, batch2.size());
    EXPECT_EQ((std::vector<std::uint64_t>{2u, 3u}), FrameIds(batch2));
    EXPECT_EQ(0u, batcher.PendingFrames());

    stats = batcher.GetStats();
    EXPECT_EQ(4u, stats.pushedTotal);
    EXPECT_EQ(4u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(1u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);
}

TEST(GpuFrameBatcherTest, BlockRetryLoopDeliversEveryFrame) {
    FrameBatcher batcher(MakeConfig(3, 0, FrameBatcherOverflowPolicy::kBlock));
    const std::uint32_t cameraId = 7;
    const std::uint64_t kFrameCount = 10;
    std::vector<std::uint64_t> received;
    std::uint64_t rejected = 0;

    for (std::uint64_t frameId = 1; frameId <= kFrameCount; ++frameId) {
        // The caller keeps ownership of its frame and retries it after a kFull
        // result; only accepted frames are counted as delivered into the batcher.
        GpuFrame frame = MakeFrame(frameId);
        while (true) {
            const FrameBatchPushResult result = batcher.Push(cameraId, frame);
            if (result != FrameBatchPushResult::kFull) {
                ASSERT_EQ(FrameBatchPushResult::kAccepted, result);
                break;
            }
            ++rejected;
            ASSERT_TRUE(batcher.HasFullBatch());
            const std::vector<BatchedFrame> batch = batcher.TakeBatch();
            ASSERT_EQ(3u, batch.size());
            for (const auto& item : batch) {
                received.push_back(item.frame.frameId);
            }
        }
    }
    if (batcher.PendingFrames() > 0) {
        const std::vector<BatchedFrame> tail = batcher.TakeBatch(true);
        for (const auto& item : tail) {
            received.push_back(item.frame.frameId);
        }
    }

    EXPECT_EQ(3u, rejected);
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u}), received);
    EXPECT_EQ(kFrameCount, received.size());
    const FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(kFrameCount, stats.pushedTotal);
    EXPECT_EQ(kFrameCount, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(3u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);
}

TEST(GpuFrameBatcherTest, ForceFlushesPartialTailInRoundRobinOrder) {
    FrameBatcher batcher(MakeConfig(4, 0));
    const std::uint32_t cameraA = 1;
    const std::uint32_t cameraB = 2;
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(11)));

    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_FALSE(batcher.HasFullBatch());
    EXPECT_TRUE(batcher.TakeBatch().empty());
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.GetStats().takenTotal);

    const std::vector<BatchedFrame> tail = batcher.TakeBatch(true);
    ASSERT_EQ(3u, tail.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraA, cameraB, cameraA}), CameraIds(tail));
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 11u, 2u}), FrameIds(tail));
    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.CameraCount());

    const FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(3u, stats.pushedTotal);
    EXPECT_EQ(3u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);
    EXPECT_TRUE(batcher.TakeBatch(true).empty());
}

TEST(GpuFrameBatcherTest, ForceStillCapsAtMaxBatchSizeWhenMoreFramesArePending) {
    FrameBatcher batcher(MakeConfig(3, 4));
    const std::uint32_t cameraId = 5;
    for (std::uint64_t frameId = 1; frameId <= 4; ++frameId) {
        ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraId, MakeFrame(frameId)));
    }
    EXPECT_EQ(4u, batcher.PendingFrames());
    EXPECT_TRUE(batcher.HasFullBatch());

    const std::vector<BatchedFrame> first = batcher.TakeBatch(true);
    ASSERT_EQ(3u, first.size());
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 2u, 3u}), FrameIds(first));
    EXPECT_EQ(1u, batcher.PendingFrames());
    EXPECT_EQ(1u, batcher.CameraCount());
    EXPECT_FALSE(batcher.HasFullBatch());

    const std::vector<BatchedFrame> second = batcher.TakeBatch(true);
    ASSERT_EQ(1u, second.size());
    EXPECT_EQ(4u, second[0].frame.frameId);
    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(4u, batcher.GetStats().takenTotal);
    EXPECT_EQ(4u, batcher.GetStats().maxBufferedFrames);
}

TEST(GpuFrameBatcherTest, ClearDiscardsFramesWithoutCountingOverflowOrResettingStats) {
    FrameBatcher batcher(MakeConfig(2, 2, FrameBatcherOverflowPolicy::kBlock));
    const std::uint32_t cameraA = 1;
    const std::uint32_t cameraB = 2;

    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kFull, batcher.Push(cameraA, MakeFrame(3)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(10)));
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    EXPECT_EQ(3u, batcher.Clear());
    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.CameraCount());
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(cameraB));
    EXPECT_FALSE(batcher.HasFullBatch());
    EXPECT_TRUE(batcher.TakeBatch().empty());
    EXPECT_TRUE(batcher.TakeBatch(true).empty());
    EXPECT_EQ(0u, batcher.Clear());

    FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(3u, stats.pushedTotal);
    EXPECT_EQ(0u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(1u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);

    // Reconfigure on the empty batcher; counters still survive, and clearing a
    // DropOldest overflow queue does not reclassify the clear as overflow drops.
    EXPECT_EQ(ErrorCode::SUCCESS, batcher.Configure(MakeConfig(2, 2, FrameBatcherOverflowPolicy::kDropOldest)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(3, MakeFrame(20)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(3, MakeFrame(21)));
    EXPECT_EQ(FrameBatchPushResult::kDroppedOldestAccepted, batcher.Push(3, MakeFrame(22)));
    EXPECT_EQ(2u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.Clear());

    stats = batcher.GetStats();
    EXPECT_EQ(6u, stats.pushedTotal);
    EXPECT_EQ(0u, stats.takenTotal);
    EXPECT_EQ(1u, stats.droppedOldestTotal);
    EXPECT_EQ(1u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);

    // The batcher remains usable after Clear.
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(9, MakeFrame(99)));
    EXPECT_EQ(1u, batcher.PendingFrames());
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(9, MakeFrame(100)));
    EXPECT_EQ(2u, batcher.PendingFrames());
    const std::vector<BatchedFrame> batch = batcher.TakeBatch();
    ASSERT_EQ(2u, batch.size());
    EXPECT_EQ((std::vector<std::uint64_t>{99u, 100u}), FrameIds(batch));
    EXPECT_EQ(2u, batcher.GetStats().takenTotal);
}

TEST(GpuFrameBatcherTest, ConfigureRejectsCapacityShrinkBelowBufferedStateWithoutChanges) {
    FrameBatcher batcher(MakeConfig(2, 0, FrameBatcherOverflowPolicy::kDropOldest));
    const std::uint32_t cameraA = 1;
    const std::uint32_t cameraB = 2;
    EXPECT_EQ(2u, batcher.PerCameraCapacity());
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(1)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraA, MakeFrame(2)));
    EXPECT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(cameraB, MakeFrame(10)));
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    // New capacity 1 would require evicting buffered frames: reject, change nothing.
    EXPECT_EQ(ErrorCode::FAILURE, batcher.Configure(MakeConfig(2, 1)));
    EXPECT_EQ(2u, batcher.GetConfig().maxBatchSize);
    EXPECT_EQ(0u, batcher.GetConfig().maxBufferedFramesPerCamera);
    EXPECT_EQ(2u, batcher.PerCameraCapacity());
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());
    EXPECT_EQ(2u, batcher.PendingFramesForCamera(cameraA));
    EXPECT_EQ(1u, batcher.PendingFramesForCamera(cameraB));
    FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(3u, stats.pushedTotal);
    EXPECT_EQ(0u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(3u, stats.bufferedFrames);
    EXPECT_EQ(2u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);

    // Invalid configs also leave state untouched.
    EXPECT_EQ(ErrorCode::FAILURE, batcher.Configure(MakeConfig(0, 0)));
    EXPECT_EQ(ErrorCode::FAILURE, batcher.Configure(MakeConfig(2, 0, static_cast<FrameBatcherOverflowPolicy>(123))));
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    // Growing the batch size/capacity preserves buffered frames and counters.
    EXPECT_EQ(ErrorCode::SUCCESS, batcher.Configure(MakeConfig(3, 0, FrameBatcherOverflowPolicy::kDropOldest)));
    EXPECT_EQ(3u, batcher.PerCameraCapacity());
    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());
    EXPECT_TRUE(batcher.HasFullBatch());
    const std::vector<BatchedFrame> batch = batcher.TakeBatch();
    ASSERT_EQ(3u, batch.size());
    EXPECT_EQ((std::vector<std::uint32_t>{cameraA, cameraB, cameraA}), CameraIds(batch));
    EXPECT_EQ((std::vector<std::uint64_t>{1u, 10u, 2u}), FrameIds(batch));
    EXPECT_EQ(0u, batcher.PendingFrames());

    // Once empty, the capacity shrink is accepted.
    EXPECT_EQ(ErrorCode::SUCCESS, batcher.Configure(MakeConfig(2, 1)));
    EXPECT_EQ(1u, batcher.PerCameraCapacity());
    stats = batcher.GetStats();
    EXPECT_EQ(3u, stats.pushedTotal);
    EXPECT_EQ(3u, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(3u, stats.maxBufferedFrames);
}

TEST(GpuFrameBatcherTest, ManyCamerasAndMaxBatchSize32) {
    FrameBatcher batcher(MakeConfig(32, 0));
    const std::uint32_t kCameraCount = 100;
    const std::uint32_t kCameraIdBase = 1000;
    EXPECT_EQ(32u, batcher.GetConfig().maxBatchSize);
    EXPECT_EQ(32u, batcher.PerCameraCapacity());

    for (std::uint32_t camera = 0; camera < kCameraCount; ++camera) {
        ASSERT_EQ(FrameBatchPushResult::kAccepted,
                  batcher.Push(kCameraIdBase + camera, MakeFrame(static_cast<std::uint64_t>(camera) + 1)));
    }
    EXPECT_EQ(kCameraCount, batcher.PendingFrames());
    EXPECT_EQ(kCameraCount, batcher.CameraCount());
    EXPECT_TRUE(batcher.HasFullBatch());

    std::vector<std::uint32_t> cameras;
    std::vector<std::uint64_t> frameIds;
    for (int batchIndex = 0; batchIndex < 3; ++batchIndex) {
        const std::vector<BatchedFrame> batch = batcher.TakeBatch();
        ASSERT_EQ(32u, batch.size());
        for (const auto& item : batch) {
            cameras.push_back(item.cameraId);
            frameIds.push_back(item.frame.frameId);
        }
    }
    EXPECT_EQ(96u, cameras.size());
    EXPECT_EQ(4u, batcher.PendingFrames());
    EXPECT_EQ(4u, batcher.CameraCount());
    EXPECT_FALSE(batcher.HasFullBatch());
    EXPECT_TRUE(batcher.TakeBatch().empty());
    EXPECT_EQ(4u, batcher.PendingFrames());

    const std::vector<BatchedFrame> tail = batcher.TakeBatch(true);
    ASSERT_EQ(4u, tail.size());
    for (const auto& item : tail) {
        cameras.push_back(item.cameraId);
        frameIds.push_back(item.frame.frameId);
    }

    ASSERT_EQ(kCameraCount, cameras.size());
    for (std::uint32_t camera = 0; camera < kCameraCount; ++camera) {
        EXPECT_EQ(kCameraIdBase + camera, cameras[camera]);
        EXPECT_EQ(static_cast<std::uint64_t>(camera) + 1, frameIds[camera]);
    }
    FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(kCameraCount, stats.pushedTotal);
    EXPECT_EQ(kCameraCount, stats.takenTotal);
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(kCameraCount, stats.maxBufferedFrames);

    // A single camera with maxBatchSize 32 keeps FIFO order and drops only its
    // own oldest frame when it reaches its default capacity of 32.
    FrameBatcher singleCamera(MakeConfig(32, 0, FrameBatcherOverflowPolicy::kDropOldest));
    const std::uint32_t cameraId = 5;
    for (std::uint64_t frameId = 1; frameId <= 32; ++frameId) {
        ASSERT_EQ(FrameBatchPushResult::kAccepted, singleCamera.Push(cameraId, MakeFrame(frameId)));
    }
    EXPECT_TRUE(singleCamera.HasFullBatch());
    EXPECT_EQ(FrameBatchPushResult::kDroppedOldestAccepted, singleCamera.Push(cameraId, MakeFrame(33)));
    EXPECT_EQ(32u, singleCamera.PendingFrames());
    EXPECT_EQ(32u, singleCamera.PendingFramesForCamera(cameraId));
    EXPECT_EQ(1u, singleCamera.CameraCount());

    const std::vector<BatchedFrame> batch = singleCamera.TakeBatch();
    ASSERT_EQ(32u, batch.size());
    for (std::size_t i = 0; i < batch.size(); ++i) {
        EXPECT_EQ(cameraId, batch[i].cameraId);
        EXPECT_EQ(static_cast<std::uint64_t>(i) + 2, batch[i].frame.frameId);
    }
    EXPECT_EQ(0u, singleCamera.PendingFrames());
    EXPECT_EQ(0u, singleCamera.CameraCount());
    stats = singleCamera.GetStats();
    EXPECT_EQ(33u, stats.pushedTotal);
    EXPECT_EQ(32u, stats.takenTotal);
    EXPECT_EQ(1u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(0u, stats.bufferedFrames);
    EXPECT_EQ(0u, stats.bufferedCameras);
    EXPECT_EQ(32u, stats.maxBufferedFrames);
}

TEST(GpuFrameBatcherTest, PurgeRouteSelectiveEpochAndOrderPreservation) {
    FrameBatcher batcher(MakeConfig(4, 4, FrameBatcherOverflowPolicy::kDropOldest));

    auto makeEpochFrame = [](std::uint32_t routeId, std::uint64_t routeEpoch, std::uint64_t frameIndex) {
        GpuFrame f = MakeFrame(frameIndex);
        f.streamId = routeId;
        f.stamp.key = {routeId, 1u, frameIndex, routeEpoch};
        auto rec = std::make_shared<FrameRecord>();
        rec->stamp = f.stamp;
        f.frameRef = rec;
        return f;
    };

    GpuFrame r1e1 = makeEpochFrame(1u, 1u, 10u);
    GpuFrame r1e2 = makeEpochFrame(1u, 2u, 11u);
    GpuFrame r2e1 = makeEpochFrame(2u, 1u, 20u);
    std::weak_ptr<const FrameRecord> weakR1E1 = r1e1.frameRef;
    std::weak_ptr<const FrameRecord> weakR1E2 = r1e2.frameRef;

    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(1u, std::move(r1e1)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(2u, std::move(r2e1)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(1u, std::move(r1e2)));

    // Purge route 1 with maxRouteEpoch = 1 -> only r1e1 is removed and its FrameRef released.
    EXPECT_EQ(1u, batcher.PurgeRoute(1u, 1u));
    EXPECT_TRUE(weakR1E1.expired());
    EXPECT_FALSE(weakR1E2.expired());
    EXPECT_EQ(2u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    // Round-robin order preserves route 1 ahead of route 2, with r1e2 intact.
    const std::vector<BatchedFrame> batch = batcher.TakeBatch(true);
    ASSERT_EQ(2u, batch.size());
    EXPECT_EQ(1u, batch[0].cameraId);
    EXPECT_EQ(11u, batch[0].frame.EffectiveStamp().key.frameIndex);
    EXPECT_EQ(2u, batch[0].frame.EffectiveStamp().key.routeEpoch);
    EXPECT_EQ(2u, batch[1].cameraId);
    EXPECT_EQ(20u, batch[1].frame.EffectiveStamp().key.frameIndex);

    // Purging an unknown route is a no-op.
    EXPECT_EQ(0u, batcher.PurgeRoute(99u, 10u));
}

}  // namespace

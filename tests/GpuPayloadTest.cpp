#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Message.hpp>

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

TEST(GpuPayloadTest, GpuFrameZeroCopyShareAndExplicitClone) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::size_t kBytes = 128;
    std::vector<std::uint8_t> srcBytes(kBytes, 0x3C);

    GpuFrame frame;
    frame.buffer = GpuBuffer::Allocate(kBytes, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, frame.buffer);
    ASSERT_TRUE(frame.buffer->CopyFromHost(srcBytes.data(), kBytes));
    frame.frameId = 101;
    frame.ptsUs = 33333;
    frame.streamId = 2;
    frame.width = 16;
    frame.height = 8;
    frame.format = PixelFormat::kNV12;

    Message original = MakeMessage(std::move(frame));
    EXPECT_TRUE(original.IsCloneable());

    // Copying Message shares the underlying GpuBuffer (zero device copy).
    Message alias = original;
    EXPECT_EQ(original.Borrow<GpuFrame>().buffer.get(), alias.Borrow<GpuFrame>().buffer.get());
    EXPECT_EQ(original.Borrow<GpuFrame>().buffer->Id(), alias.Borrow<GpuFrame>().buffer->Id());

    // Explicit Clone() performs a real independent device copy via CloneAble<GpuFrame>.
    Message cloned = original.Clone();
    ASSERT_TRUE(cloned.HasType<GpuFrame>());
    EXPECT_NE(original.Borrow<GpuFrame>().buffer->Id(), cloned.Borrow<GpuFrame>().buffer->Id());
    EXPECT_EQ(101u, cloned.Borrow<GpuFrame>().frameId);
    EXPECT_EQ(33333, cloned.Borrow<GpuFrame>().ptsUs);
    EXPECT_EQ(2u, cloned.Borrow<GpuFrame>().streamId);

    // Mutating the clone's buffer does not mutate the original.
    std::vector<std::uint8_t> mutated(kBytes, 0xEE);
    ASSERT_TRUE(cloned.Mut<GpuFrame>().buffer->CopyFromHost(mutated.data(), kBytes));

    std::vector<std::uint8_t> origCheck(kBytes, 0);
    std::vector<std::uint8_t> cloneCheck(kBytes, 0);
    ASSERT_TRUE(original.Borrow<GpuFrame>().buffer->CopyToHost(origCheck.data(), kBytes));
    ASSERT_TRUE(cloned.Borrow<GpuFrame>().buffer->CopyToHost(cloneCheck.data(), kBytes));
    EXPECT_EQ(srcBytes, origCheck);
    EXPECT_EQ(mutated, cloneCheck);
}

TEST(GpuPayloadTest, GpuTensorShapeAndBatchClone) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuTensor tensor;
    tensor.name = "input";
    tensor.shape = {1, 3, 4, 4};
    tensor.dtype = DataType::kFloat32;
    EXPECT_EQ(48u, tensor.ElementCount());
    EXPECT_EQ(48u * 4u, tensor.ExpectedBytes());

    tensor.buffer = GpuBuffer::Allocate(tensor.ExpectedBytes(), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, tensor.buffer);

    std::vector<float> floats(48, 1.5f);
    ASSERT_TRUE(tensor.buffer->CopyFromHost(floats.data(), tensor.ExpectedBytes()));

    GpuBatch batch;
    batch.batchId = 7;
    batch.hasRouteIds = true;
    GpuTensor t1 = tensor;
    t1.frameId = 10ull;
    t1.streamId = 0u;
    batch.items.push_back(GpuBatchItem::FromTensor(t1, 0u));
    GpuTensor t2 = tensor;
    t2.frameId = 11ull;
    t2.streamId = 1u;
    batch.items.push_back(GpuBatchItem::FromTensor(t2, 1u));
    EXPECT_EQ(2u, batch.Size());
    EXPECT_FALSE(batch.Empty());

    Message batchMsg = MakeMessage(std::move(batch));
    Message clonedBatch = batchMsg.Clone();
    ASSERT_TRUE(clonedBatch.HasType<GpuBatch>());
    EXPECT_EQ(7u, clonedBatch.Borrow<GpuBatch>().batchId);
    EXPECT_TRUE(clonedBatch.Borrow<GpuBatch>().hasRouteIds);
    ASSERT_EQ(2u, clonedBatch.Borrow<GpuBatch>().items.size());
    EXPECT_EQ(0u, clonedBatch.Borrow<GpuBatch>().items[0].routeId);
    EXPECT_EQ(1u, clonedBatch.Borrow<GpuBatch>().items[1].routeId);
    EXPECT_EQ(10ull, clonedBatch.Borrow<GpuBatch>().items[0].stamp.key.frameIndex);
    EXPECT_EQ(11ull, clonedBatch.Borrow<GpuBatch>().items[1].stamp.key.frameIndex);
    EXPECT_NE(batchMsg.Borrow<GpuBatch>().items[0].tensor.buffer->Id(),
              clonedBatch.Borrow<GpuBatch>().items[0].tensor.buffer->Id());
}

}  // namespace

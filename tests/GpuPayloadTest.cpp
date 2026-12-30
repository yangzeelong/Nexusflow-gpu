#include "core/GpuDevice.hpp"
#include "payload/GpuPayload.hpp"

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

TEST(GpuPayloadTest, GpuTensorShapeAndExplicitClone) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    GpuTensor tensor;
    tensor.name = "input";
    tensor.shape = {1, 3, 4, 4};
    tensor.dtype = DataType::kFloat32;
    tensor.frameId = 10ull;
    tensor.streamId = 2u;
    tensor.stamp.key = {2u, 1u, 10ull, 3u};
    EXPECT_EQ(48u, tensor.ElementCount());
    EXPECT_EQ(48u * 4u, tensor.ExpectedBytes());

    tensor.buffer = GpuBuffer::Allocate(tensor.ExpectedBytes(), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, tensor.buffer);

    std::vector<float> floats(48, 1.5f);
    ASSERT_TRUE(tensor.buffer->CopyFromHost(floats.data(), tensor.ExpectedBytes()));

    Message tensorMsg = MakeMessage(std::move(tensor));
    Message alias = tensorMsg;
    EXPECT_EQ(tensorMsg.Borrow<GpuTensor>().buffer->Id(), alias.Borrow<GpuTensor>().buffer->Id());

    Message cloned = tensorMsg.Clone();
    ASSERT_TRUE(cloned.HasType<GpuTensor>());
    EXPECT_EQ("input", cloned.Borrow<GpuTensor>().name);
    EXPECT_EQ(10ull, cloned.Borrow<GpuTensor>().frameId);
    EXPECT_EQ(2u, cloned.Borrow<GpuTensor>().streamId);
    EXPECT_EQ(tensorMsg.Borrow<GpuTensor>().stamp, cloned.Borrow<GpuTensor>().stamp);
    EXPECT_NE(tensorMsg.Borrow<GpuTensor>().buffer->Id(), cloned.Borrow<GpuTensor>().buffer->Id());

    std::vector<float> readback(48, 0.0f);
    ASSERT_TRUE(
        cloned.Borrow<GpuTensor>().buffer->CopyToHost(readback.data(), cloned.Borrow<GpuTensor>().ExpectedBytes()));
    EXPECT_FLOAT_EQ(1.5f, readback[0]);
    EXPECT_FLOAT_EQ(1.5f, readback[47]);
}

TEST(GpuPayloadTest, RouteControlSignalEqualityAndClone) {
    GpuRouteControlSignal sig{GpuRouteControlKind::kRouteRemoved, 7u, 5u, 42u};
    Message orig = MakeMessage(sig, "src");
    EXPECT_TRUE(orig.IsCloneable());
    Message cloned = orig.Clone();
    ASSERT_TRUE(cloned.HasType<GpuRouteControlSignal>());
    EXPECT_EQ(sig, cloned.Borrow<GpuRouteControlSignal>());
}

}  // namespace

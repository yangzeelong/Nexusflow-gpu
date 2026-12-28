#include <gtest/gtest.h>

#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/ops/PreprocessOp.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace {

int ChannelsForTest(PixelFormat format) {
    if (format == PixelFormat::kRGB8 || format == PixelFormat::kBGR8) {
        return 3;
    }
    if (format == PixelFormat::kRGBA8 || format == PixelFormat::kBGRA8) {
        return 4;
    }
    return 0;
}

PreprocessConfig MakeConfig(int width, int height, bool swapRB = false) {
    PreprocessConfig config;
    config.targetWidth = width;
    config.targetHeight = height;
    config.swapRB = swapRB;
    config.scale = 1.0f;
    config.mean[0] = 0.5f;
    config.mean[1] = 1.0f;
    config.mean[2] = 2.0f;
    config.std[0] = 1.0f;
    config.std[1] = 2.0f;
    config.std[2] = 4.0f;
    config.outputName = "roi_input";
    return config;
}

RoiCrop MakeCrop(std::size_t frameIndex,
                 int x,
                 int y,
                 int width,
                 int height) {
    RoiCrop crop;
    crop.frameIndex = frameIndex;
    crop.x = x;
    crop.y = y;
    crop.width = width;
    crop.height = height;
    return crop;
}

void FillPattern(int width,
                 int height,
                 int pitch,
                 PixelFormat format,
                 std::vector<std::uint8_t>* bytes) {
    const int channels = ChannelsForTest(format);
    bytes->assign(static_cast<std::size_t>(pitch) * static_cast<std::size_t>(height), 0xA5u);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::uint8_t r =
                static_cast<std::uint8_t>((x * 37 + y * 11 + 13) % 251);
            const std::uint8_t g =
                static_cast<std::uint8_t>((x * 17 + y * 31 + 5) % 241);
            const std::uint8_t b =
                static_cast<std::uint8_t>((x * 7 + y * 13 + 7) % 239);
            const std::uint8_t a =
                static_cast<std::uint8_t>((x * 23 + y * 7 + 31) % 256);
            const std::size_t offset =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(pitch) +
                static_cast<std::size_t>(x) * static_cast<std::size_t>(channels);
            if (channels == 3) {
                if (format == PixelFormat::kRGB8) {
                    (*bytes)[offset + 0u] = r;
                    (*bytes)[offset + 1u] = g;
                    (*bytes)[offset + 2u] = b;
                } else {
                    (*bytes)[offset + 0u] = b;
                    (*bytes)[offset + 1u] = g;
                    (*bytes)[offset + 2u] = r;
                }
            } else {
                if (format == PixelFormat::kRGBA8) {
                    (*bytes)[offset + 0u] = r;
                    (*bytes)[offset + 1u] = g;
                    (*bytes)[offset + 2u] = b;
                } else {
                    (*bytes)[offset + 0u] = b;
                    (*bytes)[offset + 1u] = g;
                    (*bytes)[offset + 2u] = r;
                }
                (*bytes)[offset + 3u] = a;
            }
        }
    }
}

GpuFrame MakeFrame(int width,
                   int height,
                   int pitch,
                   PixelFormat format,
                   MemoryType memoryType,
                   const std::vector<std::uint8_t>& bytes,
                   std::uint32_t sourceId,
                   std::uint64_t frameIndex) {
    GpuFrame frame;
    frame.width = width;
    frame.height = height;
    frame.pitch = pitch;
    frame.format = format;
    frame.streamId = sourceId;
    frame.frameId = frameIndex;
    frame.ptsUs = static_cast<std::int64_t>(frameIndex) * 1000;
    frame.stamp.key.sourceId = sourceId;
    frame.stamp.key.epoch = 4;
    frame.stamp.key.frameIndex = frameIndex;
    frame.stamp.key.routeEpoch = 2;
    frame.stamp.ptsUs = frame.ptsUs;
    frame.buffer = GpuBuffer::Allocate(bytes.size(), 0, memoryType);
    EXPECT_NE(nullptr, frame.buffer.get());
    if (frame.buffer) {
        EXPECT_TRUE(frame.buffer->CopyFromHost(bytes.data(), bytes.size()));
    }
    std::shared_ptr<FrameRecord> record(new FrameRecord());
    record->stamp = frame.stamp;
    record->buffer = frame.buffer;
    record->width = width;
    record->height = height;
    record->pitch = pitch;
    record->format = format;
    frame.frameRef = record;
    return frame;
}

std::array<float, 3> ExpectedPixel(const std::vector<std::uint8_t>& pixels,
                                   int pitch,
                                   PixelFormat format,
                                   const RoiCrop& crop,
                                   const PreprocessConfig& config,
                                   int dx,
                                   int dy) {
    int sx = crop.x + (dx * crop.width) / config.targetWidth;
    if (sx >= crop.x + crop.width) {
        sx = crop.x + crop.width - 1;
    }
    int sy = crop.y + (dy * crop.height) / config.targetHeight;
    if (sy >= crop.y + crop.height) {
        sy = crop.y + crop.height - 1;
    }
    const int channels = ChannelsForTest(format);
    const std::uint8_t* px =
        pixels.data() + static_cast<std::size_t>(sy) * static_cast<std::size_t>(pitch) +
        static_cast<std::size_t>(sx) * static_cast<std::size_t>(channels);
    const bool implicitBgr =
        (format == PixelFormat::kBGR8 || format == PixelFormat::kBGRA8);
    const bool swapChannels = (config.swapRB != implicitBgr);
    const float c0 = static_cast<float>(swapChannels ? px[2] : px[0]);
    const float c1 = static_cast<float>(px[1]);
    const float c2 = static_cast<float>(swapChannels ? px[0] : px[2]);
    std::array<float, 3> expected;
    expected[0] = (c0 * config.scale - config.mean[0]) / config.std[0];
    expected[1] = (c1 * config.scale - config.mean[1]) / config.std[1];
    expected[2] = (c2 * config.scale - config.mean[2]) / config.std[2];
    return expected;
}

void ExpectPoolStatsEqual(const GpuMemoryPoolStats& expected,
                          const GpuMemoryPoolStats& actual) {
    EXPECT_EQ(expected.hitsTotal, actual.hitsTotal);
    EXPECT_EQ(expected.missesTotal, actual.missesTotal);
    EXPECT_EQ(expected.allocationsTotal, actual.allocationsTotal);
    EXPECT_EQ(expected.recycledTotal, actual.recycledTotal);
    EXPECT_EQ(expected.freedTotal, actual.freedTotal);
    EXPECT_EQ(expected.poisonedBuffersTotal, actual.poisonedBuffersTotal);
    EXPECT_EQ(expected.inUseBuffers, actual.inUseBuffers);
    EXPECT_EQ(expected.cachedBuffers, actual.cachedBuffers);
    EXPECT_EQ(expected.retiringBuffers, actual.retiringBuffers);
    EXPECT_EQ(expected.inUseBytes, actual.inUseBytes);
    EXPECT_EQ(expected.cachedBytes, actual.cachedBytes);
    EXPECT_EQ(expected.retiringBytes, actual.retiringBytes);
    EXPECT_EQ(expected.peakInUseBytes, actual.peakInUseBytes);
}

class GpuRoiPreprocessTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (GpuDevice::GetDeviceCount() == 0) {
            GTEST_SKIP() << "No GPU device available on this host";
        }
        m_stream = GpuStream::Create(0);
        ASSERT_NE(nullptr, m_stream.get());
        m_pool.reset(new GpuMemoryPool(0));
    }

    std::vector<float> ReadOutput(const PreprocessOutput& output) {
        std::vector<float> values(output.tensor.ElementCount(), 0.0f);
        EXPECT_TRUE(output.tensor.buffer != nullptr);
        if (!output.tensor.buffer) {
            return values;
        }
        EXPECT_TRUE(m_stream->Synchronize());
        EXPECT_TRUE(output.tensor.buffer->CopyToHost(
            values.data(), output.tensor.ExpectedBytes(), m_stream.get()));
        EXPECT_TRUE(m_stream->Synchronize());
        return values;
    }

    std::shared_ptr<GpuStream> m_stream;
    std::unique_ptr<GpuMemoryPool> m_pool;
};

TEST_F(GpuRoiPreprocessTest, ZeroRoiReturnsEmptyWithoutTouchingPoolStreamOrFrameEvents) {
    const PreprocessConfig config = MakeConfig(4, 3);
    PreprocessOp op(config);
    std::vector<std::uint8_t> pixels;
    FillPattern(8, 6, 24, PixelFormat::kRGB8, &pixels);
    GpuFrame frame = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kPinnedHost,
                               pixels, 3, 42);
    ASSERT_TRUE(frame.IsValid());
    const std::shared_ptr<GpuEvent> event = GpuEvent::Create(0);
    ASSERT_NE(nullptr, event.get());
    event->SetTestStatusOverride(true, GpuEventStatus::kError);
    frame.readyEvent = event;
    std::vector<GpuFrame> frames;
    frames.push_back(frame);
    const GpuMemoryPoolStats before = m_pool->GetStats();

    const PreprocessOutput output =
        op.RunRoiBatch(frames, std::vector<RoiCrop>(), *m_pool, *m_stream);

    EXPECT_FALSE(output.tensor.IsValid());
    EXPECT_TRUE(output.tensor.shape.empty());
    EXPECT_TRUE(output.transforms.empty());
    ExpectPoolStatsEqual(before, m_pool->GetStats());

    // The errored event would fail a real wait, proving that the zero-ROI path
    // returned without waiting even though a frame was supplied.
    std::vector<RoiCrop> oneCrop;
    oneCrop.push_back(MakeCrop(0, 0, 0, 2, 2));
    EXPECT_THROW(op.RunRoiBatch(frames, oneCrop, *m_pool, *m_stream), std::runtime_error);
}

TEST_F(GpuRoiPreprocessTest, InvalidRectsAndInvalidFramesAreRejectedBeforePoolWork) {
    const PreprocessConfig config = MakeConfig(4, 3);
    PreprocessOp op(config);
    std::vector<std::uint8_t> pixels;
    FillPattern(10, 8, 30, PixelFormat::kRGB8, &pixels);
    GpuFrame frame = MakeFrame(10, 8, 30, PixelFormat::kRGB8, MemoryType::kPinnedHost,
                               pixels, 1, 1);
    ASSERT_TRUE(frame.IsValid());
    std::vector<GpuFrame> frames;
    frames.push_back(frame);

    std::vector<RoiCrop> invalid;
    invalid.push_back(MakeCrop(1, 0, 0, 1, 1));
    invalid.push_back(MakeCrop(std::numeric_limits<std::size_t>::max(), 0, 0, 1, 1));
    invalid.push_back(MakeCrop(0, -1, 0, 1, 1));
    invalid.push_back(MakeCrop(0, 0, -1, 1, 1));
    invalid.push_back(MakeCrop(0, 0, 0, 0, 1));
    invalid.push_back(MakeCrop(0, 0, 0, 1, 0));
    invalid.push_back(MakeCrop(0, 0, 0, -2, 1));
    invalid.push_back(MakeCrop(0, 0, 0, 1, -2));
    invalid.push_back(MakeCrop(0, 10, 0, 1, 1));
    invalid.push_back(MakeCrop(0, 9, 0, 2, 1));
    invalid.push_back(MakeCrop(0, 0, 8, 1, 1));
    invalid.push_back(MakeCrop(0, 0, 7, 1, 2));
    invalid.push_back(MakeCrop(0, std::numeric_limits<int>::max(), 0, 1, 1));
    invalid.push_back(MakeCrop(0, 0, std::numeric_limits<int>::max(), 1, 1));

    for (std::size_t i = 0; i < invalid.size(); ++i) {
        std::vector<RoiCrop> crops;
        crops.push_back(invalid[i]);
        const GpuMemoryPoolStats before = m_pool->GetStats();
        EXPECT_THROW(op.RunRoiBatch(frames, crops, *m_pool, *m_stream), std::runtime_error)
            << "invalid crop case " << i;
        ExpectPoolStatsEqual(before, m_pool->GetStats());
    }

    GpuFrame invalidFrame = frame;
    invalidFrame.width = 0;
    std::vector<GpuFrame> invalidFrames;
    invalidFrames.push_back(invalidFrame);
    std::vector<RoiCrop> validCrop;
    validCrop.push_back(MakeCrop(0, 0, 0, 1, 1));
    const GpuMemoryPoolStats beforeInvalidFrame = m_pool->GetStats();
    EXPECT_THROW(op.RunRoiBatch(invalidFrames, validCrop, *m_pool, *m_stream), std::runtime_error);
    ExpectPoolStatsEqual(beforeInvalidFrame, m_pool->GetStats());
}

TEST_F(GpuRoiPreprocessTest, RoiBatchMatchesReferenceWithSourceTransformsAndStrides) {
    const PreprocessConfig config = MakeConfig(4, 3);
    PreprocessOp op(config);
    std::vector<std::uint8_t> pixels0;
    std::vector<std::uint8_t> pixels1;
    FillPattern(8, 6, 37, PixelFormat::kRGBA8, &pixels0);
    FillPattern(7, 5, 21, PixelFormat::kBGR8, &pixels1);
    GpuFrame frame0 = MakeFrame(8, 6, 37, PixelFormat::kRGBA8, MemoryType::kPinnedHost,
                                pixels0, 3, 42);
    GpuFrame frame1 = MakeFrame(7, 5, 21, PixelFormat::kBGR8, MemoryType::kPinnedHost,
                                pixels1, 9, 77);
    ASSERT_TRUE(frame0.IsValid());
    ASSERT_TRUE(frame1.IsValid());
    std::vector<GpuFrame> frames;
    frames.push_back(frame0);
    frames.push_back(frame1);
    std::vector<RoiCrop> crops;
    crops.push_back(MakeCrop(0, 1, 2, 5, 3));
    crops.push_back(MakeCrop(1, 0, 2, 7, 2));
    crops.push_back(MakeCrop(0, 6, 4, 1, 1));

    const PreprocessOutput output = op.RunRoiBatch(frames, crops, *m_pool, *m_stream);

    ASSERT_TRUE(output.tensor.IsValid());
    std::vector<std::int64_t> expectedShape;
    expectedShape.push_back(3);
    expectedShape.push_back(3);
    expectedShape.push_back(3);
    expectedShape.push_back(4);
    EXPECT_EQ(expectedShape, output.tensor.shape);
    EXPECT_EQ(DataType::kFloat32, output.tensor.dtype);
    EXPECT_EQ("roi_input", output.tensor.name);
    EXPECT_EQ(42u, output.tensor.frameId);
    EXPECT_EQ(3u, output.tensor.streamId);
    EXPECT_EQ(frame0.stamp, output.tensor.stamp);
    EXPECT_EQ(frame0.frameRef.get(), output.tensor.frameRef.get());

    ASSERT_EQ(3u, output.transforms.size());
    EXPECT_EQ(8, output.transforms[0].srcWidth);
    EXPECT_EQ(6, output.transforms[0].srcHeight);
    EXPECT_EQ(4, output.transforms[0].dstWidth);
    EXPECT_EQ(3, output.transforms[0].dstHeight);
    EXPECT_FLOAT_EQ(5.0f / 4.0f, output.transforms[0].scaleX);
    EXPECT_FLOAT_EQ(1.0f, output.transforms[0].scaleY);
    EXPECT_FLOAT_EQ(1.0f, output.transforms[0].offsetX);
    EXPECT_FLOAT_EQ(2.0f, output.transforms[0].offsetY);

    EXPECT_EQ(7, output.transforms[1].srcWidth);
    EXPECT_EQ(5, output.transforms[1].srcHeight);
    EXPECT_FLOAT_EQ(7.0f / 4.0f, output.transforms[1].scaleX);
    EXPECT_FLOAT_EQ(2.0f / 3.0f, output.transforms[1].scaleY);
    EXPECT_FLOAT_EQ(0.0f, output.transforms[1].offsetX);
    EXPECT_FLOAT_EQ(2.0f, output.transforms[1].offsetY);

    EXPECT_EQ(8, output.transforms[2].srcWidth);
    EXPECT_EQ(6, output.transforms[2].srcHeight);
    EXPECT_FLOAT_EQ(1.0f / 4.0f, output.transforms[2].scaleX);
    EXPECT_FLOAT_EQ(1.0f / 3.0f, output.transforms[2].scaleY);
    EXPECT_FLOAT_EQ(6.0f, output.transforms[2].offsetX);
    EXPECT_FLOAT_EQ(4.0f, output.transforms[2].offsetY);

    const std::vector<float> values = ReadOutput(output);
    const std::size_t planeSize =
        static_cast<std::size_t>(config.targetWidth) * static_cast<std::size_t>(config.targetHeight);
    ASSERT_EQ(3u * 3u * planeSize, values.size());
    const std::vector<std::uint8_t>* hostPixels[3] = {&pixels0, &pixels1, &pixels0};
    const PixelFormat formats[3] = {PixelFormat::kRGBA8, PixelFormat::kBGR8, PixelFormat::kRGBA8};
    const int pitches[3] = {37, 21, 37};
    for (std::size_t r = 0; r < crops.size(); ++r) {
        for (int dy = 0; dy < config.targetHeight; ++dy) {
            for (int dx = 0; dx < config.targetWidth; ++dx) {
                const std::array<float, 3> expected =
                    ExpectedPixel(*hostPixels[r], pitches[r], formats[r], crops[r], config, dx, dy);
                const std::size_t spatial =
                    static_cast<std::size_t>(dy) * static_cast<std::size_t>(config.targetWidth) +
                    static_cast<std::size_t>(dx);
                for (std::size_t c = 0; c < 3; ++c) {
                    const std::size_t idx = (r * 3u + c) * planeSize + spatial;
                    EXPECT_NEAR(expected[c], values[idx], 1e-5f)
                        << "roi=" << r << " dx=" << dx << " dy=" << dy << " c=" << c;
                }
            }
        }
    }
}

TEST_F(GpuRoiPreprocessTest, RoiBatchHonorsSwapAndPackedStrideForBothSourceFormats) {
    const PreprocessConfig config = MakeConfig(2, 2, true);
    PreprocessOp op(config);
    std::vector<std::uint8_t> pixelsBgr;
    std::vector<std::uint8_t> pixelsRgb;
    FillPattern(5, 4, 23, PixelFormat::kBGR8, &pixelsBgr);
    FillPattern(6, 3, 21, PixelFormat::kRGB8, &pixelsRgb);
    GpuFrame frameBgr = MakeFrame(5, 4, 23, PixelFormat::kBGR8, MemoryType::kPinnedHost,
                                  pixelsBgr, 1, 100);
    GpuFrame frameRgb = MakeFrame(6, 3, 21, PixelFormat::kRGB8, MemoryType::kPinnedHost,
                                  pixelsRgb, 2, 200);
    ASSERT_TRUE(frameBgr.IsValid());
    ASSERT_TRUE(frameRgb.IsValid());
    std::vector<GpuFrame> frames;
    frames.push_back(frameBgr);
    frames.push_back(frameRgb);
    std::vector<RoiCrop> crops;
    crops.push_back(MakeCrop(0, 2, 1, 3, 2));
    crops.push_back(MakeCrop(1, 1, 0, 4, 3));

    const PreprocessOutput output = op.RunRoiBatch(frames, crops, *m_pool, *m_stream);
    ASSERT_TRUE(output.tensor.IsValid());
    const std::vector<float> values = ReadOutput(output);
    const std::size_t planeSize = 4;
    ASSERT_EQ(2u * 3u * planeSize, values.size());
    const std::vector<std::uint8_t>* hostPixels[2] = {&pixelsBgr, &pixelsRgb};
    const PixelFormat formats[2] = {PixelFormat::kBGR8, PixelFormat::kRGB8};
    const int pitches[2] = {23, 21};
    for (std::size_t r = 0; r < crops.size(); ++r) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                const std::array<float, 3> expected =
                    ExpectedPixel(*hostPixels[r], pitches[r], formats[r], crops[r], config, dx, dy);
                const std::size_t spatial = static_cast<std::size_t>(dy) * 2u + static_cast<std::size_t>(dx);
                for (std::size_t c = 0; c < 3; ++c) {
                    EXPECT_NEAR(expected[c], values[(r * 3u + c) * planeSize + spatial], 1e-5f);
                }
            }
        }
    }
}

TEST_F(GpuRoiPreprocessTest, FullFrameRoiMatchesLegacySingleAndBatchDirectPaths) {
    const PreprocessConfig config = MakeConfig(3, 2, true);
    PreprocessOp op(config);
    std::vector<std::uint8_t> pixels;
    FillPattern(5, 4, 19, PixelFormat::kBGR8, &pixels);
    GpuFrame frame = MakeFrame(5, 4, 19, PixelFormat::kBGR8, MemoryType::kPinnedHost,
                               pixels, 6, 300);
    ASSERT_TRUE(frame.IsValid());
    std::vector<GpuFrame> frames;
    frames.push_back(frame);
    std::vector<RoiCrop> crops;
    crops.push_back(MakeCrop(0, 0, 0, 5, 4));

    const PreprocessOutput single = op.RunSingle(frame, *m_pool, *m_stream);
    const PreprocessOutput batch = op.RunBatchDirect(frames, *m_pool, *m_stream);
    const PreprocessOutput roi = op.RunRoiBatch(frames, crops, *m_pool, *m_stream);
    ASSERT_TRUE(single.tensor.IsValid());
    ASSERT_TRUE(batch.tensor.IsValid());
    ASSERT_TRUE(roi.tensor.IsValid());
    EXPECT_EQ(single.tensor.shape, batch.tensor.shape);
    EXPECT_EQ(single.tensor.shape, roi.tensor.shape);
    ASSERT_EQ(1u, single.transforms.size());
    ASSERT_EQ(1u, batch.transforms.size());
    ASSERT_EQ(1u, roi.transforms.size());
    EXPECT_FLOAT_EQ(0.0f, single.transforms[0].offsetX);
    EXPECT_FLOAT_EQ(0.0f, single.transforms[0].offsetY);
    EXPECT_FLOAT_EQ(0.0f, batch.transforms[0].offsetX);
    EXPECT_FLOAT_EQ(0.0f, batch.transforms[0].offsetY);
    EXPECT_FLOAT_EQ(0.0f, roi.transforms[0].offsetX);
    EXPECT_FLOAT_EQ(0.0f, roi.transforms[0].offsetY);
    EXPECT_FLOAT_EQ(batch.transforms[0].scaleX, roi.transforms[0].scaleX);
    EXPECT_FLOAT_EQ(batch.transforms[0].scaleY, roi.transforms[0].scaleY);

    const std::vector<float> singleValues = ReadOutput(single);
    const std::vector<float> batchValues = ReadOutput(batch);
    const std::vector<float> roiValues = ReadOutput(roi);
    ASSERT_EQ(singleValues.size(), batchValues.size());
    ASSERT_EQ(singleValues.size(), roiValues.size());
    for (std::size_t i = 0; i < singleValues.size(); ++i) {
        EXPECT_FLOAT_EQ(singleValues[i], batchValues[i]);
        EXPECT_FLOAT_EQ(singleValues[i], roiValues[i]);
    }

    const std::vector<GpuFrame> empty;
    EXPECT_THROW(op.RunBatchDirect(empty, *m_pool, *m_stream), std::runtime_error);
}

TEST_F(GpuRoiPreprocessTest, DeviceRoiPathMatchesReferenceAndFullFrameLegacyPath) {
#if !NF_GPU_HAS_CUDA
    GTEST_SKIP() << "ROI kernel test requires a CUDA build";
#else
    const PreprocessConfig config = MakeConfig(3, 2, true);
    PreprocessOp op(config);
    std::vector<std::uint8_t> pixels0;
    std::vector<std::uint8_t> pixels1;
    FillPattern(9, 7, 41, PixelFormat::kRGBA8, &pixels0);
    FillPattern(8, 5, 26, PixelFormat::kBGR8, &pixels1);
    GpuFrame frame0 = MakeFrame(9, 7, 41, PixelFormat::kRGBA8, MemoryType::kDevice,
                                pixels0, 4, 500);
    GpuFrame frame1 = MakeFrame(8, 5, 26, PixelFormat::kBGR8, MemoryType::kDevice,
                                pixels1, 8, 600);
    ASSERT_TRUE(frame0.IsValid());
    ASSERT_TRUE(frame1.IsValid());
    std::vector<GpuFrame> frames;
    frames.push_back(frame0);
    frames.push_back(frame1);
    std::vector<RoiCrop> crops;
    crops.push_back(MakeCrop(0, 2, 1, 5, 3));
    crops.push_back(MakeCrop(1, 0, 3, 4, 2));
    crops.push_back(MakeCrop(0, 6, 5, 3, 2));

    const PreprocessOutput output = op.RunRoiBatch(frames, crops, *m_pool, *m_stream);
    ASSERT_TRUE(output.tensor.IsValid());
    const std::vector<float> values = ReadOutput(output);
    const std::size_t planeSize =
        static_cast<std::size_t>(config.targetWidth) * static_cast<std::size_t>(config.targetHeight);
    ASSERT_EQ(3u * 3u * planeSize, values.size());
    const std::vector<std::uint8_t>* hostPixels[3] = {&pixels0, &pixels1, &pixels0};
    const PixelFormat formats[3] = {PixelFormat::kRGBA8, PixelFormat::kBGR8, PixelFormat::kRGBA8};
    const int pitches[3] = {41, 26, 41};
    for (std::size_t r = 0; r < crops.size(); ++r) {
        for (int dy = 0; dy < config.targetHeight; ++dy) {
            for (int dx = 0; dx < config.targetWidth; ++dx) {
                const std::array<float, 3> expected =
                    ExpectedPixel(*hostPixels[r], pitches[r], formats[r], crops[r], config, dx, dy);
                const std::size_t spatial =
                    static_cast<std::size_t>(dy) * static_cast<std::size_t>(config.targetWidth) +
                    static_cast<std::size_t>(dx);
                for (std::size_t c = 0; c < 3; ++c) {
                    EXPECT_NEAR(expected[c], values[(r * 3u + c) * planeSize + spatial], 1e-5f);
                }
            }
        }
    }

    std::vector<std::uint8_t> fullPixels;
    FillPattern(7, 4, 23, PixelFormat::kBGR8, &fullPixels);
    GpuFrame fullFrame = MakeFrame(7, 4, 23, PixelFormat::kBGR8, MemoryType::kDevice,
                                   fullPixels, 12, 700);
    ASSERT_TRUE(fullFrame.IsValid());
    std::vector<GpuFrame> fullFrames;
    fullFrames.push_back(fullFrame);
    std::vector<RoiCrop> fullCrops;
    fullCrops.push_back(MakeCrop(0, 0, 0, 7, 4));
    const PreprocessOutput legacy = op.RunBatchDirect(fullFrames, *m_pool, *m_stream);
    const PreprocessOutput fullRoi = op.RunRoiBatch(fullFrames, fullCrops, *m_pool, *m_stream);
    ASSERT_TRUE(legacy.tensor.IsValid());
    ASSERT_TRUE(fullRoi.tensor.IsValid());
    const std::vector<float> legacyValues = ReadOutput(legacy);
    const std::vector<float> fullRoiValues = ReadOutput(fullRoi);
    ASSERT_EQ(legacyValues.size(), fullRoiValues.size());
    for (std::size_t i = 0; i < legacyValues.size(); ++i) {
        EXPECT_FLOAT_EQ(legacyValues[i], fullRoiValues[i]);
    }
    ASSERT_EQ(1u, legacy.transforms.size());
    ASSERT_EQ(1u, fullRoi.transforms.size());
    EXPECT_FLOAT_EQ(0.0f, legacy.transforms[0].offsetX);
    EXPECT_FLOAT_EQ(0.0f, legacy.transforms[0].offsetY);
    EXPECT_FLOAT_EQ(legacy.transforms[0].scaleX, fullRoi.transforms[0].scaleX);
    EXPECT_FLOAT_EQ(legacy.transforms[0].scaleY, fullRoi.transforms[0].scaleY);
#endif
}

} // namespace
} // namespace gpu
} // namespace nexusflow

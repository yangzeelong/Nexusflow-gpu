#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuMemoryPool.hpp"
#include "core/GpuStream.hpp"
#include "ops/IPreprocessor.hpp"
#include "ops/PreprocessorFactory.hpp"
#include "ops/ResizeNormPreprocessor.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/common/Any.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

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

Config MakeResizeNormConfig(int width, int height, bool swapRB = false) {
    Config cfg;
    cfg.Add("targetWidth", width);
    cfg.Add("targetHeight", height);
    cfg.Add("swapRB", swapRB);
    cfg.Add("scale", 1.0f);
    cfg.Add("mean", std::vector<float>{0.5f, 1.0f, 2.0f});
    cfg.Add("std", std::vector<float>{1.0f, 2.0f, 4.0f});
    cfg.Add("outputName", std::string("roi_input"));
    return cfg;
}

CropRect MakeCrop(std::size_t frameIndex, int x, int y, int width, int height) {
    CropRect roi;
    roi.frameIndex = frameIndex;
    roi.x = x;
    roi.y = y;
    roi.width = width;
    roi.height = height;
    return roi;
}

void FillPattern(int width, int height, int pitch, PixelFormat format, std::vector<std::uint8_t>* bytes) {
    const int channels = ChannelsForTest(format);
    bytes->assign(static_cast<std::size_t>(pitch) * static_cast<std::size_t>(height), 0xA5u);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::uint8_t r = static_cast<std::uint8_t>((x * 37 + y * 11 + 13) % 251);
            const std::uint8_t g = static_cast<std::uint8_t>((x * 17 + y * 31 + 5) % 241);
            const std::uint8_t b = static_cast<std::uint8_t>((x * 7 + y * 13 + 7) % 239);
            const std::uint8_t a = static_cast<std::uint8_t>((x * 23 + y * 7 + 31) % 256);
            const std::size_t offset = static_cast<std::size_t>(y) * static_cast<std::size_t>(pitch) +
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
                                   int roiX,
                                   int roiY,
                                   int roiW,
                                   int roiH,
                                   const ResizeNormConfig& config,
                                   int dx,
                                   int dy) {
    int sx = roiX + (dx * roiW) / config.targetWidth;
    if (sx >= roiX + roiW) {
        sx = roiX + roiW - 1;
    }
    int sy = roiY + (dy * roiH) / config.targetHeight;
    if (sy >= roiY + roiH) {
        sy = roiY + roiH - 1;
    }
    const int channels = ChannelsForTest(format);
    const std::uint8_t* px = pixels.data() + static_cast<std::size_t>(sy) * static_cast<std::size_t>(pitch) +
                             static_cast<std::size_t>(sx) * static_cast<std::size_t>(channels);
    const bool implicitBgr = (format == PixelFormat::kBGR8 || format == PixelFormat::kBGRA8);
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

void ExpectPoolStatsEqual(const GpuMemoryPoolStats& expected, const GpuMemoryPoolStats& actual) {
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

/// Custom plugin testing multi-input non-FP32 DescribeSampleOutput and ProcessSampleAsync(const CropRect*).
class MultiInputCustomPreprocessor : public IPreprocessor {
public:
    std::string Name() const override { return "custom_multi_input"; }

    ErrorCode Configure(const Config& /*config*/, std::string* /*error*/) override { return ErrorCode::SUCCESS; }

protected:
    std::vector<SampleTensorDesc> DescribeSampleOutput() const override {
        SampleTensorDesc imageDesc;
        imageDesc.name = "image_u8";
        imageDesc.dtype = DataType::kUInt8;
        imageDesc.sampleShape = {2, 2};

        SampleTensorDesc metaDesc;
        metaDesc.name = "meta_i32";
        metaDesc.dtype = DataType::kInt32;
        metaDesc.sampleShape = {3};

        std::vector<SampleTensorDesc> descs;
        descs.push_back(imageDesc);
        descs.push_back(metaDesc);
        return descs;
    }

    ErrorCode ProcessSampleAsync(const GpuFrame& frame,
                                 const CropRect* roi,
                                 std::size_t sampleIndex,
                                 std::vector<GpuTensor>& batchOutputs,
                                 CoordTransform& outTransform,
                                 GpuStream& stream,
                                 std::string* error) const override {
        if (batchOutputs.size() != 2u) {
            if (error != nullptr) {
                *error = "expected 2 output tensors";
            }
            return ErrorCode::FAILURE;
        }
        const std::uint8_t imgVals[4] = {
            static_cast<std::uint8_t>(sampleIndex + 10u),
            static_cast<std::uint8_t>(frame.width),
            static_cast<std::uint8_t>(frame.height),
            static_cast<std::uint8_t>(roi != nullptr ? 1u : 0u),
        };
        const std::int32_t metaVals[3] = {
            roi != nullptr ? roi->x : -1,
            roi != nullptr ? roi->y : -1,
            static_cast<std::int32_t>(sampleIndex),
        };

        std::vector<std::uint8_t> imgFull(batchOutputs[0].ExpectedBytes(), 0u);
        std::vector<std::int32_t> metaFull(batchOutputs[1].ElementCount(), 0);
        if (!batchOutputs[0].buffer->CopyToHost(imgFull.data(), imgFull.size(), &stream) ||
            !batchOutputs[1].buffer->CopyToHost(metaFull.data(), batchOutputs[1].ExpectedBytes(), &stream) ||
            !stream.Synchronize()) {
            return ErrorCode::FAILURE;
        }
        std::memcpy(imgFull.data() + sampleIndex * 4u, imgVals, sizeof(imgVals));
        std::memcpy(metaFull.data() + sampleIndex * 3u, metaVals, sizeof(metaVals));
        if (!batchOutputs[0].buffer->CopyFromHost(imgFull.data(), imgFull.size(), &stream) ||
            !batchOutputs[1].buffer->CopyFromHost(metaFull.data(), batchOutputs[1].ExpectedBytes(), &stream) ||
            !stream.Synchronize()) {
            return ErrorCode::FAILURE;
        }

        outTransform.srcWidth = frame.width;
        outTransform.srcHeight = frame.height;
        outTransform.dstWidth = 2;
        outTransform.dstHeight = 2;
        outTransform.offsetX = roi != nullptr ? static_cast<float>(roi->x) : 0.0f;
        outTransform.offsetY = roi != nullptr ? static_cast<float>(roi->y) : 0.0f;
        return ErrorCode::SUCCESS;
    }
};

class GpuPreprocessorTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (GpuDevice::GetDeviceCount() == 0) {
            GTEST_SKIP() << "No GPU device available on this host";
        }
        m_stream = GpuStream::Create(0);
        ASSERT_NE(nullptr, m_stream.get());
        m_pool.reset(new GpuMemoryPool(0));
    }

    std::vector<float> ReadFloatTensor(const GpuTensor& tensor) {
        std::vector<float> values(tensor.ElementCount(), 0.0f);
        EXPECT_TRUE(tensor.buffer != nullptr);
        if (!tensor.buffer) {
            return values;
        }
        EXPECT_TRUE(m_stream->Synchronize());
        EXPECT_TRUE(tensor.buffer->CopyToHost(values.data(), tensor.ExpectedBytes(), m_stream.get()));
        EXPECT_TRUE(m_stream->Synchronize());
        return values;
    }

    std::shared_ptr<GpuStream> m_stream;
    std::unique_ptr<GpuMemoryPool> m_pool;
};

TEST(GpuPreprocessorFactoryTest, SelfRegistersBuiltinAndSupportsCustomPlugin) {
    // Do NOT call RegisterBuiltinGpuModules(); factory must self-register "resize_norm".
    PreprocessorFactory& factory = PreprocessorFactory::GetInstance();
    EXPECT_TRUE(factory.HasPreprocessor("resize_norm"));
    const std::vector<std::string> names = factory.ListPreprocessors();
    EXPECT_NE(names.end(), std::find(names.begin(), names.end(), "resize_norm"));

    std::unique_ptr<IPreprocessor> builtin = factory.Create("resize_norm");
    ASSERT_NE(nullptr, builtin.get());
    EXPECT_EQ("resize_norm", builtin->Name());
    EXPECT_EQ(nullptr, factory.Create("does_not_exist").get());

    const std::string customName = "test_custom_multi_input_pre";
    factory.Register(customName, []() { return std::unique_ptr<IPreprocessor>(new MultiInputCustomPreprocessor()); });
    EXPECT_TRUE(factory.HasPreprocessor(customName));
    std::unique_ptr<IPreprocessor> custom = factory.Create(customName);
    ASSERT_NE(nullptr, custom.get());
    EXPECT_EQ("custom_multi_input", custom->Name());
    EXPECT_TRUE(factory.Unregister(customName));
    EXPECT_FALSE(factory.HasPreprocessor(customName));
}

TEST(GpuPreprocessorConfigTest, ResizeNormValidatesConfigAndWidensNumericsWithoutClobbering) {
    ResizeNormPreprocessor pre;
    std::string error;

    // Numeric widening via ConfigReader: int64_t width/height, double scale, Any list with ints/doubles.
    Config validCfg;
    validCfg.Add("targetWidth", static_cast<std::int64_t>(320));
    validCfg.Add("targetHeight", static_cast<std::int64_t>(240));
    validCfg.Add("swapRB", true);
    validCfg.Add("scale", static_cast<double>(0.5));
    std::vector<Any> meanAny;
    meanAny.push_back(Any(0));
    meanAny.push_back(Any(1.5));
    meanAny.push_back(Any(2.0f));
    validCfg.Add("mean", meanAny);
    std::vector<Any> stdAny;
    stdAny.push_back(Any(2));
    stdAny.push_back(Any(4.0));
    stdAny.push_back(Any(8.0f));
    validCfg.Add("std", stdAny);
    validCfg.Add("outputName", std::string("images"));

    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(validCfg, &error)) << error;
    EXPECT_EQ(320, pre.GetConfig().targetWidth);
    EXPECT_EQ(240, pre.GetConfig().targetHeight);
    EXPECT_TRUE(pre.GetConfig().swapRB);
    EXPECT_FLOAT_EQ(0.5f, pre.GetConfig().scale);
    EXPECT_FLOAT_EQ(0.0f, pre.GetConfig().mean[0]);
    EXPECT_FLOAT_EQ(1.5f, pre.GetConfig().mean[1]);
    EXPECT_FLOAT_EQ(2.0f, pre.GetConfig().mean[2]);
    EXPECT_FLOAT_EQ(2.0f, pre.GetConfig().std[0]);
    EXPECT_FLOAT_EQ(4.0f, pre.GetConfig().std[1]);
    EXPECT_FLOAT_EQ(8.0f, pre.GetConfig().std[2]);
    EXPECT_EQ("images", pre.GetConfig().outputName);

    // Invalid configs must fail and leave previous valid config intact.
    std::vector<Config> invalidConfigs;
    {
        Config c;
        c.Add("targetWidth", 0);
        invalidConfigs.push_back(c);
    }
    {
        Config c;
        c.Add("targetHeight", -16);
        invalidConfigs.push_back(c);
    }
    {
        Config c;
        c.Add("std", std::vector<float>{1.0f, 0.0f, 1.0f});
        invalidConfigs.push_back(c);
    }
    {
        Config c;
        c.Add("std", std::vector<float>{1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f});
        invalidConfigs.push_back(c);
    }
    {
        Config c;
        c.Add("mean", std::vector<float>{0.0f, 0.0f});
        invalidConfigs.push_back(c);
    }
    {
        Config c;
        c.Add("scale", std::numeric_limits<float>::quiet_NaN());
        invalidConfigs.push_back(c);
    }
    {
        Config c;
        c.Add("outputName", std::string(""));
        invalidConfigs.push_back(c);
    }
    {
        Config c;
        c.Add("targetWidth", std::string("not_an_int"));
        invalidConfigs.push_back(c);
    }

    for (std::size_t i = 0; i < invalidConfigs.size(); ++i) {
        error.clear();
        EXPECT_EQ(ErrorCode::FAILURE, pre.Configure(invalidConfigs[i], &error)) << "case " << i;
        EXPECT_FALSE(error.empty()) << "case " << i;
        EXPECT_EQ(320, pre.GetConfig().targetWidth);
        EXPECT_EQ(240, pre.GetConfig().targetHeight);
        EXPECT_EQ("images", pre.GetConfig().outputName);
    }
}

TEST_F(GpuPreprocessorTest, CustomPluginMultiInputNonFp32FullFrameAndCrop) {
    MultiInputCustomPreprocessor custom;
    std::vector<std::uint8_t> pixels0;
    std::vector<std::uint8_t> pixels1;
    FillPattern(8, 6, 24, PixelFormat::kRGB8, &pixels0);
    FillPattern(10, 8, 30, PixelFormat::kBGR8, &pixels1);
    GpuFrame frame0 = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kDevice, pixels0, 1, 10);
    GpuFrame frame1 = MakeFrame(10, 8, 30, PixelFormat::kBGR8, MemoryType::kDevice, pixels1, 2, 20);
    frame0.readyEvent.reset();  // explicit nullptr readyEvent must be skipped silently
    frame1.readyEvent.reset();

    // Full-frame mode (useCrops == false)
    PreprocessInput fullInput;
    fullInput.frames.push_back(frame0);
    fullInput.frames.push_back(frame1);
    fullInput.useCrops = false;

    const PreprocessBatchOutput fullOut = custom.ProcessBatchAsync(fullInput, *m_pool, *m_stream);
    ASSERT_EQ(2u, fullOut.tensors.size());
    ASSERT_EQ(2u, fullOut.transforms.size());
    EXPECT_EQ("image_u8", fullOut.tensors[0].name);
    EXPECT_EQ(DataType::kUInt8, fullOut.tensors[0].dtype);
    EXPECT_EQ((std::vector<std::int64_t>{2, 2, 2}), fullOut.tensors[0].shape);
    EXPECT_EQ("meta_i32", fullOut.tensors[1].name);
    EXPECT_EQ(DataType::kInt32, fullOut.tensors[1].dtype);
    EXPECT_EQ((std::vector<std::int64_t>{2, 3}), fullOut.tensors[1].shape);

    std::vector<std::uint8_t> u8Host(fullOut.tensors[0].ExpectedBytes(), 0u);
    std::vector<std::int32_t> i32Host(fullOut.tensors[1].ElementCount(), 0);
    ASSERT_TRUE(fullOut.tensors[0].buffer->CopyToHost(u8Host.data(), u8Host.size(), m_stream.get()));
    ASSERT_TRUE(
        fullOut.tensors[1].buffer->CopyToHost(i32Host.data(), fullOut.tensors[1].ExpectedBytes(), m_stream.get()));
    ASSERT_TRUE(m_stream->Synchronize());
    EXPECT_EQ(10u, u8Host[0]);
    EXPECT_EQ(8u, u8Host[1]);
    EXPECT_EQ(6u, u8Host[2]);
    EXPECT_EQ(0u, u8Host[3]);  // roi == nullptr
    EXPECT_EQ(-1, i32Host[0]);
    EXPECT_EQ(1, i32Host[5]);

    // ROI mode (useCrops == true)
    PreprocessInput roiInput;
    roiInput.frames = fullInput.frames;
    roiInput.useCrops = true;
    roiInput.crops.push_back(MakeCrop(1, 3, 2, 4, 4));
    roiInput.crops.push_back(MakeCrop(0, 1, 1, 2, 2));

    const PreprocessBatchOutput roiOut = custom.ProcessBatchAsync(roiInput, *m_pool, *m_stream);
    ASSERT_EQ(2u, roiOut.tensors.size());
    ASSERT_EQ(2u, roiOut.transforms.size());
    ASSERT_TRUE(roiOut.tensors[0].buffer->CopyToHost(u8Host.data(), u8Host.size(), m_stream.get()));
    ASSERT_TRUE(
        roiOut.tensors[1].buffer->CopyToHost(i32Host.data(), roiOut.tensors[1].ExpectedBytes(), m_stream.get()));
    ASSERT_TRUE(m_stream->Synchronize());
    EXPECT_EQ(1u, u8Host[3]);  // roi != nullptr
    EXPECT_EQ(3, i32Host[0]);
    EXPECT_EQ(2, i32Host[1]);
    EXPECT_EQ(1, i32Host[3]);
    EXPECT_EQ(1, i32Host[4]);
    EXPECT_FLOAT_EQ(3.0f, roiOut.transforms[0].offsetX);
    EXPECT_FLOAT_EQ(2.0f, roiOut.transforms[0].offsetY);
}

TEST_F(GpuPreprocessorTest, ZeroCropAndEmptyFullFrameReturnEmptyWithoutTouchingPoolOrEvents) {
    ResizeNormPreprocessor pre;
    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(MakeResizeNormConfig(4, 3)));

    std::vector<std::uint8_t> pixels;
    FillPattern(8, 6, 24, PixelFormat::kRGB8, &pixels);
    GpuFrame frame = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kPinnedHost, pixels, 3, 42);
    const std::shared_ptr<GpuEvent> badEvent = GpuEvent::Create(0);
    ASSERT_NE(nullptr, badEvent.get());
    badEvent->SetTestStatusOverride(true, GpuEventStatus::kError);
    frame.readyEvent = badEvent;

    const GpuMemoryPoolStats before = m_pool->GetStats();

    // 1. useCrops == true && rois.empty() must NOT touch pool, stream, or frame events.
    PreprocessInput zeroRoi;
    zeroRoi.frames.push_back(frame);
    zeroRoi.useCrops = true;
    const PreprocessBatchOutput zeroRoiOut = pre.ProcessBatchAsync(zeroRoi, *m_pool, *m_stream);
    EXPECT_TRUE(zeroRoiOut.tensors.empty());
    EXPECT_TRUE(zeroRoiOut.transforms.empty());
    ExpectPoolStatsEqual(before, m_pool->GetStats());

    // 2. useCrops == false && frames.empty() must NOT touch pool or stream.
    PreprocessInput emptyFull;
    emptyFull.useCrops = false;
    const PreprocessBatchOutput emptyFullOut = pre.ProcessBatchAsync(emptyFull, *m_pool, *m_stream);
    EXPECT_TRUE(emptyFullOut.tensors.empty());
    EXPECT_TRUE(emptyFullOut.transforms.empty());
    ExpectPoolStatsEqual(before, m_pool->GetStats());

    // Confirm the errored event actually fails when a real ROI is submitted.
    zeroRoi.crops.push_back(MakeCrop(0, 0, 0, 2, 2));
    EXPECT_THROW(pre.ProcessBatchAsync(zeroRoi, *m_pool, *m_stream), std::runtime_error);
}

TEST_F(GpuPreprocessorTest, NullAndDuplicateReadyEventsHandledCleanly) {
    ResizeNormPreprocessor pre;
    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(MakeResizeNormConfig(4, 3)));

    std::vector<std::uint8_t> pixels;
    FillPattern(8, 6, 24, PixelFormat::kRGB8, &pixels);
    GpuFrame frame0 = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kDevice, pixels, 1, 1);
    GpuFrame frame1 = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kDevice, pixels, 2, 2);
    GpuFrame frame2 = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kDevice, pixels, 3, 3);

    const std::shared_ptr<GpuEvent> sharedEvent = GpuEvent::Create(0);
    ASSERT_NE(nullptr, sharedEvent.get());
    ASSERT_TRUE(sharedEvent->Record(*m_stream));

    frame0.readyEvent.reset();        // nullptr event
    frame1.readyEvent = sharedEvent;  // first occurrence
    frame2.readyEvent = sharedEvent;  // duplicate event pointer

    PreprocessInput input;
    input.frames.push_back(frame0);
    input.frames.push_back(frame1);
    input.frames.push_back(frame2);
    input.useCrops = false;

    const PreprocessBatchOutput output = pre.ProcessBatchAsync(input, *m_pool, *m_stream);
    ASSERT_EQ(1u, output.tensors.size());
    EXPECT_EQ((std::vector<std::int64_t>{3, 3, 3, 4}), output.tensors[0].shape);
    ASSERT_EQ(3u, output.transforms.size());
}

TEST_F(GpuPreprocessorTest, InvalidCropsAndFramesRejectedBeforePoolAllocation) {
    ResizeNormPreprocessor pre;
    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(MakeResizeNormConfig(4, 3)));

    std::vector<std::uint8_t> pixels;
    FillPattern(10, 8, 30, PixelFormat::kRGB8, &pixels);
    GpuFrame frame = MakeFrame(10, 8, 30, PixelFormat::kRGB8, MemoryType::kPinnedHost, pixels, 1, 1);

    std::vector<CropRect> badRois;
    badRois.push_back(MakeCrop(1, 0, 0, 1, 1));
    badRois.push_back(MakeCrop(0, -1, 0, 1, 1));
    badRois.push_back(MakeCrop(0, 0, 0, 0, 1));
    badRois.push_back(MakeCrop(0, 9, 0, 2, 1));
    badRois.push_back(MakeCrop(0, 0, 7, 1, 2));
    badRois.push_back(MakeCrop(0, std::numeric_limits<int>::max(), 0, 1, 1));

    for (std::size_t i = 0; i < badRois.size(); ++i) {
        PreprocessInput input;
        input.frames.push_back(frame);
        input.useCrops = true;
        input.crops.push_back(badRois[i]);
        const GpuMemoryPoolStats before = m_pool->GetStats();
        EXPECT_THROW(pre.ProcessBatchAsync(input, *m_pool, *m_stream), std::runtime_error) << "bad ROI " << i;
        ExpectPoolStatsEqual(before, m_pool->GetStats());
    }

    GpuFrame badFormat = frame;
    badFormat.format = PixelFormat::kNV12;
    PreprocessInput badFormatInput;
    badFormatInput.frames.push_back(badFormat);
    badFormatInput.useCrops = false;
    const GpuMemoryPoolStats beforeFormat = m_pool->GetStats();
    EXPECT_THROW(pre.ProcessBatchAsync(badFormatInput, *m_pool, *m_stream), std::runtime_error);
    ExpectPoolStatsEqual(beforeFormat, m_pool->GetStats());
}

TEST_F(GpuPreprocessorTest, HostFallbackNumericalParityAllFormatsAndCrops) {
    ResizeNormPreprocessor pre;
    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(MakeResizeNormConfig(4, 3, true)));
    const ResizeNormConfig& cfg = pre.GetConfig();

    const PixelFormat formats[4] = {PixelFormat::kRGB8, PixelFormat::kBGR8, PixelFormat::kRGBA8, PixelFormat::kBGRA8};
    const int widths[4] = {8, 7, 9, 6};
    const int heights[4] = {6, 5, 7, 5};
    const int pitches[4] = {29, 21, 41, 28};

    std::vector<std::vector<std::uint8_t>> hostPixels(4);
    PreprocessInput fullInput;
    fullInput.useCrops = false;
    for (int i = 0; i < 4; ++i) {
        FillPattern(widths[i], heights[i], pitches[i], formats[i], &hostPixels[i]);
        fullInput.frames.push_back(
            MakeFrame(widths[i], heights[i], pitches[i], formats[i], MemoryType::kPinnedHost, hostPixels[i], i + 1, i));
    }

    const PreprocessBatchOutput fullOut = pre.ProcessBatchAsync(fullInput, *m_pool, *m_stream);
    ASSERT_EQ(1u, fullOut.tensors.size());
    EXPECT_EQ((std::vector<std::int64_t>{4, 3, 3, 4}), fullOut.tensors[0].shape);
    EXPECT_EQ("roi_input", fullOut.tensors[0].name);
    ASSERT_EQ(4u, fullOut.transforms.size());

    const std::vector<float> fullVals = ReadFloatTensor(fullOut.tensors[0]);
    const std::size_t planeSize = static_cast<std::size_t>(cfg.targetWidth * cfg.targetHeight);
    for (int f = 0; f < 4; ++f) {
        EXPECT_FLOAT_EQ(static_cast<float>(widths[f]) / static_cast<float>(cfg.targetWidth),
                        fullOut.transforms[f].scaleX);
        EXPECT_FLOAT_EQ(static_cast<float>(heights[f]) / static_cast<float>(cfg.targetHeight),
                        fullOut.transforms[f].scaleY);
        EXPECT_FLOAT_EQ(0.0f, fullOut.transforms[f].offsetX);
        EXPECT_FLOAT_EQ(0.0f, fullOut.transforms[f].offsetY);
        for (int dy = 0; dy < cfg.targetHeight; ++dy) {
            for (int dx = 0; dx < cfg.targetWidth; ++dx) {
                const std::array<float, 3> exp =
                    ExpectedPixel(hostPixels[f], pitches[f], formats[f], 0, 0, widths[f], heights[f], cfg, dx, dy);
                const std::size_t spatial = static_cast<std::size_t>(dy * cfg.targetWidth + dx);
                for (std::size_t c = 0; c < 3u; ++c) {
                    EXPECT_NEAR(exp[c], fullVals[(static_cast<std::size_t>(f) * 3u + c) * planeSize + spatial], 1e-5f);
                }
            }
        }
    }

    // ROI batch over the same host-resident frames.
    PreprocessInput roiInput;
    roiInput.frames = fullInput.frames;
    roiInput.useCrops = true;
    roiInput.crops.push_back(MakeCrop(0, 1, 2, 5, 3));
    roiInput.crops.push_back(MakeCrop(2, 2, 1, 6, 4));
    roiInput.crops.push_back(MakeCrop(0, 6, 4, 2, 2));

    const PreprocessBatchOutput roiOut = pre.ProcessBatchAsync(roiInput, *m_pool, *m_stream);
    ASSERT_EQ(1u, roiOut.tensors.size());
    EXPECT_EQ((std::vector<std::int64_t>{3, 3, 3, 4}), roiOut.tensors[0].shape);
    ASSERT_EQ(3u, roiOut.transforms.size());
    EXPECT_FLOAT_EQ(5.0f / 4.0f, roiOut.transforms[0].scaleX);
    EXPECT_FLOAT_EQ(1.0f, roiOut.transforms[0].scaleY);
    EXPECT_FLOAT_EQ(1.0f, roiOut.transforms[0].offsetX);
    EXPECT_FLOAT_EQ(2.0f, roiOut.transforms[0].offsetY);

    const std::vector<float> roiVals = ReadFloatTensor(roiOut.tensors[0]);
    for (std::size_t r = 0; r < roiInput.crops.size(); ++r) {
        const CropRect& roi = roiInput.crops[r];
        const std::size_t f = roi.frameIndex;
        for (int dy = 0; dy < cfg.targetHeight; ++dy) {
            for (int dx = 0; dx < cfg.targetWidth; ++dx) {
                const std::array<float, 3> exp = ExpectedPixel(
                    hostPixels[f], pitches[f], formats[f], roi.x, roi.y, roi.width, roi.height, cfg, dx, dy);
                const std::size_t spatial = static_cast<std::size_t>(dy * cfg.targetWidth + dx);
                for (std::size_t c = 0; c < 3u; ++c) {
                    EXPECT_NEAR(exp[c], roiVals[(r * 3u + c) * planeSize + spatial], 1e-5f);
                }
            }
        }
    }
}

TEST_F(GpuPreprocessorTest, CudaDevicePathNumericalParityFullFrameAndCrop) {
#if !NF_GPU_HAS_CUDA
    GTEST_SKIP() << "CUDA device preprocess test requires NF_GPU_HAS_CUDA=1";
#else
    ResizeNormPreprocessor pre;
    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(MakeResizeNormConfig(5, 4, true)));
    const ResizeNormConfig& cfg = pre.GetConfig();

    std::vector<std::uint8_t> pixels0;
    std::vector<std::uint8_t> pixels1;
    FillPattern(9, 7, 41, PixelFormat::kRGBA8, &pixels0);
    FillPattern(8, 5, 26, PixelFormat::kBGR8, &pixels1);
    GpuFrame frame0 = MakeFrame(9, 7, 41, PixelFormat::kRGBA8, MemoryType::kDevice, pixels0, 4, 500);
    GpuFrame frame1 = MakeFrame(8, 5, 26, PixelFormat::kBGR8, MemoryType::kDevice, pixels1, 8, 600);

    // Full-frame CUDA path
    PreprocessInput fullInput;
    fullInput.frames.push_back(frame0);
    fullInput.frames.push_back(frame1);
    fullInput.useCrops = false;
    const PreprocessBatchOutput fullOut = pre.ProcessBatchAsync(fullInput, *m_pool, *m_stream);
    ASSERT_EQ(1u, fullOut.tensors.size());
    EXPECT_EQ((std::vector<std::int64_t>{2, 3, 4, 5}), fullOut.tensors[0].shape);

    // ROI CUDA path
    PreprocessInput roiInput;
    roiInput.frames = fullInput.frames;
    roiInput.useCrops = true;
    roiInput.crops.push_back(MakeCrop(0, 2, 1, 5, 3));
    roiInput.crops.push_back(MakeCrop(1, 0, 3, 4, 2));
    roiInput.crops.push_back(MakeCrop(0, 6, 5, 3, 2));
    const PreprocessBatchOutput roiOut = pre.ProcessBatchAsync(roiInput, *m_pool, *m_stream);
    ASSERT_EQ(1u, roiOut.tensors.size());
    EXPECT_EQ((std::vector<std::int64_t>{3, 3, 4, 5}), roiOut.tensors[0].shape);

    const std::size_t planeSize = static_cast<std::size_t>(cfg.targetWidth * cfg.targetHeight);
    const std::vector<float> fullVals = ReadFloatTensor(fullOut.tensors[0]);
    const std::vector<std::uint8_t>* fullPix[2] = {&pixels0, &pixels1};
    const PixelFormat fullFmt[2] = {PixelFormat::kRGBA8, PixelFormat::kBGR8};
    const int fullW[2] = {9, 8};
    const int fullH[2] = {7, 5};
    const int fullP[2] = {41, 26};
    for (std::size_t f = 0; f < 2u; ++f) {
        for (int dy = 0; dy < cfg.targetHeight; ++dy) {
            for (int dx = 0; dx < cfg.targetWidth; ++dx) {
                const std::array<float, 3> exp =
                    ExpectedPixel(*fullPix[f], fullP[f], fullFmt[f], 0, 0, fullW[f], fullH[f], cfg, dx, dy);
                const std::size_t spatial = static_cast<std::size_t>(dy * cfg.targetWidth + dx);
                for (std::size_t c = 0; c < 3u; ++c) {
                    EXPECT_NEAR(exp[c], fullVals[(f * 3u + c) * planeSize + spatial], 1e-5f);
                }
            }
        }
    }

    const std::vector<float> roiVals = ReadFloatTensor(roiOut.tensors[0]);
    for (std::size_t r = 0; r < roiInput.crops.size(); ++r) {
        const CropRect& roi = roiInput.crops[r];
        const std::size_t f = roi.frameIndex;
        for (int dy = 0; dy < cfg.targetHeight; ++dy) {
            for (int dx = 0; dx < cfg.targetWidth; ++dx) {
                const std::array<float, 3> exp =
                    ExpectedPixel(*fullPix[f], fullP[f], fullFmt[f], roi.x, roi.y, roi.width, roi.height, cfg, dx, dy);
                const std::size_t spatial = static_cast<std::size_t>(dy * cfg.targetWidth + dx);
                for (std::size_t c = 0; c < 3u; ++c) {
                    EXPECT_NEAR(exp[c], roiVals[(r * 3u + c) * planeSize + spatial], 1e-5f);
                }
            }
        }
    }
#endif
}

class FailOnSecondSamplePreprocessor : public IPreprocessor {
public:
    std::string Name() const override { return "fail_on_second_sample"; }
    ErrorCode Configure(const Config& /*config*/, std::string* /*error*/) override { return ErrorCode::SUCCESS; }

protected:
    std::vector<SampleTensorDesc> DescribeSampleOutput() const override {
        SampleTensorDesc desc;
        desc.name = "out";
        desc.dtype = DataType::kFloat32;
        desc.sampleShape = {3, 4, 4};
        return std::vector<SampleTensorDesc>(1, desc);
    }

    ErrorCode ProcessSampleAsync(const GpuFrame& /*frame*/,
                                 const CropRect* /*roi*/,
                                 std::size_t sampleIndex,
                                 std::vector<GpuTensor>& batchOutputs,
                                 CoordTransform& outTransform,
                                 GpuStream& stream,
                                 std::string* error) const override {
        if (sampleIndex == 0u) {
            std::vector<float> zeros(batchOutputs[0].ElementCount(), 0.0f);
            if (!batchOutputs[0].buffer->CopyFromHost(zeros.data(), batchOutputs[0].ExpectedBytes(), &stream)) {
                if (error != nullptr) {
                    *error = "sample 0 upload failed";
                }
                return ErrorCode::FAILURE;
            }
            outTransform.srcWidth = 8;
            outTransform.srcHeight = 6;
            return ErrorCode::SUCCESS;
        }
        if (error != nullptr) {
            *error = "intentional mid-batch failure on sample 1";
        }
        return ErrorCode::FAILURE;
    }
};

TEST_F(GpuPreprocessorTest, MidBatchSampleFailureSynchronizesAndReleasesPoolBuffers) {
    FailOnSecondSamplePreprocessor failing;
    std::vector<std::uint8_t> pixels;
    FillPattern(8, 6, 24, PixelFormat::kRGB8, &pixels);
    GpuFrame frame0 = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kDevice, pixels, 1, 1);
    GpuFrame frame1 = MakeFrame(8, 6, 24, PixelFormat::kRGB8, MemoryType::kDevice, pixels, 2, 2);

    PreprocessInput input;
    input.frames.push_back(frame0);
    input.frames.push_back(frame1);
    input.useCrops = false;

    EXPECT_THROW(failing.ProcessBatchAsync(input, *m_pool, *m_stream), std::runtime_error);
    const GpuMemoryPoolStats stats = m_pool->GetStats();
    EXPECT_EQ(0u, stats.inUseBuffers);
    EXPECT_EQ(0u, stats.poisonedBuffersTotal);
    EXPECT_GE(stats.recycledTotal, 1u);
}

TEST_F(GpuPreprocessorTest, PreprocessConvertsBgr8ToNormalizedNchwRgb) {
    Config cfg;
    cfg.Add("targetWidth", 2);
    cfg.Add("targetHeight", 2);
    cfg.Add("swapRB", false);
    cfg.Add("scale", 1.0f / 255.0f);
    ResizeNormPreprocessor pre;
    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(cfg));

    // 2x2 BGR8 frame with constant pixel (B=51, G=102, R=255) -> RGB = (1.0, 0.4, 0.2)
    std::vector<std::uint8_t> bgr(2u * 2u * 3u);
    for (std::size_t i = 0; i < 4u; ++i) {
        bgr[i * 3u + 0u] = 51u;
        bgr[i * 3u + 1u] = 102u;
        bgr[i * 3u + 2u] = 255u;
    }

    PreprocessInput input;
    input.useCrops = false;
    input.frames.push_back(MakeFrame(2, 2, 6, PixelFormat::kBGR8, MemoryType::kDevice, bgr, 1u, 0u));

    const PreprocessBatchOutput out = pre.ProcessBatchAsync(input, *m_pool, *m_stream);
    ASSERT_EQ(1u, out.tensors.size());
    EXPECT_EQ((std::vector<std::int64_t>{1, 3, 2, 2}), out.tensors[0].shape);
    const std::vector<float> nchw = ReadFloatTensor(out.tensors[0]);
    ASSERT_EQ(12u, nchw.size());
    for (std::size_t i = 0; i < 4u; ++i) {
        EXPECT_NEAR(1.0f, nchw[0u * 4u + i], 1e-4f);
        EXPECT_NEAR(0.4f, nchw[1u * 4u + i], 1e-4f);
        EXPECT_NEAR(0.2f, nchw[2u * 4u + i], 1e-4f);
    }
}

TEST_F(GpuPreprocessorTest, PreprocessRetainsInputIndependentlyWithoutFrameCache) {
    Config cfg;
    cfg.Add("targetWidth", 4);
    cfg.Add("targetHeight", 4);
    ResizeNormPreprocessor pre;
    ASSERT_EQ(ErrorCode::SUCCESS, pre.Configure(cfg));

    auto completionEvent = GpuEvent::Create(0, false);
    ASSERT_NE(nullptr, completionEvent);
    completionEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);

    void* inputRawPtr = nullptr;
    {
        GpuFrame frame;
        frame.width = 4;
        frame.height = 4;
        frame.pitch = 12;
        frame.format = PixelFormat::kRGB8;
        frame.frameId = 10u;
        frame.streamId = 1u;
        frame.buffer = m_pool->Acquire(4u * 4u * 3u, MemoryType::kDevice);
        ASSERT_NE(nullptr, frame.buffer);
        inputRawPtr = frame.buffer->Data();

        PreprocessInput input;
        input.useCrops = false;
        input.frames.push_back(frame);
        const PreprocessBatchOutput out = pre.ProcessBatchAsync(input, *m_pool, *m_stream);
        ASSERT_EQ(1u, out.tensors.size());
        frame.buffer->AttachCompletionEvent(completionEvent);
        ASSERT_TRUE(m_stream->Synchronize());
    }

    // No FrameCache exists; input buffer must remain retiring (not recycled) while completionEvent is kPending.
    {
        const GpuMemoryPoolStats stats = m_pool->GetStats();
        EXPECT_EQ(1u, stats.retiringBuffers);
    }
    auto probe = m_pool->Acquire(4u * 4u * 3u, MemoryType::kDevice);
    ASSERT_NE(nullptr, probe);
    EXPECT_NE(inputRawPtr, probe->Data());
    probe.reset();

    // Once completionEvent flips kReady, input buffer is reaped and safely reused.
    completionEvent->SetTestStatusOverride(true, GpuEventStatus::kReady);
    m_pool->Trim();
    EXPECT_EQ(0u, m_pool->GetStats().retiringBuffers);
}

}  // namespace
}  // namespace gpu
}  // namespace nexusflow

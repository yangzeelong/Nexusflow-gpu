#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuMemoryPool.hpp"
#include "core/GpuStream.hpp"
#include "geometry/BoxOps.hpp"
#include "inference/InferContext.hpp"
#include "inference/ModelEngine.hpp"
#include "ops/ClassificationPostprocessor.hpp"
#include "ops/IPostprocessor.hpp"
#include "ops/PostprocessorFactory.hpp"
#include "ops/Xyxy6DetPostprocessor.hpp"
#include "ops/YoloV8DetPostprocessor.hpp"
#include "ops/YoloV8PosePostprocessor.hpp"

#if NF_GPU_HAS_CUDA
#include "cuda/GpuKernels.hpp"

#include <cuda_runtime.h>
#endif

#include <nexusflow/Config.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace nexusflow {
namespace gpu {
namespace {

template <typename T>
GpuTensor MakeTypedTensor(const std::vector<T>& values,
                          const std::vector<std::int64_t>& shape,
                          DataType dtype,
                          const std::string& name = "output",
                          MemoryType type = MemoryType::kDevice) {
    GpuTensor tensor;
    tensor.name = name;
    tensor.shape = shape;
    tensor.dtype = dtype;
    if (!values.empty()) {
        tensor.buffer = GpuBuffer::Allocate(values.size() * sizeof(T), 0, type);
        EXPECT_NE(nullptr, tensor.buffer.get());
        if (tensor.buffer) {
            EXPECT_TRUE(tensor.buffer->CopyFromHost(values.data(), values.size() * sizeof(T)));
        }
    }
    return tensor;
}

GpuTensor MakeFloatTensor(const std::vector<float>& values,
                          const std::vector<std::int64_t>& shape,
                          const std::string& name = "output",
                          MemoryType type = MemoryType::kDevice) {
    return MakeTypedTensor<float>(values, shape, DataType::kFloat32, name, type);
}

CoordTransform MakeScaleOffsetTransform(float sx, float sy, float ox, float oy) {
    CoordTransform t;
    t.srcWidth = 1280;
    t.srcHeight = 720;
    t.dstWidth = 640;
    t.dstHeight = 640;
    t.scaleX = sx;
    t.scaleY = sy;
    t.offsetX = ox;
    t.offsetY = oy;
    return t;
}

/// Custom plugin exercising multi-output, non-FP32 (int32 + uint8), and empty slice handling.
class MultiDtypeCustomPostprocessor : public IPostprocessor {
public:
    std::string Name() const override { return "custom_multi_dtype"; }
    ErrorCode Configure(const Config& /*config*/, std::string* /*error*/) override { return ErrorCode::SUCCESS; }

protected:
    ErrorCode DecodeSampleOnHost(std::size_t sampleIndex,
                                 const std::vector<HostTensorSlice>& sampleSlices,
                                 const CoordTransform& /*transform*/,
                                 PostprocessSample& outSample,
                                 std::string* error) const override {
        if (sampleSlices.size() != 2u) {
            if (error != nullptr) {
                *error = "expected 2 slices";
            }
            return ErrorCode::FAILURE;
        }
        const HostTensorSlice& ids = sampleSlices[0];
        const HostTensorSlice& flags = sampleSlices[1];
        if (ids.dtype != DataType::kInt32 || flags.dtype != DataType::kUInt8) {
            if (error != nullptr) {
                *error = "unexpected slice dtypes";
            }
            return ErrorCode::FAILURE;
        }
        AttrInfo attr;
        attr.label = ids.name + "+" + flags.name;
        if (ids.sizeBytes == 0u || ids.data == nullptr) {
            attr.classId = -1;
            attr.score = 0.0f;
        } else {
            const std::int32_t* idPtr = static_cast<const std::int32_t*>(ids.data);
            const std::uint8_t* flagPtr = static_cast<const std::uint8_t*>(flags.data);
            attr.classId = static_cast<int>(idPtr[0]);
            attr.score = static_cast<float>(flagPtr != nullptr && flags.sizeBytes > 0u ? flagPtr[0] : 0u) +
                         static_cast<float>(sampleIndex);
        }
        outSample.attrs.push_back(std::move(attr));
        return ErrorCode::SUCCESS;
    }
};

class GpuPostprocessorTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (GpuDevice::GetDeviceCount() == 0) {
            GTEST_SKIP() << "No GPU device available on this host";
        }
        m_stream = GpuStream::Create(0);
        ASSERT_NE(nullptr, m_stream.get());
        m_pool.reset(new GpuMemoryPool(0));
    }

    std::shared_ptr<GpuStream> m_stream;
    std::unique_ptr<GpuMemoryPool> m_pool;
};

TEST(GpuPostprocessorFactoryTest, SelfRegistersFourBuiltinsAndSupportsCustomPlugin) {
    // Do NOT call RegisterBuiltinGpuModules(); factory must self-register all 4 built-ins.
    PostprocessorFactory& factory = PostprocessorFactory::GetInstance();
    EXPECT_TRUE(factory.HasPostprocessor("yolov8_det"));
    EXPECT_TRUE(factory.HasPostprocessor("xyxy6_det"));
    EXPECT_TRUE(factory.HasPostprocessor("yolov8_pose"));
    EXPECT_TRUE(factory.HasPostprocessor("classification"));
    EXPECT_EQ(nullptr, factory.Create("unknown_post").get());

    const std::vector<std::string> names = factory.ListPostprocessors();
    EXPECT_NE(names.end(), std::find(names.begin(), names.end(), "yolov8_det"));
    EXPECT_NE(names.end(), std::find(names.begin(), names.end(), "xyxy6_det"));
    EXPECT_NE(names.end(), std::find(names.begin(), names.end(), "yolov8_pose"));
    EXPECT_NE(names.end(), std::find(names.begin(), names.end(), "classification"));

    EXPECT_EQ("yolov8_det", factory.Create("yolov8_det")->Name());
    EXPECT_EQ("xyxy6_det", factory.Create("xyxy6_det")->Name());
    EXPECT_EQ("yolov8_pose", factory.Create("yolov8_pose")->Name());
    EXPECT_EQ("classification", factory.Create("classification")->Name());

    const std::string customName = "test_custom_multi_dtype_post";
    factory.Register(customName, []() { return std::unique_ptr<IPostprocessor>(new MultiDtypeCustomPostprocessor()); });
    EXPECT_TRUE(factory.HasPostprocessor(customName));
    std::unique_ptr<IPostprocessor> custom = factory.Create(customName);
    ASSERT_NE(nullptr, custom.get());
    EXPECT_EQ("custom_multi_dtype", custom->Name());
    EXPECT_TRUE(factory.Unregister(customName));
    EXPECT_FALSE(factory.HasPostprocessor(customName));
}

TEST(GpuPostprocessorConfigTest, BuiltinsValidateConfigWithoutClobbering) {
    YoloV8DetPostprocessor yolo;
    std::string error;
    Config validYolo;
    validYolo.Add("scoreThreshold", static_cast<double>(0.4));
    validYolo.Add("nmsIouThreshold", static_cast<double>(0.5));
    validYolo.Add("maxDetections", 50);
    validYolo.Add("nmsBackend", std::string("cpu"));
    validYolo.Add("classNames", std::vector<std::string>{"person", "car"});
    ASSERT_EQ(ErrorCode::SUCCESS, yolo.Configure(validYolo, &error)) << error;
    EXPECT_FLOAT_EQ(0.4f, yolo.GetConfig().scoreThreshold);
    EXPECT_EQ(50u, yolo.GetConfig().maxDetections);
    ASSERT_EQ(2u, yolo.GetConfig().classNames.size());

    Config badBackend;
    badBackend.Add("nmsBackend", std::string("tpu"));
    EXPECT_EQ(ErrorCode::FAILURE, yolo.Configure(badBackend, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_FLOAT_EQ(0.4f, yolo.GetConfig().scoreThreshold);

    Config badMaxDet;
    badMaxDet.Add("maxDetections", 0);
    EXPECT_EQ(ErrorCode::FAILURE, yolo.Configure(badMaxDet, &error));
    EXPECT_EQ(50u, yolo.GetConfig().maxDetections);

    Config nanThresh;
    nanThresh.Add("scoreThreshold", std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(ErrorCode::FAILURE, yolo.Configure(nanThresh, &error));
    EXPECT_FLOAT_EQ(0.4f, yolo.GetConfig().scoreThreshold);

    Xyxy6DetPostprocessor xyxy;
    EXPECT_EQ(ErrorCode::FAILURE, xyxy.Configure(badBackend, &error));
    EXPECT_EQ("cpu", xyxy.GetConfig().nmsBackend);

    YoloV8PosePostprocessor pose;
    EXPECT_EQ(ErrorCode::FAILURE, pose.Configure(badMaxDet, &error));
    EXPECT_EQ(100u, pose.GetConfig().maxDetections);
}

TEST_F(GpuPostprocessorTest, DefaultSlicingThreeRulesMultiOutputAndNonFp32) {
    MultiDtypeCustomPostprocessor custom;

    // Rule 2: shape[0] == sampleCount with 2 multi-output non-FP32 tensors (int32 + uint8).
    PostprocessRequest batchReq;
    batchReq.sampleCount = 2;
    batchReq.modelName = "MultiOutModel";
    batchReq.modelVersion = "v2";
    batchReq.outputs.push_back(MakeTypedTensor<std::int32_t>({11, 22}, {2, 1}, DataType::kInt32, "ids"));
    batchReq.outputs.push_back(MakeTypedTensor<std::uint8_t>({5, 9}, {2, 1}, DataType::kUInt8, "flags"));

    const PostprocessAsyncHandle batchHandle = custom.ProcessBatchAsync(batchReq, *m_stream, *m_pool);
    const PostprocessBatchResult batchRes = custom.WaitResult(batchHandle);
    ASSERT_EQ(2u, batchRes.size());
    ASSERT_EQ(1u, batchRes[0].attrs.size());
    EXPECT_EQ(11, batchRes[0].attrs[0].classId);
    EXPECT_FLOAT_EQ(5.0f, batchRes[0].attrs[0].score);
    EXPECT_EQ("ids+flags", batchRes[0].attrs[0].label);
    EXPECT_EQ("MultiOutModel", batchRes[0].attrs[0].modelName);
    EXPECT_EQ("v2", batchRes[0].attrs[0].modelVersion);
    ASSERT_EQ(1u, batchRes[1].attrs.size());
    EXPECT_EQ(22, batchRes[1].attrs[0].classId);
    EXPECT_FLOAT_EQ(10.0f, batchRes[1].attrs[0].score);

    // Rule 1: totalBytes == 0 skips D2H copy (buffer == nullptr is allowed, pool untouched).
    PostprocessRequest emptyReq;
    emptyReq.sampleCount = 2;
    GpuTensor emptyIds;
    emptyIds.name = "ids";
    emptyIds.dtype = DataType::kInt32;
    emptyIds.shape = {2, 0};
    GpuTensor emptyFlags;
    emptyFlags.name = "flags";
    emptyFlags.dtype = DataType::kUInt8;
    emptyFlags.shape = {2, 0};
    emptyReq.outputs.push_back(emptyIds);
    emptyReq.outputs.push_back(emptyFlags);

    const std::uint64_t allocsBefore = m_pool->GetStats().allocationsTotal;
    const PostprocessAsyncHandle emptyHandle = custom.ProcessBatchAsync(emptyReq, *m_stream, *m_pool);
    const PostprocessBatchResult emptyRes = custom.WaitResult(emptyHandle);
    EXPECT_EQ(allocsBefore, m_pool->GetStats().allocationsTotal);
    ASSERT_EQ(2u, emptyRes.size());
    ASSERT_EQ(1u, emptyRes[0].attrs.size());
    EXPECT_EQ(-1, emptyRes[0].attrs[0].classId);

    // Rule 3: sampleCount == 1 with shape[0] != 1 (unbatched 1D/2D).
    PostprocessRequest unbatchedReq;
    unbatchedReq.sampleCount = 1;
    unbatchedReq.outputs.push_back(MakeTypedTensor<std::int32_t>({77, 88, 99}, {3}, DataType::kInt32, "ids"));
    unbatchedReq.outputs.push_back(MakeTypedTensor<std::uint8_t>({4, 5, 6}, {3}, DataType::kUInt8, "flags"));
    const PostprocessBatchResult unbatchedRes =
        custom.WaitResult(custom.ProcessBatchAsync(unbatchedReq, *m_stream, *m_pool));
    ASSERT_EQ(1u, unbatchedRes.size());
    EXPECT_EQ(77, unbatchedRes[0].attrs[0].classId);
    EXPECT_FLOAT_EQ(4.0f, unbatchedRes[0].attrs[0].score);

    // Rejection: sampleCount > 1 && shape[0] != sampleCount.
    PostprocessRequest irregularReq;
    irregularReq.sampleCount = 3;
    irregularReq.outputs.push_back(MakeTypedTensor<std::int32_t>({1, 2}, {2, 1}, DataType::kInt32, "ids"));
    irregularReq.outputs.push_back(MakeTypedTensor<std::uint8_t>({1, 2}, {2, 1}, DataType::kUInt8, "flags"));
    EXPECT_THROW(custom.ProcessBatchAsync(irregularReq, *m_stream, *m_pool), std::runtime_error);
}

TEST_F(GpuPostprocessorTest, YoloV8DetCpuGpuParityTransformLabelsAndEmpty) {
    const std::vector<float> data = {
        // batch 0: C=6 (4 box + 2 classes), A=3
        20.0f,
        20.0f,
        60.0f,  // cx
        20.0f,
        20.0f,
        60.0f,  // cy
        10.0f,
        10.0f,
        10.0f,  // w
        10.0f,
        10.0f,
        10.0f,  // h
        0.90f,
        0.80f,
        0.20f,  // class 0 (anchor 1 suppressed by anchor 0)
        0.10f,
        0.10f,
        0.75f,  // class 1
        // batch 1
        30.0f,
        30.0f,
        80.0f,  // cx
        40.0f,
        40.0f,
        90.0f,  // cy
        20.0f,
        20.0f,
        10.0f,  // w
        10.0f,
        10.0f,
        10.0f,  // h
        0.10f,
        0.85f,
        0.15f,  // class 0
        0.70f,
        0.10f,
        0.10f,  // class 1 (same box as anchor 1, different class -> kept!)
    };

    YoloV8DetPostprocessor cpuOp;
    Config cpuCfg;
    cpuCfg.Add("scoreThreshold", 0.25f);
    cpuCfg.Add("nmsIouThreshold", 0.45f);
    cpuCfg.Add("maxDetections", 10);
    cpuCfg.Add("nmsBackend", std::string("cpu"));
    cpuCfg.Add("classNames", std::vector<std::string>{"person", "helmet"});
    ASSERT_EQ(ErrorCode::SUCCESS, cpuOp.Configure(cpuCfg));

    PostprocessRequest req;
    req.sampleCount = 2;
    req.modelName = "PersonDet";
    req.modelVersion = "v1";
    req.outputs.push_back(MakeFloatTensor(data, {2, 6, 3}, "output0"));
    req.transforms.push_back(MakeScaleOffsetTransform(2.0f, 2.0f, 10.0f, 20.0f));
    req.transforms.push_back(MakeScaleOffsetTransform(1.0f, 1.0f, 0.0f, 0.0f));

    const PostprocessBatchResult cpuRes = cpuOp.WaitResult(cpuOp.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(2u, cpuRes.size());
    ASSERT_EQ(2u, cpuRes[0].objects.size());
    // Anchor 0: [15, 15, 25, 25] -> *2 + (10,20) = [40, 50, 60, 70]
    EXPECT_FLOAT_EQ(40.0f, cpuRes[0].objects[0].box.x1);
    EXPECT_FLOAT_EQ(50.0f, cpuRes[0].objects[0].box.y1);
    EXPECT_FLOAT_EQ(60.0f, cpuRes[0].objects[0].box.x2);
    EXPECT_FLOAT_EQ(70.0f, cpuRes[0].objects[0].box.y2);
    EXPECT_FLOAT_EQ(0.90f, cpuRes[0].objects[0].score);
    EXPECT_EQ(0, cpuRes[0].objects[0].classId);
    EXPECT_EQ("person", cpuRes[0].objects[0].label);
    EXPECT_EQ("PersonDet", cpuRes[0].objects[0].modelName);
    EXPECT_EQ("v1", cpuRes[0].objects[0].modelVersion);

    EXPECT_EQ(1, cpuRes[0].objects[1].classId);
    EXPECT_EQ("helmet", cpuRes[0].objects[1].label);

    ASSERT_EQ(2u, cpuRes[1].objects.size());
    EXPECT_EQ(0, cpuRes[1].objects[0].classId);
    EXPECT_EQ(1, cpuRes[1].objects[1].classId);

    // 2D [C, A] single-sample (Rule 3)
    PostprocessRequest req2d;
    req2d.sampleCount = 1;
    std::vector<float> singleData(data.begin(), data.begin() + 18);
    req2d.outputs.push_back(MakeFloatTensor(singleData, {6, 3}));
    const PostprocessBatchResult res2d = cpuOp.WaitResult(cpuOp.ProcessBatchAsync(req2d, *m_stream, *m_pool));
    ASSERT_EQ(1u, res2d.size());
    ASSERT_EQ(2u, res2d[0].objects.size());

    // GPU NMS backend parity & rejection checks
    YoloV8DetPostprocessor gpuOp;
    Config gpuCfg = cpuCfg;
    gpuCfg.Add("nmsBackend", std::string("gpu"));
    ASSERT_EQ(ErrorCode::SUCCESS, gpuOp.Configure(gpuCfg));

#if NF_GPU_HAS_CUDA
    const PostprocessBatchResult gpuRes = gpuOp.WaitResult(gpuOp.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(cpuRes.size(), gpuRes.size());
    for (std::size_t b = 0; b < cpuRes.size(); ++b) {
        ASSERT_EQ(cpuRes[b].objects.size(), gpuRes[b].objects.size());
        for (std::size_t i = 0; i < cpuRes[b].objects.size(); ++i) {
            EXPECT_NEAR(cpuRes[b].objects[i].box.x1, gpuRes[b].objects[i].box.x1, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].box.y1, gpuRes[b].objects[i].box.y1, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].box.x2, gpuRes[b].objects[i].box.x2, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].box.y2, gpuRes[b].objects[i].box.y2, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].score, gpuRes[b].objects[i].score, 1e-5f);
            EXPECT_EQ(cpuRes[b].objects[i].classId, gpuRes[b].objects[i].classId);
            EXPECT_EQ(cpuRes[b].objects[i].label, gpuRes[b].objects[i].label);
            EXPECT_EQ(cpuRes[b].objects[i].modelName, gpuRes[b].objects[i].modelName);
            EXPECT_EQ(cpuRes[b].objects[i].modelVersion, gpuRes[b].objects[i].modelVersion);
        }
    }
    // Non-device tensor must be rejected cleanly by GPU NMS path.
    PostprocessRequest hostReq = req;
    hostReq.outputs[0] = MakeFloatTensor(data, {2, 6, 3}, "output0", MemoryType::kPinnedHost);
    EXPECT_THROW(gpuOp.ProcessBatchAsync(hostReq, *m_stream, *m_pool), std::runtime_error);
#else
    EXPECT_THROW(gpuOp.ProcessBatchAsync(req, *m_stream, *m_pool), std::runtime_error);
#endif
}

TEST_F(GpuPostprocessorTest, Xyxy6DetCpuGpuParityBatch2DAndZeroRows) {
    const std::vector<float> data = {
        // batch 0: 3 rows
        10.0f,
        10.0f,
        50.0f,
        50.0f,
        0.9f,
        0.0f,
        10.0f,
        10.0f,
        50.0f,
        50.0f,
        0.8f,
        0.0f,
        100.0f,
        100.0f,
        150.0f,
        150.0f,
        0.7f,
        1.0f,
        // batch 1: 3 rows
        5.0f,
        5.0f,
        25.0f,
        25.0f,
        0.6f,
        2.0f,
        5.0f,
        5.0f,
        25.0f,
        25.0f,
        0.2f,
        2.0f,
        30.0f,
        30.0f,
        60.0f,
        60.0f,
        0.4f,
        2.0f,
    };

    Xyxy6DetPostprocessor cpuOp;
    Config cpuCfg;
    cpuCfg.Add("scoreThreshold", 0.25f);
    cpuCfg.Add("nmsIouThreshold", 0.45f);
    cpuCfg.Add("maxDetections", 10);
    cpuCfg.Add("nmsBackend", std::string("cpu"));
    cpuCfg.Add("classNames", std::vector<std::string>{"car", "bus", "truck"});
    ASSERT_EQ(ErrorCode::SUCCESS, cpuOp.Configure(cpuCfg));

    PostprocessRequest req;
    req.sampleCount = 2;
    req.modelName = "XyxyDet";
    req.modelVersion = "v3";
    req.outputs.push_back(MakeFloatTensor(data, {2, 3, 6}));
    req.transforms.push_back(MakeScaleOffsetTransform(0.5f, 0.5f, 5.0f, 10.0f));
    req.transforms.push_back(CoordTransform());

    const PostprocessBatchResult cpuRes = cpuOp.WaitResult(cpuOp.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(2u, cpuRes.size());
    ASSERT_EQ(2u, cpuRes[0].objects.size());
    EXPECT_FLOAT_EQ(10.0f, cpuRes[0].objects[0].box.x1);
    EXPECT_FLOAT_EQ(15.0f, cpuRes[0].objects[0].box.y1);
    EXPECT_FLOAT_EQ(30.0f, cpuRes[0].objects[0].box.x2);
    EXPECT_FLOAT_EQ(35.0f, cpuRes[0].objects[0].box.y2);
    EXPECT_EQ("car", cpuRes[0].objects[0].label);
    EXPECT_EQ("bus", cpuRes[0].objects[1].label);
    ASSERT_EQ(2u, cpuRes[1].objects.size());
    EXPECT_EQ("truck", cpuRes[1].objects[0].label);

    // 2D [N, 6]
    PostprocessRequest req2d;
    req2d.sampleCount = 1;
    std::vector<float> singleRows(data.begin(), data.begin() + 18);
    req2d.outputs.push_back(MakeFloatTensor(singleRows, {3, 6}));
    const PostprocessBatchResult res2d = cpuOp.WaitResult(cpuOp.ProcessBatchAsync(req2d, *m_stream, *m_pool));
    ASSERT_EQ(1u, res2d.size());
    ASSERT_EQ(2u, res2d[0].objects.size());

    // Zero rows [2, 0, 6]
    PostprocessRequest zeroReq;
    zeroReq.sampleCount = 2;
    GpuTensor zeroTensor;
    zeroTensor.dtype = DataType::kFloat32;
    zeroTensor.shape = {2, 0, 6};
    zeroReq.outputs.push_back(zeroTensor);
    const PostprocessBatchResult zeroRes = cpuOp.WaitResult(cpuOp.ProcessBatchAsync(zeroReq, *m_stream, *m_pool));
    ASSERT_EQ(2u, zeroRes.size());
    EXPECT_TRUE(zeroRes[0].objects.empty());
    EXPECT_TRUE(zeroRes[1].objects.empty());

    // GPU NMS backend parity & rejection
    Xyxy6DetPostprocessor gpuOp;
    Config gpuCfg = cpuCfg;
    gpuCfg.Add("nmsBackend", std::string("gpu"));
    ASSERT_EQ(ErrorCode::SUCCESS, gpuOp.Configure(gpuCfg));

#if NF_GPU_HAS_CUDA
    const PostprocessBatchResult gpuRes = gpuOp.WaitResult(gpuOp.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(cpuRes.size(), gpuRes.size());
    for (std::size_t b = 0; b < cpuRes.size(); ++b) {
        ASSERT_EQ(cpuRes[b].objects.size(), gpuRes[b].objects.size());
        for (std::size_t i = 0; i < cpuRes[b].objects.size(); ++i) {
            EXPECT_NEAR(cpuRes[b].objects[i].box.x1, gpuRes[b].objects[i].box.x1, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].box.y1, gpuRes[b].objects[i].box.y1, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].box.x2, gpuRes[b].objects[i].box.x2, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].box.y2, gpuRes[b].objects[i].box.y2, 1e-4f);
            EXPECT_NEAR(cpuRes[b].objects[i].score, gpuRes[b].objects[i].score, 1e-5f);
            EXPECT_EQ(cpuRes[b].objects[i].classId, gpuRes[b].objects[i].classId);
            EXPECT_EQ(cpuRes[b].objects[i].label, gpuRes[b].objects[i].label);
        }
    }
    const PostprocessBatchResult gpuRes2d = gpuOp.WaitResult(gpuOp.ProcessBatchAsync(req2d, *m_stream, *m_pool));
    ASSERT_EQ(res2d.size(), gpuRes2d.size());
    ASSERT_EQ(res2d[0].objects.size(), gpuRes2d[0].objects.size());
    for (std::size_t i = 0; i < res2d[0].objects.size(); ++i) {
        EXPECT_NEAR(res2d[0].objects[i].box.x1, gpuRes2d[0].objects[i].box.x1, 1e-4f);
        EXPECT_NEAR(res2d[0].objects[i].box.y1, gpuRes2d[0].objects[i].box.y1, 1e-4f);
        EXPECT_NEAR(res2d[0].objects[i].box.x2, gpuRes2d[0].objects[i].box.x2, 1e-4f);
        EXPECT_NEAR(res2d[0].objects[i].box.y2, gpuRes2d[0].objects[i].box.y2, 1e-4f);
        EXPECT_NEAR(res2d[0].objects[i].score, gpuRes2d[0].objects[i].score, 1e-5f);
        EXPECT_EQ(res2d[0].objects[i].classId, gpuRes2d[0].objects[i].classId);
        EXPECT_EQ(res2d[0].objects[i].label, gpuRes2d[0].objects[i].label);
    }
    PostprocessRequest hostReq = req;
    hostReq.outputs[0] = MakeFloatTensor(data, {2, 3, 6}, "output", MemoryType::kPinnedHost);
    EXPECT_THROW(gpuOp.ProcessBatchAsync(hostReq, *m_stream, *m_pool), std::runtime_error);
#else
    EXPECT_THROW(gpuOp.ProcessBatchAsync(req, *m_stream, *m_pool), std::runtime_error);
#endif
}

TEST_F(GpuPostprocessorTest, YoloV8PoseDecodeNmsAndBoxKeypointCoordMapping) {
    // 2 keypoints -> C = 5 + 3 * 2 = 11, A = 3
    const std::size_t C = 11;
    const std::size_t A = 3;
    std::vector<float> data(C * A, 0.0f);
    // Anchor 0: high score person at cx=20, cy=20, w=10, h=10 -> [15,15,25,25], kps (18,19,0.9), (22,24,0.8)
    data[0 * A + 0] = 20.0f;
    data[1 * A + 0] = 20.0f;
    data[2 * A + 0] = 10.0f;
    data[3 * A + 0] = 10.0f;
    data[4 * A + 0] = 0.90f;
    data[5 * A + 0] = 18.0f;
    data[6 * A + 0] = 19.0f;
    data[7 * A + 0] = 0.95f;
    data[8 * A + 0] = 22.0f;
    data[9 * A + 0] = 24.0f;
    data[10 * A + 0] = 0.85f;
    // Anchor 1: overlapping lower score -> suppressed by class-agnostic NMS
    data[0 * A + 1] = 20.0f;
    data[1 * A + 1] = 20.0f;
    data[2 * A + 1] = 10.0f;
    data[3 * A + 1] = 10.0f;
    data[4 * A + 1] = 0.70f;
    // Anchor 2: separate person at cx=60, cy=80, w=20, h=20 -> [50,70,70,90], kps (55,75,0.6), (65,85,0.5)
    data[0 * A + 2] = 60.0f;
    data[1 * A + 2] = 80.0f;
    data[2 * A + 2] = 20.0f;
    data[3 * A + 2] = 20.0f;
    data[4 * A + 2] = 0.80f;
    data[5 * A + 2] = 55.0f;
    data[6 * A + 2] = 75.0f;
    data[7 * A + 2] = 0.60f;
    data[8 * A + 2] = 65.0f;
    data[9 * A + 2] = 85.0f;
    data[10 * A + 2] = 0.50f;

    YoloV8PosePostprocessor poseOp;
    Config cfg;
    cfg.Add("scoreThreshold", 0.25f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 10);
    cfg.Add("classNames", std::vector<std::string>{"person"});
    ASSERT_EQ(ErrorCode::SUCCESS, poseOp.Configure(cfg));

    PostprocessRequest req;
    req.sampleCount = 1;
    req.modelName = "PoseNet";
    req.modelVersion = "pose-v1";
    req.outputs.push_back(MakeFloatTensor(data, {1, 11, 3}));
    req.transforms.push_back(MakeScaleOffsetTransform(2.0f, 3.0f, 100.0f, 50.0f));

    const PostprocessBatchResult res = poseOp.WaitResult(poseOp.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(1u, res.size());
    ASSERT_EQ(2u, res[0].objects.size());

    const ObjectInfo& p0 = res[0].objects[0];
    EXPECT_EQ(0, p0.classId);
    EXPECT_EQ("person", p0.label);
    EXPECT_EQ("PoseNet", p0.modelName);
    EXPECT_EQ("pose-v1", p0.modelVersion);
    EXPECT_FLOAT_EQ(0.90f, p0.score);
    // Box [15,15,25,25] -> * (2,3) + (100,50) = [130, 95, 150, 125]
    EXPECT_FLOAT_EQ(130.0f, p0.box.x1);
    EXPECT_FLOAT_EQ(95.0f, p0.box.y1);
    EXPECT_FLOAT_EQ(150.0f, p0.box.x2);
    EXPECT_FLOAT_EQ(125.0f, p0.box.y2);
    ASSERT_EQ(2u, p0.keypoints.size());
    // kp0 (18,19) -> (136, 107), kp1 (22,24) -> (144, 122)
    EXPECT_FLOAT_EQ(136.0f, p0.keypoints[0].x);
    EXPECT_FLOAT_EQ(107.0f, p0.keypoints[0].y);
    EXPECT_FLOAT_EQ(0.95f, p0.keypoints[0].score);
    EXPECT_FLOAT_EQ(144.0f, p0.keypoints[1].x);
    EXPECT_FLOAT_EQ(122.0f, p0.keypoints[1].y);
    EXPECT_FLOAT_EQ(0.85f, p0.keypoints[1].score);

    // 2D [C, A]
    PostprocessRequest req2d = req;
    req2d.outputs[0] = MakeFloatTensor(data, {11, 3});
    req2d.transforms.clear();
    const PostprocessBatchResult res2d = poseOp.WaitResult(poseOp.ProcessBatchAsync(req2d, *m_stream, *m_pool));
    ASSERT_EQ(1u, res2d.size());
    ASSERT_EQ(2u, res2d[0].objects.size());
    EXPECT_FLOAT_EQ(18.0f, res2d[0].objects[0].keypoints[0].x);

    // Invalid channel count (C=10 -> (10-5)%3 != 0)
    PostprocessRequest badReq;
    badReq.sampleCount = 1;
    badReq.outputs.push_back(MakeFloatTensor(std::vector<float>(10 * 2, 0.0f), {1, 10, 2}));
    EXPECT_THROW(poseOp.WaitResult(poseOp.ProcessBatchAsync(badReq, *m_stream, *m_pool)), std::runtime_error);
}

TEST_F(GpuPostprocessorTest, ClassificationRawScoresArgmaxNoSoftmaxAndShapes) {
    ClassificationPostprocessor clsOp;
    Config cfg;
    cfg.Add("classNames", std::vector<std::string>{"no_helmet", "helmet", "unknown"});
    ASSERT_EQ(ErrorCode::SUCCESS, clsOp.Configure(cfg));

    // Batched [2, 3] with negative & unnormalized logits (verifies NO implicit softmax).
    const std::vector<float> logits = {-1.5f, 3.25f, 2.0f, 0.2f, -0.4f, 0.9f};
    PostprocessRequest req;
    req.sampleCount = 2;
    req.modelName = "HelmetCls";
    req.modelVersion = "cls-v1";
    req.outputs.push_back(MakeFloatTensor(logits, {2, 3}));

    const PostprocessBatchResult res = clsOp.WaitResult(clsOp.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(2u, res.size());
    EXPECT_TRUE(res[0].objects.empty());
    ASSERT_EQ(1u, res[0].attrs.size());
    EXPECT_EQ(1, res[0].attrs[0].classId);
    EXPECT_FLOAT_EQ(3.25f, res[0].attrs[0].score);
    EXPECT_EQ("helmet", res[0].attrs[0].label);
    EXPECT_EQ("HelmetCls", res[0].attrs[0].modelName);
    EXPECT_EQ("cls-v1", res[0].attrs[0].modelVersion);
    ASSERT_EQ(3u, res[0].attrs[0].scores.size());
    EXPECT_FLOAT_EQ(-1.5f, res[0].attrs[0].scores[0]);
    EXPECT_FLOAT_EQ(3.25f, res[0].attrs[0].scores[1]);
    EXPECT_FLOAT_EQ(2.0f, res[0].attrs[0].scores[2]);

    ASSERT_EQ(1u, res[1].attrs.size());
    EXPECT_EQ(2, res[1].attrs[0].classId);
    EXPECT_FLOAT_EQ(0.9f, res[1].attrs[0].score);
    EXPECT_EQ("unknown", res[1].attrs[0].label);

    // 1D [numClasses] single sample (Rule 3)
    PostprocessRequest req1d;
    req1d.sampleCount = 1;
    req1d.outputs.push_back(MakeFloatTensor({5.0f, 1.0f, 2.0f}, {3}));
    const PostprocessBatchResult res1d = clsOp.WaitResult(clsOp.ProcessBatchAsync(req1d, *m_stream, *m_pool));
    ASSERT_EQ(1u, res1d.size());
    EXPECT_EQ(0, res1d[0].attrs[0].classId);
    EXPECT_EQ("no_helmet", res1d[0].attrs[0].label);

    // [B, C, 1] and [B, 1, C]
    PostprocessRequest reqC1 = req;
    reqC1.outputs[0] = MakeFloatTensor(logits, {2, 3, 1});
    const PostprocessBatchResult resC1 = clsOp.WaitResult(clsOp.ProcessBatchAsync(reqC1, *m_stream, *m_pool));
    EXPECT_EQ(1, resC1[0].attrs[0].classId);
    EXPECT_EQ(2, resC1[1].attrs[0].classId);

    PostprocessRequest req1C = req;
    req1C.outputs[0] = MakeFloatTensor(logits, {2, 1, 3});
    const PostprocessBatchResult res1C = clsOp.WaitResult(clsOp.ProcessBatchAsync(req1C, *m_stream, *m_pool));
    EXPECT_EQ(1, res1C[0].attrs[0].classId);
    EXPECT_EQ(2, res1C[1].attrs[0].classId);
}

TEST_F(GpuPostprocessorTest, AsyncHandleLifecyclePendingReadyCacheEventDetachErrorAndRollback) {
    ClassificationPostprocessor clsOp;
    const std::vector<float> logits = {0.1f, 2.5f, 0.3f};
    GpuTensor tensor = MakeFloatTensor(logits, {1, 3});
    ASSERT_EQ(0u, tensor.buffer->CompletionEventCount());

    PostprocessRequest req;
    req.sampleCount = 1;
    req.outputs.push_back(tensor);

    // 1. Pending -> Ready -> Idempotent cached second call -> CompletionEvent detached
    const PostprocessAsyncHandle handle = clsOp.ProcessBatchAsync(req, *m_stream, *m_pool);
    ASSERT_TRUE(handle.IsValid());
    ASSERT_NE(nullptr, handle.State()->completionEvent.get());
    EXPECT_EQ(1u, tensor.buffer->CompletionEventCount());

    handle.State()->completionEvent->SetTestStatusOverride(true, GpuEventStatus::kPending);
    PostprocessBatchResult out;
    EXPECT_FALSE(clsOp.TryGetResult(handle, out));
    EXPECT_EQ(1u, tensor.buffer->CompletionEventCount());

    handle.State()->completionEvent->SetTestStatusOverride(false);
    ASSERT_TRUE(handle.State()->completionEvent->Synchronize());
    EXPECT_TRUE(clsOp.TryGetResult(handle, out));
    ASSERT_EQ(1u, out.size());
    EXPECT_EQ(1, out[0].attrs[0].classId);
    EXPECT_EQ(0u, tensor.buffer->CompletionEventCount());

    // Idempotent second call returns cached result.
    PostprocessBatchResult out2;
    EXPECT_TRUE(clsOp.TryGetResult(handle, out2));
    ASSERT_EQ(1u, out2.size());
    EXPECT_EQ(1, out2[0].attrs[0].classId);
    EXPECT_FLOAT_EQ(2.5f, out2[0].attrs[0].score);

    // 2. GPU error event throws on both TryGetResult and WaitResult.
    const PostprocessAsyncHandle errHandle = clsOp.ProcessBatchAsync(req, *m_stream, *m_pool);
    errHandle.State()->completionEvent->SetTestStatusOverride(true, GpuEventStatus::kError);
    EXPECT_THROW(clsOp.TryGetResult(errHandle, out), std::runtime_error);
    EXPECT_THROW(clsOp.WaitResult(errHandle), std::runtime_error);
    // Clear override so teardown can detach/clean up deterministically.
    errHandle.State()->completionEvent->SetTestStatusOverride(false);
    ASSERT_TRUE(errHandle.State()->completionEvent->Synchronize());
    EXPECT_TRUE(clsOp.TryGetResult(errHandle, out));
    EXPECT_EQ(0u, tensor.buffer->CompletionEventCount());

    // 3. Submit failure rolls back cleanly without leaving dangling completion events on input buffer.
    GpuTensor badReadyTensor = tensor;
    const std::shared_ptr<GpuEvent> badEvent = GpuEvent::Create(0);
    ASSERT_NE(nullptr, badEvent.get());
    badEvent->SetTestStatusOverride(true, GpuEventStatus::kError);
    badReadyTensor.readyEvent = badEvent;

    PostprocessRequest failReq;
    failReq.sampleCount = 1;
    failReq.outputs.push_back(badReadyTensor);
    EXPECT_THROW(clsOp.ProcessBatchAsync(failReq, *m_stream, *m_pool), std::runtime_error);
    EXPECT_EQ(0u, tensor.buffer->CompletionEventCount());
}

TEST_F(GpuPostprocessorTest, BuiltinsHandleNaNNegativeThresholdsOutOfRangeClassIdsAndIdempotentFailure) {
    const float kNan = std::numeric_limits<float>::quiet_NaN();

    // 1. Classification: invalid classNames config rejected without clobbering.
    ClassificationPostprocessor clsOp;
    Config validClsCfg;
    validClsCfg.Add("classNames", std::vector<std::string>{"a", "b", "c"});
    ASSERT_EQ(ErrorCode::SUCCESS, clsOp.Configure(validClsCfg));
    Config badClsCfg;
    badClsCfg.Add("classNames", 12345);
    std::string cfgErr;
    EXPECT_EQ(ErrorCode::FAILURE, clsOp.Configure(badClsCfg, &cfgErr));
    EXPECT_FALSE(cfgErr.empty());
    ASSERT_EQ(3u, clsOp.GetConfig().classNames.size());

    // Classification: leading NaN picks valid class.
    PostprocessRequest leadingNanReq;
    leadingNanReq.sampleCount = 1;
    leadingNanReq.outputs.push_back(MakeFloatTensor({kNan, 1.5f, 0.5f}, {1, 3}));
    const PostprocessBatchResult leadingNanRes =
        clsOp.WaitResult(clsOp.ProcessBatchAsync(leadingNanReq, *m_stream, *m_pool));
    ASSERT_EQ(1u, leadingNanRes.size());
    ASSERT_EQ(1u, leadingNanRes[0].attrs.size());
    EXPECT_EQ(1, leadingNanRes[0].attrs[0].classId);
    EXPECT_FLOAT_EQ(1.5f, leadingNanRes[0].attrs[0].score);
    EXPECT_EQ("b", leadingNanRes[0].attrs[0].label);

    // Classification: all-NaN fails on TryGetResult AND re-throws idempotently on subsequent TryGetResult/WaitResult.
    PostprocessRequest allNanReq;
    allNanReq.sampleCount = 1;
    allNanReq.outputs.push_back(MakeFloatTensor({kNan, kNan, kNan}, {1, 3}));
    const PostprocessAsyncHandle failedHandle = clsOp.ProcessBatchAsync(allNanReq, *m_stream, *m_pool);
    ASSERT_TRUE(failedHandle.State()->completionEvent->Synchronize());
    PostprocessBatchResult dummyOut;
    EXPECT_THROW(clsOp.TryGetResult(failedHandle, dummyOut), std::runtime_error);
    EXPECT_THROW(clsOp.TryGetResult(failedHandle, dummyOut), std::runtime_error);
    EXPECT_THROW(clsOp.WaitResult(failedHandle), std::runtime_error);

    // 2. YoloV8Det: negative scoreThreshold (-2.0f) with NaN anchor scores must NOT emit classId = -1,
    // while valid negative score (-1.5f) is preserved with classId >= 0.
    YoloV8DetPostprocessor yoloOp;
    Config yoloCfg;
    yoloCfg.Add("scoreThreshold", -2.0f);
    yoloCfg.Add("nmsIouThreshold", 0.45f);
    yoloCfg.Add("maxDetections", 10);
    ASSERT_EQ(ErrorCode::SUCCESS, yoloOp.Configure(yoloCfg));
    // C = 6, A = 2: anchor 0 has all-NaN class scores; anchor 1 has (-1.5, -3.0).
    const std::vector<float> yoloData = {
        20.0f,
        60.0f,  // cx
        20.0f,
        60.0f,  // cy
        10.0f,
        10.0f,  // w
        10.0f,
        10.0f,  // h
        kNan,
        -1.5f,  // class 0
        kNan,
        -3.0f,  // class 1
    };
    PostprocessRequest yoloReq;
    yoloReq.sampleCount = 1;
    yoloReq.outputs.push_back(MakeFloatTensor(yoloData, {1, 6, 2}));
    const PostprocessBatchResult yoloRes = yoloOp.WaitResult(yoloOp.ProcessBatchAsync(yoloReq, *m_stream, *m_pool));
    ASSERT_EQ(1u, yoloRes.size());
    ASSERT_EQ(1u, yoloRes[0].objects.size());
    EXPECT_EQ(0, yoloRes[0].objects[0].classId);
    EXPECT_FLOAT_EQ(-1.5f, yoloRes[0].objects[0].score);

    // 3. Xyxy6Det: NaN score, NaN classId, and out-of-range classId are skipped cleanly.
    Xyxy6DetPostprocessor xyxyOp;
    const std::vector<float> xyxyData = {
        10.0f, 10.0f, 20.0f,  20.0f,  kNan, 0.0f,    // NaN score -> skipped
        30.0f, 30.0f, 40.0f,  40.0f,  0.9f, kNan,    // NaN classId -> skipped
        50.0f, 50.0f, 60.0f,  60.0f,  0.9f, 1e20f,   // out-of-range classId -> skipped
        70.0f, 70.0f, 80.0f,  80.0f,  0.9f, -1e20f,  // out-of-range negative classId -> skipped
        90.0f, 90.0f, 100.0f, 100.0f, 0.8f, 2.0f,    // valid
    };
    PostprocessRequest xyxyReq;
    xyxyReq.sampleCount = 1;
    xyxyReq.outputs.push_back(MakeFloatTensor(xyxyData, {1, 5, 6}));
    const PostprocessBatchResult xyxyRes = xyxyOp.WaitResult(xyxyOp.ProcessBatchAsync(xyxyReq, *m_stream, *m_pool));
    ASSERT_EQ(1u, xyxyRes.size());
    ASSERT_EQ(1u, xyxyRes[0].objects.size());
    EXPECT_EQ(2, xyxyRes[0].objects[0].classId);
    EXPECT_FLOAT_EQ(0.8f, xyxyRes[0].objects[0].score);

    // 4. YoloV8Pose: NaN score anchor skipped cleanly.
    YoloV8PosePostprocessor poseOp;
    const std::size_t A = 2;
    std::vector<float> poseData(8 * A, 0.0f);  // 1 keypoint -> C = 8
    poseData[0 * A + 0] = 20.0f;
    poseData[1 * A + 0] = 20.0f;
    poseData[2 * A + 0] = 10.0f;
    poseData[3 * A + 0] = 10.0f;
    poseData[4 * A + 0] = kNan;  // NaN score -> skipped
    poseData[0 * A + 1] = 60.0f;
    poseData[1 * A + 1] = 60.0f;
    poseData[2 * A + 1] = 10.0f;
    poseData[3 * A + 1] = 10.0f;
    poseData[4 * A + 1] = 0.85f;
    poseData[5 * A + 1] = 61.0f;
    poseData[6 * A + 1] = 62.0f;
    poseData[7 * A + 1] = 0.90f;
    PostprocessRequest poseReq;
    poseReq.sampleCount = 1;
    poseReq.outputs.push_back(MakeFloatTensor(poseData, {1, 8, 2}));
    const PostprocessBatchResult poseRes = poseOp.WaitResult(poseOp.ProcessBatchAsync(poseReq, *m_stream, *m_pool));
    ASSERT_EQ(1u, poseRes.size());
    ASSERT_EQ(1u, poseRes[0].objects.size());
    EXPECT_FLOAT_EQ(0.85f, poseRes[0].objects[0].score);
}

TEST_F(GpuPostprocessorTest, ZeroAnchorYoloV8AndZeroRowXyxy6CpuAndGpuNms) {
    // YoloV8Det zero-anchor [2, 6, 0] on CPU path
    YoloV8DetPostprocessor yoloCpu;
    PostprocessRequest zeroYoloReq;
    zeroYoloReq.sampleCount = 2;
    GpuTensor zeroYoloTensor;
    zeroYoloTensor.dtype = DataType::kFloat32;
    zeroYoloTensor.shape = {2, 6, 0};
    zeroYoloReq.outputs.push_back(zeroYoloTensor);
    const PostprocessBatchResult yoloCpuRes =
        yoloCpu.WaitResult(yoloCpu.ProcessBatchAsync(zeroYoloReq, *m_stream, *m_pool));
    ASSERT_EQ(2u, yoloCpuRes.size());
    EXPECT_TRUE(yoloCpuRes[0].objects.empty());
    EXPECT_TRUE(yoloCpuRes[1].objects.empty());

#if NF_GPU_HAS_CUDA
    // YoloV8Det zero-anchor [2, 6, 0] on GPU NMS path
    YoloV8DetPostprocessor yoloGpu;
    Config gpuCfg;
    gpuCfg.Add("nmsBackend", std::string("gpu"));
    ASSERT_EQ(ErrorCode::SUCCESS, yoloGpu.Configure(gpuCfg));
    const PostprocessBatchResult yoloGpuRes =
        yoloGpu.WaitResult(yoloGpu.ProcessBatchAsync(zeroYoloReq, *m_stream, *m_pool));
    ASSERT_EQ(2u, yoloGpuRes.size());
    EXPECT_TRUE(yoloGpuRes[0].objects.empty());
    EXPECT_TRUE(yoloGpuRes[1].objects.empty());

    // Xyxy6Det zero-row [2, 0, 6] on GPU NMS path
    Xyxy6DetPostprocessor xyxyGpu;
    ASSERT_EQ(ErrorCode::SUCCESS, xyxyGpu.Configure(gpuCfg));
    PostprocessRequest zeroXyxyReq;
    zeroXyxyReq.sampleCount = 2;
    GpuTensor zeroXyxyTensor;
    zeroXyxyTensor.dtype = DataType::kFloat32;
    zeroXyxyTensor.shape = {2, 0, 6};
    zeroXyxyReq.outputs.push_back(zeroXyxyTensor);
    const PostprocessBatchResult xyxyGpuRes =
        xyxyGpu.WaitResult(xyxyGpu.ProcessBatchAsync(zeroXyxyReq, *m_stream, *m_pool));
    ASSERT_EQ(2u, xyxyGpuRes.size());
    EXPECT_TRUE(xyxyGpuRes[0].objects.empty());
    EXPECT_TRUE(xyxyGpuRes[1].objects.empty());
#endif
}

TEST_F(GpuPostprocessorTest, PostprocessGpuNmsRestoresPackedBatch16Identity) {
    const std::size_t batchSize = 16;
    const std::size_t channels = 20;  // 4 box coords + 16 classes
    const std::size_t numAnchors = 8;
    std::vector<float> data(batchSize * channels * numAnchors, 0.0f);

    auto setAnchor =
        [&](std::size_t b, std::size_t a, std::size_t cls, float cx, float cy, float w, float h, float score) {
            float* base = data.data() + b * channels * numAnchors;
            base[0u * numAnchors + a] = cx;
            base[1u * numAnchors + a] = cy;
            base[2u * numAnchors + a] = w;
            base[3u * numAnchors + a] = h;
            base[(4u + cls) * numAnchors + a] = score;
        };

    for (std::size_t b = 0; b < batchSize; ++b) {
        const float cx = 20.0f + static_cast<float>(b) * 10.0f;
        const float cy = 30.0f + static_cast<float>(b) * 5.0f;
        const float topScore = 0.90f - static_cast<float>(b) * 0.01f;
        setAnchor(b, 0u, b, cx, cy, 8.0f, 8.0f, topScore);
        setAnchor(b, 1u, b, cx + 0.5f, cy + 0.5f, 8.0f, 8.0f, topScore - 0.15f);
        setAnchor(b, 2u, b, cx + 50.0f, cy + 50.0f, 8.0f, 8.0f, 0.10f);
    }

    GpuTensor tensor = MakeTypedTensor(data,
                                       {static_cast<std::int64_t>(batchSize),
                                        static_cast<std::int64_t>(channels),
                                        static_cast<std::int64_t>(numAnchors)},
                                       DataType::kFloat32,
                                       "output0");

    Config cfg;
    cfg.Add("scoreThreshold", 0.25f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 16);
#if NF_GPU_HAS_CUDA
    cfg.Add("nmsBackend", std::string("gpu"));
#else
    cfg.Add("nmsBackend", std::string("cpu"));
#endif

    YoloV8DetPostprocessor op;
    ASSERT_EQ(ErrorCode::SUCCESS, op.Configure(cfg));

    PostprocessRequest req;
    req.outputs = {tensor};
    req.sampleCount = batchSize;
    req.modelName = "packed16";

    const PostprocessBatchResult out = op.WaitResult(op.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(batchSize, out.size());
    for (std::size_t b = 0; b < batchSize; ++b) {
        ASSERT_EQ(1u, out[b].objects.size()) << "slot " << b;
        EXPECT_EQ(static_cast<int>(b), out[b].objects[0].classId);
        EXPECT_NEAR(0.90f - static_cast<float>(b) * 0.01f, out[b].objects[0].score, 1e-4f);
    }
}

TEST_F(GpuPostprocessorTest, YoloV8GpuAndCpuMatchOnLargeTensor25000Anchors) {
    const std::size_t batchSize = 2;
    const std::size_t channels = 20;  // 4 box + 16 classes
    const std::size_t numAnchors = 25000;
    std::vector<float> data(batchSize * channels * numAnchors, 0.0f);

    auto setAnchor =
        [&](std::size_t b, std::size_t a, std::size_t cls, float cx, float cy, float w, float h, float score) {
            float* base = data.data() + b * channels * numAnchors;
            base[0u * numAnchors + a] = cx;
            base[1u * numAnchors + a] = cy;
            base[2u * numAnchors + a] = w;
            base[3u * numAnchors + a] = h;
            base[(4u + cls) * numAnchors + a] = score;
        };

    setAnchor(0u, 0u, 0u, 10.0f, 10.0f, 4.0f, 4.0f, 0.90f);
    setAnchor(0u, 1u, 0u, 10.5f, 10.5f, 4.0f, 4.0f, 0.80f);
    setAnchor(0u, 2u, 1u, 10.5f, 10.5f, 4.0f, 4.0f, 0.85f);
    setAnchor(0u, numAnchors - 1u, 15u, 100.0f, 100.0f, 20.0f, 10.0f, 0.70f);

    setAnchor(1u, 0u, 0u, 30.0f, 30.0f, 6.0f, 6.0f, 0.95f);
    setAnchor(1u, 1u, 0u, 30.5f, 30.5f, 6.0f, 6.0f, 0.85f);
    setAnchor(1u, 2u, 1u, 30.5f, 30.5f, 6.0f, 6.0f, 0.80f);
    setAnchor(1u, numAnchors - 1u, 15u, 200.0f, 200.0f, 10.0f, 20.0f, 0.75f);

    GpuTensor tensor = MakeTypedTensor(data,
                                       {static_cast<std::int64_t>(batchSize),
                                        static_cast<std::int64_t>(channels),
                                        static_cast<std::int64_t>(numAnchors)},
                                       DataType::kFloat32,
                                       "output0");

    auto runMode = [&](const std::string& backend) {
        Config cfg;
        cfg.Add("scoreThreshold", 0.5f);
        cfg.Add("nmsIouThreshold", 0.45f);
        cfg.Add("maxDetections", 10);
        cfg.Add("nmsBackend", backend);
        YoloV8DetPostprocessor op;
        EXPECT_EQ(ErrorCode::SUCCESS, op.Configure(cfg));
        PostprocessRequest req;
        req.outputs = {tensor};
        req.sampleCount = batchSize;
        return op.WaitResult(op.ProcessBatchAsync(req, *m_stream, *m_pool));
    };

    const PostprocessBatchResult cpuOut = runMode("cpu");
    ASSERT_EQ(batchSize, cpuOut.size());
    for (std::size_t b = 0; b < batchSize; ++b) {
        ASSERT_EQ(3u, cpuOut[b].objects.size());
    }
#if NF_GPU_HAS_CUDA
    const PostprocessBatchResult gpuOut = runMode("gpu");
    ASSERT_EQ(batchSize, gpuOut.size());
    for (std::size_t b = 0; b < batchSize; ++b) {
        ASSERT_EQ(cpuOut[b].objects.size(), gpuOut[b].objects.size());
        for (std::size_t i = 0; i < cpuOut[b].objects.size(); ++i) {
            EXPECT_EQ(cpuOut[b].objects[i].classId, gpuOut[b].objects[i].classId);
            EXPECT_FLOAT_EQ(cpuOut[b].objects[i].score, gpuOut[b].objects[i].score);
            EXPECT_FLOAT_EQ(cpuOut[b].objects[i].box.x1, gpuOut[b].objects[i].box.x1);
            EXPECT_FLOAT_EQ(cpuOut[b].objects[i].box.y1, gpuOut[b].objects[i].box.y1);
            EXPECT_FLOAT_EQ(cpuOut[b].objects[i].box.x2, gpuOut[b].objects[i].box.x2);
            EXPECT_FLOAT_EQ(cpuOut[b].objects[i].box.y2, gpuOut[b].objects[i].box.y2);
        }
    }
#endif
}

#if NF_GPU_HAS_CUDA
TEST_F(GpuPostprocessorTest, GpuNmsKernelMatchesCpuBoxOpsApplyNmsForBatchedCandidates) {
    const std::size_t batchSize = 2;
    const std::size_t numRows = 256;
    const std::size_t maxDetections = 32;
    const float scoreThreshold = 0.25f;
    const float iouThreshold = 0.45f;

    std::vector<float> rows(batchSize * numRows * 6u, 0.0f);
    std::vector<std::vector<BoundingBox>> boxesPerBatch(batchSize);
    std::vector<std::vector<float>> scoresPerBatch(batchSize);
    std::vector<std::vector<int>> classesPerBatch(batchSize);

    std::uint32_t state = 0x12345678u;
    auto nextFloat = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    };

    for (std::size_t b = 0; b < batchSize; ++b) {
        float* base = rows.data() + b * numRows * 6u;
        for (std::size_t i = 0; i < numRows; ++i) {
            const float cx = nextFloat() * 640.0f;
            const float cy = nextFloat() * 640.0f;
            const float w = 24.0f + nextFloat() * 140.0f;
            const float h = 24.0f + nextFloat() * 140.0f;
            const float score = nextFloat();
            const int cls = static_cast<int>(nextFloat() * 5.0f) % 5;

            BoundingBox box{cx - 0.5f * w, cy - 0.5f * h, cx + 0.5f * w, cy + 0.5f * h};
            boxesPerBatch[b].push_back(box);
            scoresPerBatch[b].push_back(score);
            classesPerBatch[b].push_back(cls);

            float* row = base + i * 6u;
            row[0] = box.x1;
            row[1] = box.y1;
            row[2] = box.x2;
            row[3] = box.y2;
            row[4] = score;
            row[5] = static_cast<float>(cls);
        }
    }

    auto candidates = GpuBuffer::Allocate(rows.size() * sizeof(float), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, candidates);
    ASSERT_TRUE(candidates->CopyFromHost(rows.data(), rows.size() * sizeof(float)));

    std::vector<unsigned int> hostCounts(batchSize, static_cast<unsigned int>(numRows));
    auto counts = GpuBuffer::Allocate(hostCounts.size() * sizeof(unsigned int), 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, counts);
    ASSERT_TRUE(counts->CopyFromHost(hostCounts.data(), hostCounts.size() * sizeof(unsigned int)));

    const std::size_t keptStrideFloats = maxDetections * 6u;
    const std::size_t workspaceBytes = cuda::NmsWorkspaceBytes(batchSize, numRows, maxDetections);
    auto kept = GpuBuffer::Allocate(batchSize * keptStrideFloats * sizeof(float), 0, MemoryType::kDevice);
    auto keptCounts = GpuBuffer::Allocate(batchSize * sizeof(unsigned int), 0, MemoryType::kDevice);
    auto workspace = GpuBuffer::Allocate(workspaceBytes, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, kept);
    ASSERT_NE(nullptr, keptCounts);
    ASSERT_NE(nullptr, workspace);

    cudaStream_t rawStream = static_cast<cudaStream_t>(m_stream->NativeHandle());
    const cudaError_t err = cuda::LaunchNms(static_cast<const float*>(candidates->Data()),
                                            static_cast<const unsigned int*>(counts->Data()),
                                            numRows * 6u,
                                            batchSize,
                                            numRows,
                                            scoreThreshold,
                                            iouThreshold,
                                            maxDetections,
                                            static_cast<float*>(kept->Data()),
                                            static_cast<unsigned int*>(keptCounts->Data()),
                                            workspace->Data(),
                                            workspaceBytes,
                                            rawStream);
    ASSERT_EQ(cudaSuccess, err) << cudaGetErrorString(err);
    ASSERT_TRUE(m_stream->Synchronize());

    std::vector<unsigned int> hostKeptCounts(batchSize, 0u);
    std::vector<float> hostKept(batchSize * keptStrideFloats, 0.0f);
    ASSERT_TRUE(
        keptCounts->CopyToHost(hostKeptCounts.data(), hostKeptCounts.size() * sizeof(unsigned int), m_stream.get()));
    ASSERT_TRUE(kept->CopyToHost(hostKept.data(), hostKept.size() * sizeof(float), m_stream.get()));
    ASSERT_TRUE(m_stream->Synchronize());

    for (std::size_t b = 0; b < batchSize; ++b) {
        const std::vector<std::size_t> keptIdx = BoxOps::ApplyNms(
            boxesPerBatch[b], scoresPerBatch[b], scoreThreshold, iouThreshold, maxDetections, &classesPerBatch[b]);
        ASSERT_EQ(keptIdx.size(), static_cast<std::size_t>(hostKeptCounts[b])) << "batch " << b;
        const float* base = hostKept.data() + b * keptStrideFloats;
        for (std::size_t i = 0; i < keptIdx.size(); ++i) {
            const std::size_t idx = keptIdx[i];
            const float* row = base + i * 6u;
            EXPECT_EQ(classesPerBatch[b][idx], static_cast<int>(std::lround(row[5]))) << "batch " << b << " item " << i;
            EXPECT_FLOAT_EQ(scoresPerBatch[b][idx], row[4]) << "batch " << b << " item " << i;
            EXPECT_FLOAT_EQ(boxesPerBatch[b][idx].x1, row[0]);
            EXPECT_FLOAT_EQ(boxesPerBatch[b][idx].y1, row[1]);
            EXPECT_FLOAT_EQ(boxesPerBatch[b][idx].x2, row[2]);
            EXPECT_FLOAT_EQ(boxesPerBatch[b][idx].y2, row[3]);
        }
    }
}
#endif

TEST_F(GpuPostprocessorTest, ValidatesShape0MismatchXyxy62DBatchAndUnsupportedNmsBackend) {
    // 1. Rejects unsupported nmsBackend values cleanly in Configure().
    {
        YoloV8DetPostprocessor op;
        Config badAuto;
        badAuto.Add("nmsBackend", std::string("auto"));
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(badAuto));
        Config badBogus;
        badBogus.Add("nmsBackend", std::string("bogus"));
        EXPECT_EQ(ErrorCode::FAILURE, op.Configure(badBogus));
    }

    // 2. xyxy6 2D [2, 6] with sampleCount == 2 must throw explicitly.
    {
        Xyxy6DetPostprocessor op;
        Config cfg;
        ASSERT_EQ(ErrorCode::SUCCESS, op.Configure(cfg));
        GpuTensor packed = MakeTypedTensor(std::vector<float>(12u, 0.0f), {2, 6}, DataType::kFloat32, "dets");
        PostprocessRequest req;
        req.outputs = {packed};
        req.sampleCount = 2;
        EXPECT_THROW(op.WaitResult(op.ProcessBatchAsync(req, *m_stream, *m_pool)), std::runtime_error);
    }

    // 3. yolov8 shape[0] mismatch (tensor B=2 vs sampleCount=3) must throw.
    {
        YoloV8DetPostprocessor op;
        Config cfg;
        ASSERT_EQ(ErrorCode::SUCCESS, op.Configure(cfg));
        GpuTensor packed =
            MakeTypedTensor(std::vector<float>(2u * 5u * 2u, 0.0f), {2, 5, 2}, DataType::kFloat32, "out");
        PostprocessRequest req;
        req.outputs = {packed};
        req.sampleCount = 3;
        EXPECT_THROW(op.ProcessBatchAsync(req, *m_stream, *m_pool), std::runtime_error);
    }
}

TEST_F(GpuPostprocessorTest, YoloV8PoseBatch3DecodeAndOverlappingNms) {
    const std::size_t kBatch = 3;
    const std::size_t kChannels = 56;  // 4 box + 1 person score + 17*3 keypoints
    const std::size_t kAnchors = 4;
    const std::size_t kKpts = 17;

    std::vector<float> data(kBatch * kChannels * kAnchors, 0.0f);
    auto setPoseAnchor = [&](std::size_t b,
                             std::size_t a,
                             float cx,
                             float cy,
                             float w,
                             float h,
                             float score,
                             float kx0,
                             float ky0,
                             float ks0) {
        float* base = data.data() + b * kChannels * kAnchors;
        base[0u * kAnchors + a] = cx;
        base[1u * kAnchors + a] = cy;
        base[2u * kAnchors + a] = w;
        base[3u * kAnchors + a] = h;
        base[4u * kAnchors + a] = score;
        for (std::size_t k = 0; k < kKpts; ++k) {
            const std::size_t ch = 5u + 3u * k;
            base[ch * kAnchors + a] = kx0 + static_cast<float>(k);
            base[(ch + 1u) * kAnchors + a] = ky0 + 2.0f * static_cast<float>(k);
            base[(ch + 2u) * kAnchors + a] = ks0 + 0.01f * static_cast<float>(k);
        }
    };

    const float expectedScores[kBatch] = {0.90f, 0.80f, 0.70f};
    for (std::size_t b = 0; b < kBatch; ++b) {
        const float shift = 100.0f * static_cast<float>(b);
        setPoseAnchor(b,
                      0u,
                      100.0f + shift,
                      120.0f + shift,
                      40.0f,
                      60.0f,
                      expectedScores[b],
                      100.0f + shift,
                      125.0f + shift,
                      0.50f + 0.10f * static_cast<float>(b));
        setPoseAnchor(
            b, 1u, 101.0f + shift, 121.0f + shift, 40.0f, 60.0f, expectedScores[b] - 0.10f, 200.0f, 200.0f, 0.40f);
        setPoseAnchor(b, 2u, 300.0f, 300.0f, 20.0f, 20.0f, 0.10f, 300.0f, 300.0f, 0.10f);
    }

    GpuTensor tensor = MakeTypedTensor(
        data,
        {static_cast<std::int64_t>(kBatch), static_cast<std::int64_t>(kChannels), static_cast<std::int64_t>(kAnchors)},
        DataType::kFloat32,
        "pose");

    YoloV8PosePostprocessor op;
    Config cfg;
    cfg.Add("scoreThreshold", 0.25f);
    cfg.Add("nmsIouThreshold", 0.45f);
    cfg.Add("maxDetections", 100);
    ASSERT_EQ(ErrorCode::SUCCESS, op.Configure(cfg));

    PostprocessRequest req;
    req.outputs = {tensor};
    req.sampleCount = kBatch;
    req.modelName = "pose_b3";

    const PostprocessBatchResult out = op.WaitResult(op.ProcessBatchAsync(req, *m_stream, *m_pool));
    ASSERT_EQ(kBatch, out.size());
    for (std::size_t b = 0; b < kBatch; ++b) {
        ASSERT_EQ(1u, out[b].objects.size()) << "slot " << b;
        const ObjectInfo& pose = out[b].objects[0];
        const float shift = 100.0f * static_cast<float>(b);
        EXPECT_NEAR(expectedScores[b], pose.score, 1e-5f);
        EXPECT_NEAR(80.0f + shift, pose.box.x1, 1e-4f);
        EXPECT_NEAR(90.0f + shift, pose.box.y1, 1e-4f);
        EXPECT_NEAR(120.0f + shift, pose.box.x2, 1e-4f);
        EXPECT_NEAR(150.0f + shift, pose.box.y2, 1e-4f);
        ASSERT_EQ(kKpts, pose.keypoints.size());
        EXPECT_NEAR(100.0f + shift, pose.keypoints[0].x, 1e-4f);
        EXPECT_NEAR(125.0f + shift, pose.keypoints[0].y, 1e-4f);
        EXPECT_NEAR(116.0f + shift, pose.keypoints[16].x, 1e-4f);
        EXPECT_NEAR(157.0f + shift, pose.keypoints[16].y, 1e-4f);
    }
}

#if NF_GPU_HAS_TENSORRT
namespace {

constexpr std::size_t kTrtPoseImageSize = 640;
constexpr std::size_t kTrtPoseImagePlane = kTrtPoseImageSize * kTrtPoseImageSize;
constexpr std::size_t kTrtPoseImageBytes = kTrtPoseImagePlane * 3;
constexpr std::size_t kTrtPoseInputElements = 3 * kTrtPoseImagePlane;

std::string GetEnvString(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

bool FileExists(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return file.good();
}

std::string LocateAsset(const char* envName, const std::string& relativePath) {
    const std::string envVal = GetEnvString(envName);
    if (!envVal.empty()) {
        return envVal;
    }
    const std::array<std::string, 4> prefixes = {"", "../", "../../", "../../../"};
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
        const std::string candidate = prefixes[i] + relativePath;
        if (FileExists(candidate)) {
            return candidate;
        }
    }
    return std::string();
}

std::vector<unsigned char> ReadBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.good()) {
        return std::vector<unsigned char>();
    }
    const std::streamoff size = static_cast<std::streamoff>(file.tellg());
    if (size <= 0) {
        return std::vector<unsigned char>();
    }
    file.seekg(0, std::ios::beg);
    std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
    if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) {
        return std::vector<unsigned char>();
    }
    return bytes;
}

std::vector<float> BuildPoseImageNchw(const std::vector<unsigned char>& rgb, bool mirror) {
    std::vector<float> nchw(kTrtPoseInputElements, 0.0f);
    for (std::size_t y = 0; y < kTrtPoseImageSize; ++y) {
        for (std::size_t x = 0; x < kTrtPoseImageSize; ++x) {
            const std::size_t srcX = mirror ? (kTrtPoseImageSize - 1u - x) : x;
            const std::size_t pixel = (y * kTrtPoseImageSize + srcX) * 3u;
            const std::size_t offset = y * kTrtPoseImageSize + x;
            for (std::size_t c = 0; c < 3u; ++c) {
                nchw[c * kTrtPoseImagePlane + offset] = static_cast<float>(rgb[pixel + c]) * (1.0f / 255.0f);
            }
        }
    }
    return nchw;
}

}  // namespace

TEST_F(GpuPostprocessorTest, DynamicTrtPoseGoldenBatchesMatchB1) {
    const std::string enginePath =
        LocateAsset("NF_GPU_TENSORRT_POSE_DYNAMIC_ENGINE", "third_party/yolov8n-pose_dynamic.engine");
    if (enginePath.empty()) {
        GTEST_SKIP() << "No dynamic pose engine available";
    }
    const std::string imagePath = LocateAsset("NF_GPU_TENSORRT_POSE_TEST_IMAGE", "third_party/bus_640x640.rgb");
    if (imagePath.empty()) {
        GTEST_SKIP() << "No pose fixture image available";
    }
    const std::vector<unsigned char> rgb = ReadBinaryFile(imagePath);
    ASSERT_EQ(kTrtPoseImageBytes, rgb.size());
    const std::vector<std::vector<float>> frames = {BuildPoseImageNchw(rgb, false), BuildPoseImageNchw(rgb, true)};

    ModelEngine model;
    ModelEngineConfig modelCfg;
    modelCfg.backend = "tensorrt";
    modelCfg.modelPath = enginePath;
    modelCfg.deviceId = 0;
    modelCfg.maxBatchSize = 8;
    ASSERT_EQ(ErrorCode::SUCCESS, model.LoadModel(modelCfg)) << model.GetLastError();
    std::unique_ptr<InferContext> ctx = model.CreateContext();
    ASSERT_NE(nullptr, ctx.get()) << model.GetLastError();

    YoloV8PosePostprocessor poseOp;
    Config postCfg;
    postCfg.Add("scoreThreshold", 0.5f);
    postCfg.Add("nmsIouThreshold", 0.45f);
    postCfg.Add("maxDetections", 100);
    ASSERT_EQ(ErrorCode::SUCCESS, poseOp.Configure(postCfg));

    auto runBatch = [&](const std::vector<std::size_t>& indices) {
        const std::size_t batch = indices.size();
        std::vector<float> host(batch * kTrtPoseInputElements, 0.0f);
        for (std::size_t b = 0; b < batch; ++b) {
            std::copy(frames[indices[b]].begin(),
                      frames[indices[b]].end(),
                      host.begin() + static_cast<std::ptrdiff_t>(b * kTrtPoseInputElements));
        }
        GpuTensor in;
        in.name = model.GetInputSpecs()[0].name;
        in.shape = {static_cast<std::int64_t>(batch), 3, 640, 640};
        in.dtype = DataType::kFloat32;
        in.buffer = GpuBuffer::Allocate(host.size() * sizeof(float), 0, MemoryType::kDevice);
        EXPECT_TRUE(in.buffer->CopyFromHost(host.data(), host.size() * sizeof(float)));

        std::vector<GpuTensor> outputs;
        EXPECT_EQ(ErrorCode::SUCCESS, ctx->InferAsync(std::vector<GpuTensor>(1, in), outputs));
        EXPECT_EQ(ErrorCode::SUCCESS, ctx->Wait());
        PostprocessRequest req;
        req.outputs = outputs;
        req.sampleCount = batch;
        req.modelName = "yolov8n-pose";
        return poseOp.WaitResult(poseOp.ProcessBatchAsync(req, ctx->GetStream(), ctx->GetMemoryPool()));
    };

    const PostprocessBatchResult ref0 = runBatch({0});
    const PostprocessBatchResult ref1 = runBatch({1});
    ASSERT_EQ(1u, ref0.size());
    ASSERT_EQ(1u, ref1.size());
    ASSERT_FALSE(ref0[0].objects.empty());

    const PostprocessBatchResult batch4 = runBatch({0, 1, 0, 1});
    ASSERT_EQ(4u, batch4.size());
    for (std::size_t b = 0; b < 4u; ++b) {
        const std::vector<ObjectInfo>& expected = (b % 2u == 0u) ? ref0[0].objects : ref1[0].objects;
        const std::vector<ObjectInfo>& actual = batch4[b].objects;
        ASSERT_EQ(expected.size(), actual.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(expected[i].score, actual[i].score, 0.01f);
            EXPECT_NEAR(expected[i].box.x1, actual[i].box.x1, 0.5f);
            EXPECT_NEAR(expected[i].box.y1, actual[i].box.y1, 0.5f);
            EXPECT_NEAR(expected[i].box.x2, actual[i].box.x2, 0.5f);
            EXPECT_NEAR(expected[i].box.y2, actual[i].box.y2, 0.5f);
            ASSERT_EQ(expected[i].keypoints.size(), actual[i].keypoints.size());
            for (std::size_t k = 0; k < expected[i].keypoints.size(); ++k) {
                EXPECT_NEAR(expected[i].keypoints[k].x, actual[i].keypoints[k].x, 0.5f);
                EXPECT_NEAR(expected[i].keypoints[k].y, actual[i].keypoints[k].y, 0.5f);
            }
        }
    }
}
#endif

}  // namespace
}  // namespace gpu
}  // namespace nexusflow

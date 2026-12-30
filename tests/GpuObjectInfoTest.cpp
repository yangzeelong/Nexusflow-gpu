#include "core/GpuDevice.hpp"
#include "core/GpuStream.hpp"
#include "core/StreamSignal.hpp"
#include "geometry/BoxOps.hpp"
#include "geometry/CoordTransform.hpp"
#include "geometry/GeometryTypes.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/framework/ConfigReader.hpp"
#include "processing/FrameBatcher.hpp"

#include <nexusflow/Config.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

namespace nexusflow {
namespace gpu {
namespace {

static_assert(std::is_same<FrameResultBatch, std::vector<FrameResult>>::value,
              "FrameResultBatch must be a std::vector<FrameResult> alias");

GpuFrame MakeEpochFrame(std::uint64_t frameIndex,
                        std::uint32_t routeId,
                        std::uint64_t routeEpoch,
                        std::shared_ptr<FrameRecord>* outRecord = nullptr) {
    GpuFrame frame;
    frame.stamp.key.sourceId = routeId;
    frame.stamp.key.epoch = 1;
    frame.stamp.key.frameIndex = frameIndex;
    frame.stamp.key.routeEpoch = routeEpoch;
    frame.stamp.ptsUs = static_cast<std::int64_t>(frameIndex) * 1000;
    frame.frameId = frameIndex;
    frame.streamId = routeId;
    frame.ptsUs = frame.stamp.ptsUs;
    frame.width = 64;
    frame.height = 48;
    frame.pitch = 64;
    frame.format = PixelFormat::kRGB8;

    auto record = std::make_shared<FrameRecord>();
    record->stamp = frame.stamp;
    record->width = frame.width;
    record->height = frame.height;
    record->pitch = frame.pitch;
    record->format = frame.format;
    frame.frameRef = record;
    if (outRecord != nullptr) {
        *outRecord = record;
    }
    return frame;
}

// ============================================================================
// Geometry Layer: CoordTransform, GeometryTypes, BoxOps
// ============================================================================

TEST(GpuObjectInfoTest, GeometryTypesDefaultsAndCoordTransformMapping) {
    BoundingBox box;
    EXPECT_FLOAT_EQ(0.0f, box.x1);
    EXPECT_FLOAT_EQ(0.0f, box.y1);
    EXPECT_FLOAT_EQ(0.0f, box.x2);
    EXPECT_FLOAT_EQ(0.0f, box.y2);

    Keypoint kp;
    EXPECT_FLOAT_EQ(0.0f, kp.x);
    EXPECT_FLOAT_EQ(0.0f, kp.y);
    EXPECT_FLOAT_EQ(0.0f, kp.score);

    CropRect crop;
    EXPECT_EQ(0u, crop.frameIndex);
    EXPECT_EQ(0, crop.x);
    EXPECT_EQ(0, crop.y);
    EXPECT_EQ(0, crop.width);
    EXPECT_EQ(0, crop.height);

    CoordTransform transform;
    EXPECT_EQ(0, transform.srcWidth);
    EXPECT_EQ(0, transform.srcHeight);
    EXPECT_EQ(0, transform.dstWidth);
    EXPECT_EQ(0, transform.dstHeight);
    EXPECT_FLOAT_EQ(1.0f, transform.scaleX);
    EXPECT_FLOAT_EQ(1.0f, transform.scaleY);
    EXPECT_FLOAT_EQ(0.0f, transform.offsetX);
    EXPECT_FLOAT_EQ(0.0f, transform.offsetY);

    transform.scaleX = 2.0f;
    transform.scaleY = 0.5f;
    transform.offsetX = 10.0f;
    transform.offsetY = 20.0f;
    float x1 = 1.0f;
    float y1 = 4.0f;
    float x2 = 5.0f;
    float y2 = 12.0f;
    transform.MapBoxToSource(x1, y1, x2, y2);
    EXPECT_FLOAT_EQ(12.0f, x1);
    EXPECT_FLOAT_EQ(22.0f, y1);
    EXPECT_FLOAT_EQ(20.0f, x2);
    EXPECT_FLOAT_EQ(26.0f, y2);

    float px = 3.0f;
    float py = 8.0f;
    transform.MapPointToSource(px, py);
    EXPECT_FLOAT_EQ(16.0f, px);
    EXPECT_FLOAT_EQ(24.0f, py);
}

TEST(GpuObjectInfoTest, BoxOpsComputeIoUHandlesNormalAndDegenerateBoxes) {
    const BoundingBox a{0.0f, 0.0f, 10.0f, 10.0f};
    const BoundingBox same{0.0f, 0.0f, 10.0f, 10.0f};
    const BoundingBox halfOverlap{5.0f, 0.0f, 15.0f, 10.0f};
    const BoundingBox touching{10.0f, 0.0f, 20.0f, 10.0f};
    const BoundingBox disjoint{20.0f, 20.0f, 30.0f, 30.0f};
    const BoundingBox zeroArea{0.0f, 0.0f, 0.0f, 10.0f};
    const BoundingBox inverted{10.0f, 10.0f, 0.0f, 0.0f};
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    const BoundingBox nanBox{nanVal, 0.0f, 10.0f, 10.0f};
    const BoundingBox infBox{0.0f, 0.0f, infVal, 10.0f};

    EXPECT_FLOAT_EQ(1.0f, BoxOps::ComputeIoU(a, same));
    // Intersection = 50, union = 100 + 100 - 50 = 150 -> 1/3.
    EXPECT_NEAR(1.0f / 3.0f, BoxOps::ComputeIoU(a, halfOverlap), 1e-6f);
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(a, touching));
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(a, disjoint));
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(a, zeroArea));
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(a, inverted));
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(inverted, inverted));
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(a, nanBox));
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(nanBox, a));
    EXPECT_FLOAT_EQ(0.0f, BoxOps::ComputeIoU(a, infBox));
}

TEST(GpuObjectInfoTest, BoxOpsApplyNmsIndicesClassAwareAgnosticAndEdgeCases) {
    const std::vector<BoundingBox> boxes = {
        {0.0f, 0.0f, 10.0f, 10.0f},   // 0: score 0.80, class 0
        {1.0f, 1.0f, 10.0f, 10.0f},   // 1: score 0.90, class 0 (highest; suppresses 0 & 2 if agnostic)
        {0.5f, 0.5f, 10.0f, 10.0f},   // 2: score 0.85, class 1 (different class)
        {50.0f, 50.0f, 60.0f, 60.0f}  // 3: score 0.85, class 1 (tie with 2; deterministic index order 2 < 3)
    };
    const std::vector<float> scores = {0.80f, 0.90f, 0.85f, 0.85f};
    const std::vector<int> classIds = {0, 0, 1, 1};

    // Class-aware: keep 1 (0.90, c0), 2 (0.85, c1), 3 (0.85, c1); suppress 0 (overlaps 1, same class).
    const std::vector<std::size_t> classAware = BoxOps::ApplyNmsIndices(boxes, scores, 0.5f, 10, &classIds);
    ASSERT_EQ(3u, classAware.size());
    EXPECT_EQ(1u, classAware[0]);
    EXPECT_EQ(2u, classAware[1]);
    EXPECT_EQ(3u, classAware[2]);

    // Class-agnostic: 1 (0.90) also suppresses 2 (0.85) because IoU > 0.5.
    const std::vector<std::size_t> classAgnostic = BoxOps::ApplyNmsIndices(boxes, scores, 0.5f, 10, nullptr);
    ASSERT_EQ(2u, classAgnostic.size());
    EXPECT_EQ(1u, classAgnostic[0]);
    EXPECT_EQ(3u, classAgnostic[1]);

    // maxDetections cap.
    const std::vector<std::size_t> capped = BoxOps::ApplyNmsIndices(boxes, scores, 0.5f, 2, &classIds);
    ASSERT_EQ(2u, capped.size());
    EXPECT_EQ(1u, capped[0]);
    EXPECT_EQ(2u, capped[1]);

    // maxDetections == 0 and empty input.
    EXPECT_TRUE(BoxOps::ApplyNmsIndices(boxes, scores, 0.5f, 0, &classIds).empty());
    EXPECT_TRUE(BoxOps::ApplyNmsIndices({}, {}, 0.5f, 10, nullptr).empty());

    // Size mismatch returns empty safely.
    const std::vector<float> shortScores = {0.9f};
    EXPECT_TRUE(BoxOps::ApplyNmsIndices(boxes, shortScores, 0.5f, 10, nullptr).empty());
    const std::vector<int> shortClasses = {0};
    EXPECT_TRUE(BoxOps::ApplyNmsIndices(boxes, scores, 0.5f, 10, &shortClasses).empty());

    // NaN / Inf scores are safely skipped without breaking sort ordering.
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    const std::vector<float> dirtyScores = {nanVal, 0.7f, infVal, 0.7f};
    const std::vector<std::size_t> cleanKept = BoxOps::ApplyNmsIndices(boxes, dirtyScores, 0.5f, 10, nullptr);
    ASSERT_EQ(2u, cleanKept.size());
    EXPECT_EQ(1u, cleanKept[0]);
    EXPECT_EQ(3u, cleanKept[1]);

    // Score-thresholded ApplyNms filters below threshold before NMS.
    const std::vector<std::size_t> threshKept = BoxOps::ApplyNms(boxes, scores, 0.85f, 0.5f, 10, &classIds);
    ASSERT_EQ(3u, threshKept.size());
    EXPECT_EQ(1u, threshKept[0]);
    EXPECT_EQ(2u, threshKept[1]);
    EXPECT_EQ(3u, threshKept[2]);

    const std::vector<std::size_t> highThresh = BoxOps::ApplyNms(boxes, scores, 0.88f, 0.5f, 10, &classIds);
    ASSERT_EQ(1u, highThresh.size());
    EXPECT_EQ(1u, highThresh[0]);
    EXPECT_TRUE(BoxOps::ApplyNms(boxes, scores, nanVal, 0.5f, 10, &classIds).empty());
    EXPECT_TRUE(BoxOps::ApplyNmsIndices(boxes, scores, nanVal, 10, &classIds).empty());
    EXPECT_TRUE(BoxOps::ApplyNms(boxes, scores, 0.0f, nanVal, 10, &classIds).empty());
}

// ============================================================================
// Unified Data Contract: AttrInfo, ObjectInfo, FrameResult, FrameResultBatch
// ============================================================================

TEST(GpuObjectInfoTest, ObjectInfoAndFrameResultDefaultsAndHierarchy) {
    AttrInfo defaultAttr;
    EXPECT_TRUE(defaultAttr.modelName.empty());
    EXPECT_TRUE(defaultAttr.modelVersion.empty());
    EXPECT_EQ(-1, defaultAttr.classId);
    EXPECT_TRUE(defaultAttr.label.empty());
    EXPECT_FLOAT_EQ(0.0f, defaultAttr.score);
    EXPECT_TRUE(defaultAttr.scores.empty());
    EXPECT_TRUE(defaultAttr.feature.empty());

    ObjectInfo defaultObj;
    EXPECT_EQ(-1, defaultObj.classId);
    EXPECT_TRUE(defaultObj.label.empty());
    EXPECT_FLOAT_EQ(0.0f, defaultObj.score);
    EXPECT_EQ(-1, defaultObj.trackId);
    EXPECT_EQ(-1, defaultObj.parentIndex);
    EXPECT_TRUE(defaultObj.modelName.empty());
    EXPECT_TRUE(defaultObj.modelVersion.empty());
    EXPECT_TRUE(defaultObj.keypoints.empty());
    EXPECT_TRUE(defaultObj.attrs.empty());

    FrameResult frame;
    EXPECT_EQ(0u, frame.routeId);
    EXPECT_EQ(0u, frame.stamp.key.frameIndex);
    EXPECT_EQ(nullptr, frame.frameRef.get());
    EXPECT_EQ(0, frame.frameWidth);
    EXPECT_EQ(0, frame.frameHeight);
    EXPECT_TRUE(frame.objects.empty());
    EXPECT_TRUE(frame.attrs.empty());

    auto record = std::make_shared<FrameRecord>();
    record->width = 1920;
    record->height = 1080;

    frame.routeId = 3;
    frame.stamp.key.sourceId = 3;
    frame.stamp.key.epoch = 2;
    frame.stamp.key.frameIndex = 42;
    frame.stamp.key.routeEpoch = 5;
    frame.stamp.ptsUs = 1680000;
    frame.frameRef = record;
    frame.frameWidth = 1920;
    frame.frameHeight = 1080;

    // Frame-level attribute (e.g. scene classification).
    AttrInfo sceneAttr;
    sceneAttr.modelName = "SceneCls";
    sceneAttr.modelVersion = "v1";
    sceneAttr.classId = 2;
    sceneAttr.label = "indoor";
    sceneAttr.score = 0.91f;
    sceneAttr.scores = {0.04f, 0.05f, 0.91f};
    frame.attrs.push_back(sceneAttr);

    // Top-level object (index 0, parentIndex == -1).
    ObjectInfo vehicle;
    vehicle.box = {100.0f, 50.0f, 400.0f, 300.0f};
    vehicle.classId = 2;
    vehicle.label = "car";
    vehicle.score = 0.92f;
    vehicle.trackId = 7;
    vehicle.parentIndex = -1;
    vehicle.modelName = "VehicleDet";
    vehicle.modelVersion = "v1";
    frame.objects.push_back(vehicle);

    // Child ROI object appended flatly with parentIndex == 0.
    ObjectInfo plate;
    plate.box = {210.0f, 220.0f, 290.0f, 250.0f};
    plate.classId = 0;
    plate.label = "plate";
    plate.score = 0.89f;
    plate.parentIndex = 0;
    plate.modelName = "PlateDet";
    plate.modelVersion = "v1";
    AttrInfo ocrAttr;
    ocrAttr.modelName = "PlateOcr";
    ocrAttr.label = "ABC1234";
    ocrAttr.score = 0.97f;
    ocrAttr.feature = {0.1f, 0.2f, 0.3f};
    plate.attrs.push_back(ocrAttr);
    frame.objects.push_back(plate);

    // Zero-copy FrameRef sharing across batch copies.
    EXPECT_EQ(2, record.use_count());
    FrameResultBatch batch;
    batch.push_back(frame);
    EXPECT_EQ(3, record.use_count());
    EXPECT_EQ(record.get(), batch[0].frameRef.get());

    // ReleaseImageRef clears frameRef while preserving dimensions, stamp, objects, and attrs.
    batch[0].ReleaseImageRef();
    EXPECT_EQ(nullptr, batch[0].frameRef.get());
    EXPECT_EQ(2, record.use_count());
    EXPECT_EQ(1920, batch[0].frameWidth);
    EXPECT_EQ(1080, batch[0].frameHeight);
    EXPECT_EQ(3u, batch[0].routeId);
    EXPECT_EQ(frame.stamp, batch[0].stamp);
    ASSERT_EQ(2u, batch[0].objects.size());
    EXPECT_EQ(-1, batch[0].objects[0].parentIndex);
    EXPECT_EQ(0, batch[0].objects[1].parentIndex);
    EXPECT_EQ("ABC1234", batch[0].objects[1].attrs[0].label);
    ASSERT_EQ(1u, batch[0].attrs.size());
    EXPECT_EQ("indoor", batch[0].attrs[0].label);
}

// ============================================================================
// Shared Utility: ConfigReader
// ============================================================================

TEST(GpuObjectInfoTest, ConfigReaderNumericWideningAndValidation) {
    Config cfg;
    cfg.Add("iVal", 42);
    cfg.Add("negInt", -7);
    cfg.Add("i64Val", static_cast<std::int64_t>(5000000000LL));
    cfg.Add("u64Val", static_cast<std::uint64_t>(128));
    cfg.Add("sizeVal", static_cast<std::size_t>(16));
    cfg.Add("floatVal", 0.25f);
    cfg.Add("exactFloat", 8.0f);
    cfg.Add("doubleVal", 0.125);
    cfg.Add("exactDouble", 64.0);
    cfg.Add("hugeDouble", 1e300);
    cfg.Add("negHugeDouble", -1e300);
    cfg.Add("nanDouble", std::numeric_limits<double>::quiet_NaN());
    cfg.Add("boolVal", true);
    cfg.Add("strVal", std::string("tensorrt"));
    cfg.Add("cstrVal", "resize_norm");
    cfg.Add("nullVal", Any());

    ConfigReader reader(cfg);
    EXPECT_TRUE(reader.HasKey("iVal"));
    EXPECT_FALSE(reader.HasKey("absent"));
    EXPECT_EQ(16u, reader.Keys().size());

    // Absent key uses default and succeeds.
    int intOut = -1;
    std::string err;
    EXPECT_TRUE(reader.ReadInt("absent", 99, &intOut, &err));
    EXPECT_EQ(99, intOut);

    // int -> float, double, int64, size_t widening.
    float fOut = 0.0f;
    double dOut = 0.0;
    std::int64_t i64Out = 0;
    std::size_t szOut = 0;
    EXPECT_TRUE(reader.ReadFloat("iVal", 0.0f, &fOut, &err));
    EXPECT_FLOAT_EQ(42.0f, fOut);
    EXPECT_TRUE(reader.ReadDouble("iVal", 0.0, &dOut, &err));
    EXPECT_DOUBLE_EQ(42.0, dOut);
    EXPECT_TRUE(reader.ReadInt64("iVal", 0, &i64Out, &err));
    EXPECT_EQ(42, i64Out);
    EXPECT_TRUE(reader.ReadSize("iVal", 0, &szOut, &err));
    EXPECT_EQ(42u, szOut);

    // double -> float and float -> double.
    EXPECT_TRUE(reader.ReadFloat("doubleVal", 0.0f, &fOut, &err));
    EXPECT_FLOAT_EQ(0.125f, fOut);
    EXPECT_TRUE(reader.ReadDouble("floatVal", 0.0, &dOut, &err));
    EXPECT_DOUBLE_EQ(0.25, dOut);

    // Exact integral float/double -> int/size_t accepted; fractional rejected.
    EXPECT_TRUE(reader.ReadInt("exactFloat", 0, &intOut, &err));
    EXPECT_EQ(8, intOut);
    EXPECT_TRUE(reader.ReadSize("exactDouble", 0, &szOut, &err));
    EXPECT_EQ(64u, szOut);
    EXPECT_FALSE(reader.ReadInt("floatVal", 0, &intOut, &err));
    EXPECT_FALSE(err.empty());

    // Overflow & negative & NaN rejected with error.
    err.clear();
    EXPECT_FALSE(reader.ReadInt("i64Val", 0, &intOut, &err));
    EXPECT_FALSE(err.empty());
    err.clear();
    EXPECT_FALSE(reader.ReadSize("negInt", 0, &szOut, &err));
    EXPECT_FALSE(err.empty());
    err.clear();
    EXPECT_FALSE(reader.ReadFloat("hugeDouble", 0.0f, &fOut, &err));
    EXPECT_FALSE(err.empty());
    err.clear();
    EXPECT_FALSE(reader.ReadFloat("negHugeDouble", 0.0f, &fOut, &err));
    EXPECT_FALSE(err.empty());
    err.clear();
    EXPECT_FALSE(reader.ReadDouble("nanDouble", 0.0, &dOut, &err));
    EXPECT_FALSE(err.empty());

    // Bool / string strict separation & C-string support.
    bool bOut = false;
    std::string sOut;
    EXPECT_TRUE(reader.ReadBool("boolVal", false, &bOut, &err));
    EXPECT_TRUE(bOut);
    EXPECT_FALSE(reader.ReadInt("boolVal", 0, &intOut, &err));
    EXPECT_FALSE(reader.ReadFloat("boolVal", 0.0f, &fOut, &err));
    EXPECT_FALSE(reader.ReadBool("iVal", false, &bOut, &err));

    EXPECT_TRUE(reader.ReadString("strVal", "", &sOut, &err));
    EXPECT_EQ("tensorrt", sOut);
    EXPECT_TRUE(reader.ReadString("cstrVal", "", &sOut, &err));
    EXPECT_EQ("resize_norm", sOut);
    EXPECT_FALSE(reader.ReadString("iVal", "", &sOut, &err));
    EXPECT_FALSE(reader.ReadInt("strVal", 0, &intOut, &err));
    EXPECT_FALSE(reader.ReadInt("nullVal", 0, &intOut, &err));

    // Unsigned / size_t -> int / size_t.
    EXPECT_TRUE(reader.ReadInt("u64Val", 0, &intOut, &err));
    EXPECT_EQ(128, intOut);
    EXPECT_TRUE(reader.ReadSize("sizeVal", 0, &szOut, &err));
    EXPECT_EQ(16u, szOut);
}

TEST(GpuObjectInfoTest, ConfigReaderListsAndSubConfig) {
    Config cfg;

    // Programmatic typed lists.
    cfg.Add("typedInts", std::vector<int>{0, 2, 5});
    cfg.Add("typedFloats", std::vector<float>{0.1f, 0.2f});
    cfg.Add("typedDoubles", std::vector<double>{0.5, 1.5});
    cfg.Add("typedStrings", std::vector<std::string>{"person", "car"});

    // YAML-style vector<Any> lists.
    cfg.Add("yamlInts", std::vector<Any>{Any(1), Any(3), Any(7)});
    cfg.Add("yamlFloats", std::vector<Any>{Any(0), Any(0.5f), Any(1.25)});
    cfg.Add("yamlStrings", std::vector<Any>{Any(std::string("helmet")), Any("vest")});
    cfg.Add("emptyYamlList", std::vector<Any>{});
    cfg.Add("badList", std::vector<Any>{Any(1), Any(std::string("oops"))});

    // Nested YAML map + flat dotted keys for SubConfig.
    std::map<std::string, Any> preMap;
    preMap["targetWidth"] = Any(640);
    preMap["targetHeight"] = Any(640);
    preMap["swapRB"] = Any(false);
    std::map<std::string, Any> nestedNorm;
    nestedNorm["scale"] = Any(0.0039215686f);
    preMap["norm"] = Any(nestedNorm);
    cfg.Add("preprocess", preMap);
    // Flat dotted key overrides nested map entry.
    cfg.Add("preprocess.targetWidth", 320);
    cfg.Add("preprocess.mean", std::vector<Any>{Any(0.0f), Any(0.0f), Any(0.0f)});
    cfg.Add("postprocess.scoreThreshold", 0.35);
    cfg.Add("unrelated", 123);

    ConfigReader reader(cfg);
    std::vector<int> ints;
    std::vector<float> floats;
    std::vector<std::string> strings;
    std::string err;

    ASSERT_TRUE(reader.ReadIntList("typedInts", {}, &ints, &err));
    EXPECT_EQ((std::vector<int>{0, 2, 5}), ints);
    ASSERT_TRUE(reader.ReadIntList("yamlInts", {}, &ints, &err));
    EXPECT_EQ((std::vector<int>{1, 3, 7}), ints);

    ASSERT_TRUE(reader.ReadFloatList("typedFloats", {}, &floats, &err));
    ASSERT_EQ(2u, floats.size());
    EXPECT_FLOAT_EQ(0.2f, floats[1]);

    ASSERT_TRUE(reader.ReadFloatList("typedDoubles", {}, &floats, &err));
    ASSERT_EQ(2u, floats.size());
    EXPECT_FLOAT_EQ(1.5f, floats[1]);

    ASSERT_TRUE(reader.ReadFloatList("yamlFloats", {}, &floats, &err));
    ASSERT_EQ(3u, floats.size());
    EXPECT_FLOAT_EQ(0.0f, floats[0]);
    EXPECT_FLOAT_EQ(0.5f, floats[1]);
    EXPECT_FLOAT_EQ(1.25f, floats[2]);

    ASSERT_TRUE(reader.ReadStringList("typedStrings", {}, &strings, &err));
    EXPECT_EQ((std::vector<std::string>{"person", "car"}), strings);
    ASSERT_TRUE(reader.ReadStringList("yamlStrings", {}, &strings, &err));
    EXPECT_EQ((std::vector<std::string>{"helmet", "vest"}), strings);

    ints = {99};
    floats = {1.0f};
    strings = {"stale"};
    ASSERT_TRUE(reader.ReadIntList("emptyYamlList", {1}, &ints, &err));
    EXPECT_TRUE(ints.empty());
    ASSERT_TRUE(reader.ReadFloatList("emptyYamlList", {1.0f}, &floats, &err));
    EXPECT_TRUE(floats.empty());
    ASSERT_TRUE(reader.ReadStringList("emptyYamlList", {"a"}, &strings, &err));
    EXPECT_TRUE(strings.empty());

    EXPECT_FALSE(reader.ReadIntList("badList", {}, &ints, &err));
    EXPECT_FALSE(err.empty());

    // SubConfig extracts both nested map and dotted keys; dotted key overrides.
    const Config preCfg = reader.SubConfig("preprocess");
    ConfigReader preReader(preCfg);
    int w = 0;
    int h = 0;
    bool swapRb = true;
    float scale = 0.0f;
    EXPECT_TRUE(preReader.ReadInt("targetWidth", 0, &w, &err));
    EXPECT_EQ(320, w);
    EXPECT_TRUE(preReader.ReadInt("targetHeight", 0, &h, &err));
    EXPECT_EQ(640, h);
    EXPECT_TRUE(preReader.ReadBool("swapRB", true, &swapRb, &err));
    EXPECT_FALSE(swapRb);
    EXPECT_TRUE(preReader.ReadFloat("norm.scale", 0.0f, &scale, &err));
    EXPECT_NEAR(0.0039215686f, scale, 1e-6f);
    EXPECT_TRUE(preReader.ReadFloatList("mean", {}, &floats, &err));
    EXPECT_EQ(3u, floats.size());
    EXPECT_FALSE(preReader.HasKey("unrelated"));
    EXPECT_FALSE(preReader.HasKey("scoreThreshold"));

    // Chained SubConfig works on flattened nested sub-maps too.
    const Config normCfg = preReader.SubConfig("norm");
    ConfigReader normReader(normCfg);
    float nestedScale = 0.0f;
    EXPECT_TRUE(normReader.ReadFloat("scale", 0.0f, &nestedScale, &err));
    EXPECT_NEAR(0.0039215686f, nestedScale, 1e-6f);

    const Config postCfg = reader.SubConfig("postprocess");
    ConfigReader postReader(postCfg);
    float scoreThresh = 0.0f;
    EXPECT_TRUE(postReader.ReadFloat("scoreThreshold", 0.0f, &scoreThresh, &err));
    EXPECT_FLOAT_EQ(0.35f, scoreThresh);
}

// ============================================================================
// Shared Utility: StreamSignal
// ============================================================================

TEST(GpuObjectInfoTest, StreamSignalHostWakeAndTimeout) {
    StreamSignal signal;
    const std::uint64_t t0 = signal.CurrentToken();
    EXPECT_EQ(0u, t0);

    // Timeout returns false when token does not advance.
    const auto shortDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15);
    EXPECT_FALSE(signal.WaitUntil(t0, shortDeadline));
    EXPECT_EQ(t0, signal.CurrentToken());

    // Signal advances token and makes WaitUntil(t0, ...) return immediately.
    signal.Signal();
    const std::uint64_t t1 = signal.CurrentToken();
    EXPECT_GT(t1, t0);
    EXPECT_TRUE(signal.WaitUntil(t0, std::chrono::steady_clock::now()));

    // Cross-thread early wakeup before a long deadline.
    std::thread waker([&signal]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        signal.Signal();
    });
    const auto start = std::chrono::steady_clock::now();
    const bool woken = signal.WaitUntil(t1, start + std::chrono::seconds(5));
    const auto elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    waker.join();

    EXPECT_TRUE(woken);
    EXPECT_GT(signal.CurrentToken(), t1);
    EXPECT_LT(elapsedMs, 2000);
}

TEST(GpuObjectInfoTest, StreamSignalNotifyOnValidAndInvalidStream) {
    StreamSignal signal;
    const std::uint64_t t0 = signal.CurrentToken();

    // Null / failed stream creation is a safe no-op.
    auto invalidStream = GpuStream::Create(-1);
    EXPECT_EQ(nullptr, invalidStream);
    signal.NotifyOnComplete(invalidStream.get());
    signal.NotifyOnComplete(nullptr);
    EXPECT_EQ(t0, signal.CurrentToken());

    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);
    ASSERT_TRUE(stream->IsValid());

    signal.NotifyOnComplete(*stream);
    const bool completed = signal.WaitUntil(t0, std::chrono::steady_clock::now() + std::chrono::seconds(5));
    EXPECT_TRUE(completed);
    EXPECT_GT(signal.CurrentToken(), t0);

    // Callback lifetime safety: destroying StreamSignal right after posting on
    // stream must not crash when the CUDA host callback runs.
    {
        StreamSignal ephemeral;
        ephemeral.NotifyOnComplete(*stream);
    }
    EXPECT_TRUE(stream->Synchronize());
}

// ============================================================================
// FrameBatcher::PurgeRoute
// ============================================================================

TEST(GpuObjectInfoTest, FrameBatcherPurgeRouteSelectiveEpochPreservesFifoAndStats) {
    FrameBatcherConfig cfg;
    cfg.maxBatchSize = 8;
    cfg.maxBufferedFramesPerCamera = 8;
    FrameBatcher batcher(cfg);

    std::shared_ptr<FrameRecord> recR1E1A;
    std::shared_ptr<FrameRecord> recR1E1B;
    std::shared_ptr<FrameRecord> recR1E2A;
    std::shared_ptr<FrameRecord> recR1E2B;
    std::shared_ptr<FrameRecord> recR2E1;

    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(1, MakeEpochFrame(10, 1, 1, &recR1E1A)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(2, MakeEpochFrame(20, 2, 1, &recR2E1)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(1, MakeEpochFrame(11, 1, 1, &recR1E1B)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(1, MakeEpochFrame(12, 1, 2, &recR1E2A)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(1, MakeEpochFrame(13, 1, 2, &recR1E2B)));

    std::weak_ptr<const FrameRecord> weakR1E1A = recR1E1A;
    std::weak_ptr<const FrameRecord> weakR1E1B = recR1E1B;
    std::weak_ptr<const FrameRecord> weakR1E2A = recR1E2A;
    std::weak_ptr<const FrameRecord> weakR2E1 = recR2E1;
    // Drop local shared_ptrs so only FrameBatcher holds references.
    recR1E1A.reset();
    recR1E1B.reset();
    recR1E2A.reset();
    recR1E2B.reset();
    recR2E1.reset();

    EXPECT_FALSE(weakR1E1A.expired());
    EXPECT_FALSE(weakR1E1B.expired());
    EXPECT_EQ(5u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.CameraCount());

    // Purge epoch <= 1 for route 1: removes frames 10 and 11, keeps 12 and 13, leaves route 2 intact.
    EXPECT_EQ(2u, batcher.PurgeRoute(1, 1));
    EXPECT_TRUE(weakR1E1A.expired());
    EXPECT_TRUE(weakR1E1B.expired());
    EXPECT_FALSE(weakR1E2A.expired());
    EXPECT_FALSE(weakR2E1.expired());

    EXPECT_EQ(3u, batcher.PendingFrames());
    EXPECT_EQ(2u, batcher.PendingFramesForCamera(1));
    EXPECT_EQ(1u, batcher.PendingFramesForCamera(2));
    EXPECT_EQ(2u, batcher.CameraCount());

    // Overflow counters must remain untouched; maxBufferedFrames remains monotonic.
    const FrameBatcherStats stats = batcher.GetStats();
    EXPECT_EQ(0u, stats.droppedOldestTotal);
    EXPECT_EQ(0u, stats.rejectedFullTotal);
    EXPECT_EQ(3u, stats.bufferedFrames);
    EXPECT_EQ(2u, stats.bufferedCameras);
    EXPECT_EQ(5u, stats.maxBufferedFrames);

    // Purging absent route or older epoch returns 0 without mutating state.
    EXPECT_EQ(0u, batcher.PurgeRoute(999, 10));
    EXPECT_EQ(0u, batcher.PurgeRoute(1, 1));
    EXPECT_EQ(3u, batcher.PendingFrames());

    // Remaining frames come out in round-robin order with route 1 FIFO preserved: (r1,12), (r2,20), (r1,13).
    const std::vector<BatchedFrame> batch = batcher.TakeBatch(true);
    ASSERT_EQ(3u, batch.size());
    EXPECT_EQ(1u, batch[0].cameraId);
    EXPECT_EQ(12u, batch[0].frame.EffectiveStamp().key.frameIndex);
    EXPECT_EQ(2u, batch[1].cameraId);
    EXPECT_EQ(20u, batch[1].frame.EffectiveStamp().key.frameIndex);
    EXPECT_EQ(1u, batch[2].cameraId);
    EXPECT_EQ(13u, batch[2].frame.EffectiveStamp().key.frameIndex);
}

TEST(GpuObjectInfoTest, FrameBatcherPurgeRouteCompleteRemovalUpdatesOrderAndReleasesRefs) {
    FrameBatcherConfig cfg;
    cfg.maxBatchSize = 8;
    cfg.maxBufferedFramesPerCamera = 8;
    FrameBatcher batcher(cfg);

    std::shared_ptr<FrameRecord> recMiddle;
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(10, MakeEpochFrame(1, 10, 1)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(20, MakeEpochFrame(2, 20, 3, &recMiddle)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(30, MakeEpochFrame(3, 30, 1)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(10, MakeEpochFrame(4, 10, 1)));
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(30, MakeEpochFrame(5, 30, 1)));

    std::weak_ptr<const FrameRecord> weakMiddle = recMiddle;
    recMiddle.reset();
    EXPECT_FALSE(weakMiddle.expired());

    // Remove middle route 20 completely.
    EXPECT_EQ(1u, batcher.PurgeRoute(20, 3));
    EXPECT_TRUE(weakMiddle.expired());
    EXPECT_EQ(0u, batcher.PendingFramesForCamera(20));
    EXPECT_EQ(2u, batcher.CameraCount());
    EXPECT_EQ(4u, batcher.PendingFrames());

    // Re-adding route 20 with newer epoch appends it at the back of round-robin order (10, 30, 20).
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(20, MakeEpochFrame(6, 20, 4)));
    EXPECT_EQ(3u, batcher.CameraCount());

    const std::vector<BatchedFrame> batch = batcher.TakeBatch(true);
    ASSERT_EQ(5u, batch.size());
    EXPECT_EQ(10u, batch[0].cameraId);
    EXPECT_EQ(1u, batch[0].frame.EffectiveStamp().key.frameIndex);
    EXPECT_EQ(30u, batch[1].cameraId);
    EXPECT_EQ(3u, batch[1].frame.EffectiveStamp().key.frameIndex);
    EXPECT_EQ(20u, batch[2].cameraId);
    EXPECT_EQ(6u, batch[2].frame.EffectiveStamp().key.frameIndex);
    EXPECT_EQ(10u, batch[3].cameraId);
    EXPECT_EQ(4u, batch[3].frame.EffectiveStamp().key.frameIndex);
    EXPECT_EQ(30u, batch[4].cameraId);
    EXPECT_EQ(5u, batch[4].frame.EffectiveStamp().key.frameIndex);

    // Purging static routeEpoch == 0 frames with maxRouteEpoch == 0 removes them cleanly.
    std::shared_ptr<FrameRecord> recStatic;
    ASSERT_EQ(FrameBatchPushResult::kAccepted, batcher.Push(40, MakeEpochFrame(100, 40, 0, &recStatic)));
    std::weak_ptr<const FrameRecord> weakStatic = recStatic;
    recStatic.reset();
    EXPECT_EQ(1u, batcher.PurgeRoute(40, 0));
    EXPECT_TRUE(weakStatic.expired());
    EXPECT_EQ(0u, batcher.PendingFrames());
    EXPECT_EQ(0u, batcher.CameraCount());
}

}  // namespace
}  // namespace gpu
}  // namespace nexusflow

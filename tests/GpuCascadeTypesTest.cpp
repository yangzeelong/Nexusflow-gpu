#include <gtest/gtest.h>

#include <nexusflow_gpu/ops/CascadeTypes.hpp>
#include <nexusflow_gpu/types/CoordTransform.hpp>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace {

static_assert(std::is_same<DetectionAttrBatch, std::vector<DetectionAttr> >::value,
              "DetectionAttrBatch must remain a std::vector alias");
static_assert(std::is_same<DetectBatchResult, std::vector<DetectResult> >::value,
              "DetectBatchResult must remain a std::vector alias");
static_assert(std::is_same<PoseBatchResult, std::vector<PoseResult> >::value,
              "PoseBatchResult must remain a std::vector alias");
static_assert(std::is_same<ClassifyBatchResult, std::vector<ClassifyResult> >::value,
              "ClassifyBatchResult must remain a std::vector alias");

TEST(GpuCascadeTypesTest, DetectionAttrDefaultsDescribeNoPrimaryAndNoSecondary) {
    DetectionAttr attr;
    EXPECT_EQ(0u, attr.frameId);
    EXPECT_EQ(0u, attr.cameraId);
    EXPECT_EQ(0u, attr.streamId);
    EXPECT_EQ(0u, attr.stamp.key.frameIndex);
    EXPECT_EQ(nullptr, attr.frameRef.get());
    EXPECT_TRUE(attr.primaryModelVersion.empty());
    EXPECT_FALSE(attr.hasPrimary);
    EXPECT_EQ(0u, attr.detectionIndex);
    EXPECT_EQ(-1, attr.primary.classId);
    EXPECT_FLOAT_EQ(0.0f, attr.primary.score);
    EXPECT_FALSE(attr.hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kNone, attr.kind);
    EXPECT_EQ(-1, attr.classId);
    EXPECT_FLOAT_EQ(0.0f, attr.score);
    EXPECT_TRUE(attr.classScores.empty());
    EXPECT_TRUE(attr.poses.empty());
    EXPECT_TRUE(attr.subDetections.empty());
    EXPECT_TRUE(attr.secondaryModelVersion.empty());
    EXPECT_EQ(0, attr.transform.offsetX);
    EXPECT_EQ(0, attr.transform.offsetY);
}

TEST(GpuCascadeTypesTest, DetectionAttrCarriesPrimarySecondaryAndFrameIdentity) {
    FrameStamp stamp;
    stamp.key.sourceId = 7;
    stamp.key.epoch = 11;
    stamp.key.frameIndex = 99;
    stamp.key.routeEpoch = 2;
    stamp.ptsUs = 1234;
    const FrameRef ref = std::make_shared<FrameRecord>();

    DetectionAttr attr;
    attr.frameId = 99;
    attr.cameraId = 5;
    attr.streamId = 7;
    attr.stamp = stamp;
    attr.frameRef = ref;
    attr.primaryModelVersion = "detector-v2";
    attr.hasPrimary = true;
    attr.detectionIndex = 3;
    attr.primary.box.x1 = 10.0f;
    attr.primary.box.y1 = 20.0f;
    attr.primary.box.x2 = 110.0f;
    attr.primary.box.y2 = 220.0f;
    attr.primary.classId = 4;
    attr.primary.score = 0.875f;
    attr.hasSecondary = true;
    attr.kind = DetectionAttrKind::kClassification;
    attr.classId = 2;
    attr.score = 0.75f;
    attr.classScores.push_back(0.1f);
    attr.classScores.push_back(0.75f);
    attr.secondaryModelVersion = "classifier-v3";
    attr.transform.offsetX = 10.0f;
    attr.transform.offsetY = 20.0f;

    EXPECT_EQ(5u, attr.cameraId);
    EXPECT_EQ(ref.get(), attr.frameRef.get());
    EXPECT_EQ(stamp, attr.stamp);
    EXPECT_EQ("detector-v2", attr.primaryModelVersion);
    EXPECT_TRUE(attr.hasPrimary);
    EXPECT_EQ(3u, attr.detectionIndex);
    EXPECT_FLOAT_EQ(110.0f, attr.primary.box.x2);
    EXPECT_EQ(4, attr.primary.classId);
    EXPECT_TRUE(attr.hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kClassification, attr.kind);
    EXPECT_EQ(2, attr.classId);
    EXPECT_FLOAT_EQ(0.75f, attr.score);
    ASSERT_EQ(2u, attr.classScores.size());
    EXPECT_FLOAT_EQ(0.75f, attr.classScores[1]);
    EXPECT_TRUE(attr.poses.empty());
    EXPECT_TRUE(attr.subDetections.empty());
    EXPECT_EQ("classifier-v3", attr.secondaryModelVersion);
    EXPECT_FLOAT_EQ(10.0f, attr.transform.offsetX);
    EXPECT_FLOAT_EQ(20.0f, attr.transform.offsetY);

    attr.ReleaseImageRef();
    EXPECT_EQ(nullptr, attr.frameRef.get());
    EXPECT_EQ(99u, attr.frameId);
    EXPECT_EQ(stamp, attr.stamp);
}

TEST(GpuCascadeTypesTest, SecondaryKindsUseTheirTypedResultArrays) {
    DetectionAttr pose;
    pose.hasSecondary = true;
    pose.kind = DetectionAttrKind::kPose;
    PoseDetection poseDetection;
    poseDetection.score = 0.5f;
    Keypoint keypoint;
    keypoint.x = 12.0f;
    keypoint.y = 34.0f;
    keypoint.score = 0.25f;
    poseDetection.keypoints.push_back(keypoint);
    pose.poses.push_back(poseDetection);

    EXPECT_TRUE(pose.hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kPose, pose.kind);
    ASSERT_EQ(1u, pose.poses.size());
    EXPECT_FLOAT_EQ(12.0f, pose.poses[0].keypoints[0].x);
    EXPECT_TRUE(pose.classScores.empty());
    EXPECT_TRUE(pose.subDetections.empty());

    DetectionAttr sub;
    sub.hasSecondary = true;
    sub.kind = DetectionAttrKind::kSubDetection;
    Detection detection;
    detection.box.x1 = 3.0f;
    detection.classId = 8;
    detection.score = 0.625f;
    sub.subDetections.push_back(detection);

    EXPECT_TRUE(sub.hasSecondary);
    EXPECT_EQ(DetectionAttrKind::kSubDetection, sub.kind);
    ASSERT_EQ(1u, sub.subDetections.size());
    EXPECT_FLOAT_EQ(3.0f, sub.subDetections[0].box.x1);
    EXPECT_EQ(8, sub.subDetections[0].classId);
    EXPECT_TRUE(sub.classScores.empty());
    EXPECT_TRUE(sub.poses.empty());
}

TEST(GpuCascadeTypesTest, DetectionAttrBatchIsAVectorSupportingMarkersAndResults) {
    DetectionAttrBatch batch;
    DetectionAttr marker;
    marker.frameId = 10;
    marker.cameraId = 2;
    marker.hasPrimary = false;
    batch.push_back(marker);

    DetectionAttr result;
    result.frameId = 10;
    result.cameraId = 2;
    result.hasPrimary = true;
    result.detectionIndex = 0;
    batch.push_back(result);

    ASSERT_EQ(2u, batch.size());
    EXPECT_FALSE(batch[0].hasPrimary);
    EXPECT_TRUE(batch[1].hasPrimary);
    EXPECT_EQ(10u, batch[0].frameId);
    EXPECT_EQ(10u, batch[1].frameId);
    EXPECT_EQ(2u, batch[0].cameraId);
    EXPECT_EQ(2u, batch[1].cameraId);
}

TEST(GpuCascadeTypesTest, CoordTransformOffsetsApplyToBoxesAndPointsOnce) {
    CoordTransform transform;
    transform.srcWidth = 1920;
    transform.srcHeight = 1080;
    transform.dstWidth = 640;
    transform.dstHeight = 320;
    transform.scaleX = 0.5f;
    transform.scaleY = 0.25f;
    transform.offsetX = 100.0f;
    transform.offsetY = 50.0f;

    float x1 = 10.0f;
    float y1 = 20.0f;
    float x2 = 30.0f;
    float y2 = 100.0f;
    transform.MapBoxToSource(x1, y1, x2, y2);
    EXPECT_FLOAT_EQ(105.0f, x1);
    EXPECT_FLOAT_EQ(55.0f, y1);
    EXPECT_FLOAT_EQ(115.0f, x2);
    EXPECT_FLOAT_EQ(75.0f, y2);

    float x = 200.0f;
    float y = -20.0f;
    transform.MapPointToSource(x, y);
    EXPECT_FLOAT_EQ(200.0f, x);
    EXPECT_FLOAT_EQ(45.0f, y);
}

TEST(GpuCascadeTypesTest, CoordTransformDefaultsKeepLegacyFullFrameMapping) {
    CoordTransform transform;
    transform.srcWidth = 1280;
    transform.srcHeight = 720;
    transform.dstWidth = 640;
    transform.dstHeight = 240;
    transform.scaleX = 2.0f;
    transform.scaleY = 3.0f;

    EXPECT_FLOAT_EQ(0.0f, transform.offsetX);
    EXPECT_FLOAT_EQ(0.0f, transform.offsetY);
    float x = 4.0f;
    float y = -2.0f;
    transform.MapPointToSource(x, y);
    EXPECT_FLOAT_EQ(8.0f, x);
    EXPECT_FLOAT_EQ(-6.0f, y);

    float x1 = 1.0f;
    float y1 = 2.0f;
    float x2 = 3.0f;
    float y2 = 4.0f;
    transform.MapBoxToSource(x1, y1, x2, y2);
    EXPECT_FLOAT_EQ(2.0f, x1);
    EXPECT_FLOAT_EQ(6.0f, y1);
    EXPECT_FLOAT_EQ(6.0f, x2);
    EXPECT_FLOAT_EQ(12.0f, y2);
}

} // namespace
} // namespace gpu
} // namespace nexusflow

#ifndef NEXUSFLOW_GPU_TYPES_COORD_TRANSFORM_HPP
#define NEXUSFLOW_GPU_TYPES_COORD_TRANSFORM_HPP

namespace nexusflow {
namespace gpu {

/// Geometry metadata emitted for every frame and ROI processed by PreprocessOp.
///
/// scaleX/scaleY convert a destination-space coordinate back to source-space:
///   srcX = offsetX + dstX * scaleX, srcY = offsetY + dstY * scaleY
/// For the full-frame stretch implemented by PreprocessOp this is the inverse
/// resize ratio (srcWidth / targetWidth, srcHeight / targetHeight) and the
/// offsets are zero. For a ROI, srcWidth/srcHeight describe the complete source
/// frame while scaleX/scaleY describe the crop-to-target ratio and the offsets
/// are the crop's top-left corner in source pixels. The mapping helpers below
/// perform pure linear mapping and do not clamp to the source image. Apply the
/// result-space transform exactly once when mapping model output to the source.
struct CoordTransform {
    int srcWidth = 0;
    int srcHeight = 0;
    int dstWidth = 0;
    int dstHeight = 0;
    float scaleX = 1.0f;
    float scaleY = 1.0f;
    float offsetX = 0.0f;
    float offsetY = 0.0f;

    void MapBoxToSource(float& x1, float& y1, float& x2, float& y2) const {
        x1 *= scaleX;
        y1 *= scaleY;
        x2 *= scaleX;
        y2 *= scaleY;
        x1 += offsetX;
        y1 += offsetY;
        x2 += offsetX;
        y2 += offsetY;
    }

    void MapPointToSource(float& x, float& y) const {
        x *= scaleX;
        y *= scaleY;
        x += offsetX;
        y += offsetY;
    }
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_TYPES_COORD_TRANSFORM_HPP

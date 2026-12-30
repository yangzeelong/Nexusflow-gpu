#ifndef NEXUSFLOW_GPU_OPS_I_PREPROCESSOR_HPP
#define NEXUSFLOW_GPU_OPS_I_PREPROCESSOR_HPP

#include "core/GpuMemoryPool.hpp"
#include "core/GpuStream.hpp"
#include "geometry/CoordTransform.hpp"
#include "geometry/GeometryTypes.hpp"
#include "payload/GpuPayload.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/ErrorCode.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Single-sample output tensor layout declared by an IPreprocessor.
/// The base class prepends the batch dimension N to sampleShape -> [N, sampleShape...].
struct SampleTensorDesc {
    std::string name;
    DataType dtype = DataType::kFloat32;
    std::vector<std::int64_t> sampleShape;
};

/// Input to IPreprocessor::ProcessBatchAsync().
/// Explicit @ref useCrops distinguishes full-frame mode (useCrops == false) from
/// crop mode with zero detections (useCrops == true && crops.empty()).
struct PreprocessInput {
    std::vector<GpuFrame> frames;
    bool useCrops = false;
    std::vector<CropRect> crops;
};

/// Batched output produced by IPreprocessor::ProcessBatchAsync().
/// Supports multi-input models via @ref tensors; @ref transforms is parallel to
/// the processed samples (frames when useCrops == false, crops when useCrops == true).
struct PreprocessBatchOutput {
    std::vector<GpuTensor> tensors;
    std::vector<CoordTransform> transforms;
};

/// Single-layer pluggable preprocessing interface.
///
/// Subclasses implement DescribeSampleOutput() and ProcessSampleAsync() to
/// support arbitrary model input layouts, data types, and multi-input models.
/// Subclasses that provide a batched optimization (e.g. single-batch host
/// fallback) may also override ProcessBatchAsync().
class IPreprocessor {
public:
    virtual ~IPreprocessor() = default;

    /// Returns the registered name of this preprocessor (e.g. "resize_norm").
    virtual std::string Name() const = 0;

    /// Validates and applies configuration. On failure, returns ErrorCode::FAILURE,
    /// writes an explanation to @p error (if non-null), and leaves previous valid
    /// configuration unchanged.
    virtual ErrorCode Configure(const Config& config, std::string* error = nullptr) = 0;

    /// Preprocesses all samples described by @p input into packed device tensors
    /// acquired from @p outputPool on @p stream.
    ///
    /// Empty-input contract:
    /// - When useCrops == true && crops.empty(), or useCrops == false && frames.empty(),
    ///   returns an empty PreprocessBatchOutput immediately without touching
    ///   @p outputPool, @p stream, frames, or ready events.
    /// - Null readyEvent pointers are treated as already ready and skipped.
    /// - Distinct non-null readyEvents across referenced frames are waited at most once.
    virtual PreprocessBatchOutput
    ProcessBatchAsync(const PreprocessInput& input, GpuMemoryPool& outputPool, GpuStream& stream) const;

protected:
    /// Describes the per-sample output tensors (without the leading batch dim N).
    virtual std::vector<SampleTensorDesc> DescribeSampleOutput() const = 0;

    /// Writes one preprocessed sample at @p sampleIndex into @p batchOutputs and
    /// populates @p outTransform. @p crop is nullptr for full-frame preprocessing
    /// and points to the source-pixel crop rectangle when cropping from objects.
    virtual ErrorCode ProcessSampleAsync(const GpuFrame& frame,
                                         const CropRect* crop,
                                         std::size_t sampleIndex,
                                         std::vector<GpuTensor>& batchOutputs,
                                         CoordTransform& outTransform,
                                         GpuStream& stream,
                                         std::string* error) const = 0;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_OPS_I_PREPROCESSOR_HPP

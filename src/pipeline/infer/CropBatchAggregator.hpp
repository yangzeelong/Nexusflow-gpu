#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_CROP_BATCH_AGGREGATOR_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_CROP_BATCH_AGGREGATOR_HPP

#include "geometry/GeometryTypes.hpp"
#include "ops/IPostprocessor.hpp"
#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/infer/InferRunner.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// One slice of crops extracted from a single PendingCropBatch ready to submit to
/// an InferRunner belonging to @ref runtimeId.
struct CropChunkWork {
    std::uint64_t cropBatchId = 0;
    std::uint64_t runtimeId = 0;
    std::size_t chunkIndex = 0;
    std::vector<GpuFrame> sourceFrames;
    std::vector<CropRect> crops;
    std::vector<CropTargetRef> targets;
};

/// Counters returned by CropBatchAggregator::StageBatch().
struct CropStageStats {
    std::size_t framesAccepted = 0;
    std::size_t framesDroppedStale = 0;
    std::size_t framesDroppedInvalid = 0;
    std::size_t cropsExtracted = 0;
    std::size_t cropsSkippedInvalid = 0;
    bool batchEnqueued = false;
    bool zeroCropFastPass = false;
};

/// Worker-thread-exclusive lock-free state machine for cropFromObjects=true.
///
/// Validates incoming FrameResultBatch entries, extracts and clips CropRects
/// filtered by optional filterClassIds / filterModelName, slices crops according
/// to the bound runtime's maxBatchSize (tracked by uint64_t runtimeId, never a
/// bare pointer), writes back decoded child ObjectInfo (with parentIndex) and
/// AttrInfo onto shallow-copied upstream FrameResults, and emits completed
/// FrameResultBatches in strict FIFO order.
class CropBatchAggregator {
public:
    CropBatchAggregator() = default;

    void Configure(const std::vector<int>& filterClassIds,
                   const std::string& filterModelName,
                   const std::string& moduleName = std::string());

    /// Validates a FrameResult's FrameRef, geometry, and stamp consistency, and
    /// reconstructs a zero-copy GpuFrame view sharing its GpuBuffer.
    static bool ReconstructFrameFromRef(const FrameResult& result, GpuFrame& outFrame, std::string* error = nullptr);

    /// Clips @p box in source-image pixel space to [0, frameWidth) x [0, frameHeight).
    static bool ClipBoxToCrop(const BoundingBox& box, int frameWidth, int frameHeight, CropRect& outCrop);

    /// Validates, filters, and stages one incoming FrameResultBatch.
    /// Does NOT mutate @p input.
    /// If 0 valid crops exist across accepted frames, marks the staged batch
    /// immediately ready (0-crop fast path without touching GPU).
    CropStageStats StageBatch(const FrameResultBatch& input,
                              std::uint64_t bindRuntimeId,
                              RouteEpochTracker& routeTracker,
                              const std::string& moduleName);

    /// Takes the next unsubmitted crop chunk for @p runtimeId (or binds an
    /// unbound batch to @p runtimeId) sliced up to @p maxBatchSize.
    bool TakeNextChunk(std::uint64_t runtimeId, std::size_t maxBatchSize, CropChunkWork& outChunk);

    /// Writes decoded postprocess results for one completed crop chunk back into
    /// its PendingCropBatch:
    /// - sample.objects -> appended to frame.objects with parentIndex = targetObjIdx
    /// - sample.attrs   -> appended to frame.objects[targetObjIdx].attrs
    void OnChunkCompleted(std::uint64_t cropBatchId,
                          std::size_t chunkIndex,
                          const std::vector<CropTargetRef>& targets,
                          const PostprocessBatchResult& decoded);

    /// Strict FIFO readiness check and extraction.
    bool HasReadyBatch() const;
    FrameResultBatch PopReadyBatch();

    /// Scheme B route purge: for any pending batch with submittedSlices == 0,
    /// removes frames matching (routeId, <= maxRouteEpoch) and rebuilds its
    /// unsubmitted crop list; erases the batch immediately (releasing FrameRefs)
    /// if all its frames were purged. Returns the number of purged frames.
    std::size_t PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch);

    std::size_t PendingBatchCount() const { return m_batches.size(); }
    bool HasUnsubmittedChunksForRuntime(std::uint64_t runtimeId) const;
    bool HasRunningChunksForRuntime(std::uint64_t runtimeId) const;
    bool HasWorkForRuntime(std::uint64_t runtimeId) const {
        return HasUnsubmittedChunksForRuntime(runtimeId) || HasRunningChunksForRuntime(runtimeId);
    }

    /// Clears all pending crop batches and returns the total number of frames
    /// released.
    std::size_t Clear();

private:
    struct CropEntry {
        CropTargetRef target;
        CropRect rect;
    };

    struct PendingCropBatch {
        std::uint64_t batchId = 0;
        std::uint64_t boundRuntimeId = 0;
        std::vector<FrameResult> frames;
        std::vector<GpuFrame> sourceFrames;
        std::vector<CropEntry> crops;
        std::size_t nextCropIndex = 0;
        std::size_t submittedSlices = 0;
        std::size_t runningSlices = 0;
        bool ready = false;
    };

    bool MatchesFilter(const ObjectInfo& obj) const;
    void ExtractCropsForBatch(PendingCropBatch& batch,
                              const std::string& moduleName,
                              std::size_t& outExtracted,
                              std::size_t& outSkippedInvalid) const;

    std::vector<int> m_filterClassIds;
    std::string m_filterModelName;
    std::string m_moduleName;
    std::deque<PendingCropBatch> m_batches;
    std::uint64_t m_nextBatchId = 1;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_CROP_BATCH_AGGREGATOR_HPP

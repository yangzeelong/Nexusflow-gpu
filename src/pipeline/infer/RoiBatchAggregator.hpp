#ifndef NEXUSFLOW_GPU_PIPELINE_INFER_ROI_BATCH_AGGREGATOR_HPP
#define NEXUSFLOW_GPU_PIPELINE_INFER_ROI_BATCH_AGGREGATOR_HPP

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

/// One slice of ROIs extracted from a single PendingRoiBatch ready to submit to
/// an InferRunner belonging to @ref runtimeId.
struct RoiChunkWork {
    std::uint64_t roiBatchId = 0;
    std::uint64_t runtimeId = 0;
    std::size_t chunkIndex = 0;
    std::vector<GpuFrame> sourceFrames;
    std::vector<RoiRect> rois;
    std::vector<RoiTargetRef> targets;
};

/// Counters returned by RoiBatchAggregator::StageBatch().
struct RoiStageStats {
    std::size_t framesAccepted = 0;
    std::size_t framesDroppedStale = 0;
    std::size_t framesDroppedInvalid = 0;
    std::size_t roisExtracted = 0;
    std::size_t roisSkippedInvalid = 0;
    bool batchEnqueued = false;
    bool zeroRoiFastPass = false;
};

/// Worker-thread-exclusive lock-free state machine for cropFromObjects=true.
///
/// Validates incoming FrameResultBatch entries, extracts and clips RoiRects
/// filtered by optional filterClassIds / filterModelName, slices ROIs according
/// to the bound runtime's maxBatchSize (tracked by uint64_t runtimeId, never a
/// bare pointer), writes back decoded child ObjectInfo (with parentIndex) and
/// AttrInfo onto shallow-copied upstream FrameResults, and emits completed
/// FrameResultBatches in strict FIFO order.
class RoiBatchAggregator {
public:
    RoiBatchAggregator() = default;

    void Configure(const std::vector<int>& filterClassIds,
                   const std::string& filterModelName,
                   const std::string& moduleName = std::string());

    /// Validates a FrameResult's FrameRef, geometry, and stamp consistency, and
    /// reconstructs a zero-copy GpuFrame view sharing its GpuBuffer.
    static bool ReconstructFrameFromRef(const FrameResult& result, GpuFrame& outFrame, std::string* error = nullptr);

    /// Clips @p box in source-image pixel space to [0, frameWidth) x [0, frameHeight).
    static bool ClipBoxToRoi(const BoundingBox& box, int frameWidth, int frameHeight, RoiRect& outRoi);

    /// Validates, filters, and stages one incoming FrameResultBatch.
    /// Does NOT mutate @p input.
    /// If 0 valid ROIs exist across accepted frames, marks the staged batch
    /// immediately ready (0-ROI fast path without touching GPU).
    RoiStageStats StageBatch(const FrameResultBatch& input,
                             std::uint64_t bindRuntimeId,
                             RouteEpochTracker& routeTracker,
                             const std::string& moduleName);

    /// Takes the next unsubmitted ROI chunk for @p runtimeId (or binds an
    /// unbound batch to @p runtimeId) sliced up to @p maxBatchSize.
    bool TakeNextChunk(std::uint64_t runtimeId, std::size_t maxBatchSize, RoiChunkWork& outChunk);

    /// Writes decoded postprocess results for one completed ROI chunk back into
    /// its PendingRoiBatch:
    /// - sample.objects -> appended to frame.objects with parentIndex = targetObjIdx
    /// - sample.attrs   -> appended to frame.objects[targetObjIdx].attrs
    void OnChunkCompleted(std::uint64_t roiBatchId,
                          std::size_t chunkIndex,
                          const std::vector<RoiTargetRef>& targets,
                          const PostprocessBatchResult& decoded);

    /// Strict FIFO readiness check and extraction.
    bool HasReadyBatch() const;
    FrameResultBatch PopReadyBatch();

    /// Scheme B route purge: for any pending batch with submittedSlices == 0,
    /// removes frames matching (routeId, <= maxRouteEpoch) and rebuilds its
    /// unsubmitted ROI list; erases the batch immediately (releasing FrameRefs)
    /// if all its frames were purged. Returns the number of purged frames.
    std::size_t PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch);

    std::size_t PendingBatchCount() const { return m_batches.size(); }
    bool HasUnsubmittedChunksForRuntime(std::uint64_t runtimeId) const;
    bool HasInFlightChunksForRuntime(std::uint64_t runtimeId) const;
    bool HasWorkForRuntime(std::uint64_t runtimeId) const {
        return HasUnsubmittedChunksForRuntime(runtimeId) || HasInFlightChunksForRuntime(runtimeId);
    }

    /// Clears all pending ROI batches and returns the total number of frames
    /// released.
    std::size_t Clear();

private:
    struct RoiEntry {
        RoiTargetRef target;
        RoiRect rect;
    };

    struct PendingRoiBatch {
        std::uint64_t batchId = 0;
        std::uint64_t boundRuntimeId = 0;
        std::vector<FrameResult> frames;
        std::vector<GpuFrame> sourceFrames;
        std::vector<RoiEntry> rois;
        std::size_t nextRoiIndex = 0;
        std::size_t submittedSlices = 0;
        std::size_t inFlightSlices = 0;
        bool ready = false;
    };

    bool MatchesFilter(const ObjectInfo& obj) const;
    void ExtractRoisForBatch(PendingRoiBatch& batch,
                             const std::string& moduleName,
                             std::size_t& outExtracted,
                             std::size_t& outSkippedInvalid) const;

    std::vector<int> m_filterClassIds;
    std::string m_filterModelName;
    std::string m_moduleName;
    std::deque<PendingRoiBatch> m_batches;
    std::uint64_t m_nextBatchId = 1;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_INFER_ROI_BATCH_AGGREGATOR_HPP

#include "pipeline/infer/CropBatchAggregator.hpp"

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace nexusflow {
namespace gpu {

namespace {

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool ValidateFrameRecordGeometry(const FrameRecord& record, std::string* error) {
    if (!record.IsValid()) {
        SetError(error, "FrameRef buffer is null or invalid");
        return false;
    }
    if (record.width <= 0 || record.height <= 0) {
        SetError(error, "FrameRef has non-positive width or height");
        return false;
    }

    std::uint64_t requiredBytes = 0;
    if (record.format == PixelFormat::kNV12) {
        if ((record.height % 2) != 0) {
            SetError(error, "NV12 FrameRef requires even height");
            return false;
        }
        const std::uint64_t minRow = static_cast<std::uint64_t>(record.width);
        const std::uint64_t rowStride = record.pitch > 0 ? static_cast<std::uint64_t>(record.pitch) : minRow;
        const std::uint64_t totalRows = static_cast<std::uint64_t>(record.height) * 3u / 2u;
        if (rowStride < minRow || totalRows > std::numeric_limits<std::uint64_t>::max() / rowStride) {
            SetError(error, "NV12 FrameRef has invalid stride");
            return false;
        }
        requiredBytes = rowStride * totalRows;
    } else {
        std::uint64_t channels = 0;
        switch (record.format) {
            case PixelFormat::kRGB8:
            case PixelFormat::kBGR8:
                channels = 3;
                break;
            case PixelFormat::kRGBA8:
            case PixelFormat::kBGRA8:
                channels = 4;
                break;
            default:
                SetError(error, "FrameRef has unsupported pixel format");
                return false;
        }
        const std::uint64_t minRow = static_cast<std::uint64_t>(record.width) * channels;
        const std::uint64_t rowStride = record.pitch > 0 ? static_cast<std::uint64_t>(record.pitch) : minRow;
        if (rowStride < minRow ||
            static_cast<std::uint64_t>(record.height) > std::numeric_limits<std::uint64_t>::max() / rowStride) {
            SetError(error, "FrameRef has invalid stride");
            return false;
        }
        requiredBytes = rowStride * static_cast<std::uint64_t>(record.height);
    }

    if (static_cast<std::uint64_t>(record.buffer->SizeBytes()) < requiredBytes) {
        SetError(error, "FrameRef buffer is smaller than its geometry requires");
        return false;
    }
    return true;
}

FrameStamp ResolveResultStamp(const FrameResult& result) {
    FrameStamp stamp = result.stamp;
    if (stamp.key.sourceId == 0 && result.routeId != 0) {
        stamp.key.sourceId = result.routeId;
    }
    return stamp;
}

}  // namespace

void CropBatchAggregator::Configure(const std::vector<int>& filterClassIds,
                                    const std::string& filterModelName,
                                    const std::string& moduleName) {
    m_filterClassIds = filterClassIds;
    m_filterModelName = filterModelName;
    m_moduleName = moduleName;
}

bool CropBatchAggregator::ReconstructFrameFromRef(const FrameResult& result, GpuFrame& outFrame, std::string* error) {
    if (!result.frameRef) {
        SetError(error, "FrameResult has null FrameRef");
        return false;
    }
    const FrameRecord& record = *result.frameRef;
    if (!ValidateFrameRecordGeometry(record, error)) {
        return false;
    }

    const FrameStamp actual = ResolveResultStamp(result);
    if (actual != record.stamp) {
        SetError(error, "FrameResult stamp contradicts FrameRef stamp");
        return false;
    }

    GpuFrame frame;
    frame.buffer = record.buffer;
    frame.readyEvent = record.readyEvent;
    frame.frameId = record.stamp.key.frameIndex;
    frame.ptsUs = record.stamp.ptsUs;
    frame.streamId = record.stamp.key.sourceId;
    frame.stamp = record.stamp;
    frame.frameRef = result.frameRef;
    frame.width = record.width;
    frame.height = record.height;
    frame.pitch = record.pitch;
    frame.format = record.format;
    outFrame = std::move(frame);
    return true;
}

bool CropBatchAggregator::ClipBoxToCrop(const BoundingBox& box, int frameWidth, int frameHeight, CropRect& outCrop) {
    if (frameWidth <= 0 || frameHeight <= 0) {
        return false;
    }
    if (!std::isfinite(box.x1) || !std::isfinite(box.y1) || !std::isfinite(box.x2) || !std::isfinite(box.y2) ||
        !(box.x2 > box.x1) || !(box.y2 > box.y1)) {
        return false;
    }
    const double maxW = static_cast<double>(frameWidth);
    const double maxH = static_cast<double>(frameHeight);
    const double lx = std::max(0.0, std::min(maxW, static_cast<double>(box.x1)));
    const double ty = std::max(0.0, std::min(maxH, static_cast<double>(box.y1)));
    const double rx = std::max(0.0, std::min(maxW, static_cast<double>(box.x2)));
    const double by = std::max(0.0, std::min(maxH, static_cast<double>(box.y2)));
    if (!(rx > lx) || !(by > ty)) {
        return false;
    }

    const int left = std::max(0, static_cast<int>(std::floor(lx)));
    const int top = std::max(0, static_cast<int>(std::floor(ty)));
    const int right = std::min(frameWidth, static_cast<int>(std::ceil(rx)));
    const int bottom = std::min(frameHeight, static_cast<int>(std::ceil(by)));
    if (right <= left || bottom <= top) {
        return false;
    }

    outCrop.x = left;
    outCrop.y = top;
    outCrop.width = right - left;
    outCrop.height = bottom - top;
    return true;
}

bool CropBatchAggregator::MatchesFilter(const ObjectInfo& obj) const {
    if (!m_filterClassIds.empty()) {
        if (std::find(m_filterClassIds.begin(), m_filterClassIds.end(), obj.classId) == m_filterClassIds.end()) {
            return false;
        }
    }
    if (!m_filterModelName.empty() && obj.modelName != m_filterModelName) {
        return false;
    }
    return true;
}

void CropBatchAggregator::ExtractCropsForBatch(PendingCropBatch& batch,
                                               const std::string& moduleName,
                                               std::size_t& outExtracted,
                                               std::size_t& outSkippedInvalid) const {
    batch.crops.clear();
    batch.nextCropIndex = 0;

    for (std::size_t f = 0; f < batch.frames.size(); ++f) {
        const FrameResult& frameResult = batch.frames[f];
        const GpuFrame& sourceFrame = batch.sourceFrames[f];
        for (std::size_t objIdx = 0; objIdx < frameResult.objects.size(); ++objIdx) {
            const ObjectInfo& obj = frameResult.objects[objIdx];
            if (!MatchesFilter(obj)) {
                continue;
            }
            CropRect crop;
            crop.frameIndex = f;
            if (!ClipBoxToCrop(obj.box, sourceFrame.width, sourceFrame.height, crop)) {
                ++outSkippedInvalid;
                LOG_WARN(
                    "GpuInferModule[{}]: skipped invalid crop box on frameIndex={} objectIndex={} "
                    "box=({},{},{},{})",
                    moduleName,
                    frameResult.stamp.key.frameIndex,
                    objIdx,
                    obj.box.x1,
                    obj.box.y1,
                    obj.box.x2,
                    obj.box.y2);
                continue;
            }
            CropEntry entry;
            entry.target.frameIndex = f;
            entry.target.objectIndex = objIdx;
            entry.rect = crop;
            batch.crops.push_back(entry);
            ++outExtracted;
        }
    }
}

CropStageStats CropBatchAggregator::StageBatch(const FrameResultBatch& input,
                                               std::uint64_t bindRuntimeId,
                                               RouteEpochTracker& routeTracker,
                                               const std::string& moduleName) {
    const std::string& logModuleName = moduleName.empty() ? m_moduleName : moduleName;
    CropStageStats stats;
    if (input.empty()) {
        return stats;
    }

    PendingCropBatch batch;
    batch.batchId = m_nextBatchId++;
    batch.boundRuntimeId = bindRuntimeId;
    batch.frames.reserve(input.size());
    batch.sourceFrames.reserve(input.size());

    for (std::size_t i = 0; i < input.size(); ++i) {
        const FrameResult& upstream = input[i];
        const FrameStamp stamp = ResolveResultStamp(upstream);
        const std::uint32_t routeId = stamp.key.sourceId;

        const RouteEpochVerdict verdict = routeTracker.EvaluateFrame(routeId, stamp.key.routeEpoch);
        if (verdict == RouteEpochVerdict::kDropStale) {
            ++stats.framesDroppedStale;
            continue;
        }

        GpuFrame reconstructed;
        std::string refError;
        if (!ReconstructFrameFromRef(upstream, reconstructed, &refError)) {
            ++stats.framesDroppedInvalid;
            LOG_WARN(
                "GpuInferModule[{}]: dropping invalid FrameResult at batch index {} (routeId={}, "
                "frameIndex={}): {}",
                logModuleName,
                i,
                routeId,
                stamp.key.frameIndex,
                refError);
            continue;
        }

        // Shallow-copy upstream CPU metadata while preserving existing objects
        // order/indices untouched and sharing FrameRef with zero VRAM copy.
        FrameResult copy = upstream;
        copy.routeId = routeId;
        copy.stamp = reconstructed.stamp;
        if (copy.frameWidth <= 0) {
            copy.frameWidth = reconstructed.width;
        }
        if (copy.frameHeight <= 0) {
            copy.frameHeight = reconstructed.height;
        }

        batch.frames.push_back(std::move(copy));
        batch.sourceFrames.push_back(std::move(reconstructed));
        ++stats.framesAccepted;
    }

    if (batch.frames.empty()) {
        return stats;
    }

    ExtractCropsForBatch(batch, logModuleName, stats.cropsExtracted, stats.cropsSkippedInvalid);

    if (batch.crops.empty()) {
        // 0-crop fast path: mark immediately complete without touching GPU,
        // memory pool, or any InferRunner, and detach from runtime binding.
        batch.ready = true;
        batch.boundRuntimeId = 0;
        batch.sourceFrames.clear();
        stats.zeroCropFastPass = true;
    }

    m_batches.push_back(std::move(batch));
    stats.batchEnqueued = true;
    return stats;
}

bool CropBatchAggregator::TakeNextChunk(std::uint64_t runtimeId, std::size_t maxBatchSize, CropChunkWork& outChunk) {
    if (runtimeId == 0 || maxBatchSize == 0) {
        return false;
    }
    for (std::size_t bi = 0; bi < m_batches.size(); ++bi) {
        PendingCropBatch& batch = m_batches[bi];
        if (batch.ready || batch.nextCropIndex >= batch.crops.size()) {
            continue;
        }
        if (batch.boundRuntimeId == 0) {
            batch.boundRuntimeId = runtimeId;
        }
        if (batch.boundRuntimeId != runtimeId) {
            continue;
        }

        const std::size_t remaining = batch.crops.size() - batch.nextCropIndex;
        const std::size_t count = std::min(remaining, maxBatchSize);
        if (count == 0) {
            continue;
        }

        outChunk = CropChunkWork();
        outChunk.cropBatchId = batch.batchId;
        outChunk.runtimeId = runtimeId;
        outChunk.chunkIndex = batch.submittedSlices;
        outChunk.sourceFrames = batch.sourceFrames;
        outChunk.crops.reserve(count);
        outChunk.targets.reserve(count);
        for (std::size_t k = 0; k < count; ++k) {
            const CropEntry& entry = batch.crops[batch.nextCropIndex + k];
            outChunk.crops.push_back(entry.rect);
            outChunk.targets.push_back(entry.target);
        }

        batch.nextCropIndex += count;
        ++batch.submittedSlices;
        ++batch.runningSlices;
        return true;
    }
    return false;
}

void CropBatchAggregator::OnChunkCompleted(std::uint64_t cropBatchId,
                                           std::size_t chunkIndex,
                                           const std::vector<CropTargetRef>& targets,
                                           const PostprocessBatchResult& decoded) {
    (void)chunkIndex;
    PendingCropBatch* batch = nullptr;
    for (std::size_t i = 0; i < m_batches.size(); ++i) {
        if (m_batches[i].batchId == cropBatchId) {
            batch = &m_batches[i];
            break;
        }
    }
    if (batch == nullptr) {
        throw std::runtime_error("CropBatchAggregator: completion references unknown cropBatchId " +
                                 std::to_string(cropBatchId));
    }
    if (batch->runningSlices == 0) {
        throw std::runtime_error("CropBatchAggregator: completion has zero running slices for cropBatchId " +
                                 std::to_string(cropBatchId));
    }
    if (targets.size() != decoded.size()) {
        throw std::runtime_error("CropBatchAggregator: decoded sample count does not match crop target count");
    }

    for (std::size_t k = 0; k < targets.size(); ++k) {
        const CropTargetRef& ref = targets[k];
        if (ref.frameIndex >= batch->frames.size()) {
            throw std::runtime_error("CropBatchAggregator: crop target frameIndex out of range");
        }
        FrameResult& frame = batch->frames[ref.frameIndex];
        if (ref.objectIndex >= frame.objects.size()) {
            throw std::runtime_error("CropBatchAggregator: crop target objectIndex out of range");
        }

        const PostprocessSample& sample = decoded[k];

        // Append decoded attributes onto the targeted parent object.
        if (!sample.attrs.empty()) {
            std::vector<AttrInfo>& dstAttrs = frame.objects[ref.objectIndex].attrs;
            dstAttrs.reserve(dstAttrs.size() + sample.attrs.size());
            for (std::size_t a = 0; a < sample.attrs.size(); ++a) {
                dstAttrs.push_back(sample.attrs[a]);
            }
        }

        // Append decoded child objects at the tail of frame.objects with
        // parentIndex pointing to targetObjectIndex so existing indices stay stable.
        if (!sample.objects.empty()) {
            frame.objects.reserve(frame.objects.size() + sample.objects.size());
            for (std::size_t o = 0; o < sample.objects.size(); ++o) {
                ObjectInfo child = sample.objects[o];
                child.parentIndex = static_cast<int>(ref.objectIndex);
                frame.objects.push_back(std::move(child));
            }
        }
    }

    --batch->runningSlices;
    if (batch->runningSlices == 0 && batch->nextCropIndex >= batch->crops.size()) {
        batch->ready = true;
        batch->sourceFrames.clear();
    }
}

bool CropBatchAggregator::HasReadyBatch() const {
    return !m_batches.empty() && m_batches.front().ready;
}

FrameResultBatch CropBatchAggregator::PopReadyBatch() {
    if (!HasReadyBatch()) {
        return FrameResultBatch();
    }
    FrameResultBatch out = std::move(m_batches.front().frames);
    m_batches.pop_front();
    return out;
}

std::size_t CropBatchAggregator::PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch) {
    std::size_t purgedFrames = 0;

    for (auto it = m_batches.begin(); it != m_batches.end();) {
        PendingCropBatch& batch = *it;
        if (batch.submittedSlices > 0) {
            // Already has slices in flight on GPU; downstream RouteEpochTracker
            // tombstone will discard stale frames upon delivery.
            ++it;
            continue;
        }

        std::vector<FrameResult> keptFrames;
        std::vector<GpuFrame> keptSourceFrames;
        keptFrames.reserve(batch.frames.size());
        keptSourceFrames.reserve(batch.sourceFrames.size());

        std::size_t batchPurged = 0;
        for (std::size_t i = 0; i < batch.frames.size(); ++i) {
            const FrameResult& f = batch.frames[i];
            if (f.routeId == routeId && f.stamp.key.routeEpoch <= maxRouteEpoch) {
                ++batchPurged;
                continue;
            }
            keptFrames.push_back(std::move(batch.frames[i]));
            if (i < batch.sourceFrames.size()) {
                keptSourceFrames.push_back(std::move(batch.sourceFrames[i]));
            }
        }

        if (batchPurged == 0) {
            ++it;
            continue;
        }

        purgedFrames += batchPurged;
        if (keptFrames.empty()) {
            it = m_batches.erase(it);
            continue;
        }

        batch.frames = std::move(keptFrames);
        batch.sourceFrames = std::move(keptSourceFrames);

        if (!batch.ready) {
            std::size_t ignoredExtracted = 0;
            std::size_t ignoredSkipped = 0;
            ExtractCropsForBatch(batch, m_moduleName, ignoredExtracted, ignoredSkipped);
            if (batch.crops.empty()) {
                batch.ready = true;
                batch.boundRuntimeId = 0;
                batch.sourceFrames.clear();
            }
        }
        ++it;
    }

    return purgedFrames;
}

bool CropBatchAggregator::HasUnsubmittedChunksForRuntime(std::uint64_t runtimeId) const {
    if (runtimeId == 0) {
        return false;
    }
    for (std::size_t i = 0; i < m_batches.size(); ++i) {
        const PendingCropBatch& batch = m_batches[i];
        if (!batch.ready && batch.nextCropIndex < batch.crops.size() &&
            (batch.boundRuntimeId == runtimeId || batch.boundRuntimeId == 0)) {
            return true;
        }
    }
    return false;
}

bool CropBatchAggregator::HasRunningChunksForRuntime(std::uint64_t runtimeId) const {
    if (runtimeId == 0) {
        return false;
    }
    for (std::size_t i = 0; i < m_batches.size(); ++i) {
        const PendingCropBatch& batch = m_batches[i];
        if (batch.boundRuntimeId == runtimeId && batch.runningSlices > 0) {
            return true;
        }
    }
    return false;
}

std::size_t CropBatchAggregator::Clear() {
    std::size_t releasedFrames = 0;
    for (std::size_t i = 0; i < m_batches.size(); ++i) {
        releasedFrames += m_batches[i].frames.size();
    }
    m_batches.clear();
    return releasedFrames;
}

}  // namespace gpu
}  // namespace nexusflow

#ifndef NEXUSFLOW_GPU_PROCESSING_FRAME_BATCHER_HPP
#define NEXUSFLOW_GPU_PROCESSING_FRAME_BATCHER_HPP

#include "payload/GpuPayload.hpp"

#include <nexusflow/ErrorCode.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Overflow policy for one camera's unbatched accumulation buffer.
enum class FrameBatcherOverflowPolicy {
    /// Real-time default: when the target camera is at capacity, evict that
    /// camera's oldest unbatched frame and accept the new one. Frames already
    /// returned by TakeBatch() (or in flight elsewhere) are never touched.
    kDropOldest = 0,
    /// Never drop frames: when the target camera is at capacity, Push() returns
    /// kFull and the caller retries after harvesting a completed batch.
    kBlock,
};

/// Result of FrameBatcher::Push().
enum class FrameBatchPushResult {
    /// The frame was stored; the target camera was below its capacity.
    kAccepted = 0,
    /// kDropOldest only: the target camera's oldest unbatched frame was evicted
    /// and the new frame was stored.
    kDroppedOldestAccepted,
    /// kBlock only: the target camera was at capacity. The frame was NOT stored
    /// and no buffered frame or ordering changed; the caller must retain the
    /// frame and retry after taking a batch.
    kFull,
};

/// One batched frame with its explicit camera id. cameraId is kept separately
/// from GpuFrame fields so v0.3 outputs can carry camera identity without
/// relying on legacy route/epoch or GpuFrame.streamId fields.
struct BatchedFrame {
    std::uint32_t cameraId = 0;
    GpuFrame frame;
};

/// Configuration of FrameBatcher.
struct FrameBatcherConfig {
    /// Maximum number of frames returned by one TakeBatch() call. Must be > 0.
    /// The dynamic inference batch range up to 32 is supported; FrameBatcher
    /// imposes no fixed upper bound.
    std::size_t maxBatchSize = 4;
    /// Per-camera cap on buffered (unbatched) frames. Zero selects
    /// maxBatchSize. A non-zero value is used as-is, including values below
    /// maxBatchSize: with fewer active cameras than needed to reach
    /// maxBatchSize, a full batch may then never form without TakeBatch(true).
    /// Use 0 (or a value >= maxBatchSize) when any single camera must be able
    /// to fill a batch on its own.
    std::size_t maxBufferedFramesPerCamera = 0;
    /// Behaviour when a camera's buffer is at capacity.
    FrameBatcherOverflowPolicy overflowPolicy = FrameBatcherOverflowPolicy::kDropOldest;
};

/// Cumulative counters and current gauges reported by FrameBatcher::GetStats().
/// Counters are monotonic since construction and survive Clear() and Configure().
struct FrameBatcherStats {
    /// Frames accepted by Push() (kAccepted or kDroppedOldestAccepted). A frame
    /// accepted and later evicted by kDropOldest is counted here and in
    /// droppedOldestTotal. Frames rejected with kFull are not counted here.
    std::uint64_t pushedTotal = 0;
    /// Frames returned by TakeBatch().
    std::uint64_t takenTotal = 0;
    /// Frames evicted by kDropOldest overflow. Clear() does not increment this.
    std::uint64_t droppedOldestTotal = 0;
    /// Push() calls rejected with kFull under kBlock.
    std::uint64_t rejectedFullTotal = 0;
    /// Current number of buffered frames (gauge).
    std::size_t bufferedFrames = 0;
    /// Current number of camera ids with at least one buffered frame (gauge).
    std::size_t bufferedCameras = 0;
    /// High-water mark of bufferedFrames since construction. Monotonic; never
    /// lowered or reset by TakeBatch(), Clear(), or Configure().
    std::size_t maxBufferedFrames = 0;
};

/// Working-thread-local accumulation buffer for GpuInferModule, keyed by
/// cameraId.
///
/// FrameBatcher is deliberately NOT a queue: it owns no threads, creates no
/// locks or condition variables, and never touches the GPU. It must be used
/// from a single worker thread only (not thread-safe). Frames are stored and
/// returned by value as GpuFrame (shared_ptr handles only), so buffering adds
/// no device copies.
///
/// Per-camera FIFO: frames of one camera are always returned in Push() order.
/// Effective per-camera capacity is maxBufferedFramesPerCamera when non-zero,
/// otherwise maxBatchSize.
///
/// TakeBatch(false) emits only when at least maxBatchSize frames are pending
/// and then returns exactly maxBatchSize frames. TakeBatch(true) flushes a
/// partial tail and returns min(maxBatchSize, pending frames). Frames are
/// drained round-robin: the camera order starts in first-Push (or re-activation)
/// order, new active cameras are appended at the back, and each pass takes one
/// frame per camera before returning to the first camera. If fewer cameras are
/// pending than maxBatchSize, a pass wraps around and takes another frame from
/// the first camera. Empty cameras are erased from both the frame map and the
/// round-robin order immediately. Output is deterministic for a given sequence
/// of Push()/TakeBatch() calls.
///
/// Clear() discards every buffered frame and returns the number discarded so
/// the owner can keep a separate stop-drop counter. Clear() is not an overflow
/// drop (droppedOldestTotal/rejectedFullTotal are unchanged) and cumulative
/// counters survive it.
class FrameBatcher {
public:
    /// Constructs with @p config when it is valid. If @p config is invalid
    /// (maxBatchSize == 0, unknown policy, or capacity below already buffered
    /// state), the batcher stays in its default-constructed configuration;
    /// call Configure() when validation failures must be observed.
    explicit FrameBatcher(const FrameBatcherConfig& config = FrameBatcherConfig());

    /// Validates and applies @p config. Returns ErrorCode::FAILURE without
    /// changing anything when:
    /// - maxBatchSize == 0,
    /// - overflowPolicy is not kDropOldest or kBlock, or
    /// - any camera currently holds more frames than the new effective
    ///   per-camera capacity (Configure never evicts buffered frames; take or
    ///   Clear() them first).
    /// On success buffered frames, round-robin order, and all cumulative stats
    /// are preserved. maxBatchSize values up to 32 are supported (no upper cap).
    ErrorCode Configure(const FrameBatcherConfig& config);

    const FrameBatcherConfig& GetConfig() const { return m_config; }

    /// Attempts to buffer @p frame for @p cameraId.
    /// - Below capacity: stores the frame and returns kAccepted.
    /// - At capacity with kDropOldest: evicts the oldest unbatched frame of
    ///   this camera only, stores the new frame, increments droppedOldestTotal,
    ///   and returns kDroppedOldestAccepted. Other cameras are untouched.
    /// - At capacity with kBlock: increments rejectedFullTotal and returns
    ///   kFull. No buffered frame, per-camera count, or round-robin order
    ///   changes; the frame is not stored, so the caller must retain it and
    ///   retry later.
    /// An accepted frame increments pushedTotal.
    FrameBatchPushResult Push(std::uint32_t cameraId, GpuFrame frame);

    /// Removes and returns up to maxBatchSize frames in deterministic
    /// round-robin order (one frame per camera per pass, FIFO within a camera).
    /// With force == false, returns an empty vector unless at least
    /// maxBatchSize frames are buffered; otherwise returns exactly maxBatchSize.
    /// With force == true, returns min(maxBatchSize, bufferedFrames) frames
    /// (empty only when nothing is buffered), flushing a partial tail.
    std::vector<BatchedFrame> TakeBatch(bool force = false);

    /// Discards all buffered frames, clears per-camera state, and returns how
    /// many frames were discarded. Cumulative counters and maxBufferedFrames
    /// survive; neither overflow counter is incremented. The owner can add the
    /// returned count to a separate stop/clear drop counter.
    std::size_t Clear();

    /// Removes buffered frames belonging to @p routeId whose
    /// `EffectiveStamp().key.routeEpoch <= maxRouteEpoch`, preserving FIFO order
    /// of any remaining newer-epoch frames of @p routeId. If @p routeId's queue
    /// becomes empty, erases it from internal maps and the round-robin order
    /// without disturbing other cameras' relative order. Evicted frames and
    /// their FrameRefs are released immediately; overflow counters
    /// (droppedOldestTotal / rejectedFullTotal) are not incremented.
    /// Returns the number of purged frames.
    std::size_t PurgeRoute(std::uint32_t routeId, std::uint64_t maxRouteEpoch);

    /// True when PendingFrames() >= maxBatchSize, i.e. TakeBatch(false) emits.
    bool HasFullBatch() const { return m_pendingFrames >= m_config.maxBatchSize; }
    /// Current total buffered frames (all cameras).
    std::size_t PendingFrames() const { return m_pendingFrames; }
    /// Buffered frames for @p cameraId (0 when the camera is not buffered).
    std::size_t PendingFramesForCamera(std::uint32_t cameraId) const;
    /// Number of cameras with at least one buffered frame.
    std::size_t CameraCount() const { return m_cameraQueues.size(); }
    /// Effective per-camera buffered frame capacity under the current config.
    std::size_t PerCameraCapacity() const { return m_perCameraCapacity; }
    /// Snapshot of cumulative counters plus current gauges.
    FrameBatcherStats GetStats() const;

private:
    FrameBatcherConfig m_config;
    std::size_t m_perCameraCapacity = 4;
    /// FIFO of unbatched frames per camera. Empty camera entries are erased.
    std::map<std::uint32_t, std::deque<GpuFrame>> m_cameraQueues;
    /// Round-robin order of non-empty cameras. Each buffered camera appears
    /// exactly once; front is the next camera to serve.
    std::deque<std::uint32_t> m_cameraOrder;
    std::size_t m_pendingFrames = 0;
    std::size_t m_maxBufferedFrames = 0;
    std::uint64_t m_pushedTotal = 0;
    std::uint64_t m_takenTotal = 0;
    std::uint64_t m_droppedOldestTotal = 0;
    std::uint64_t m_rejectedFullTotal = 0;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PROCESSING_FRAME_BATCHER_HPP

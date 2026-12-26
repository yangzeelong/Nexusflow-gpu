#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include <nexstream/Nexstream.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace nexusflow {
namespace gpu {

class GpuBuffer;

namespace demo {

/// Active source module that pulls a live stream or a video file through
/// NexStream and broadcasts zero-copy `GpuFrame` messages (RGB24, device memory).
///
/// Why an internal reader thread: `nexstream::VideoReader::ReadFrame()` blocks
/// while waiting for the next frame, and NexusFlow stops a module by joining its
/// worker. Reading inline would therefore make `Pipeline::Stop()` wait for a
/// frame that may never arrive. The reader thread owns the blocking call, and
/// `OnGpuDeInit()` signals stop, wakes any wait condition (interrupting via
/// `VideoReader::Close()` only in live async-queue mode), and joins the thread
/// before final reader cleanup.
///
/// Config keys:
/// - `uri` (string): RTSP/RTMP URL or local file path (constructor argument wins).
/// - `streamId` (int, default 0, must be >= 0): route/stream identifier stamped on
///   every emitted `GpuFrame` (both decoded and placeholder frames).
/// - `outputWidth` / `outputHeight` (int, default 0 = native size).
/// - `liveDropOldFrames` (bool, default true): keep only the newest frames.
/// - `loopFile` (bool, default true): loop a local file at EOF (prefers `Seek(0)`
///   to avoid tearing down the decoder, falling back to reopen on error).
/// - `deviceId` (int, default 0).
/// - `startDelayMs` (int, default 0, must be >= 0): delays this route's first
///   *decoded* frame by that many milliseconds from the first `ProcessGpu()` call.
///   While the delay runs the module emits placeholder black frames instead of
///   pulling from the decode queue, so the reader thread keeps buffering and the
///   first real frame is available the moment the delay ends.
/// - `fallbackPlaceholderOnFailure` (bool, default false): when true, if opening
///   the stream fails, hits a terminal read error, or reaches non-looping EOF,
///   emits paced placeholder black frames instead of going silent so a single
///   broken route does not stall a multi-route batcher.
/// - `skipInterval` (int, default 1, must be >= 1): passed to NexStream
///   `VideoReaderConfig::skipInterval`. Drops skipped decoded frames inside
///   NexStream before NPP color conversion/scaling, keeping H.264/HEVC
///   reference-frame chains intact while cutting conversion and downstream load.
///
/// Why placeholder frames instead of staying silent: `GpuBatcherModule` in
/// multi-route mode only emits a batch once *every* route has an item (the batch
/// dimension is fixed at `routeCount`). A route that produced nothing during its
/// delay would stall the whole batch, so the routes that already started would
/// show no picture at all. The placeholder keeps the batch complete; the delayed
/// route's window simply shows black until its real frames arrive.
///
/// Placeholder details: one black device buffer is allocated in `OnGpuInit()` and
/// reused by every placeholder frame (its pixels never change), the frames share
/// the real frames' `frameId` counter so `FrameCache` lookups stay contiguous,
/// and they are emitted on a fixed 33 ms interval rather than once per `Process()`
/// call so the worker does not spin and the GPU is not flooded with preprocess
/// work for frames nobody sees.
class NexStreamSourceModule : public GpuModuleBase {
public:
    NexStreamSourceModule(std::string name,
                          std::string uri,
                          int defaultDeviceId = 0);
    ~NexStreamSourceModule() override;

    ErrorCode Configure(const Config& config) override;

    /// Non-blocking stop signal for parallel multi-route teardown.
    /// Sets `m_stopping` and wakes any wait condition so `ReaderLoop()` exits
    /// promptly without touching `VideoReader::Close()`, preserving single-threaded
    /// teardown safety in offline synchronous mode.
    void RequestStop();

    const std::string& GetUri() const { return m_uri; }
    std::size_t GetMaxInFlightFrames() const { return m_maxInFlightFrames; }
    std::size_t GetInFlightFrames() const;
    std::uint64_t GetPlaceholderFrameCount() const {
        return m_placeholderFrames.load(std::memory_order_relaxed);
    }
    std::uint64_t GetReconnectSuccessCount() const {
        return m_reconnectSuccesses.load(std::memory_order_relaxed);
    }

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    struct InFlightGate {
        std::mutex mutex;
        std::condition_variable cv;
        std::size_t inFlight = 0;
    };

    void ReaderLoop();
    bool OpenReader();
    void InterruptReader();
    void StopAndJoinReader();
    bool AllocatePlaceholderFrame();
    void EmitPlaceholderFrame();

    std::string m_uri;
    int m_streamId = 0;
    int m_outputWidth = 0;
    int m_outputHeight = 0;
    bool m_liveDropOldFrames = false;
    bool m_loopFile = true;
    int m_startDelayMs = 0;
    bool m_fallbackPlaceholderOnFailure = false;
    int m_skipInterval = 1;
    std::size_t m_maxInFlightFrames = 4;
    std::shared_ptr<InFlightGate> m_inFlightGate;

    std::mutex m_readerMutex;
    std::shared_ptr<nexstream::VideoReader> m_reader;
    nexstream::VideoReaderConfig m_readerConfig;
    std::thread m_readerThread;
    bool m_readerStarted = false;
    std::atomic<bool> m_stopping{false};
    std::atomic<bool> m_readerFailed{false};
    std::mutex m_stopMutex;
    std::condition_variable m_stopCv;

    struct QueuedFrame {
        nexstream::VideoFrame frame;
        std::uint64_t sourceEpoch = 0;
    };

    std::mutex m_queueMutex;
    std::condition_variable m_queueCv;
    std::deque<QueuedFrame> m_queue;
    std::size_t m_maxQueueDepth = 2;

    std::uint64_t m_nextFrameId = 0;
    std::uint64_t m_monotonicEpoch = 0;
    std::uint64_t m_lastEpoch = 0;
    bool m_hasEpoch = false;

    // Start-delay and failure-fallback state. Only the worker thread touches
    // these after Init().
    std::chrono::steady_clock::time_point m_startTime;
    std::chrono::steady_clock::time_point m_lastPlaceholderTime;
    bool m_delayClockStarted = false;
    bool m_delayActive = false;
    bool m_failureFallbackLogged = false;
    std::shared_ptr<GpuBuffer> m_placeholderBuffer;
    int m_placeholderWidth = 0;
    int m_placeholderHeight = 0;
    std::atomic<std::uint64_t> m_placeholderFrames{0};
    std::atomic<std::uint64_t> m_reconnectSuccesses{0};
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP

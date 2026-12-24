#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include "FrameCache.hpp"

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
/// `OnGpuDeInit()` unblocks it through `VideoReader::Close()` before joining.
///
/// Config keys:
/// - `uri` (string): RTSP/RTMP URL or local file path (constructor argument wins).
/// - `outputWidth` / `outputHeight` (int, default 0 = native size).
/// - `liveDropOldFrames` (bool, default true): keep only the newest frames.
/// - `loopFile` (bool, default true): reopen a local file at EOF so a demo can
///   run unattended.
/// - `deviceId` (int, default 0).
/// - `startDelayMs` (int, default 0, must be >= 0): delays this route's first
///   *decoded* frame by that many milliseconds after `Init()`. While the delay
///   runs the module emits placeholder black frames instead of pulling from the
///   decode queue, so the reader thread keeps buffering and the first real frame
///   is available the moment the delay ends.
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
                          std::shared_ptr<FrameCache> cache,
                          int defaultDeviceId = 0);
    ~NexStreamSourceModule() override;

    ErrorCode Configure(const Config& config) override;

    const std::string& GetUri() const { return m_uri; }

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    void ReaderLoop();
    bool OpenReader();
    void CloseReader();
    bool AllocatePlaceholderFrame();
    void EmitPlaceholderFrame();

    std::string m_uri;
    std::shared_ptr<FrameCache> m_cache;
    int m_outputWidth = 0;
    int m_outputHeight = 0;
    bool m_liveDropOldFrames = false;
    bool m_loopFile = true;
    int m_startDelayMs = 0;

    std::unique_ptr<nexstream::VideoReader> m_reader;
    nexstream::VideoReaderConfig m_readerConfig;
    std::thread m_readerThread;
    std::atomic<bool> m_stopping{false};

    std::mutex m_queueMutex;
    std::condition_variable m_queueCv;
    std::deque<nexstream::VideoFrame> m_queue;
    std::size_t m_maxQueueDepth = 4;

    std::uint64_t m_nextFrameId = 0;
    std::uint32_t m_lastEpoch = 0;
    bool m_hasEpoch = false;

    // Start-delay state. Only the worker thread touches these after Init().
    std::chrono::steady_clock::time_point m_startTime;
    std::chrono::steady_clock::time_point m_lastPlaceholderTime;
    bool m_delayActive = false;
    std::shared_ptr<GpuBuffer> m_placeholderBuffer;
    int m_placeholderWidth = 0;
    int m_placeholderHeight = 0;
    std::uint64_t m_placeholderFrames = 0;
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP

#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP

#include <nexusflow_gpu/modules/GpuModuleBase.hpp>

#include "FrameCache.hpp"

#include <nexstream/Nexstream.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace nexusflow {
namespace gpu {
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

    std::string m_uri;
    std::shared_ptr<FrameCache> m_cache;
    int m_outputWidth = 0;
    int m_outputHeight = 0;
    bool m_liveDropOldFrames = false;
    bool m_loopFile = true;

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
};

} // namespace demo
} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_NEXSTREAM_SOURCE_MODULE_HPP

#include "NexStreamSourceModule.hpp"
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Message.hpp>

#include <chrono>
#include <cstring>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace demo {

namespace {

/// Placeholder frames are emitted on a fixed 33 ms interval during the start
/// delay. Emitting one per `Process()` call would spin the worker at thousands of
/// frames per second and saturate the GPU with preprocess work for frames nobody
/// sees. The effective rate is a little below 30 fps: a skipped call returns
/// without an output, so the worker's own idle backoff (sourceIdleMs, 1 ms) plus
/// the OS timer granularity add to the interval.
constexpr int kPlaceholderIntervalMs = 33;
constexpr std::size_t kMaxConcurrentOpens = 4u;

/// Process-wide semaphore limiting how many NVDEC/FFmpeg VideoReader::Open()
/// calls execute simultaneously. Opening 64 1080p hardware decoders at once
/// can contend on the CUDA driver lock / NVDEC session pool and intermittently
/// stall startup; bounding concurrency to 4 keeps 64-route startup deterministic.
struct ReaderOpenGate {
    std::mutex mutex;
    std::condition_variable cv;
    std::size_t active = 0;
};

ReaderOpenGate& GetReaderOpenGate() {
    static ReaderOpenGate gate;
    return gate;
}

/// Fallback placeholder geometry when `outputWidth`/`outputHeight` are 0 (native
/// size), which is only known after the reader has opened the stream.
constexpr int kDefaultPlaceholderWidth = 1280;
constexpr int kDefaultPlaceholderHeight = 720;

/// Converts a NexStream timestamp (in `TimeBase()` units) to microseconds.
std::int64_t PtsToMicroseconds(const nexstream::VideoFrame& frame) {
    const std::int64_t pts = frame.Pts();
    if (pts == nexstream::kNoPts) {
        return 0;
    }
    const nexstream::Rational tb = frame.TimeBase();
    if (!tb.IsValid()) {
        return 0;
    }
    return static_cast<std::int64_t>(static_cast<double>(pts) * tb.num * 1000000.0 / tb.den);
}

bool IsRetryable(nexstream::ErrorCode code) {
    return code == nexstream::ErrorCode::STREAM_DISCONNECTED || code == nexstream::ErrorCode::TIMEOUT ||
           code == nexstream::ErrorCode::IO_ERROR;
}

}  // namespace

NexStreamSourceModule::NexStreamSourceModule(std::string name, std::string uri, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_uri(std::move(uri)),
      m_inFlightGate(std::make_shared<InFlightGate>()) {}

std::size_t NexStreamSourceModule::GetInFlightFrames() const {
    if (!m_inFlightGate) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(m_inFlightGate->mutex);
    return m_inFlightGate->inFlight;
}

NexStreamSourceModule::~NexStreamSourceModule() {
    // DeInit() normally stops the reader; this covers a module destroyed without
    // a full pipeline teardown.
    StopAndJoinReader();
}

ErrorCode NexStreamSourceModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    m_uri = config.GetValueOrDefault<std::string>("uri", m_uri);
    m_streamId = config.GetValueOrDefault<int>("streamId", m_streamId);
    m_outputWidth = config.GetValueOrDefault<int>("outputWidth", m_outputWidth);
    m_outputHeight = config.GetValueOrDefault<int>("outputHeight", m_outputHeight);
    m_liveDropOldFrames = config.GetValueOrDefault<bool>("liveDropOldFrames", m_liveDropOldFrames);
    m_loopFile = config.GetValueOrDefault<bool>("loopFile", m_loopFile);
    m_startDelayMs = config.GetValueOrDefault<int>("startDelayMs", m_startDelayMs);
    m_fallbackPlaceholderOnFailure =
        config.GetValueOrDefault<bool>("fallbackPlaceholderOnFailure", m_fallbackPlaceholderOnFailure);
    m_skipInterval = config.GetValueOrDefault<int>("skipInterval", m_skipInterval);
    const int maxInFlight = config.GetValueOrDefault<int>("maxInFlightFrames", static_cast<int>(m_maxInFlightFrames));
    if (maxInFlight < 1) {
        LOG_ERROR(
            "NexStreamSourceModule '{}': invalid maxInFlightFrames {} (must be >= 1)", GetModuleName(), maxInFlight);
        return ErrorCode::FAILURE;
    }
    m_maxInFlightFrames = static_cast<std::size_t>(maxInFlight);

    if (m_uri.empty()) {
        LOG_ERROR("NexStreamSourceModule '{}': empty uri", GetModuleName());
        return ErrorCode::FAILURE;
    }
    if (m_streamId < 0) {
        LOG_ERROR("NexStreamSourceModule '{}': invalid streamId {} (must be >= 0)", GetModuleName(), m_streamId);
        return ErrorCode::FAILURE;
    }
    if (m_outputWidth < 0 || m_outputHeight < 0) {
        LOG_ERROR(
            "NexStreamSourceModule '{}': invalid output size {}x{}", GetModuleName(), m_outputWidth, m_outputHeight);
        return ErrorCode::FAILURE;
    }
    if (m_startDelayMs < 0) {
        LOG_ERROR(
            "NexStreamSourceModule '{}': invalid startDelayMs {} (must be >= 0)", GetModuleName(), m_startDelayMs);
        return ErrorCode::FAILURE;
    }
    if (m_skipInterval < 1) {
        LOG_ERROR(
            "NexStreamSourceModule '{}': invalid skipInterval {} (must be >= 1)", GetModuleName(), m_skipInterval);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

bool NexStreamSourceModule::OpenReader() {
    if (m_stopping.load(std::memory_order_acquire)) {
        return false;
    }

    m_readerConfig = nexstream::VideoReaderConfig();
    m_readerConfig.demuxer.openTimeoutMs = 3000;
    m_readerConfig.demuxer.readTimeoutMs = 2000;
    m_readerConfig.decoder.preferHardware = true;
    m_readerConfig.decoder.deviceBackend = nexstream::DeviceBackend::CUDA;
    m_readerConfig.decoder.outputDeviceFrame = true;

    // GpuFrame carries a single buffer with one pitch, so the reader must hand
    // back a packed single-plane format. BGR24 is requested because the Windows
    // DIB path (StretchDIBits with BI_RGB/24bpp) expects BGR byte order; the
    // preprocess module is told the frame is kBGR8 and converts to RGB planes for
    // the model. NexStream converts NV12 -> BGR24 on the GPU (NPP).
    m_readerConfig.outputFormat = nexstream::PixelFormat::BGR24;
    m_readerConfig.outputWidth = m_outputWidth;
    m_readerConfig.outputHeight = m_outputHeight;
    m_readerConfig.outputMemory = nexstream::MemoryType::DEVICE;
    m_readerConfig.outputBackend = nexstream::DeviceBackend::CUDA;

    m_readerConfig.liveDropOldFrames = m_liveDropOldFrames;
    m_readerConfig.maxBufferedFrames = 2;
    m_readerConfig.monotonicPts = false;
    m_readerConfig.skipInterval = m_skipInterval;

    auto reader = std::make_shared<nexstream::VideoReader>();
    nexstream::Status status = nexstream::Status::Ok();
    {
        auto& gate = GetReaderOpenGate();
        std::unique_lock<std::mutex> gateLock(gate.mutex);
        while (gate.active >= kMaxConcurrentOpens && !m_stopping.load(std::memory_order_acquire)) {
            gate.cv.wait_for(gateLock, std::chrono::milliseconds(50));
        }
        if (m_stopping.load(std::memory_order_acquire)) {
            return false;
        }
        ++gate.active;
        gateLock.unlock();

        struct GateReleaseGuard {
            ReaderOpenGate& g;
            ~GateReleaseGuard() {
                {
                    std::lock_guard<std::mutex> lk(g.mutex);
                    if (g.active > 0) {
                        --g.active;
                    }
                }
                g.cv.notify_one();
            }
        } releaseGuard{gate};

        status = reader->Open(m_uri, m_readerConfig);
    }
    if (status.isErr()) {
        LOG_ERROR(
            "NexStreamSourceModule '{}': failed to open '{}': {}", GetModuleName(), m_uri, status.error().ToString());
        return false;
    }

    bool stoppedDuringOpen = false;
    {
        std::lock_guard<std::mutex> lock(m_readerMutex);
        if (m_stopping.load(std::memory_order_acquire)) {
            stoppedDuringOpen = true;
        } else {
            m_reader = reader;
        }
    }
    if (stoppedDuringOpen) {
        // Stop raced with Open(): close the local reader outside the lock
        // without publishing it to `m_reader`.
        reader->Close();
        return false;
    }

    // Advance source-owned strictly monotonic epoch on every successful
    // OpenReader() (called exclusively on ReaderLoop()). Real decoded frames
    // always occupy epoch >= 1 (reserving epoch == 0 exclusively for
    // placeholder frames). Any internal VideoReader StreamEpoch() change
    // (Seek / reconnect) also increments `m_monotonicEpoch` inside ReaderLoop().
    ++m_monotonicEpoch;

    const auto infoRes = reader->GetStreamInfo();
    if (infoRes.isOk()) {
        LOG_INFO("NexStreamSourceModule '{}': opened '{}' ({}x{}, codec={})",
                 GetModuleName(),
                 m_uri,
                 infoRes.value().width,
                 infoRes.value().height,
                 static_cast<int>(infoRes.value().codec));
    }
    return true;
}

void NexStreamSourceModule::InterruptReader() {
    std::shared_ptr<nexstream::VideoReader> reader;
    {
        std::lock_guard<std::mutex> lock(m_readerMutex);
        reader = m_reader;
    }
    if (reader) {
        // Close() sets the demuxer interrupt flag and notifies the reader's
        // queue, which unblocks a ReadFrame() waiting for the next frame.
        // Deliberately keep `m_reader` intact until the reader thread joins.
        reader->Close();
    }
}

void NexStreamSourceModule::RequestStop() {
    m_stopping.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        // Release queued VideoFrames immediately so NVDEC decoder surfaces
        // return to the hardware pool before ReaderLoop() finishes its current
        // ReadFrame() call during Stop()/DeInit().
        m_queue.clear();
    }
    m_queueCv.notify_all();
    {
        std::lock_guard<std::mutex> lock(m_stopMutex);
    }
    m_stopCv.notify_all();
    if (m_inFlightGate) {
        {
            std::lock_guard<std::mutex> lock(m_inFlightGate->mutex);
        }
        m_inFlightGate->cv.notify_all();
    }
}

void NexStreamSourceModule::StopAndJoinReader() {
    RequestStop();
    // In synchronous offline mode (`!m_liveDropOldFrames`), VideoReader::Close()
    // is NOT thread-safe with ReadFrame() (calling Close() cross-thread destroys
    // AVCodecContext/AVPacket while avcodec_send_packet() is active). Only call
    // InterruptReader() before join() in live async-queue mode.
    if (m_liveDropOldFrames) {
        InterruptReader();
    }
    if (m_readerThread.joinable()) {
        m_readerThread.join();
    }
    std::shared_ptr<nexstream::VideoReader> remainingReader;
    {
        std::lock_guard<std::mutex> lock(m_readerMutex);
        remainingReader = std::move(m_reader);
    }
    if (remainingReader) {
        remainingReader->Close();
    }
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_queue.clear();
    }
}

ErrorCode NexStreamSourceModule::OnGpuInit() {
    m_stopping.store(false, std::memory_order_release);
    m_readerFailed.store(false, std::memory_order_release);
    m_failureFallbackLogged = false;
    // Defer the stagger clock anchor until the first ProcessGpu() call so
    // slow Pipeline::Init() work (such as TensorRT engine loading) does not
    // consume `startDelayMs` before playback actually begins.
    m_delayClockStarted = false;
    m_lastPlaceholderTime = std::chrono::steady_clock::now() - std::chrono::milliseconds(kPlaceholderIntervalMs);
    m_delayActive = m_startDelayMs > 0;
    m_placeholderFrames.store(0, std::memory_order_relaxed);
    m_reconnectSuccesses.store(0, std::memory_order_relaxed);
    m_readerStarted = false;
    if (m_delayActive || m_fallbackPlaceholderOnFailure) {
        if (!AllocatePlaceholderFrame()) {
            return ErrorCode::FAILURE;
        }
        if (m_delayActive) {
            LOG_INFO("NexStreamSourceModule '{}': delaying decoded frames by {} ms; emitting {}x{} placeholder frames",
                     GetModuleName(),
                     m_startDelayMs,
                     m_placeholderWidth,
                     m_placeholderHeight);
        }
    }

    // Defer spawning m_readerThread until the first ProcessGpu() call so
    // Pipeline::Init() finishes all sources and TensorRT engine loading cleanly
    // before any NVDEC decoder opens begin.
    return ErrorCode::SUCCESS;
}

bool NexStreamSourceModule::AllocatePlaceholderFrame() {
    m_placeholderWidth = m_outputWidth > 0 ? m_outputWidth : kDefaultPlaceholderWidth;
    m_placeholderHeight = m_outputHeight > 0 ? m_outputHeight : kDefaultPlaceholderHeight;
    const std::size_t bytes =
        static_cast<std::size_t>(m_placeholderWidth) * static_cast<std::size_t>(m_placeholderHeight) * 3u;

    m_placeholderBuffer = GpuBuffer::Allocate(bytes, GetDeviceId(), MemoryType::kDevice);
    if (!m_placeholderBuffer) {
        LOG_ERROR("NexStreamSourceModule '{}': failed to allocate a {}x{} placeholder frame",
                  GetModuleName(),
                  m_placeholderWidth,
                  m_placeholderHeight);
        return false;
    }
    // Zeroed once: every placeholder frame reuses this buffer and its pixels never
    // change, so the black fill is a one-time upload.
    std::vector<std::uint8_t> zeros(bytes, 0);
    if (!m_placeholderBuffer->CopyFromHost(zeros.data(), bytes)) {
        LOG_ERROR("NexStreamSourceModule '{}': failed to clear the placeholder frame", GetModuleName());
        m_placeholderBuffer.reset();
        return false;
    }
    return true;
}

void NexStreamSourceModule::EmitPlaceholderFrame() {
    if (!m_placeholderBuffer) {
        return;
    }

    auto readyEvent = RecordOutputReady();
    // ADR-001: offline placeholder frames occupy reserved epoch 0 (real decoded
    // frames always have epoch >= 1 via m_openEpochBase) with monotonic
    // placeholder frameIndex so placeholder FrameKeys never collide with real
    // frames or with each other.
    FrameStamp stamp;
    stamp.key.sourceId = static_cast<std::uint32_t>(m_streamId);
    stamp.key.epoch = 0;
    stamp.key.frameIndex = m_placeholderFrames.fetch_add(1, std::memory_order_relaxed);
    stamp.ptsUs = 0;

    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    record->buffer = m_placeholderBuffer;
    record->readyEvent = readyEvent;
    record->width = m_placeholderWidth;
    record->height = m_placeholderHeight;
    record->pitch = m_placeholderWidth * 3;
    record->format = PixelFormat::kBGR8;

    GpuFrame out;
    out.buffer = m_placeholderBuffer;
    out.readyEvent = std::move(readyEvent);
    out.stamp = stamp;
    out.frameRef = std::move(record);
    out.frameId = 0;
    out.ptsUs = 0;
    out.streamId = static_cast<std::uint32_t>(m_streamId);
    out.width = m_placeholderWidth;
    out.height = m_placeholderHeight;
    out.pitch = m_placeholderWidth * 3;
    out.format = PixelFormat::kBGR8;

    Broadcast(MakeMessage(std::move(out), GetModuleName()));
}

ErrorCode NexStreamSourceModule::OnGpuDeInit() {
    StopAndJoinReader();
    m_readerStarted = false;
    // Frames already handed downstream keep the buffer alive through their own
    // shared_ptr; this only drops the module's reference.
    m_placeholderBuffer.reset();
    m_delayClockStarted = false;
    m_delayActive = false;
    m_failureFallbackLogged = false;
    return ErrorCode::SUCCESS;
}

void NexStreamSourceModule::ReaderLoop() {
    if (m_stopping.load(std::memory_order_acquire)) {
        return;
    }

    auto markReaderFailed = [this]() {
        if (!m_stopping.load(std::memory_order_acquire)) {
            m_readerFailed.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lock(m_queueMutex);
            }
            m_queueCv.notify_all();
        }
    };

    auto waitBackoffMs = [this](int ms) -> bool {
        std::unique_lock<std::mutex> stopLock(m_stopMutex);
        m_stopCv.wait_for(
            stopLock, std::chrono::milliseconds(ms), [this]() { return m_stopping.load(std::memory_order_acquire); });
        return !m_stopping.load(std::memory_order_acquire);
    };

    auto closeCurrentReader = [this]() {
        std::shared_ptr<nexstream::VideoReader> oldReader;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            oldReader = std::move(m_reader);
        }
        if (oldReader) {
            oldReader->Close();
        }
    };

    // Open here rather than in OnGpuInit(): N routes opening decoders serially
    // inside Init() would stall the pipeline for ten seconds or more.
    // In live network mode (`m_liveDropOldFrames`), retry initial open with
    // interruptible backoff instead of giving up permanently on transient startup
    // unavailability.
    int openBackoffMs = 500;
    while (!m_stopping.load(std::memory_order_acquire)) {
        if (OpenReader()) {
            break;
        }
        if (!m_liveDropOldFrames) {
            if (!m_stopping.load(std::memory_order_acquire)) {
                LOG_ERROR("NexStreamSourceModule '{}': failed to open '{}'", GetModuleName(), m_uri);
                markReaderFailed();
            }
            return;
        }
        LOG_WARN("NexStreamSourceModule '{}': live open '{}' failed, retrying in {} ms",
                 GetModuleName(),
                 m_uri,
                 openBackoffMs);
        if (!waitBackoffMs(openBackoffMs)) {
            return;
        }
        openBackoffMs = std::min(openBackoffMs * 2, 3000);
    }
    if (m_stopping.load(std::memory_order_acquire)) {
        return;
    }

    // Playback pacing: a file decodes far faster than real time, so frames are
    // released on the wall clock according to their PTS. Without this a 10 s clip
    // would loop dozens of times per second.
    std::chrono::steady_clock::time_point wallStart;
    std::int64_t firstPtsUs = -1;
    bool pacing = false;
    bool decodedSinceReset = false;
    int consecutiveEmptyEofs = 0;
    bool hasReaderEpoch = false;
    std::uint32_t lastReaderEpoch = 0;

    auto reconnectLiveStream = [&](const char* reason) -> bool {
        closeCurrentReader();
        hasReaderEpoch = false;
        decodedSinceReset = false;
        int backoffMs = 500;
        while (!m_stopping.load(std::memory_order_acquire)) {
            LOG_WARN("NexStreamSourceModule '{}': live stream '{}' disconnected ({}), reconnecting in {} ms",
                     GetModuleName(),
                     m_uri,
                     reason,
                     backoffMs);
            if (!waitBackoffMs(backoffMs)) {
                return false;
            }
            if (OpenReader()) {
                const std::uint64_t count = m_reconnectSuccesses.fetch_add(1, std::memory_order_relaxed) + 1;
                m_readerFailed.store(false, std::memory_order_release);
                LOG_INFO("NexStreamSourceModule '{}': live stream '{}' reconnected (count={}, epoch={})",
                         GetModuleName(),
                         m_uri,
                         count,
                         m_monotonicEpoch);
                return true;
            }
            backoffMs = std::min(backoffMs * 2, 3000);
        }
        return false;
    };

    while (!m_stopping.load(std::memory_order_acquire)) {
        std::shared_ptr<nexstream::VideoReader> reader;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            reader = m_reader;
        }
        if (!reader) {
            break;
        }

        auto frameRes = reader->ReadFrame();
        if (frameRes.isErr()) {
            const nexstream::ErrorCode code = frameRes.error().code;
            if (m_stopping.load(std::memory_order_acquire)) {
                break;
            }
            if (m_liveDropOldFrames) {
                // Only pure read TIMEOUT can recover on the same open socket;
                // STREAM_DISCONNECTED / IO_ERROR / END_OF_STREAM mean the live
                // RTSP/TCP session is dead and require closing & reopening.
                if (code == nexstream::ErrorCode::TIMEOUT) {
                    LOG_WARN("NexStreamSourceModule '{}': live read timeout, retrying", GetModuleName());
                    if (!waitBackoffMs(20)) {
                        break;
                    }
                    continue;
                }
                if (!reconnectLiveStream(frameRes.error().ToString().c_str())) {
                    break;
                }
                continue;
            }
            if (code == nexstream::ErrorCode::END_OF_STREAM) {
                if (!m_loopFile) {
                    LOG_INFO("NexStreamSourceModule '{}': end of stream", GetModuleName());
                    markReaderFailed();
                    break;
                }
                if (m_stopping.load(std::memory_order_acquire)) {
                    break;
                }
                // Prefer seeking back to the start only when at least one frame was
                // decoded since the last open/reset so a corrupt 0-frame file or
                // ineffective Seek(0) cannot spin at 100% CPU.
                bool seeked = false;
                if (!m_liveDropOldFrames && decodedSinceReset) {
                    const nexstream::Status seekStatus = reader->Seek(0);
                    if (m_stopping.load(std::memory_order_acquire)) {
                        break;
                    }
                    if (seekStatus.isOk()) {
                        seeked = true;
                    } else {
                        LOG_WARN("NexStreamSourceModule '{}': Seek(0) failed at EOF ({}), reopening reader",
                                 GetModuleName(),
                                 seekStatus.error().ToString());
                    }
                }
                pacing = false;
                firstPtsUs = -1;
                if (seeked) {
                    decodedSinceReset = false;
                    continue;
                }

                if (!decodedSinceReset) {
                    ++consecutiveEmptyEofs;
                    if (consecutiveEmptyEofs >= 3) {
                        LOG_ERROR(
                            "NexStreamSourceModule '{}': {} consecutive 0-frame EOFs on '{}'; "
                            "marking reader failed",
                            GetModuleName(),
                            consecutiveEmptyEofs,
                            m_uri);
                        markReaderFailed();
                        break;
                    }
                    LOG_WARN("NexStreamSourceModule '{}': 0-frame EOF ({}/3) on '{}', retrying after 50 ms",
                             GetModuleName(),
                             consecutiveEmptyEofs,
                             m_uri);
                    {
                        std::unique_lock<std::mutex> stopLock(m_stopMutex);
                        m_stopCv.wait_for(stopLock, std::chrono::milliseconds(50), [this]() {
                            return m_stopping.load(std::memory_order_acquire);
                        });
                    }
                    if (m_stopping.load(std::memory_order_acquire)) {
                        break;
                    }
                }
                decodedSinceReset = false;

                std::shared_ptr<nexstream::VideoReader> oldReader;
                {
                    std::lock_guard<std::mutex> lock(m_readerMutex);
                    oldReader = std::move(m_reader);
                }
                if (m_stopping.load(std::memory_order_acquire)) {
                    if (!m_liveDropOldFrames && oldReader) {
                        oldReader->Close();
                    }
                    break;
                }
                if (oldReader) {
                    oldReader->Close();
                }
                if (m_stopping.load(std::memory_order_acquire)) {
                    break;
                }
                if (!OpenReader()) {
                    markReaderFailed();
                    break;
                }
                hasReaderEpoch = false;
                continue;
            }
            if (IsRetryable(code)) {
                LOG_WARN("NexStreamSourceModule '{}': transient read error ({}), retrying",
                         GetModuleName(),
                         frameRes.error().ToString());
                std::unique_lock<std::mutex> stopLock(m_stopMutex);
                m_stopCv.wait_for(stopLock, std::chrono::milliseconds(10), [this]() {
                    return m_stopping.load(std::memory_order_acquire);
                });
                continue;
            }
            LOG_ERROR(
                "NexStreamSourceModule '{}': terminal read error: {}", GetModuleName(), frameRes.error().ToString());
            markReaderFailed();
            break;
        }

        decodedSinceReset = true;
        consecutiveEmptyEofs = 0;

        nexstream::VideoFrame frame = std::move(frameRes.value());
        const std::uint32_t readerEpoch = frame.StreamEpoch();
        if (hasReaderEpoch && readerEpoch != lastReaderEpoch) {
            ++m_monotonicEpoch;
        }
        lastReaderEpoch = readerEpoch;
        hasReaderEpoch = true;
        const std::uint64_t frameSourceEpoch = m_monotonicEpoch;
        // Wall-clock playback pacing applies only to offline file playback;
        // live network streams are already paced by the remote sender.
        const std::int64_t ptsUs = PtsToMicroseconds(frame);
        if (!m_liveDropOldFrames && ptsUs > 0) {
            if (!pacing) {
                pacing = true;
                wallStart = std::chrono::steady_clock::now();
                firstPtsUs = ptsUs;
            } else if (ptsUs < firstPtsUs) {
                // PTS wrapped or stepped backwards; reset pacing anchor.
                pacing = false;
                firstPtsUs = -1;
            } else {
                const auto target = wallStart + std::chrono::microseconds(ptsUs - firstPtsUs);
                const auto now = std::chrono::steady_clock::now();
                const std::int64_t scaledGapMs =
                    (m_skipInterval > 600) ? 60000LL : static_cast<std::int64_t>(m_skipInterval) * 100LL;
                const auto maxForwardGap = std::chrono::milliseconds(scaledGapMs > 1000LL ? scaledGapMs : 1000LL);
                if (target - now > maxForwardGap) {
                    // Abnormal forward PTS jump; reset pacing instead of stalling.
                    pacing = false;
                    firstPtsUs = -1;
                } else if (target > now) {
                    std::unique_lock<std::mutex> stopLock(m_stopMutex);
                    m_stopCv.wait_until(
                        stopLock, target, [this]() { return m_stopping.load(std::memory_order_acquire); });
                    if (m_stopping.load(std::memory_order_acquire)) {
                        break;
                    }
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(m_queueMutex);
            if (m_queue.size() >= m_maxQueueDepth) {
                m_queue.pop_front();
            }
            m_queue.push_back(QueuedFrame{std::move(frame), frameSourceEpoch});
        }
        m_queueCv.notify_one();
    }

    // In synchronous offline mode this thread exclusively owns VideoReader::Close(),
    // guaranteeing single-threaded teardown with zero concurrency against ReadFrame().
    if (!m_liveDropOldFrames) {
        std::shared_ptr<nexstream::VideoReader> ownedReader;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            ownedReader = std::move(m_reader);
        }
        if (ownedReader) {
            ownedReader->Close();
        }
    }
}

void NexStreamSourceModule::ProcessGpu(Message& /*inputMessage*/, GpuStream& stream) {
    if (!m_readerStarted && !m_stopping.load(std::memory_order_acquire)) {
        m_readerStarted = true;
        m_readerThread = std::thread([this]() { ReaderLoop(); });
    }
    if (m_delayActive) {
        const auto now = std::chrono::steady_clock::now();
        if (!m_delayClockStarted) {
            m_delayClockStarted = true;
            m_startTime = now;
            // Backdate so the first placeholder goes out immediately.
            m_lastPlaceholderTime = now - std::chrono::milliseconds(kPlaceholderIntervalMs);
        }
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - m_startTime).count();
        if (elapsedMs < m_startDelayMs) {
            // Paced placeholder output. Returning without an output lets the
            // worker's own idle backoff (sourceIdleMs) set the pace, so
            // ReportBlockedWaitEnded() is deliberately not called here: the module
            // is not waiting on anything, it is throttling itself.
            if (now - m_lastPlaceholderTime >= std::chrono::milliseconds(kPlaceholderIntervalMs)) {
                m_lastPlaceholderTime = now;
                EmitPlaceholderFrame();
            }
            return;
        }
        m_delayActive = false;
        LOG_INFO(
            "NexStreamSourceModule '{}': start delay of {} ms elapsed after {} placeholder frames; switching to "
            "decoded frames",
            GetModuleName(),
            m_startDelayMs,
            m_placeholderFrames.load(std::memory_order_relaxed));
    }

    QueuedFrame queued;
    bool hasFrame = false;
    {
        std::unique_lock<std::mutex> lock(m_queueMutex);
        m_queueCv.wait_for(lock, std::chrono::milliseconds(5), [this]() {
            return !m_queue.empty() || m_stopping.load(std::memory_order_relaxed) ||
                   m_readerFailed.load(std::memory_order_relaxed);
        });
        if (!m_queue.empty()) {
            queued = std::move(m_queue.front());
            m_queue.pop_front();
            hasFrame = true;
        }
    }
    nexstream::VideoFrame frame = std::move(queued.frame);
    const std::uint64_t frameSourceEpoch = queued.sourceEpoch;

    if (!hasFrame) {
        const bool stopping = m_stopping.load(std::memory_order_acquire);
        const bool failed = m_readerFailed.load(std::memory_order_acquire);
        if (failed && !stopping) {
            if (m_fallbackPlaceholderOnFailure) {
                if (!m_failureFallbackLogged) {
                    m_failureFallbackLogged = true;
                    LOG_WARN(
                        "NexStreamSourceModule '{}': reader failed or ended; falling back to paced placeholder frames",
                        GetModuleName());
                }
                if (!m_placeholderBuffer) {
                    AllocatePlaceholderFrame();
                }
                const auto now = std::chrono::steady_clock::now();
                if (now - m_lastPlaceholderTime >= std::chrono::milliseconds(kPlaceholderIntervalMs)) {
                    m_lastPlaceholderTime = now;
                    EmitPlaceholderFrame();
                }
            }
            // Do not call ReportBlockedWaitEnded() here: wait_for returned
            // immediately on m_readerFailed, so letting the worker apply its
            // idle backoff avoids spinning CPU.
            return;
        }
        if (!stopping) {
            // We genuinely blocked in wait_for(5ms) waiting for the reader
            // thread without receiving a frame.
            ReportBlockedWaitEnded();
        }
        return;
    }

    if (!frame.IsValid()) {
        LOG_WARN("NexStreamSourceModule '{}': dropping invalid frame", GetModuleName());
        return;
    }
    if (frame.Memory() != nexstream::MemoryType::DEVICE) {
        LOG_WARN("NexStreamSourceModule '{}': expected a device frame, got memory type {}",
                 GetModuleName(),
                 static_cast<int>(frame.Memory()));
        return;
    }

    const int width = frame.Width();
    const int height = frame.Height();
    const int pitch = frame.PlaneLinesize(0);
    if (width <= 0 || height <= 0 || pitch <= 0) {
        LOG_WARN(
            "NexStreamSourceModule '{}': invalid frame geometry {}x{} pitch={}", GetModuleName(), width, height, pitch);
        return;
    }

    const std::size_t bytes = static_cast<std::size_t>(pitch) * static_cast<std::size_t>(height);

    // Enforce per-route maxInFlightFrames cap to protect the NVDEC surface pool
    // (ADR-001). Wait briefly for downstream FrameRef release; never block Stop().
    if (m_inFlightGate && m_maxInFlightFrames > 0) {
        std::unique_lock<std::mutex> gateLock(m_inFlightGate->mutex);
        const bool slotAvailable = m_inFlightGate->cv.wait_for(gateLock, std::chrono::milliseconds(5), [this]() {
            return m_inFlightGate->inFlight < m_maxInFlightFrames || m_stopping.load(std::memory_order_acquire);
        });
        if (m_stopping.load(std::memory_order_acquire)) {
            return;
        }
        if (!slotAvailable) {
            ReportBlockedWaitEnded();
            return;
        }
        ++m_inFlightGate->inFlight;
    }

    // Cross-library GPU readiness sync (ADR-001): prefer non-blocking GPU-side
    // EnqueueWaitOnStream() on our module's stream, falling back to Synchronize().
    nexstream::VideoFrame held = std::move(frame);
    const nexstream::Status waitStatus = held.EnqueueWaitOnStream(stream.NativeHandle());
    if (waitStatus.isErr()) {
        if (waitStatus.error().code == nexstream::ErrorCode::NOT_SUPPORTED) {
            const nexstream::Status syncStatus = held.Synchronize();
            if (syncStatus.isErr() && syncStatus.error().code != nexstream::ErrorCode::NOT_SUPPORTED) {
                if (m_inFlightGate) {
                    std::lock_guard<std::mutex> gateLock(m_inFlightGate->mutex);
                    if (m_inFlightGate->inFlight > 0) {
                        --m_inFlightGate->inFlight;
                    }
                    m_inFlightGate->cv.notify_one();
                }
                LOG_ERROR("NexStreamSourceModule '{}': VideoFrame::Synchronize() failed: {}",
                          GetModuleName(),
                          syncStatus.error().ToString());
                return;
            }
        } else {
            if (m_inFlightGate) {
                std::lock_guard<std::mutex> gateLock(m_inFlightGate->mutex);
                if (m_inFlightGate->inFlight > 0) {
                    --m_inFlightGate->inFlight;
                }
                m_inFlightGate->cv.notify_one();
            }
            LOG_ERROR("NexStreamSourceModule '{}': EnqueueWaitOnStream() failed: {}",
                      GetModuleName(),
                      waitStatus.error().ToString());
            return;
        }
    }

    // The deleter keeps a VideoFrame copy alive for as long as the GpuBuffer
    // exists: a device frame pins the decoder surface, so releasing it early
    // would let the decoder overwrite pixels still in flight downstream.
    auto gate = m_inFlightGate;
    std::shared_ptr<GpuBuffer> buffer = GpuBuffer::WrapExternal(
        held.PlaneData(0), bytes, held.DeviceId(), MemoryType::kDevice, [held, gate](void*) mutable {
            held = nexstream::VideoFrame();
            if (gate) {
                std::lock_guard<std::mutex> gateLock(gate->mutex);
                if (gate->inFlight > 0) {
                    --gate->inFlight;
                }
                gate->cv.notify_one();
            }
        });
    if (!buffer) {
        if (gate) {
            std::lock_guard<std::mutex> gateLock(gate->mutex);
            if (gate->inFlight > 0) {
                --gate->inFlight;
            }
            gate->cv.notify_one();
        }
        LOG_ERROR("NexStreamSourceModule '{}': failed to wrap device frame", GetModuleName());
        return;
    }

    const std::uint64_t epoch = (frameSourceEpoch > 0) ? frameSourceEpoch : 1ull;
    if (m_hasEpoch && epoch != m_lastEpoch) {
        LOG_INFO("NexStreamSourceModule '{}': stream epoch changed {} -> {}", GetModuleName(), m_lastEpoch, epoch);
    }
    m_lastEpoch = epoch;
    m_hasEpoch = true;

    FrameStamp stamp;
    stamp.key.sourceId = static_cast<std::uint32_t>(m_streamId);
    stamp.key.epoch = epoch;
    stamp.key.frameIndex = held.FrameIndex();
    stamp.ptsUs = PtsToMicroseconds(held);
    const nexstream::Rational tb = held.TimeBase();
    if (tb.IsValid()) {
        stamp.timeBaseNum = tb.num;
        stamp.timeBaseDen = tb.den;
    }

    auto readyEvent = RecordOutputReady();
    buffer->AttachCompletionEvent(readyEvent);

    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    record->buffer = buffer;
    record->readyEvent = readyEvent;
    record->width = width;
    record->height = height;
    record->pitch = pitch;
    record->format = PixelFormat::kBGR8;

    GpuFrame out;
    out.buffer = std::move(buffer);
    out.readyEvent = std::move(readyEvent);
    out.stamp = stamp;
    out.frameRef = std::move(record);
    out.frameId = stamp.key.frameIndex;
    out.ptsUs = stamp.ptsUs;
    out.streamId = stamp.key.sourceId;
    out.width = width;
    out.height = height;
    out.pitch = pitch;
    out.format = PixelFormat::kBGR8;

    Broadcast(MakeMessage(std::move(out), GetModuleName()));
}

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

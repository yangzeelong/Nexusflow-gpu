#include "pipeline/source/MultiStreamSourceModule.hpp"

#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuStream.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/QueueFullPolicy.hpp>

#if NF_GPU_HAS_NEXSTREAM
#include <nexstream/Nexstream.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

#if NF_GPU_HAS_NEXSTREAM
constexpr std::size_t kMaxConcurrentNexStreamOpens = 4u;

struct NexStreamOpenGate {
    std::mutex mutex;
    std::condition_variable cv;
    std::size_t active = 0;
};

NexStreamOpenGate& GetNexStreamOpenGate() {
    static NexStreamOpenGate gate;
    return gate;
}

std::int64_t NexStreamPtsToUs(const nexstream::VideoFrame& frame) {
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

class NexStreamReader : public IStreamReader {
public:
    NexStreamReader(std::uint32_t routeId, int defaultDeviceId)
        : m_routeId(routeId),
          m_defaultDeviceId(defaultDeviceId),
          m_pendingFrameGate(std::make_shared<PendingFrameGate>()) {}

    ~NexStreamReader() override { Close(); }

    bool Open(const StreamRouteConfig& cfg) override {
        if (m_interrupted.load(std::memory_order_acquire)) {
            return false;
        }

        m_deviceId = cfg.deviceId >= 0 ? cfg.deviceId : m_defaultDeviceId;
        m_maxPendingFrames = std::max<std::size_t>(cfg.maxPendingFrames, 1u);

        const bool isLiveNetwork = IsLiveNetworkUri(cfg.uri);
        bool effectiveLiveMode = cfg.liveDropOldFrames;
        if (isLiveNetwork && !effectiveLiveMode) {
            LOG_WARN(
                "MultiStreamSourceModule NexStreamReader: route {} ('{}') is a live network URI; "
                "enforcing liveDropOldFrames=true for interruptible close",
                m_routeId,
                cfg.uri);
            effectiveLiveMode = true;
        }
        m_liveDropOldFrames.store(effectiveLiveMode, std::memory_order_release);

        nexstream::VideoReaderConfig readerCfg;
        readerCfg.demuxer.openTimeoutMs = 3000;
        readerCfg.demuxer.readTimeoutMs = 2000;
        readerCfg.decoder.preferHardware = true;
        readerCfg.decoder.deviceBackend = nexstream::DeviceBackend::CUDA;
        readerCfg.decoder.outputDeviceFrame = true;
        readerCfg.outputFormat = nexstream::PixelFormat::BGR24;
        readerCfg.outputWidth = cfg.outputWidth;
        readerCfg.outputHeight = cfg.outputHeight;
        readerCfg.outputMemory = nexstream::MemoryType::DEVICE;
        readerCfg.outputBackend = nexstream::DeviceBackend::CUDA;
        // Live streams enforce liveDropOldFrames=true so cross-thread Close() safely
        // unblocks ReadFrame(). Local files respect cfg.liveDropOldFrames (false =>
        // lossless synchronous decode, Seek(0) looping, single-threaded Close() after join).
        readerCfg.liveDropOldFrames = effectiveLiveMode;
        readerCfg.maxBufferedFrames = 2;
        readerCfg.monotonicPts = false;
        readerCfg.skipInterval = std::max(1, cfg.skipInterval);

        auto reader = std::make_shared<nexstream::VideoReader>();
        nexstream::Status status = nexstream::Status::Ok();
        {
            auto& gate = GetNexStreamOpenGate();
            std::unique_lock<std::mutex> gateLock(gate.mutex);
            while (gate.active >= kMaxConcurrentNexStreamOpens && !m_interrupted.load(std::memory_order_acquire)) {
                gate.cv.wait_for(gateLock, std::chrono::milliseconds(20));
            }
            if (m_interrupted.load(std::memory_order_acquire)) {
                return false;
            }
            ++gate.active;
            gateLock.unlock();

            struct GateRelease {
                NexStreamOpenGate& g;
                ~GateRelease() {
                    {
                        std::lock_guard<std::mutex> lk(g.mutex);
                        if (g.active > 0) {
                            --g.active;
                        }
                    }
                    g.cv.notify_one();
                }
            } release{gate};

            status = reader->Open(cfg.uri, readerCfg);
        }

        if (status.isErr()) {
            return false;
        }

        bool aborted = false;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            if (m_interrupted.load(std::memory_order_acquire)) {
                aborted = true;
            } else {
                m_reader = reader;
            }
        }
        if (aborted) {
            reader->Close();
            return false;
        }

        ++m_monotonicEpoch;
        m_hasReaderEpoch = false;
        if (!m_stream) {
            ScopedDeviceGuard guard(m_deviceId);
            if (guard.IsValid()) {
                m_stream = GpuStream::Create(m_deviceId);
            }
        }
        return true;
    }

    bool SeekToStart() override {
        if (m_interrupted.load(std::memory_order_acquire) || m_liveDropOldFrames.load(std::memory_order_acquire)) {
            return false;
        }
        std::shared_ptr<nexstream::VideoReader> reader;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            reader = m_reader;
        }
        if (!reader) {
            return false;
        }
        const nexstream::Status seekStatus = reader->Seek(0);
        if (seekStatus.isErr()) {
            LOG_WARN("MultiStreamSourceModule NexStreamReader: route {} Seek(0) failed ({}); will reopen",
                     m_routeId,
                     seekStatus.error().ToString());
            return false;
        }
        return true;
    }

    StreamReadResult ReadFrame(int timeoutMs) override {
        StreamReadResult result;
        if (m_interrupted.load(std::memory_order_acquire)) {
            result.status = StreamReadStatus::kInterrupted;
            return result;
        }

        std::shared_ptr<nexstream::VideoReader> reader;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            reader = m_reader;
        }
        if (!reader) {
            result.status = StreamReadStatus::kInterrupted;
            return result;
        }

        // Bound per-route pending GPU surfaces BEFORE decoding so NVDEC pools are never
        // exhausted and stop/remove requests are observed within <= timeoutMs.
        {
            const int boundedWaitMs = std::max(1, timeoutMs);
            std::unique_lock<std::mutex> lock(m_pendingFrameGate->mutex);
            const bool slotReady =
                m_pendingFrameGate->cv.wait_for(lock, std::chrono::milliseconds(boundedWaitMs), [this]() {
                    return m_pendingFrameGate->pendingFrames < m_maxPendingFrames ||
                           m_interrupted.load(std::memory_order_acquire);
                });
            if (m_interrupted.load(std::memory_order_acquire)) {
                result.status = StreamReadStatus::kInterrupted;
                return result;
            }
            if (!slotReady) {
                result.status = StreamReadStatus::kTimeout;
                return result;
            }
            ++m_pendingFrameGate->pendingFrames;
        }

        struct PendingFrameSlotGuard {
            std::shared_ptr<PendingFrameGate> gate;
            bool armed = true;
            ~PendingFrameSlotGuard() {
                if (armed && gate) {
                    {
                        std::lock_guard<std::mutex> lk(gate->mutex);
                        if (gate->pendingFrames > 0) {
                            --gate->pendingFrames;
                        }
                    }
                    gate->cv.notify_all();
                }
            }
            void Dismiss() { armed = false; }
        } slotGuard{m_pendingFrameGate, true};

        auto frameRes = reader->ReadFrame();
        if (m_interrupted.load(std::memory_order_acquire)) {
            result.status = StreamReadStatus::kInterrupted;
            return result;
        }
        if (frameRes.isErr()) {
            const nexstream::ErrorCode code = frameRes.error().code;
            result.errorMessage = frameRes.error().ToString();
            if (code == nexstream::ErrorCode::TIMEOUT) {
                result.status = StreamReadStatus::kTimeout;
            } else if (code == nexstream::ErrorCode::STREAM_DISCONNECTED || code == nexstream::ErrorCode::IO_ERROR) {
                result.status = StreamReadStatus::kRetryableError;
            } else if (code == nexstream::ErrorCode::END_OF_STREAM) {
                result.status = StreamReadStatus::kEndOfStream;
            } else {
                result.status = StreamReadStatus::kFatalError;
            }
            return result;
        }

        nexstream::VideoFrame vf = std::move(frameRes.value());
        if (!vf.IsValid() || vf.Memory() != nexstream::MemoryType::DEVICE || vf.Width() <= 0 || vf.Height() <= 0 ||
            vf.PlaneLinesize(0) <= 0) {
            result.status = StreamReadStatus::kTimeout;
            return result;
        }

        const std::uint32_t readerEpoch = vf.StreamEpoch();
        if (m_hasReaderEpoch && readerEpoch != m_lastReaderEpoch) {
            ++m_monotonicEpoch;
        }
        m_lastReaderEpoch = readerEpoch;
        m_hasReaderEpoch = true;

        const int width = vf.Width();
        const int height = vf.Height();
        const int pitch = vf.PlaneLinesize(0);
        const std::size_t bytes = static_cast<std::size_t>(pitch) * static_cast<std::size_t>(height);
        const std::uint64_t frameIdx = vf.FrameIndex();
        const std::int64_t ptsUs = NexStreamPtsToUs(vf);

        std::shared_ptr<GpuEvent> readyEvent;
        {
            ScopedDeviceGuard guard(m_deviceId);
            if (m_stream && guard.IsValid()) {
                if (vf.EnqueueWaitOnStream(m_stream->NativeHandle()).isErr()) {
                    vf.Synchronize();
                }
                readyEvent = GpuEvent::Create(m_deviceId, false);
                if (readyEvent) {
                    readyEvent->Record(*m_stream);
                }
            } else {
                vf.Synchronize();
            }
        }

        auto gate = m_pendingFrameGate;
        auto frameHolder = std::make_shared<nexstream::VideoFrame>(std::move(vf));
        auto wrappedBuf = GpuBuffer::WrapExternal(
            frameHolder->PlaneData(0), bytes, m_deviceId, MemoryType::kDevice, [frameHolder, gate](void*) mutable {
                frameHolder.reset();
                if (gate) {
                    {
                        std::lock_guard<std::mutex> lk(gate->mutex);
                        if (gate->pendingFrames > 0) {
                            --gate->pendingFrames;
                        }
                    }
                    gate->cv.notify_all();
                }
            });
        if (!wrappedBuf) {
            result.status = StreamReadStatus::kRetryableError;
            return result;
        }
        // Ownership of the in-flight slot has been transferred to wrappedBuf's deleter.
        slotGuard.Dismiss();
        if (readyEvent) {
            wrappedBuf->AttachCompletionEvent(readyEvent);
        }

        FrameStamp stamp;
        stamp.key.sourceId = m_routeId;
        stamp.key.epoch = m_monotonicEpoch;
        stamp.key.frameIndex = frameIdx;
        stamp.ptsUs = ptsUs;

        auto record = std::make_shared<FrameRecord>();
        record->stamp = stamp;
        record->buffer = wrappedBuf;
        record->readyEvent = readyEvent;
        record->width = width;
        record->height = height;
        record->pitch = pitch;
        record->format = PixelFormat::kBGR8;

        result.status = StreamReadStatus::kOk;
        result.frame.buffer = std::move(wrappedBuf);
        result.frame.readyEvent = std::move(readyEvent);
        result.frame.stamp = stamp;
        result.frame.frameRef = std::move(record);
        result.frame.frameId = frameIdx;
        result.frame.ptsUs = ptsUs;
        result.frame.streamId = m_routeId;
        result.frame.width = width;
        result.frame.height = height;
        result.frame.pitch = pitch;
        result.frame.format = PixelFormat::kBGR8;
        return result;
    }

    void InterruptReader() override {
        m_interrupted.store(true, std::memory_order_release);
        if (m_pendingFrameGate) {
            {
                std::lock_guard<std::mutex> lk(m_pendingFrameGate->mutex);
            }
            m_pendingFrameGate->cv.notify_all();
        }
        // NexStream thread-safety contract: cross-thread VideoReader::Close() is ONLY
        // safe when liveDropOldFrames == true. In synchronous offline mode (local file),
        // ReadFrame() is short-lived and Close() runs single-threaded after thread join.
        if (!m_liveDropOldFrames.load(std::memory_order_acquire)) {
            return;
        }
        std::shared_ptr<nexstream::VideoReader> reader;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            reader = m_reader;
        }
        if (reader) {
            std::lock_guard<std::mutex> closeLock(m_closeMutex);
            reader->Close();
        }
    }

    void Close() override {
        InterruptReader();
        std::shared_ptr<nexstream::VideoReader> reader;
        {
            std::lock_guard<std::mutex> lock(m_readerMutex);
            reader = std::move(m_reader);
        }
        if (reader) {
            std::lock_guard<std::mutex> closeLock(m_closeMutex);
            reader->Close();
        }
        m_stream.reset();
    }

private:
    struct PendingFrameGate {
        std::mutex mutex;
        std::condition_variable cv;
        std::size_t pendingFrames = 0;
    };

    std::uint32_t m_routeId = 0;
    int m_defaultDeviceId = 0;
    int m_deviceId = 0;
    std::size_t m_maxPendingFrames = 4;
    std::shared_ptr<PendingFrameGate> m_pendingFrameGate;

    std::atomic<bool> m_liveDropOldFrames{true};
    std::atomic<bool> m_interrupted{false};
    std::mutex m_readerMutex;
    std::mutex m_closeMutex;
    std::shared_ptr<nexstream::VideoReader> m_reader;
    std::shared_ptr<GpuStream> m_stream;

    std::uint64_t m_monotonicEpoch = 0;
    bool m_hasReaderEpoch = false;
    std::uint32_t m_lastReaderEpoch = 0;
};
#endif

}  // namespace

// =============================================================================
// MockStreamReader
// =============================================================================

MockStreamReader::MockStreamReader(std::uint32_t routeId, MockStreamReaderConfig cfg)
    : m_routeId(routeId), m_cfg(std::move(cfg)) {}

MockStreamReader::~MockStreamReader() {
    Close();
}

bool MockStreamReader::Open(const StreamRouteConfig& cfg) {
    if (m_cfg.onOpen) {
        m_cfg.onOpen(m_routeId);
    }
    if (m_cfg.openDelayMs > 0) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait_for(lock, std::chrono::milliseconds(m_cfg.openDelayMs), [this]() {
            return m_interrupted.load(std::memory_order_acquire);
        });
    }
    if (m_interrupted.load(std::memory_order_acquire)) {
        return false;
    }
    if (m_cfg.failOpen) {
        return false;
    }
    if (cfg.outputWidth > 0) {
        m_cfg.width = cfg.outputWidth;
    }
    if (cfg.outputHeight > 0) {
        m_cfg.height = cfg.outputHeight;
    }
    if (cfg.deviceId >= 0) {
        m_cfg.deviceId = cfg.deviceId;
    }
    if (GpuDevice::GetDeviceCount() > 0) {
        ScopedDeviceGuard guard(m_cfg.deviceId);
        if (guard.IsValid()) {
            m_stream = GpuStream::Create(m_cfg.deviceId);
        }
    }
    m_opened = true;
    m_nextFrameIndex = 0;
    return true;
}

StreamReadResult MockStreamReader::ReadFrame(int timeoutMs) {
    StreamReadResult res;
    if (m_interrupted.load(std::memory_order_acquire)) {
        res.status = StreamReadStatus::kInterrupted;
        return res;
    }
    if (!m_opened) {
        res.status = StreamReadStatus::kFatalError;
        res.errorMessage = "MockStreamReader not opened";
        return res;
    }

    if (m_cfg.blockReadUntilInterrupt) {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_cv.wait(lock, [this]() { return m_interrupted.load(std::memory_order_acquire); });
        }
        if (m_cfg.interruptDelayMs > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(m_cfg.interruptDelayMs));
        }
        res.status = StreamReadStatus::kInterrupted;
        return res;
    }

    if (m_cfg.retryableErrorAfterFrames > 0 && m_nextFrameIndex >= m_cfg.retryableErrorAfterFrames) {
        res.status = StreamReadStatus::kRetryableError;
        res.errorMessage = "MockStreamReader simulated retryable disconnect";
        return res;
    }

    if (m_cfg.maxFrames > 0 && m_nextFrameIndex >= m_cfg.maxFrames) {
        res.status = StreamReadStatus::kEndOfStream;
        return res;
    }

    const int waitMs = m_cfg.frameIntervalMs > 0 ? std::min(m_cfg.frameIntervalMs, std::max(1, timeoutMs)) : 0;
    if (waitMs > 0) {
        std::unique_lock<std::mutex> lock(m_mutex);
        const bool interrupted = m_cv.wait_for(lock, std::chrono::milliseconds(waitMs), [this]() {
            return m_interrupted.load(std::memory_order_acquire);
        });
        if (interrupted) {
            res.status = StreamReadStatus::kInterrupted;
            return res;
        }
    }

    const int width = std::max(1, m_cfg.width);
    const int height = std::max(1, m_cfg.height);
    const int pitch = width * 3;
    const std::size_t bytes = static_cast<std::size_t>(pitch) * static_cast<std::size_t>(height);

    auto backing = m_cfg.bufferPool ? m_cfg.bufferPool->Acquire(bytes, m_cfg.memoryType)
                                    : GpuBuffer::Allocate(bytes, m_cfg.deviceId, m_cfg.memoryType);
    if (!backing || !backing->IsValid()) {
        res.status = StreamReadStatus::kFatalError;
        res.errorMessage = "MockStreamReader failed to allocate GpuBuffer";
        return res;
    }
    std::vector<std::uint8_t> host(bytes, m_cfg.fillByte);
    std::shared_ptr<GpuEvent> readyEvent;
    if (m_stream && m_stream->IsValid()) {
        ScopedDeviceGuard guard(m_cfg.deviceId);
        backing->CopyFromHost(host.data(), bytes, m_stream.get());
        readyEvent = GpuEvent::Create(m_cfg.deviceId, false);
        if (readyEvent) {
            readyEvent->Record(*m_stream);
        }
    } else {
        backing->CopyFromHost(host.data(), bytes);
    }

    std::shared_ptr<GpuBuffer> frameBuf = backing;
    if (m_cfg.liveFrameRefs) {
        auto counter = m_cfg.liveFrameRefs;
        counter->fetch_add(1, std::memory_order_acq_rel);
        frameBuf = GpuBuffer::WrapExternal(
            backing->Data(), bytes, m_cfg.deviceId, m_cfg.memoryType, [backing, counter](void*) mutable {
                backing.reset();
                counter->fetch_sub(1, std::memory_order_acq_rel);
            });
        if (!frameBuf) {
            counter->fetch_sub(1, std::memory_order_acq_rel);
            res.status = StreamReadStatus::kFatalError;
            return res;
        }
    }
    if (readyEvent) {
        frameBuf->AttachCompletionEvent(readyEvent);
    }

    const std::uint64_t idx = m_nextFrameIndex++;
    FrameStamp stamp;
    stamp.key.sourceId = m_routeId;
    stamp.key.epoch = 1u;
    stamp.key.frameIndex = idx;
    const std::uint64_t ptsStepUs = m_cfg.framePtsStepUs > 0 ? static_cast<std::uint64_t>(m_cfg.framePtsStepUs) : 0u;
    stamp.ptsUs = static_cast<std::int64_t>(idx * ptsStepUs);

    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    record->buffer = frameBuf;
    record->readyEvent = readyEvent;
    record->width = width;
    record->height = height;
    record->pitch = pitch;
    record->format = PixelFormat::kBGR8;

    res.status = StreamReadStatus::kOk;
    res.frame.buffer = std::move(frameBuf);
    res.frame.readyEvent = std::move(readyEvent);
    res.frame.stamp = stamp;
    res.frame.frameRef = std::move(record);
    res.frame.frameId = idx;
    res.frame.ptsUs = stamp.ptsUs;
    res.frame.streamId = m_routeId;
    res.frame.width = width;
    res.frame.height = height;
    res.frame.pitch = pitch;
    res.frame.format = PixelFormat::kBGR8;

    if (m_cfg.producedFrames) {
        m_cfg.producedFrames->fetch_add(1, std::memory_order_relaxed);
    }
    return res;
}

bool MockStreamReader::SeekToStart() {
    if (!m_cfg.supportSeek || !m_opened || m_interrupted.load(std::memory_order_acquire)) {
        return false;
    }
    m_nextFrameIndex = 0;
    if (m_cfg.seekCount) {
        m_cfg.seekCount->fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

void MockStreamReader::InterruptReader() {
    const bool first = !m_interrupted.exchange(true, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lock(m_mutex);
    }
    m_cv.notify_all();
    if (first && m_cfg.onInterrupt) {
        m_cfg.onInterrupt();
    }
}

void MockStreamReader::Close() {
    InterruptReader();
    m_closed.store(true, std::memory_order_release);
    m_stream.reset();
}

// =============================================================================
// MultiStreamSourceModule
// =============================================================================

MultiStreamSourceModule::ApiCallGuard::~ApiCallGuard() {
    if (!self) {
        return;
    }
    bool notifyDeinit = false;
    {
        std::lock_guard<std::mutex> lock(self->m_dispatchMutex);
        if (self->m_activeApiCalls > 0) {
            --self->m_activeApiCalls;
        }
        notifyDeinit = (self->m_activeApiCalls == 0);
    }
    if (notifyDeinit) {
        self->m_apiDoneCv.notify_all();
    }
}

MultiStreamSourceModule::MultiStreamSourceModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricFramesDispatchedTotal(GetModuleName() + ".framesDispatchedTotal"),
      m_metricControlDispatchedTotal(GetModuleName() + ".controlSignalsDispatchedTotal"),
      m_metricStagingDroppedTotal(GetModuleName() + ".stagingDroppedTotal"),
      m_metricAsyncReapedTotal(GetModuleName() + ".asyncReapedReadersTotal") {}

MultiStreamSourceModule::~MultiStreamSourceModule() {
    ShutdownAllRoutesAndReaper();
}

bool MultiStreamSourceModule::HasNexStreamBackend() {
#if NF_GPU_HAS_NEXSTREAM
    return true;
#else
    return false;
#endif
}

ModuleSchema MultiStreamSourceModule::GetSchema() {
    ModuleSchema schema;
    schema.typeName = "MultiStreamSourceModule";
    schema.description =
        "Multi-route dynamic hotplug GPU source module emitting zero-copy GpuFrames and in-band "
        "GpuRouteControlSignals.";
    schema.params = {
        {"perRouteStagingCapacity", ParamType::kInt, "4", "Bounded per-route staging queue depth (>= 1).", false},
        {"dispatchWaitMs", ParamType::kInt, "5", "Bounded worker wait (ms) when all queues are empty (>= 1).", false},
        {"uri",
         ParamType::kString,
         "",
         "Optional initial source URI string (with routeCount) or routeId->URI/config map for YAML pipelines.",
         false},
        {"routeCount", ParamType::kInt, "1", "Number of initial routes to expand when uri is a string (>= 1).", false},
        {"outputWidth",
         ParamType::kInt,
         "0",
         "Default decoded output width for YAML-configured routes (0=native).",
         false},
        {"outputHeight",
         ParamType::kInt,
         "0",
         "Default decoded output height for YAML-configured routes (0=native).",
         false},
        {"skipInterval", ParamType::kInt, "1", "Default frame skip interval (>= 1) for YAML-configured routes.", false},
        {"maxPendingFrames", ParamType::kInt, "4", "Default max pending GPU surfaces (>= 1) per route.", false},
        {"staggerMs",
         ParamType::kInt,
         "0",
         "Delay (ms) between adding consecutive YAML-configured initial routes.",
         false},
        {"liveDropOldFrames",
         ParamType::kBool,
         "",
         "Optional override for YAML routes (default: auto by URI scheme).",
         false},
        {"loopFile", ParamType::kBool, "", "Optional override for YAML routes (default: true for local files).", false},
        {"paceByPts",
         ParamType::kBool,
         "",
         "Optional override for YAML routes (default: true for local files).",
         false},
        {"deviceId", ParamType::kInt, "0", "GPU device index (>= 0).", false},
        {"enableGpuTiming", ParamType::kBool, "false", "Enable per-call GPU timing metrics.", false},
    };
    return schema;
}

ErrorCode MultiStreamSourceModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    MultiStreamSourceConfig parsed;
    std::string parseErr;
    if (!MultiStreamSourceConfig::Parse(config, parsed, &parseErr)) {
        LOG_ERROR("MultiStreamSourceModule '{}': invalid config: {}", GetModuleName(), parseErr);
        return ErrorCode::FAILURE;
    }

    m_perRouteStagingCapacity = parsed.perRouteStagingCapacity;
    m_dispatchWaitMs = parsed.dispatchWaitMs;
    m_bootstrapStaggerMs = parsed.staggerMs;
    m_initialRoutes = std::move(parsed.initialRoutes);
    return ErrorCode::SUCCESS;
}

void MultiStreamSourceModule::SetReaderFactory(StreamReaderFactory factory) {
    std::lock_guard<std::mutex> lock(m_factoryMutex);
    m_readerFactory = std::move(factory);
}

bool MultiStreamSourceModule::ValidateRouteConfig(const StreamRouteConfig& cfg) {
    return ValidateStreamRouteConfig(cfg);
}

void MultiStreamSourceModule::VerifyBlockPolicyOrThrow() const {
    auto ctx = GetContext();
    if (ctx && ctx->GetQueueFullPolicy() != QueueFullPolicy::kBlock) {
        LOG_ERROR(
            "MultiStreamSourceModule '{}': pipeline QueueFullPolicy must be kBlock (got {}); "
            "non-blocking policies can drop in-band GpuRouteControlSignal",
            GetModuleName(),
            static_cast<int>(ctx->GetQueueFullPolicy()));
        throw std::runtime_error("MultiStreamSourceModule '" + GetModuleName() +
                                 "' contract violation: pipeline QueueFullPolicy must be QueueFullPolicy::kBlock");
    }
}

ErrorCode MultiStreamSourceModule::OnGpuInit() {
    auto ctx = GetContext();
    if (ctx && ctx->GetQueueFullPolicy() != QueueFullPolicy::kBlock) {
        LOG_ERROR("MultiStreamSourceModule '{}': OnGpuInit failed - requires global QueueFullPolicy::kBlock (got {})",
                  GetModuleName(),
                  static_cast<int>(ctx->GetQueueFullPolicy()));
        return ErrorCode::FAILURE;
    }

    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        m_deinitializing = false;
        m_deinitFlag.store(false, std::memory_order_release);
    }
    m_pendingBootstrapIndex = 0;
    m_nextBootstrapTime = std::chrono::steady_clock::time_point::min();
    m_firstProcessPolicyVerified.store(false, std::memory_order_release);
    EnsureReaperStarted();
    return ErrorCode::SUCCESS;
}

ErrorCode MultiStreamSourceModule::OnGpuDeInit() {
    ShutdownAllRoutesAndReaper();
    return ErrorCode::SUCCESS;
}

void MultiStreamSourceModule::EnsureReaperStarted() {
    std::lock_guard<std::mutex> lock(m_reaperMutex);
    if (!m_reaperRunning) {
        m_reaperStop = false;
        m_reaperRunning = true;
        m_reaperThread = std::thread([this]() { ReaperThreadMain(); });
    }
}

void MultiStreamSourceModule::EnqueueForAsyncReap(const std::shared_ptr<RouteSlot>& slot) {
    EnsureReaperStarted();
    {
        std::lock_guard<std::mutex> lock(m_reaperMutex);
        m_reapQueue.push_back(slot);
    }
    m_reaperCv.notify_one();

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricAsyncReapedTotal, 1);
    }
}

void MultiStreamSourceModule::ReaperThreadMain() {
    for (;;) {
        std::shared_ptr<RouteSlot> slot;
        {
            std::unique_lock<std::mutex> lock(m_reaperMutex);
            m_reaperCv.wait(lock, [this]() { return m_reaperStop || !m_reapQueue.empty(); });
            if (!m_reapQueue.empty()) {
                slot = std::move(m_reapQueue.front());
                m_reapQueue.pop_front();
            } else if (m_reaperStop) {
                break;
            }
        }
        if (!slot) {
            continue;
        }

        slot->stopRequested.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> gateLock(slot->gateMutex);
            slot->startGateAborted = true;
        }
        slot->gateCv.notify_all();
        InterruptSlotReader(slot);
        if (slot->readerThread.joinable()) {
            slot->readerThread.join();
        }
        CloseSlotReader(slot);

        {
            std::lock_guard<std::mutex> lock(m_dispatchMutex);
            slot->state = RouteLifecycleState::kClosed;
            slot->dataQueue.clear();
            const auto it = m_routes.find(slot->routeId);
            if (it != m_routes.end() && it->second == slot) {
                m_routes.erase(it);
            }
        }
        m_stateCv.notify_all();
    }
}

void MultiStreamSourceModule::ShutdownAllRoutesAndReaper() {
    std::vector<std::shared_ptr<RouteSlot>> remainingSlots;
    {
        std::unique_lock<std::mutex> lock(m_dispatchMutex);
        m_deinitializing = true;
        m_deinitFlag.store(true, std::memory_order_release);
        // Wake blocked ProcessGpu(), any waiting ReloadRoute, and any RemoveRoute waiting on exitCv.
        for (auto& entry : m_routes) {
            if (entry.second) {
                entry.second->exitCv.notify_all();
            }
        }
        m_dispatchCv.notify_all();
        m_stateCv.notify_all();

        // Release m_dispatchMutex while waiting for all in-flight Add/Remove/Reload calls to finish.
        m_apiDoneCv.wait(lock, [this]() { return m_activeApiCalls == 0; });

        remainingSlots.reserve(m_routes.size());
        for (auto& entry : m_routes) {
            if (entry.second) {
                entry.second->stopRequested.store(true, std::memory_order_release);
                entry.second->dataQueue.clear();
                // Only slots NOT already handed off to the reaper have active/starting state.
                if (entry.second->state != RouteLifecycleState::kRetiring) {
                    entry.second->state = RouteLifecycleState::kRetiring;
                    remainingSlots.push_back(entry.second);
                }
            }
        }
        m_routeOrder.clear();
        m_roundRobinCursor = 0;
        m_controlQueue.clear();
    }

    // Deterministically interrupt and join all active/starting readers outside the lock.
    for (std::size_t i = 0; i < remainingSlots.size(); ++i) {
        auto& slot = remainingSlots[i];
        {
            std::lock_guard<std::mutex> gateLock(slot->gateMutex);
            slot->startGateAborted = true;
        }
        slot->gateCv.notify_all();
        InterruptSlotReader(slot);
        if (slot->readerThread.joinable()) {
            slot->readerThread.join();
        }
        CloseSlotReader(slot);
        {
            std::lock_guard<std::mutex> lock(m_dispatchMutex);
            slot->state = RouteLifecycleState::kClosed;
            const auto it = m_routes.find(slot->routeId);
            if (it != m_routes.end() && it->second == slot) {
                m_routes.erase(it);
            }
        }
    }

    // Stop and deterministically join the background async reaper thread (drains all Retiring slots).
    std::thread reaperToJoin;
    {
        std::lock_guard<std::mutex> lock(m_reaperMutex);
        if (m_reaperRunning) {
            m_reaperStop = true;
            m_reaperCv.notify_all();
            reaperToJoin = std::move(m_reaperThread);
            m_reaperRunning = false;
        }
    }
    if (reaperToJoin.joinable()) {
        reaperToJoin.join();
    }

    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        m_routes.clear();
        m_routeOrder.clear();
        m_controlQueue.clear();
    }
    m_stateCv.notify_all();
}

std::unique_ptr<IStreamReader>
MultiStreamSourceModule::CreateReaderInstance(std::uint32_t routeId, const StreamRouteConfig& cfg) {
    StreamReaderFactory factory;
    {
        std::lock_guard<std::mutex> lock(m_factoryMutex);
        factory = m_readerFactory;
    }

    std::unique_ptr<IStreamReader> reader;
    try {
        if (factory) {
            reader = factory(routeId, cfg);
        } else {
#if NF_GPU_HAS_NEXSTREAM
            reader.reset(new NexStreamReader(routeId, GetDeviceId()));
#else
            LOG_ERROR("MultiStreamSourceModule '{}': no reader factory installed and built without NexStream",
                      GetModuleName());
#endif
        }
    } catch (const std::exception& e) {
        LOG_ERROR("MultiStreamSourceModule '{}': reader construction failed for route {}: {}",
                  GetModuleName(),
                  routeId,
                  e.what());
        reader.reset();
    } catch (...) {
        LOG_ERROR("MultiStreamSourceModule '{}': reader construction threw unknown error for route {}",
                  GetModuleName(),
                  routeId);
        reader.reset();
    }
    return reader;
}

std::shared_ptr<IStreamReader> MultiStreamSourceModule::GetSlotReader(const std::shared_ptr<RouteSlot>& slot) {
    std::lock_guard<std::mutex> lock(slot->readerMutex);
    return slot->reader;
}

bool MultiStreamSourceModule::InstallSlotReaderIfNotStopped(const std::shared_ptr<RouteSlot>& slot,
                                                            std::shared_ptr<IStreamReader> reader) {
    std::lock_guard<std::mutex> lock(slot->readerMutex);
    if (slot->stopRequested.load(std::memory_order_acquire)) {
        return false;
    }
    slot->reader = std::move(reader);
    return true;
}

void MultiStreamSourceModule::InterruptSlotReader(const std::shared_ptr<RouteSlot>& slot) {
    std::shared_ptr<IStreamReader> reader;
    {
        std::lock_guard<std::mutex> lock(slot->readerMutex);
        reader = slot->reader;
    }
    if (reader) {
        reader->InterruptReader();
    }
}

void MultiStreamSourceModule::CloseSlotReader(const std::shared_ptr<RouteSlot>& slot) {
    std::shared_ptr<IStreamReader> reader;
    {
        std::lock_guard<std::mutex> lock(slot->readerMutex);
        reader = std::move(slot->reader);
    }
    if (reader) {
        reader->Close();
    }
}

bool MultiStreamSourceModule::AcquireApiCallSlotLocked(ApiCallGuard& guard) {
    if (m_deinitializing) {
        return false;
    }
    ++m_activeApiCalls;
    guard.self = this;
    return true;
}

void MultiStreamSourceModule::RemoveFromRouteOrderLocked(std::uint32_t routeId) {
    for (std::size_t i = 0; i < m_routeOrder.size(); ++i) {
        if (m_routeOrder[i] == routeId) {
            m_routeOrder.erase(m_routeOrder.begin() + static_cast<std::ptrdiff_t>(i));
            if (m_routeOrder.empty()) {
                m_roundRobinCursor = 0;
            } else if (i < m_roundRobinCursor) {
                --m_roundRobinCursor;
            } else if (m_roundRobinCursor >= m_routeOrder.size()) {
                m_roundRobinCursor = 0;
            }
            break;
        }
    }
}

RouteOpStatus
MultiStreamSourceModule::AddRoute(std::uint32_t routeId, const StreamRouteConfig& cfg, std::uint64_t* outRouteEpoch) {
    ApiCallGuard apiGuard;
    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        if (!AcquireApiCallSlotLocked(apiGuard)) {
            return RouteOpStatus::kShuttingDown;
        }
    }
    return AddRouteInternal(routeId, cfg, outRouteEpoch);
}

RouteOpStatus MultiStreamSourceModule::AddRouteInternal(std::uint32_t routeId,
                                                        const StreamRouteConfig& cfg,
                                                        std::uint64_t* outRouteEpoch) {
    if (!ValidateRouteConfig(cfg)) {
        return RouteOpStatus::kInvalidArg;
    }

    std::shared_ptr<RouteSlot> slot;
    std::uint64_t myToken = 0;
    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        if (m_deinitializing) {
            return RouteOpStatus::kShuttingDown;
        }
        const auto it = m_routes.find(routeId);
        if (it != m_routes.end() && it->second) {
            const RouteLifecycleState st = it->second->state;
            if (st == RouteLifecycleState::kStarting || st == RouteLifecycleState::kActive) {
                return RouteOpStatus::kAlreadyExists;
            }
            if (st == RouteLifecycleState::kRetiring) {
                return RouteOpStatus::kRouteBusy;
            }
        }

        slot = std::make_shared<RouteSlot>();
        myToken = m_nextStartingToken++;
        slot->routeId = routeId;
        slot->state = RouteLifecycleState::kStarting;
        slot->startingToken = myToken;
        slot->config = cfg;
        slot->stagingCapacity =
            cfg.perRouteStagingCapacity > 0 ? cfg.perRouteStagingCapacity : m_perRouteStagingCapacity;
        m_routes[routeId] = slot;
    }

    auto rollbackStartingSlot = [&]() {
        {
            std::lock_guard<std::mutex> lock(m_dispatchMutex);
            const auto it = m_routes.find(routeId);
            if (it != m_routes.end() && it->second == slot && slot->state == RouteLifecycleState::kStarting &&
                slot->startingToken == myToken) {
                m_routes.erase(it);
            }
        }
        m_stateCv.notify_all();
    };

    // Construct reader outside m_dispatchMutex.
    std::unique_ptr<IStreamReader> reader = CreateReaderInstance(routeId, cfg);
    if (!reader) {
        rollbackStartingSlot();
        return RouteOpStatus::kFailure;
    }
    {
        std::lock_guard<std::mutex> readerLock(slot->readerMutex);
        slot->reader = std::shared_ptr<IStreamReader>(reader.release());
    }

    // Spawn reader thread (waits on startGate before opening/producing any frame).
    try {
        slot->readerThread = std::thread([this, slot]() { ReaderThreadMain(slot); });
    } catch (const std::exception& e) {
        LOG_ERROR("MultiStreamSourceModule '{}': failed to spawn reader thread for route {}: {}",
                  GetModuleName(),
                  routeId,
                  e.what());
        CloseSlotReader(slot);
        rollbackStartingSlot();
        return RouteOpStatus::kFailure;
    }

    // Re-acquire lock and double-check !m_deinitializing && (Starting, startingToken).
    std::uint64_t assignedEpoch = 0;
    bool activationAllowed = false;
    bool deinitializingNow = false;
    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        deinitializingNow = m_deinitializing;
        const auto it = m_routes.find(routeId);
        const bool slotMatches = (it != m_routes.end() && it->second == slot &&
                                  slot->state == RouteLifecycleState::kStarting && slot->startingToken == myToken);
        if (!deinitializingNow && slotMatches) {
            assignedEpoch = m_nextRouteEpoch.fetch_add(1, std::memory_order_relaxed);
            slot->routeEpoch = assignedEpoch;
            slot->state = RouteLifecycleState::kActive;
            m_routeOrder.push_back(routeId);

            // Strictly enqueue kRouteAdded BEFORE releasing the reader start gate.
            GpuRouteControlSignal sig;
            sig.kind = GpuRouteControlKind::kRouteAdded;
            sig.routeId = routeId;
            sig.routeEpoch = assignedEpoch;
            sig.controlSeq = ++m_nextControlSeq;
            m_controlQueue.push_back(sig);
            activationAllowed = true;
        } else if (slotMatches) {
            m_routes.erase(it);
        }
    }

    if (!activationAllowed) {
        slot->stopRequested.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> gateLock(slot->gateMutex);
            slot->startGateAborted = true;
        }
        slot->gateCv.notify_all();
        InterruptSlotReader(slot);
        if (slot->readerThread.joinable()) {
            slot->readerThread.join();
        }
        CloseSlotReader(slot);
        m_stateCv.notify_all();
        return deinitializingNow ? RouteOpStatus::kShuttingDown : RouteOpStatus::kFailure;
    }

    if (outRouteEpoch) {
        *outRouteEpoch = assignedEpoch;
    }

    m_dispatchCv.notify_one();
    m_stateCv.notify_all();

    // Release reader start gate so decoding begins after kRouteAdded is queued.
    {
        std::lock_guard<std::mutex> gateLock(slot->gateMutex);
        slot->startGateReleased = true;
    }
    slot->gateCv.notify_all();
    return RouteOpStatus::kOk;
}

RouteOpStatus MultiStreamSourceModule::RemoveRoute(std::uint32_t routeId, int timeoutMs) {
    ApiCallGuard apiGuard;
    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        if (!AcquireApiCallSlotLocked(apiGuard)) {
            return RouteOpStatus::kShuttingDown;
        }
    }
    return RemoveRouteInternal(routeId, timeoutMs);
}

RouteOpStatus MultiStreamSourceModule::RemoveRouteInternal(std::uint32_t routeId, int timeoutMs) {
    std::shared_ptr<RouteSlot> slot;
    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        if (m_deinitializing) {
            return RouteOpStatus::kShuttingDown;
        }
        const auto it = m_routes.find(routeId);
        if (it == m_routes.end() || !it->second || it->second->state == RouteLifecycleState::kClosed) {
            return RouteOpStatus::kNotFound;
        }
        const RouteLifecycleState st = it->second->state;
        if (st == RouteLifecycleState::kStarting || st == RouteLifecycleState::kRetiring) {
            // Contract (v0.2.0 §3.3): never mutate state or emit control signals when Starting/Retiring.
            return RouteOpStatus::kRouteBusy;
        }

        // Atomic transition under m_dispatchMutex:
        // Active -> Retiring, clear unsent frames, enqueue kRouteRemoved.
        slot = it->second;
        slot->state = RouteLifecycleState::kRetiring;
        slot->stopRequested.store(true, std::memory_order_release);
        slot->dataQueue.clear();
        RemoveFromRouteOrderLocked(routeId);

        GpuRouteControlSignal sig;
        sig.kind = GpuRouteControlKind::kRouteRemoved;
        sig.routeId = routeId;
        sig.routeEpoch = slot->routeEpoch;
        sig.controlSeq = ++m_nextControlSeq;
        m_controlQueue.push_back(sig);
    }

    m_dispatchCv.notify_one();
    m_stateCv.notify_all();

    // Wake reader if sleeping in PTS pacing or backoff wait (lock gateMutex to prevent lost wakeup).
    {
        std::lock_guard<std::mutex> gateLock(slot->gateMutex);
    }
    slot->gateCv.notify_all();

    // Wait up to timeoutMs for cooperative reader exit (wakes early if DeInit starts).
    const int effectiveTimeoutMs = std::max(0, timeoutMs);
    bool exited = false;
    {
        std::unique_lock<std::mutex> exitLock(slot->exitMutex);
        slot->exitCv.wait_for(exitLock, std::chrono::milliseconds(effectiveTimeoutMs), [this, &slot]() {
            return slot->readerExited || m_deinitFlag.load(std::memory_order_acquire);
        });
        exited = slot->readerExited;
    }

    if (exited) {
        if (slot->readerThread.joinable()) {
            slot->readerThread.join();
        }
        CloseSlotReader(slot);
        {
            std::lock_guard<std::mutex> lock(m_dispatchMutex);
            slot->state = RouteLifecycleState::kClosed;
            const auto it = m_routes.find(routeId);
            if (it != m_routes.end() && it->second == slot) {
                m_routes.erase(it);
            }
        }
        m_stateCv.notify_all();
        return RouteOpStatus::kOk;
    }

    // Timeout waiting for reader exit: force interrupt and hand off to managed background reaper.
    InterruptSlotReader(slot);
    EnqueueForAsyncReap(slot);
    return RouteOpStatus::kOk;
}

RouteOpStatus MultiStreamSourceModule::ReloadRoute(std::uint32_t routeId,
                                                   const StreamRouteConfig& newCfg,
                                                   int timeoutMs,
                                                   std::uint64_t* outRouteEpoch) {
    ApiCallGuard apiGuard;
    {
        std::lock_guard<std::mutex> lock(m_dispatchMutex);
        if (!AcquireApiCallSlotLocked(apiGuard)) {
            return RouteOpStatus::kShuttingDown;
        }
    }

    // Validate newCfg BEFORE touching the existing route.
    if (!ValidateRouteConfig(newCfg)) {
        return RouteOpStatus::kInvalidArg;
    }

    const int totalBudgetMs = std::max(0, timeoutMs);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(totalBudgetMs);

    const RouteOpStatus remStatus = RemoveRouteInternal(routeId, totalBudgetMs);
    if (remStatus != RouteOpStatus::kOk) {
        return remStatus;
    }

    // Wait within remaining total timeoutMs budget for slot to reach Closed.
    {
        std::unique_lock<std::mutex> lock(m_dispatchMutex);
        const bool readyForAdd = m_stateCv.wait_until(lock, deadline, [this, routeId]() {
            if (m_deinitializing) {
                return true;
            }
            const auto it = m_routes.find(routeId);
            return it == m_routes.end() || !it->second || it->second->state == RouteLifecycleState::kClosed;
        });
        if (m_deinitializing) {
            return RouteOpStatus::kShuttingDown;
        }
        if (!readyForAdd) {
            return RouteOpStatus::kRouteBusy;
        }
    }

    return AddRouteInternal(routeId, newCfg, outRouteEpoch);
}

RouteLifecycleState MultiStreamSourceModule::GetRouteState(std::uint32_t routeId) const {
    std::lock_guard<std::mutex> lock(m_dispatchMutex);
    const auto it = m_routes.find(routeId);
    if (it == m_routes.end() || !it->second) {
        return RouteLifecycleState::kClosed;
    }
    return it->second->state;
}

std::size_t MultiStreamSourceModule::GetActiveRouteCount() const {
    std::lock_guard<std::mutex> lock(m_dispatchMutex);
    std::size_t count = 0;
    for (const auto& entry : m_routes) {
        if (entry.second && entry.second->state == RouteLifecycleState::kActive) {
            ++count;
        }
    }
    return count;
}

void MultiStreamSourceModule::ReaderThreadMain(const std::shared_ptr<RouteSlot>& slot) {
    struct ExitNotifier {
        const std::shared_ptr<RouteSlot>& s;
        ~ExitNotifier() {
            {
                std::lock_guard<std::mutex> lk(s->exitMutex);
                s->readerExited = true;
            }
            s->exitCv.notify_all();
        }
    } exitNotifier{slot};

    // Wait for AddRoute atomic activation (or rollback abort).
    {
        std::unique_lock<std::mutex> gateLock(slot->gateMutex);
        slot->gateCv.wait(gateLock, [&slot]() {
            return slot->startGateReleased || slot->startGateAborted ||
                   slot->stopRequested.load(std::memory_order_acquire);
        });
        if (slot->startGateAborted || slot->stopRequested.load(std::memory_order_acquire)) {
            return;
        }
    }

    const std::uint64_t myEpoch = slot->routeEpoch;
    const std::uint32_t myRouteId = slot->routeId;

    auto waitInterruptibleMs = [&slot](int ms) -> bool {
        std::unique_lock<std::mutex> gateLock(slot->gateMutex);
        slot->gateCv.wait_for(gateLock, std::chrono::milliseconds(ms), [&slot]() {
            return slot->stopRequested.load(std::memory_order_acquire);
        });
        return !slot->stopRequested.load(std::memory_order_acquire);
    };

    std::uint64_t slotStreamEpoch = 0;
    bool hasReaderInternalEpoch = false;
    std::uint64_t lastReaderInternalEpoch = 0;

    // Opens the currently installed reader (when reuseExistingFirst is true) or
    // closes any previous reader and constructs a fresh IStreamReader instance on
    // every retry/reconnect attempt so an interrupted/closed reader is never reused.
    auto openOrReconnectReader = [&](bool reuseExistingFirst) -> bool {
        int backoffMs = 20;
        bool tryExisting = reuseExistingFirst;
        if (!tryExisting) {
            CloseSlotReader(slot);
        }
        while (!slot->stopRequested.load(std::memory_order_acquire)) {
            std::shared_ptr<IStreamReader> activeReader;
            if (tryExisting) {
                tryExisting = false;
                activeReader = GetSlotReader(slot);
            }
            if (!activeReader) {
                std::unique_ptr<IStreamReader> fresh = CreateReaderInstance(myRouteId, slot->config);
                if (!fresh) {
                    if (!waitInterruptibleMs(backoffMs)) {
                        return false;
                    }
                    backoffMs = std::min(backoffMs * 2, 200);
                    continue;
                }
                activeReader = std::shared_ptr<IStreamReader>(fresh.release());
                if (!InstallSlotReaderIfNotStopped(slot, activeReader)) {
                    activeReader->Close();
                    return false;
                }
            }

            if (activeReader->Open(slot->config)) {
                ++slotStreamEpoch;
                hasReaderInternalEpoch = false;
                return true;
            }

            // Close and discard failed reader before next retry so every attempt uses a clean instance.
            CloseSlotReader(slot);
            if (!waitInterruptibleMs(backoffMs)) {
                return false;
            }
            backoffMs = std::min(backoffMs * 2, 200);
        }
        return false;
    };

    // Open loop: async open failures keep route Active (offline reconnect state),
    // never auto-transitioning to Closed or emitting kRouteRemoved.
    if (!openOrReconnectReader(/*reuseExistingFirst=*/true)) {
        return;
    }

    const bool effectiveLiveMode = slot->config.liveDropOldFrames || IsLiveNetworkUri(slot->config.uri);
    const bool enablePtsPacing = (!effectiveLiveMode && slot->config.paceByPts);
    const bool enableLoopFile = slot->config.loopFile;
    const int skipInterval = std::max(1, slot->config.skipInterval);
    const std::int64_t scaledGapMs = (skipInterval > 600) ? 60000LL : static_cast<std::int64_t>(skipInterval) * 100LL;
    const auto maxForwardGap = std::chrono::milliseconds(scaledGapMs > 1000LL ? scaledGapMs : 1000LL);
    constexpr auto kMaxBehindReanchor = std::chrono::milliseconds(200);

    bool pacing = false;
    std::chrono::steady_clock::time_point wallStart;
    std::int64_t firstPtsUs = 0;

    bool decodedSinceReset = false;
    int consecutiveEmptyEofs = 0;
    bool eofOrFatalLogged = false;
    while (!slot->stopRequested.load(std::memory_order_acquire)) {
        std::shared_ptr<IStreamReader> activeReader = GetSlotReader(slot);
        if (!activeReader) {
            if (!openOrReconnectReader(/*reuseExistingFirst=*/false)) {
                break;
            }
            pacing = false;
            decodedSinceReset = false;
            continue;
        }

        StreamReadResult readRes = activeReader->ReadFrame(20);
        if (slot->stopRequested.load(std::memory_order_acquire)) {
            break;
        }

        if (readRes.status == StreamReadStatus::kInterrupted) {
            break;
        }
        if (readRes.status == StreamReadStatus::kTimeout) {
            continue;
        }
        if (readRes.status == StreamReadStatus::kRetryableError) {
            LOG_WARN(
                "MultiStreamSourceModule '{}': route {} (routeEpoch={}) hit retryable error ({}); "
                "recreating reader to reconnect",
                GetModuleName(),
                myRouteId,
                myEpoch,
                readRes.errorMessage);
            pacing = false;
            decodedSinceReset = false;
            CloseSlotReader(slot);
            if (!waitInterruptibleMs(20)) {
                break;
            }
            if (!openOrReconnectReader(/*reuseExistingFirst=*/false)) {
                break;
            }
            continue;
        }
        if (readRes.status == StreamReadStatus::kEndOfStream) {
            if (enableLoopFile && consecutiveEmptyEofs < 3) {
                pacing = false;
                if (decodedSinceReset) {
                    decodedSinceReset = false;
                    // Prefer fast in-place seek back to start when supported by the reader
                    // (avoids tearing down NVDEC sessions on every loop iteration).
                    if (activeReader->SeekToStart()) {
                        ++slotStreamEpoch;
                        hasReaderInternalEpoch = false;
                        continue;
                    }
                    // Fallback: close and reopen a fresh reader (increments slotStreamEpoch).
                    CloseSlotReader(slot);
                    if (!openOrReconnectReader(/*reuseExistingFirst=*/false)) {
                        break;
                    }
                    continue;
                }

                // 0 frames decoded since last open/seek: guard against infinite spin on
                // corrupt/empty files by capping retries at 3 with interruptible backoff.
                ++consecutiveEmptyEofs;
                if (consecutiveEmptyEofs < 3) {
                    LOG_WARN(
                        "MultiStreamSourceModule '{}': route {} (routeEpoch={}) hit 0-frame EOF ({}/3); "
                        "reopening after 50 ms",
                        GetModuleName(),
                        myRouteId,
                        myEpoch,
                        consecutiveEmptyEofs);
                    if (!waitInterruptibleMs(50)) {
                        break;
                    }
                    CloseSlotReader(slot);
                    if (!openOrReconnectReader(/*reuseExistingFirst=*/false)) {
                        break;
                    }
                    continue;
                }
            }

            // Contract (v0.2.0 §3.3): non-looping EOF or exhausted empty-file retries
            // do NOT emit kRouteRemoved; route remains Active until RemoveRoute().
            if (!eofOrFatalLogged) {
                eofOrFatalLogged = true;
                LOG_WARN(
                    "MultiStreamSourceModule '{}': route {} (routeEpoch={}) hit EOF ({}); "
                    "keeping route Active until explicit RemoveRoute()",
                    GetModuleName(),
                    myRouteId,
                    myEpoch,
                    readRes.errorMessage);
            }
            if (!waitInterruptibleMs(50)) {
                break;
            }
            continue;
        }
        if (readRes.status == StreamReadStatus::kFatalError) {
            // Contract (v0.2.0 §3.3): fatal error does NOT emit kRouteRemoved;
            // route remains Active until caller explicitly calls RemoveRoute().
            if (!eofOrFatalLogged) {
                eofOrFatalLogged = true;
                LOG_WARN(
                    "MultiStreamSourceModule '{}': route {} (routeEpoch={}) hit fatal error ({}); "
                    "keeping route Active until explicit RemoveRoute()",
                    GetModuleName(),
                    myRouteId,
                    myEpoch,
                    readRes.errorMessage);
            }
            if (!waitInterruptibleMs(50)) {
                break;
            }
            continue;
        }

        decodedSinceReset = true;
        consecutiveEmptyEofs = 0;

        // kOk: stamp routeId + strictly monotonic stream epoch + routeEpoch on both GpuFrame and FrameRecord.
        GpuFrame frame = std::move(readRes.frame);

        // Optional wall-clock PTS pacing for local file playback (!liveDropOldFrames).
        // Uses slot->gateCv.wait_until() so RemoveRoute()/DeInit() wakes immediately.
        if (enablePtsPacing && frame.ptsUs >= 0) {
            const auto now = std::chrono::steady_clock::now();
            if (!pacing || frame.ptsUs < firstPtsUs) {
                pacing = true;
                wallStart = now;
                firstPtsUs = frame.ptsUs;
            } else {
                const auto target = wallStart + std::chrono::microseconds(frame.ptsUs - firstPtsUs);
                if (target > now) {
                    if (target - now > maxForwardGap) {
                        // Abnormal forward PTS jump; re-anchor instead of stalling.
                        wallStart = now;
                        firstPtsUs = frame.ptsUs;
                    } else {
                        std::unique_lock<std::mutex> gateLock(slot->gateMutex);
                        slot->gateCv.wait_until(gateLock, target, [&slot]() {
                            return slot->stopRequested.load(std::memory_order_acquire);
                        });
                        if (slot->stopRequested.load(std::memory_order_acquire)) {
                            break;
                        }
                    }
                } else if (now - target > kMaxBehindReanchor) {
                    // Decode fell behind wall clock (e.g. NVDEC saturation or transient hiccup);
                    // re-anchor so subsequent frames do not fast-forward burst.
                    wallStart = now;
                    firstPtsUs = frame.ptsUs;
                }
            }
        }
        frame.streamId = myRouteId;
        frame.stamp = frame.EffectiveStamp();
        const std::uint64_t readerInternalEpoch = frame.stamp.key.epoch;
        if (hasReaderInternalEpoch && readerInternalEpoch != lastReaderInternalEpoch) {
            ++slotStreamEpoch;
        }
        lastReaderInternalEpoch = readerInternalEpoch;
        hasReaderInternalEpoch = true;

        frame.stamp.key.sourceId = myRouteId;
        frame.stamp.key.epoch = slotStreamEpoch;
        frame.stamp.key.routeEpoch = myEpoch;
        if (frame.frameRef &&
            (frame.frameRef->stamp.key.routeEpoch != myEpoch || frame.frameRef->stamp.key.epoch != slotStreamEpoch ||
             frame.frameRef->stamp.key.sourceId != myRouteId)) {
            auto updatedRec = std::make_shared<FrameRecord>(*frame.frameRef);
            updatedRec->stamp = frame.stamp;
            frame.frameRef = std::move(updatedRec);
        }

        // Reader enqueue gate under m_dispatchMutex: drop & release FrameRef immediately
        // if route is no longer Active with matching routeEpoch.
        bool droppedOldest = false;
        bool enqueued = false;
        {
            std::lock_guard<std::mutex> lock(m_dispatchMutex);
            if (m_deinitializing || slot->state != RouteLifecycleState::kActive || slot->routeEpoch != myEpoch) {
                // Frame & its FrameRef are destroyed immediately upon leaving scope.
                break;
            }
            if (slot->dataQueue.size() >= slot->stagingCapacity) {
                slot->dataQueue.pop_front();
                droppedOldest = true;
            }
            slot->dataQueue.push_back(std::move(frame));
            enqueued = true;
        }

        if (droppedOldest) {
            auto ctx = GetContext();
            if (ctx) {
                ctx->GetMetrics().IncrementCounter(m_metricStagingDroppedTotal, 1);
            }
        }
        if (enqueued) {
            m_dispatchCv.notify_one();
        }
    }

    // Reader cleanup (Close()) is performed deterministically after readerThread.join()
    // by RemoveRoute / ReaperThread / OnGpuDeInit to avoid concurrent Close() races.
}

bool MultiStreamSourceModule::HasAnyQueuedDataLocked() const {
    for (std::size_t i = 0; i < m_routeOrder.size(); ++i) {
        const auto it = m_routes.find(m_routeOrder[i]);
        if (it != m_routes.end() && it->second && it->second->state == RouteLifecycleState::kActive &&
            !it->second->dataQueue.empty()) {
            return true;
        }
    }
    return false;
}

void MultiStreamSourceModule::ProcessGpu(Message& /*inputMessage*/, GpuStream& /*stream*/) {
    if (!m_firstProcessPolicyVerified.load(std::memory_order_acquire)) {
        VerifyBlockPolicyOrThrow();
        m_firstProcessPolicyVerified.store(true, std::memory_order_release);
    }

    // Lazily bootstrap YAML-configured initial routes after pipeline->Start(),
    // honoring optional staggerMs without blocking Init() or Stop().
    int effectiveWaitMs = m_dispatchWaitMs;
    while (m_pendingBootstrapIndex < m_initialRoutes.size()) {
        if (m_deinitFlag.load(std::memory_order_acquire)) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (m_pendingBootstrapIndex > 0 && m_bootstrapStaggerMs > 0 && now < m_nextBootstrapTime) {
            const auto remMs = std::chrono::duration_cast<std::chrono::milliseconds>(m_nextBootstrapTime - now).count();
            effectiveWaitMs = std::max(1, std::min(m_dispatchWaitMs, static_cast<int>(remMs) + 1));
            break;
        }
        const InitialRouteSpec& spec = m_initialRoutes[m_pendingBootstrapIndex++];
        const RouteOpStatus addStatus = AddRoute(spec.routeId, spec.config);
        if (addStatus == RouteOpStatus::kShuttingDown) {
            return;
        }
        if (addStatus != RouteOpStatus::kOk && addStatus != RouteOpStatus::kAlreadyExists) {
            LOG_WARN("MultiStreamSourceModule '{}': failed to add YAML initial route {} (status={})",
                     GetModuleName(),
                     spec.routeId,
                     static_cast<int>(addStatus));
        }
        if (m_bootstrapStaggerMs > 0 && m_pendingBootstrapIndex < m_initialRoutes.size()) {
            m_nextBootstrapTime = std::chrono::steady_clock::now() + std::chrono::milliseconds(m_bootstrapStaggerMs);
            effectiveWaitMs = std::max(1, std::min(m_dispatchWaitMs, m_bootstrapStaggerMs));
            break;
        }
    }

    GpuRouteControlSignal pendingCtrl;
    bool hasCtrl = false;
    GpuFrame pendingFrame;
    bool hasFrame = false;
    bool timedOutEmpty = false;

    {
        std::unique_lock<std::mutex> lock(m_dispatchMutex);
        if (m_deinitializing) {
            return;
        }
        const bool wokeWithWork = m_dispatchCv.wait_for(lock, std::chrono::milliseconds(effectiveWaitMs), [this]() {
            return m_deinitializing || !m_controlQueue.empty() || HasAnyQueuedDataLocked();
        });
        if (m_deinitializing) {
            return;
        }

        if (!m_controlQueue.empty()) {
            pendingCtrl = m_controlQueue.front();
            m_controlQueue.pop_front();
            hasCtrl = true;
        } else if (!m_routeOrder.empty()) {
            const std::size_t n = m_routeOrder.size();
            for (std::size_t offset = 0; offset < n; ++offset) {
                const std::size_t idx = (m_roundRobinCursor + offset) % n;
                const auto it = m_routes.find(m_routeOrder[idx]);
                if (it == m_routes.end() || !it->second || it->second->state != RouteLifecycleState::kActive ||
                    it->second->dataQueue.empty()) {
                    continue;
                }
                pendingFrame = std::move(it->second->dataQueue.front());
                it->second->dataQueue.pop_front();
                m_roundRobinCursor = (idx + 1u) % n;
                hasFrame = true;
                break;
            }
        }
        timedOutEmpty = (!hasCtrl && !hasFrame && !wokeWithWork);
    }
    // m_dispatchMutex is strictly RELEASED before calling potentially blocking Broadcast().

    if (hasCtrl) {
        Broadcast(MakeMessage(pendingCtrl, GetModuleName()));
        auto ctx = GetContext();
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricControlDispatchedTotal, 1);
        }
        return;
    }

    if (hasFrame) {
        Broadcast(MakeMessage(std::move(pendingFrame), GetModuleName()));
        auto ctx = GetContext();
        if (ctx) {
            ctx->GetMetrics().IncrementCounter(m_metricFramesDispatchedTotal, 1);
        }
        return;
    }

    if (timedOutEmpty) {
        ReportBlockedWaitEnded();
    }
}

}  // namespace gpu
}  // namespace nexusflow

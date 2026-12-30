#ifndef NEXUSFLOW_GPU_MODULES_MULTI_STREAM_SOURCE_MODULE_HPP
#define NEXUSFLOW_GPU_MODULES_MULTI_STREAM_SOURCE_MODULE_HPP

#include "core/GpuMemoryPool.hpp"
#include "payload/GpuPayload.hpp"
#include "pipeline/framework/GpuModuleBase.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Return status for MultiStreamSourceModule dynamic route control operations.
enum class RouteOpStatus {
    kOk = 0,
    kInvalidArg,
    kAlreadyExists,
    kNotFound,
    kRouteBusy,
    kShuttingDown,
    kFailure,
};

/// Explicit per-route hotplug lifecycle state machine (v0.2.0).
enum class RouteLifecycleState {
    kStarting = 0,
    kActive,
    kRetiring,
    kClosed,
};

/// Per-route configuration passed to AddRoute() / ReloadRoute().
struct StreamRouteConfig {
    std::string uri;
    int outputWidth = 0;
    int outputHeight = 0;
    /// For live network URIs (`rtsp://`, `rtmp://`, `srt://`, etc.), NexStream
    /// enforces `liveDropOldFrames = true` so cross-thread `VideoReader::Close()`
    /// safely unblocks `ReadFrame()`. For local files, setting `false` enables
    /// lossless synchronous decoding (no 2-frame drop-oldest queue), `Seek(0)`
    /// looping, and optional PTS wall-clock pacing.
    bool liveDropOldFrames = true;
    bool loopFile = true;
    /// When true in offline file mode (`!liveDropOldFrames`), paces frame delivery
    /// to wall-clock time based on frame PTS so local files play smoothly at native
    /// FPS rather than decoding as fast as possible. Ignored when `liveDropOldFrames`
    /// is true.
    bool paceByPts = true;
    int skipInterval = 1;
    std::size_t maxInFlightFrames = 4;
    /// 0 means use MultiStreamSourceModule's configured perRouteStagingCapacity (default 4).
    std::size_t perRouteStagingCapacity = 0;
    /// -1 means inherit MultiStreamSourceModule's deviceId.
    int deviceId = -1;
};

/// Status returned by IStreamReader::ReadFrame().
enum class StreamReadStatus {
    kOk = 0,
    kTimeout,
    kRetryableError,
    kEndOfStream,
    kFatalError,
    kInterrupted,
};

/// Result of a single IStreamReader::ReadFrame() call.
struct StreamReadResult {
    StreamReadStatus status = StreamReadStatus::kTimeout;
    GpuFrame frame;
    std::string errorMessage;
};

/// Abstract stream reader backend consumed by MultiStreamSourceModule.
///
/// Contracts:
/// - Live network NexStream backend MUST enable `liveDropOldFrames = true` so
///   `InterruptReader()` safely unblocks a blocked `ReadFrame()`.
/// - File / offline / Mock backends MUST use bounded blocking (<= timeoutMs,
///   recommended <= 20 ms) and check stop/interrupt state periodically; in
///   synchronous offline mode `InterruptReader()` must NOT call non-thread-safe
///   `Close()` concurrently with `ReadFrame()`.
/// - `InterruptReader()` MUST be thread-safe with `Open()` and `ReadFrame()`.
class IStreamReader {
public:
    virtual ~IStreamReader() = default;

    virtual bool Open(const StreamRouteConfig& cfg) = 0;
    virtual StreamReadResult ReadFrame(int timeoutMs) = 0;
    /// Optional fast seek to stream start for `loopFile = true` playback.
    /// Called exclusively on the reader thread (never concurrently with ReadFrame/Close).
    /// Returns true on success; default returns false so caller falls back to reopening.
    virtual bool SeekToStart() { return false; }
    virtual void InterruptReader() = 0;
    virtual void Close() = 0;
};

/// Factory callback creating an IStreamReader instance for a route.
using StreamReaderFactory =
    std::function<std::unique_ptr<IStreamReader>(std::uint32_t routeId, const StreamRouteConfig& cfg)>;

/// Configuration for MockStreamReader (deterministic testing & stress harness).
struct MockStreamReaderConfig {
    int width = 64;
    int height = 48;
    std::uint8_t fillByte = 0x40;
    int frameIntervalMs = 5;
    /// PTS increment (microseconds) per emitted frame (default 33333 us = 30 fps).
    int framePtsStepUs = 33333;
    /// 0 = produce frames indefinitely until interrupted.
    std::uint64_t maxFrames = 0;
    /// When true, SeekToStart() resets frame index to 0 and returns true.
    bool supportSeek = false;
    /// Optional shared atomic counter tracking successful SeekToStart() calls.
    std::shared_ptr<std::atomic<std::uint64_t>> seekCount;
    /// If > 0, returns StreamReadStatus::kRetryableError after emitting this many frames
    /// (for deterministic disconnect/reconnect testing).
    std::uint64_t retryableErrorAfterFrames = 0;
    /// Simulates remote open failure (async runtime fault; route stays Active retrying).
    bool failOpen = false;
    /// Simulates an uncooperative reader that blocks in ReadFrame() until InterruptReader().
    bool blockReadUntilInterrupt = false;
    /// Optional delay (ms) after InterruptReader() before ReadFrame() returns kInterrupted.
    int interruptDelayMs = 0;
    /// Optional delay (ms) inside Open().
    int openDelayMs = 0;
    /// Device ID & memory type for generated GpuFrames.
    int deviceId = 0;
    MemoryType memoryType = MemoryType::kDevice;
    /// Optional shared GPU memory pool for mock frame backing buffers.
    std::shared_ptr<GpuMemoryPool> bufferPool;
    /// Optional shared atomic counter incremented when a FrameRef is created and
    /// decremented when its backing GpuBuffer is destroyed (for exact FrameRef = 0 checks).
    std::shared_ptr<std::atomic<std::int64_t>> liveFrameRefs;
    /// Optional shared atomic counter tracking how many frames this reader produced.
    std::shared_ptr<std::atomic<std::uint64_t>> producedFrames;
    /// Optional callback invoked when Open() is called (for fault-injection tests).
    std::function<void(std::uint32_t)> onOpen;
    /// Optional callback invoked when InterruptReader() is called.
    std::function<void()> onInterrupt;
};

/// Deterministic in-memory/GPU mock stream reader for unit tests and 64-route soak tests.
class MockStreamReader : public IStreamReader {
public:
    explicit MockStreamReader(std::uint32_t routeId, MockStreamReaderConfig cfg = MockStreamReaderConfig());
    ~MockStreamReader() override;

    bool Open(const StreamRouteConfig& cfg) override;
    StreamReadResult ReadFrame(int timeoutMs) override;
    bool SeekToStart() override;
    void InterruptReader() override;
    void Close() override;

    bool WasInterrupted() const { return m_interrupted.load(std::memory_order_acquire); }
    bool IsClosed() const { return m_closed.load(std::memory_order_acquire); }

private:
    std::uint32_t m_routeId = 0;
    MockStreamReaderConfig m_cfg;
    std::atomic<bool> m_interrupted{false};
    std::atomic<bool> m_closed{false};
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_opened = false;
    std::uint64_t m_nextFrameIndex = 0;
    std::shared_ptr<GpuStream> m_stream;
};

/// Formal multi-stream dynamic hotplug source module (ADR-002 / v0.2.0).
///
/// Key architecture invariants:
/// - Never resets its monotonic `m_nextRouteEpoch{1}` across the object lifetime.
/// - Enforces global `QueueFullPolicy::kBlock` via dual fail-fast validation:
///   once in `OnGpuInit()` and again on the first `ProcessGpu()` (exception-safe atomic once guard).
/// - Per-route state machine: `Starting -> Active -> Retiring -> Closed`.
/// - Splits internal queues into bounded per-route staging data queues + unbounded
///   control queue (`GpuRouteControlSignal`), prioritizing control dispatch to
///   guarantee single-route causal order:
///     `kRouteAdded(E) < frames of E < kRouteRemoved(E) < kRouteAdded(E')`.
/// - Strictly releases `m_dispatchMutex` BEFORE invoking potentially blocking `Broadcast()`.
/// - `OnGpuDeInit()` sets `m_deinitializing = true`, releases lock to wait for
///   `m_activeApiCalls == 0`, then interrupts & joins all active readers and the
///   managed background async reaper thread.
class MultiStreamSourceModule : public GpuModuleBase {
public:
    explicit MultiStreamSourceModule(std::string name, int defaultDeviceId = 0);
    ~MultiStreamSourceModule() override;

    ErrorCode Configure(const Config& config) override;
    static ModuleSchema GetSchema();

    /// Installs a custom stream reader factory (e.g., MockStreamReader for tests).
    /// When unset and `NF_GPU_HAS_NEXSTREAM == 1`, defaults to NexStream live reader
    /// (with `liveDropOldFrames = true` enforced).
    void SetReaderFactory(StreamReaderFactory factory);

    /// Dynamically adds a route with a fresh monotonic `routeEpoch >= 1`.
    /// Optionally outputs the assigned epoch via @p outRouteEpoch.
    RouteOpStatus AddRoute(std::uint32_t routeId, const StreamRouteConfig& cfg, std::uint64_t* outRouteEpoch = nullptr);

    /// Dynamically removes an active route, atomically closing its enqueue gate,
    /// purging unsent frames, and enqueueing `kRouteRemoved`.
    /// `timeoutMs` bounds waiting for the source reader thread to exit (not full
    /// downstream pipeline drain); on timeout the reader is interrupted and handed
    /// off to the managed background reaper thread.
    RouteOpStatus RemoveRoute(std::uint32_t routeId, int timeoutMs = 1000);

    /// Non-atomic reload: validates `newCfg` first (never damages old route on
    /// invalid config), removes old route, waits within total `timeoutMs` budget
    /// for slot to reach `Closed` (returning `kRouteBusy` on budget expiry), then
    /// adds `newCfg` with a new monotonic `routeEpoch`.
    RouteOpStatus ReloadRoute(std::uint32_t routeId,
                              const StreamRouteConfig& newCfg,
                              int timeoutMs = 1000,
                              std::uint64_t* outRouteEpoch = nullptr);

    /// Thread-safe inspection helpers.
    RouteLifecycleState GetRouteState(std::uint32_t routeId) const;
    std::size_t GetActiveRouteCount() const;
    std::uint64_t PeekNextRouteEpoch() const { return m_nextRouteEpoch.load(std::memory_order_acquire); }
    std::size_t GetPerRouteStagingCapacity() const { return m_perRouteStagingCapacity; }
    static bool HasNexStreamBackend();

protected:
    ErrorCode OnGpuInit() override;
    ErrorCode OnGpuDeInit() override;
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override;

private:
    struct RouteSlot {
        std::uint32_t routeId = 0;
        RouteLifecycleState state = RouteLifecycleState::kStarting;
        std::uint64_t startingToken = 0;
        std::uint64_t routeEpoch = 0;
        StreamRouteConfig config;
        std::size_t stagingCapacity = 4;

        mutable std::mutex readerMutex;
        std::shared_ptr<IStreamReader> reader;
        std::thread readerThread;

        std::mutex gateMutex;
        std::condition_variable gateCv;
        bool startGateReleased = false;
        bool startGateAborted = false;

        std::atomic<bool> stopRequested{false};
        std::mutex exitMutex;
        std::condition_variable exitCv;
        bool readerExited = false;

        std::deque<GpuFrame> dataQueue;
    };

    struct ApiCallGuard {
        MultiStreamSourceModule* self = nullptr;
        ApiCallGuard() = default;
        explicit ApiCallGuard(MultiStreamSourceModule* s) : self(s) {}
        ApiCallGuard(const ApiCallGuard&) = delete;
        ApiCallGuard& operator=(const ApiCallGuard&) = delete;
        ~ApiCallGuard();
    };

    static bool ValidateRouteConfig(const StreamRouteConfig& cfg);
    void VerifyBlockPolicyOrThrow() const;
    bool AcquireApiCallSlotLocked(ApiCallGuard& guard);
    std::unique_ptr<IStreamReader> CreateReaderInstance(std::uint32_t routeId, const StreamRouteConfig& cfg);
    static std::shared_ptr<IStreamReader> GetSlotReader(const std::shared_ptr<RouteSlot>& slot);
    static bool
    InstallSlotReaderIfNotStopped(const std::shared_ptr<RouteSlot>& slot, std::shared_ptr<IStreamReader> reader);
    static void InterruptSlotReader(const std::shared_ptr<RouteSlot>& slot);
    static void CloseSlotReader(const std::shared_ptr<RouteSlot>& slot);

    RouteOpStatus AddRouteInternal(std::uint32_t routeId, const StreamRouteConfig& cfg, std::uint64_t* outRouteEpoch);
    RouteOpStatus RemoveRouteInternal(std::uint32_t routeId, int timeoutMs);

    void ReaderThreadMain(const std::shared_ptr<RouteSlot>& slot);
    bool HasAnyQueuedDataLocked() const;
    void RemoveFromRouteOrderLocked(std::uint32_t routeId);
    void EnsureReaperStarted();
    void EnqueueForAsyncReap(const std::shared_ptr<RouteSlot>& slot);
    void ReaperThreadMain();
    void ShutdownAllRoutesAndReaper();

    std::size_t m_perRouteStagingCapacity = 4;
    int m_dispatchWaitMs = 5;

    mutable std::mutex m_factoryMutex;
    StreamReaderFactory m_readerFactory;

    // Never reset over the lifetime of this module instance.
    std::atomic<std::uint64_t> m_nextRouteEpoch{1};

    // Protects route table state transitions, API call counter, control queue,
    // and per-route staging data queues. NEVER held across Broadcast().
    mutable std::mutex m_dispatchMutex;
    std::condition_variable m_dispatchCv;
    std::condition_variable m_stateCv;
    std::condition_variable m_apiDoneCv;

    bool m_deinitializing = false;
    std::atomic<bool> m_deinitFlag{false};
    std::size_t m_activeApiCalls = 0;
    std::uint64_t m_nextStartingToken = 1;
    std::uint64_t m_nextControlSeq = 0;

    std::unordered_map<std::uint32_t, std::shared_ptr<RouteSlot>> m_routes;
    std::vector<std::uint32_t> m_routeOrder;
    std::size_t m_roundRobinCursor = 0;
    std::deque<GpuRouteControlSignal> m_controlQueue;

    // Managed background async reaper for timed-out Retiring readers.
    std::mutex m_reaperMutex;
    std::condition_variable m_reaperCv;
    std::deque<std::shared_ptr<RouteSlot>> m_reapQueue;
    std::thread m_reaperThread;
    bool m_reaperRunning = false;
    bool m_reaperStop = false;

    std::atomic<bool> m_firstProcessPolicyVerified{false};

    std::string m_metricFramesDispatchedTotal;
    std::string m_metricControlDispatchedTotal;
    std::string m_metricStagingDroppedTotal;
    std::string m_metricAsyncReapedTotal;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_MODULES_MULTI_STREAM_SOURCE_MODULE_HPP

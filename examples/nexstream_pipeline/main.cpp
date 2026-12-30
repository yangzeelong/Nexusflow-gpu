#include <nexusflow_gpu/GpuExtension.hpp>

#include "FrameSlot.hpp"
#include "SdlDisplayWindow.hpp"
#include "pipeline/framework/GpuModuleBase.hpp"
#include "pipeline/infer/GpuInferModule.hpp"
#include "pipeline/sink/GpuStructuredOutputModule.hpp"
#include "pipeline/sink/GpuTilingOsdModule.hpp"
#include "pipeline/source/MultiStreamSourceModule.hpp"
#include "pipeline/tracker/ByteTrackModule.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/QueueFullPolicy.hpp>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace nexusflow;
using namespace nexusflow::gpu;
using namespace nexusflow::gpu::demo;

namespace {

const int kMaxRoutes = 64;
const int kMaxEngineBatch = 16;
const int kMaxPageSize = 16;
const int kMaxCanvasWidth = 1920;
const int kMaxCanvasHeight = 1080;
const int kMaxTileWidth = 960;
const int kMaxTileHeight = 540;

enum class OutputMode {
    kOsd = 0,
    kRaw,
    kBoth,
};

const char* OutputModeName(OutputMode mode) {
    switch (mode) {
        case OutputMode::kOsd:
            return "osd";
        case OutputMode::kRaw:
            return "raw";
        case OutputMode::kBoth:
            return "both";
    }
    return "osd";
}

struct GridLayout {
    int cols = 1;
    int rows = 1;
};

GridLayout ComputeGrid(int routes) {
    GridLayout layout;
    layout.cols = 1;
    while (layout.cols * layout.cols < routes) {
        ++layout.cols;
    }
    layout.rows = (routes + layout.cols - 1) / layout.cols;
    return layout;
}

/// Lightweight SDL window bridge sink for windowed mode: consumes composited
/// `GpuFrame` emitted by `GpuTilingOsdModule`, DMAs directly into recycled
/// pinned-host memory (zero per-frame heap allocation and zero CPU memcpy when
/// canvas pitch already matches 4-byte DIB alignment), and publishes to `FrameSlot`.
class GpuFrameToSlotSink : public GpuModuleBase {
public:
    GpuFrameToSlotSink(std::string name, std::shared_ptr<FrameSlot> slot)
        : GpuModuleBase(std::move(name)), m_slot(std::move(slot)) {}

protected:
    ErrorCode OnGpuDeInit() override {
        m_scratchPinned.reset();
        return ErrorCode::SUCCESS;
    }

    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        if (!m_slot) {
            return;
        }
        const auto* frame = inputMessage.BorrowPtr<GpuFrame>();
        if (!frame || !frame->IsValid() || frame->width <= 0 || frame->height <= 0) {
            return;
        }
        RequireInputReady(frame->readyEvent);
        const std::size_t rowBytes = static_cast<std::size_t>(frame->width) * 3u;
        const std::size_t dibPitch = (rowBytes + 3u) & ~static_cast<std::size_t>(3u);
        const std::size_t srcPitch = frame->pitch > 0 ? static_cast<std::size_t>(frame->pitch) : rowBytes;
        if (srcPitch < rowBytes) {
            return;
        }
        const std::size_t totalBytes = srcPitch * static_cast<std::size_t>(frame->height);
        const std::size_t dibBytes = dibPitch * static_cast<std::size_t>(frame->height);
        if (frame->buffer->SizeBytes() < totalBytes) {
            return;
        }

        DisplayFrame disp;
        m_slot->AcquireRecycled(disp);
        disp.width = frame->width;
        disp.height = frame->height;
        disp.frameId = frame->frameId;

        if (srcPitch == dibPitch) {
            if (!disp.pinnedBuffer || !disp.pinnedBuffer->IsValid() || disp.pinnedBuffer->SizeBytes() < totalBytes) {
                disp.pinnedBuffer = GpuBuffer::Allocate(totalBytes, GetDeviceId(), MemoryType::kPinnedHost);
                if (!disp.pinnedBuffer || !disp.pinnedBuffer->IsValid()) {
                    return;
                }
            }
            if (!frame->buffer->CopyToHost(disp.pinnedBuffer->Data(), totalBytes, &stream) || !stream.Synchronize()) {
                return;
            }
            disp.validBytes = totalBytes;
            disp.rgb.clear();
            m_slot->Publish(std::move(disp));
            return;
        }

        // Fallback path when source pitch differs from 4-byte aligned DIB pitch.
        if (!m_scratchPinned || !m_scratchPinned->IsValid() || m_scratchPinned->SizeBytes() < totalBytes) {
            m_scratchPinned = GpuBuffer::Allocate(totalBytes, GetDeviceId(), MemoryType::kPinnedHost);
            if (!m_scratchPinned || !m_scratchPinned->IsValid()) {
                return;
            }
        }
        if (!frame->buffer->CopyToHost(m_scratchPinned->Data(), totalBytes, &stream) || !stream.Synchronize()) {
            return;
        }
        disp.pinnedBuffer.reset();
        disp.validBytes = 0;
        disp.rgb.resize(dibBytes);
        const auto* srcBase = static_cast<const std::uint8_t*>(m_scratchPinned->Data());
        for (int y = 0; y < frame->height; ++y) {
            std::uint8_t* dstRow = disp.rgb.data() + static_cast<std::size_t>(y) * dibPitch;
            std::memcpy(dstRow, srcBase + static_cast<std::size_t>(y) * srcPitch, rowBytes);
            if (dibPitch > rowBytes) {
                std::memset(dstRow + rowBytes, 0, dibPitch - rowBytes);
            }
        }
        m_slot->Publish(std::move(disp));
    }

private:
    std::shared_ptr<FrameSlot> m_slot;
    std::shared_ptr<GpuBuffer> m_scratchPinned;
};

/// Process-local binding context allowing standard `Pipeline::CreateFromYaml()`
/// graphs to wire `SdlWindowSink` to the UI thread and expose interactive
/// `GpuTilingOsdModule` / `GpuStructuredOutputModule` handles.
struct DemoGraphContext {
    std::mutex mutex;
    std::shared_ptr<FrameSlot> displaySlot;
    bool headless = false;
    bool hasWindowSink = false;
    MultiStreamSourceModule* source = nullptr;
    GpuTilingOsdModule* tilingOsd = nullptr;
    GpuStructuredOutputModule* structuredModule = nullptr;

    void Reset(bool headlessMode) {
        std::lock_guard<std::mutex> lock(mutex);
        displaySlot = std::make_shared<FrameSlot>();
        headless = headlessMode;
        hasWindowSink = false;
        source = nullptr;
        tilingOsd = nullptr;
        structuredModule = nullptr;
    }
};

DemoGraphContext& GetDemoGraphContext() {
    static DemoGraphContext ctx;
    return ctx;
}

class SdlWindowSink final : public GpuFrameToSlotSink {
public:
    explicit SdlWindowSink(std::string name) : GpuFrameToSlotSink(std::move(name), AcquireSlot()) {}

private:
    static std::shared_ptr<FrameSlot> AcquireSlot() {
        auto& gctx = GetDemoGraphContext();
        std::lock_guard<std::mutex> lock(gctx.mutex);
        gctx.hasWindowSink = true;
        return gctx.headless ? std::shared_ptr<FrameSlot>() : gctx.displaySlot;
    }
};

class CapturedMultiStreamSource final : public MultiStreamSourceModule {
public:
    explicit CapturedMultiStreamSource(std::string name) : MultiStreamSourceModule(std::move(name)) {
        auto& gctx = GetDemoGraphContext();
        std::lock_guard<std::mutex> lock(gctx.mutex);
        if (gctx.source == nullptr) {
            gctx.source = this;
        }
    }
    ~CapturedMultiStreamSource() override {
        auto& gctx = GetDemoGraphContext();
        std::lock_guard<std::mutex> lock(gctx.mutex);
        if (gctx.source == this) {
            gctx.source = nullptr;
        }
    }
};

class CapturedTilingOsd final : public GpuTilingOsdModule {
public:
    explicit CapturedTilingOsd(std::string name) : GpuTilingOsdModule(std::move(name)) {
        auto& gctx = GetDemoGraphContext();
        std::lock_guard<std::mutex> lock(gctx.mutex);
        if (gctx.tilingOsd == nullptr) {
            gctx.tilingOsd = this;
        }
    }
    ~CapturedTilingOsd() override {
        auto& gctx = GetDemoGraphContext();
        std::lock_guard<std::mutex> lock(gctx.mutex);
        if (gctx.tilingOsd == this) {
            gctx.tilingOsd = nullptr;
        }
    }
};

class CapturedStructuredOutput final : public GpuStructuredOutputModule {
public:
    explicit CapturedStructuredOutput(std::string name) : GpuStructuredOutputModule(std::move(name)) {
        auto& gctx = GetDemoGraphContext();
        std::lock_guard<std::mutex> lock(gctx.mutex);
        if (gctx.structuredModule == nullptr) {
            gctx.structuredModule = this;
        }
    }
    ~CapturedStructuredOutput() override {
        auto& gctx = GetDemoGraphContext();
        std::lock_guard<std::mutex> lock(gctx.mutex);
        if (gctx.structuredModule == this) {
            gctx.structuredModule = nullptr;
        }
    }
};

void RegisterDemoGraphModules() {
    auto& factory = nexusflow::ModuleFactory::GetInstance();
    factory.Register<SdlWindowSink>("SdlWindowSink");
    factory.Register<CapturedMultiStreamSource>("MultiStreamSourceModule");
    factory.Register<CapturedTilingOsd>("GpuTilingOsdModule");
    factory.Register<CapturedStructuredOutput>("GpuStructuredOutputModule");
}

struct PipelineHandles {
    std::shared_ptr<MultiStreamSourceModule> source;
    std::shared_ptr<GpuInferModule> infer;
    std::shared_ptr<ByteTrackModule> tracker;
    std::shared_ptr<FrameSlot> displaySlot;
    std::shared_ptr<GpuTilingOsdModule> tilingOsd;
    std::shared_ptr<GpuStructuredOutputModule> structuredModule;
    int gridCols = 1;
    int gridRows = 1;
    int tileWidth = 640;
    int tileHeight = 360;
    int pageSize = 1;
};

struct PipelineRuntimeView {
    MultiStreamSourceModule* source = nullptr;
    GpuTilingOsdModule* tilingOsd = nullptr;
    GpuStructuredOutputModule* structuredModule = nullptr;
    std::shared_ptr<FrameSlot> displaySlot;
    int gridCols = 1;
    int gridRows = 1;
    int tileWidth = 640;
    int tileHeight = 360;
    int pageSize = 1;
    bool graphYamlMode = false;
};

volatile std::sig_atomic_t g_stopRequested = 0;

void SignalHandler(int /*sig*/) {
    g_stopRequested = 1;
}

bool ParseStrictInt(const char* text, int& out) {
    if (text == nullptr || *text == '\0') {
        return false;
    }
    errno = 0;
    char* endPtr = nullptr;
    const long parsed = std::strtol(text, &endPtr, 10);
    if (errno == ERANGE || endPtr == text || *endPtr != '\0') {
        return false;
    }
    if (parsed < static_cast<long>(std::numeric_limits<int>::min()) ||
        parsed > static_cast<long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

void ComputeTileSize(int routes, int width, int height, int& tileWidth, int& tileHeight) {
    tileWidth = width;
    tileHeight = height;
    if (routes <= 1) {
        return;
    }
    const GridLayout grid = ComputeGrid(routes);
    double scale = 1.0;
    scale = std::min(scale, static_cast<double>(kMaxTileWidth) / width);
    scale = std::min(scale, static_cast<double>(kMaxTileHeight) / height);
    scale = std::min(scale, static_cast<double>(kMaxCanvasWidth) / (static_cast<double>(grid.cols) * width));
    scale = std::min(scale, static_cast<double>(kMaxCanvasHeight) / (static_cast<double>(grid.rows) * height));

    const int rawW = std::max(4, static_cast<int>(width * scale));
    const int rawH = std::max(2, static_cast<int>(height * scale));
    tileWidth = std::max(4, (rawW / 4) * 4);
    tileHeight = std::max(2, (rawH / 2) * 2);
}

void ComputeMultiRouteSourceSize(int srcWidth, int srcHeight, int& outWidth, int& outHeight) {
    constexpr int kMaxSide = 640;
    const int maxDim = std::max(srcWidth, srcHeight);
    double scale = 1.0;
    if (maxDim > kMaxSide) {
        scale = static_cast<double>(kMaxSide) / static_cast<double>(maxDim);
    }
    auto toPositiveEven = [](int value) {
        const int even = (value / 2) * 2;
        return even >= 2 ? even : 2;
    };
    outWidth = toPositiveEven(static_cast<int>(std::lround(srcWidth * scale)));
    outHeight = toPositiveEven(static_cast<int>(std::lround(srcHeight * scale)));
}

void PrintUsage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "Options:\n"
        "  --config <graph.yaml>          Build & run a standard NexusFlow `graph:` YAML pipeline\n"
        "                                 (supports --headless and --duration overrides)\n"
        "  --uri <path_or_url>            Video file or RTSP/RTMP URI (repeatable; CLI mode)\n"
        "  --engine <path>                TensorRT detection engine path\n"
        "  --pose                         Run pose estimation topology (yolov8_pose)\n"
        "  --pose-engine <path>           TensorRT pose engine path\n"
        "  --width <px>                   Source/display reference width (must be > 0)\n"
        "  --height <px>                  Source/display reference height (must be > 0)\n"
        "  --routes <N>                   Number of routes in [1, %d] (default 1)\n"
        "  --max-batch <N>                Max inference batch size in [1, %d] (default %d)\n"
        "  --num-contexts <N>             TensorRT execution contexts in [1, 4] (default 1)\n"
        "  --skip-interval <N>            NexStream reader skipInterval >= 1 (1=no skip, 2=skip 1, default 1)\n"
        "  --page-size <N>                Max visible grid cells per page in [1, %d] (default %d)\n"
        "  --stagger-ms <ms>              Delay adding route i by ms between routes (default 0)\n"
        "  --output-mode <osd|raw|both>   Output topology: osd (GPU OSD + display),\n"
        "                                 raw (GpuStructuredOutputModule lossless frame+meta),\n"
        "                                 both (dual zero-copy broadcast) (default osd)\n"
        "  --meta-jsonl <path>            Write per-frame structured metadata as JSONL (raw/both)\n"
        "  --meta-udp <host:port>         Stream per-frame JSON metadata via UDP (raw/both)\n"
        "  --headless                     Run without creating an SDL3 window (log FPS to console)\n"
        "  --duration <seconds>           Stop gracefully after N seconds and print summary (> 0)\n"
        "  --help, -h                     Show this help message and exit\n",
        argv0 ? argv0 : "nexusflow_gpu_nexstream_demo",
        kMaxRoutes,
        kMaxEngineBatch,
        kMaxEngineBatch,
        kMaxPageSize,
        kMaxPageSize);
}

bool EndsWith(const std::string& text, const char* suffix) {
    const std::size_t suffixLen = std::strlen(suffix);
    return text.size() >= suffixLen && text.compare(text.size() - suffixLen, suffixLen, suffix) == 0;
}

std::uint64_t QueryMetricCounter(const std::shared_ptr<PipelineContext>& ctx, const std::string& name) {
    if (!ctx) {
        return 0u;
    }
    CounterSnapshot snap;
    return ctx->GetMetrics().GetCounter(name, snap) ? snap.total : 0u;
}

std::uint64_t QueryAggregateProcessedFrames(const std::shared_ptr<PipelineContext>& ctx,
                                            const PipelineRuntimeView& view,
                                            std::string& pinnedCounterName) {
    // Pin to a single monotonic counter per topology so per-second deltas never
    // switch between upstream/downstream counters during startup warmup.
    if (view.structuredModule) {
        return view.structuredModule->GetTotalEmittedFrames();
    }
    if (!ctx) {
        return 0u;
    }
    if (pinnedCounterName.empty()) {
        if (!view.graphYamlMode) {
            pinnedCounterName = "Tracker.trackedFramesTotal";
        } else {
            const auto all = ctx->GetMetrics().GetAllCounters();
            const char* kSuffixes[] = {".trackedFramesTotal", ".framesOutTotal", ".framesDispatchedTotal"};
            for (std::size_t s = 0; s < sizeof(kSuffixes) / sizeof(kSuffixes[0]) && pinnedCounterName.empty(); ++s) {
                for (const auto& c : all) {
                    if (EndsWith(c.name, kSuffixes[s])) {
                        pinnedCounterName = c.name;
                        break;
                    }
                }
            }
        }
    }
    return pinnedCounterName.empty() ? 0u : QueryMetricCounter(ctx, pinnedCounterName);
}

void PrintRunSummary(const std::shared_ptr<PipelineContext>& ctx,
                     const PipelineRuntimeView& view,
                     const char* modeLabel,
                     int routes,
                     double elapsedSec,
                     std::string& pinnedCounterName) {
    std::size_t routeCount = static_cast<std::size_t>(routes);
    const std::uint64_t canvasFrames = view.tilingOsd ? view.tilingOsd->GetTotalRenderedFrames() : 0u;
    const std::uint64_t totalFrames = QueryAggregateProcessedFrames(ctx, view, pinnedCounterName);
    std::uint64_t minRouteFrames = 0;
    std::uint64_t maxRouteFrames = 0;

    if (view.structuredModule) {
        const std::vector<std::uint64_t> counts = view.structuredModule->GetRouteFrameCounts();
        if (!counts.empty()) {
            routeCount = counts.size();
            minRouteFrames = std::numeric_limits<std::uint64_t>::max();
            for (std::uint64_t c : counts) {
                minRouteFrames = std::min(minRouteFrames, c);
                maxRouteFrames = std::max(maxRouteFrames, c);
            }
        }
    } else if (routes > 0) {
        const std::uint64_t avgPerRoute = totalFrames / static_cast<std::uint64_t>(routes);
        minRouteFrames = avgPerRoute;
        maxRouteFrames = avgPerRoute;
    }

    const double avgCanvasFps = elapsedSec > 0.0 ? static_cast<double>(canvasFrames) / elapsedSec : 0.0;
    const double avgAggregateFps = elapsedSec > 0.0 ? static_cast<double>(totalFrames) / elapsedSec : 0.0;
    const double avgPerRouteFps = routeCount > 0 ? avgAggregateFps / static_cast<double>(routeCount) : 0.0;
    LOG_INFO(
        "Summary: mode={} elapsed={:.2f}s routes={} canvasFrames={} avgCanvasFps={:.2f} "
        "totalFrames={} avgAggregateFps={:.2f} avgPerRouteFps={:.2f} routeFramesMin={} routeFramesMax={}",
        modeLabel,
        elapsedSec,
        routeCount,
        canvasFrames,
        avgCanvasFps,
        totalFrames,
        avgAggregateFps,
        avgPerRouteFps,
        minRouteFrames,
        maxRouteFrames);

    if (view.structuredModule && view.tilingOsd) {
        LOG_INFO("Summary (GpuStructuredOutputModule): emittedFrames={}",
                 view.structuredModule->GetTotalEmittedFrames());
    }

    if (!ctx) {
        std::fflush(stdout);
        return;
    }
    const Metrics& metrics = ctx->GetMetrics();
    const auto counters = metrics.GetAllCounters();
    for (const auto& counter : counters) {
        if (view.graphYamlMode || counter.name.find("Display.") == 0 ||
            counter.name.find("DisplayWindowBridge.") == 0 || counter.name.find("StructuredOutput.") == 0 ||
            counter.name.find("Infer.") == 0 || counter.name.find("Tracker.") == 0 ||
            counter.name.find("Source.") == 0) {
            LOG_INFO("Metric counter {} = {}", counter.name, counter.total);
        }
    }
    const auto summaries = metrics.GetAllSummaries();
    for (const auto& summary : summaries) {
        if (view.graphYamlMode || summary.name.find("Display.") == 0 ||
            summary.name.find("DisplayWindowBridge.") == 0 || summary.name.find("StructuredOutput.") == 0 ||
            summary.name.find("Infer.") == 0 || summary.name.find("Tracker.") == 0) {
            const char* unit = EndsWith(summary.name, "Ms") ? "ms" : "";
            LOG_INFO("Metric summary {} items={} avg={:.3f}{} p95={:.3f}{} p99={:.3f}{} max={:.3f}{}",
                     summary.name,
                     summary.itemsTotal,
                     summary.average,
                     unit,
                     summary.p95,
                     unit,
                     summary.p99,
                     unit,
                     summary.max,
                     unit);
        }
    }
    std::fflush(stdout);
}

std::unique_ptr<Pipeline> BuildUnifiedPipeline(int routes,
                                               int maxBatch,
                                               int numContexts,
                                               int pageSize,
                                               const std::string& enginePath,
                                               bool poseMode,
                                               int tileWidth,
                                               int tileHeight,
                                               OutputMode outputMode,
                                               bool needWindow,
                                               const std::string& metaJsonlPath,
                                               const std::string& metaUdpEndpoint,
                                               PipelineHandles& handles) {
    const int effectiveBatch = std::min(routes, maxBatch);
    const int visibleCells = std::min(routes, pageSize);
    const GridLayout grid = ComputeGrid(visibleCells);

    auto source = std::make_shared<MultiStreamSourceModule>("Source");
    Config srcCfg;
    srcCfg.Add("perRouteStagingCapacity", (routes > 16) ? 4 : 8);
    srcCfg.Add("dispatchWaitMs", 5);
    if (source->Configure(srcCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Source (MultiStreamSourceModule)");
        return nullptr;
    }

    auto infer = std::make_shared<GpuInferModule>("Infer");
    Config inferCfg;
    inferCfg.Add("backend", std::string("tensorrt"));
    inferCfg.Add("modelPath", enginePath);
    inferCfg.Add("deviceId", 0);
    inferCfg.Add("maxBatchSize", effectiveBatch);
    inferCfg.Add("numContexts", numContexts);
    inferCfg.Add("overflowPolicy", std::string("dropOldest"));
    inferCfg.Add("maxBatchWaitMs", routes > 1 ? 20 : 5);
    inferCfg.Add("cropFromObjects", false);
    inferCfg.Add("preprocessor", std::string("resize_norm"));
    inferCfg.Add("preprocess.targetWidth", 640);
    inferCfg.Add("preprocess.targetHeight", 640);
    inferCfg.Add("preprocess.swapRB", false);
    inferCfg.Add("preprocess.scale", 0.0039215686f);
    inferCfg.Add("preprocess.outputName", std::string("images"));
    if (poseMode) {
        inferCfg.Add("postprocessor", std::string("yolov8_pose"));
    } else {
        inferCfg.Add("postprocessor", std::string("yolov8_det"));
        inferCfg.Add("postprocess.nmsBackend", std::string("gpu"));
    }
    inferCfg.Add("postprocess.scoreThreshold", 0.25f);
    inferCfg.Add("postprocess.nmsIouThreshold", 0.45f);
    inferCfg.Add("postprocess.maxDetections", 100);
    if (infer->Configure(inferCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Infer (GpuInferModule)");
        return nullptr;
    }

    auto tracker = std::make_shared<ByteTrackModule>("Tracker");
    Config trackerCfg;
    if (tracker->Configure(trackerCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Tracker (ByteTrackModule)");
        return nullptr;
    }

    PipelineBuilder builder;
    builder.AddModules(source, infer, tracker).Connect(source, infer).Connect(infer, tracker);

    if (outputMode == OutputMode::kOsd || outputMode == OutputMode::kBoth) {
        auto tiler = std::make_shared<GpuTilingOsdModule>("Display");
        Config displayCfg;
        displayCfg.Add("routeCount", 0);  // dynamic route table aligned with MultiStreamSourceModule
        displayCfg.Add("gridCols", grid.cols);
        displayCfg.Add("gridRows", grid.rows);
        displayCfg.Add("pageSize", visibleCells);
        displayCfg.Add("tileWidth", tileWidth);
        displayCfg.Add("tileHeight", tileHeight);
        if (tiler->Configure(displayCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure Display (GpuTilingOsdModule)");
            return nullptr;
        }
        builder.AddModule(tiler).Connect(tracker, tiler);
        handles.tilingOsd = tiler;
        handles.gridCols = grid.cols;
        handles.gridRows = grid.rows;
        handles.tileWidth = tileWidth;
        handles.tileHeight = tileHeight;
        handles.pageSize = visibleCells;
        if (needWindow) {
            auto compositeSlot = std::make_shared<FrameSlot>();
            auto slotSink = std::make_shared<GpuFrameToSlotSink>("DisplayWindowBridge", compositeSlot);
            builder.AddModule(slotSink).Connect(tiler, slotSink);
            handles.displaySlot = compositeSlot;
        }
    }

    if (outputMode == OutputMode::kRaw || outputMode == OutputMode::kBoth) {
        auto structured = std::make_shared<GpuStructuredOutputModule>("StructuredOutput");
        Config structCfg;
        structCfg.Add("routeCount", 0);
        if (!metaJsonlPath.empty()) {
            structCfg.Add("metaJsonlPath", metaJsonlPath);
        }
        if (!metaUdpEndpoint.empty()) {
            structCfg.Add("metaUdpEndpoint", metaUdpEndpoint);
        }
        if (structured->Configure(structCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure StructuredOutput (GpuStructuredOutputModule)");
            return nullptr;
        }
        builder.AddModule(structured).Connect(tracker, structured);
        handles.structuredModule = structured;
    }

    const std::size_t queueCapacity = (routes > 16) ? 64u : 16u;
    auto pipeline = builder.Build(queueCapacity);
    if (!pipeline) {
        LOG_ERROR("Failed to build pipeline");
        return nullptr;
    }
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);

    handles.source = source;
    handles.infer = infer;
    handles.tracker = tracker;
    return pipeline;
}

}  // namespace

int main(int argc, char** argv) {
    std::string configPath;
    std::string uri = "third_party/test_clip_1080p.mp4";
    std::string enginePath = "third_party/yolov8n.engine";
    std::string poseEnginePath = "third_party/yolov8n-pose.engine";
    std::string metaJsonlPath;
    std::string metaUdpEndpoint;
    OutputMode outputMode = OutputMode::kOsd;
    int width = 1920;
    int height = 1080;
    int routes = 1;
    int maxBatch = kMaxEngineBatch;
    int numContexts = 1;
    int skipInterval = 1;
    int pageSize = kMaxPageSize;
    int staggerMs = 0;
    bool pose = false;
    bool headless = false;
    double durationSec = 0.0;
    std::vector<std::string> uris;

    const char* argv0 = argc > 0 ? argv[0] : nullptr;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv0);
            return 0;
        } else if (arg == "--config") {
            if (i + 1 >= argc) {
                LOG_ERROR("--config requires a NexusFlow graph YAML file path");
                return 1;
            }
            configPath = argv[++i];
        } else if (arg.compare(0, 9, "--config=") == 0) {
            configPath = arg.substr(9);
            if (configPath.empty()) {
                LOG_ERROR("--config must not be empty");
                return 1;
            }
        } else if (arg == "--uri") {
            if (i + 1 >= argc) {
                LOG_ERROR("--uri requires a path or URL");
                return 1;
            }
            uri = argv[++i];
            uris.push_back(uri);
        } else if (arg == "--engine") {
            if (i + 1 >= argc) {
                LOG_ERROR("--engine requires a path");
                return 1;
            }
            enginePath = argv[++i];
        } else if (arg == "--pose") {
            pose = true;
        } else if (arg == "--pose-engine") {
            if (i + 1 >= argc) {
                LOG_ERROR("--pose-engine requires a path");
                return 1;
            }
            poseEnginePath = argv[++i];
        } else if (arg == "--width") {
            if (i + 1 >= argc) {
                LOG_ERROR("--width requires an integer value (> 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, width) || width <= 0) {
                LOG_ERROR("--width must be an integer > 0, got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--height") {
            if (i + 1 >= argc) {
                LOG_ERROR("--height requires an integer value (> 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, height) || height <= 0) {
                LOG_ERROR("--height must be an integer > 0, got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--routes") {
            if (i + 1 >= argc) {
                LOG_ERROR("--routes requires a value in [1, {}]", kMaxRoutes);
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, routes) || routes < 1 || routes > kMaxRoutes) {
                LOG_ERROR("--routes must be an integer in [1, {}], got '{}'", kMaxRoutes, valStr);
                return 1;
            }
        } else if (arg == "--max-batch") {
            if (i + 1 >= argc) {
                LOG_ERROR("--max-batch requires a value in [1, {}]", kMaxEngineBatch);
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, maxBatch) || maxBatch < 1 || maxBatch > kMaxEngineBatch) {
                LOG_ERROR("--max-batch must be an integer in [1, {}], got '{}'", kMaxEngineBatch, valStr);
                return 1;
            }
        } else if (arg == "--num-contexts") {
            if (i + 1 >= argc) {
                LOG_ERROR("--num-contexts requires a value in [1, 4]");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, numContexts) || numContexts < 1 || numContexts > 4) {
                LOG_ERROR("--num-contexts must be an integer in [1, 4], got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--skip-interval") {
            if (i + 1 >= argc) {
                LOG_ERROR("--skip-interval requires an integer value (>= 1)");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, skipInterval) || skipInterval < 1) {
                LOG_ERROR("--skip-interval must be an integer >= 1, got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--page-size") {
            if (i + 1 >= argc) {
                LOG_ERROR("--page-size requires a value in [1, {}]", kMaxPageSize);
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, pageSize) || pageSize < 1 || pageSize > kMaxPageSize) {
                LOG_ERROR("--page-size must be an integer in [1, {}], got '{}'", kMaxPageSize, valStr);
                return 1;
            }
        } else if (arg == "--stagger-ms") {
            if (i + 1 >= argc) {
                LOG_ERROR("--stagger-ms requires an integer value (>= 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, staggerMs)) {
                LOG_ERROR("--stagger-ms must be a valid integer, got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--output-mode") {
            if (i + 1 >= argc) {
                LOG_ERROR("--output-mode requires one of: osd, raw, both");
                return 1;
            }
            const std::string modeStr = argv[++i];
            if (modeStr == "osd") {
                outputMode = OutputMode::kOsd;
            } else if (modeStr == "raw") {
                outputMode = OutputMode::kRaw;
            } else if (modeStr == "both") {
                outputMode = OutputMode::kBoth;
            } else {
                LOG_ERROR("--output-mode must be one of osd|raw|both, got '{}'", modeStr);
                return 1;
            }
        } else if (arg == "--meta-jsonl") {
            if (i + 1 >= argc) {
                LOG_ERROR("--meta-jsonl requires a file path");
                return 1;
            }
            metaJsonlPath = argv[++i];
        } else if (arg == "--meta-udp") {
            if (i + 1 >= argc) {
                LOG_ERROR("--meta-udp requires a host:port endpoint");
                return 1;
            }
            metaUdpEndpoint = argv[++i];
            std::string parsedHost;
            std::uint16_t parsedPort = 0;
            if (!GpuStructuredOutputModule::ParseHostPort(metaUdpEndpoint, parsedHost, parsedPort)) {
                LOG_ERROR(
                    "--meta-udp invalid endpoint '{}' (expected host:port or [ipv6]:port "
                    "with port in 1..65535)",
                    metaUdpEndpoint);
                return 1;
            }
        } else if (arg == "--headless") {
            headless = true;
        } else if (arg == "--duration") {
            if (i + 1 >= argc) {
                LOG_ERROR("--duration requires a numeric value (> 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            errno = 0;
            char* endPtr = nullptr;
            durationSec = std::strtod(valStr, &endPtr);
            if (errno == ERANGE || endPtr == valStr || *endPtr != '\0' || !std::isfinite(durationSec) ||
                durationSec <= 0.0) {
                LOG_ERROR("--duration must be a finite number > 0, got '{}'", valStr);
                return 1;
            }
        } else {
            LOG_ERROR("Unknown argument '{}'", arg);
            PrintUsage(argv0);
            return 1;
        }
    }

#if NF_GPU_HAS_CUDA
    {
        const cudaError_t flagErr = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        if (flagErr != cudaSuccess) {
            LOG_WARN("cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) failed: {}", cudaGetErrorString(flagErr));
        }
    }
#endif

    RegisterBuiltinGpuModules();

    const bool graphYamlMode = !configPath.empty();
    PipelineHandles handles;
    PipelineRuntimeView view;
    view.graphYamlMode = graphYamlMode;
    std::unique_ptr<Pipeline> pipeline;
    bool needWindow = false;
    int winW = width;
    int winH = height;
    const char* modeLabel = OutputModeName(outputMode);

    if (graphYamlMode) {
        {
            std::ifstream cfgProbe(configPath.c_str());
            if (!cfgProbe.good()) {
                LOG_ERROR("Pipeline YAML config file does not exist or cannot be opened: '{}'", configPath);
                return 1;
            }
        }
        auto& gctx = GetDemoGraphContext();
        gctx.Reset(headless);
        RegisterDemoGraphModules();

        ErrorCode createCode = ErrorCode::SUCCESS;
        pipeline = Pipeline::CreateFromYaml(configPath, &createCode);
        if (!pipeline) {
            LOG_ERROR("Failed to create pipeline from YAML '{}' (code={})", configPath, static_cast<int>(createCode));
            return 1;
        }

        {
            std::lock_guard<std::mutex> lock(gctx.mutex);
            view.source = gctx.source;
            view.tilingOsd = gctx.tilingOsd;
            view.structuredModule = gctx.structuredModule;
            view.displaySlot = gctx.headless ? std::shared_ptr<FrameSlot>() : gctx.displaySlot;
            needWindow = (!headless && gctx.hasWindowSink);
        }

        if (needWindow && !SdlDisplayWindow::IsSupported()) {
            LOG_ERROR(
                "GUI display requires SDL3, which was not found at configure time "
                "(NF_GPU_HAS_SDL3=0). Rebuild with -DSDL3_DIR=<path> or pass --headless.");
            return 1;
        }

        if (view.tilingOsd) {
            view.gridCols = view.tilingOsd->GetGridCols();
            view.gridRows = view.tilingOsd->GetGridRows();
            view.tileWidth = view.tilingOsd->GetTileWidth();
            view.tileHeight = view.tilingOsd->GetTileHeight();
            view.pageSize = static_cast<int>(view.tilingOsd->GetPageSize());
            winW = view.tilingOsd->GetCanvasWidth();
            winH = view.tilingOsd->GetCanvasHeight();
        } else {
            winW = 1280;
            winH = 720;
        }

        if (view.source && view.source->GetConfiguredInitialRouteCount() > 0) {
            routes = static_cast<int>(view.source->GetConfiguredInitialRouteCount());
        } else if (view.tilingOsd && view.tilingOsd->RouteCount() > 0) {
            routes = static_cast<int>(view.tilingOsd->RouteCount());
        } else {
            routes = 1;
        }

        if (view.tilingOsd && view.structuredModule) {
            modeLabel = "both";
        } else if (view.structuredModule) {
            modeLabel = "raw";
        } else {
            modeLabel = "osd";
        }

        if (pipeline->Init() != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to init pipeline from YAML '{}'", configPath);
            return 1;
        }
        if (pipeline->Start() != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to start pipeline from YAML '{}'", configPath);
            pipeline->DeInit();
            return 1;
        }
    } else {
        if (uris.empty()) {
            uris.push_back(uri);
        }
        if (staggerMs < 0) {
            LOG_WARN("--stagger-ms must be >= 0, clamping {} to 0", staggerMs);
            staggerMs = 0;
        }

        needWindow = (!headless && outputMode != OutputMode::kRaw);
        if (needWindow && !SdlDisplayWindow::IsSupported()) {
            LOG_ERROR(
                "GUI display requires SDL3, which was not found at configure time "
                "(NF_GPU_HAS_SDL3=0). Rebuild with -DSDL3_DIR=<path> or pass --headless.");
            return 1;
        }

        const int visibleCells = std::min(routes, pageSize);
        int tileWidth = width;
        int tileHeight = height;
        ComputeTileSize(visibleCells, width, height, tileWidth, tileHeight);

        auto checkLocalUri = [](const std::string& path) -> bool {
            if (path.find("://") != std::string::npos) {
                return true;
            }
            std::ifstream f(path, std::ios::binary);
            return f.good();
        };
        for (const auto& u : uris) {
            if (!checkLocalUri(u)) {
                LOG_ERROR("Input media file does not exist or cannot be opened: '{}'", u);
                return 1;
            }
        }

        const std::string& selectedEngine = pose ? poseEnginePath : enginePath;
        pipeline = BuildUnifiedPipeline(routes,
                                        maxBatch,
                                        numContexts,
                                        pageSize,
                                        selectedEngine,
                                        pose,
                                        tileWidth,
                                        tileHeight,
                                        outputMode,
                                        needWindow,
                                        metaJsonlPath,
                                        metaUdpEndpoint,
                                        handles);
        if (!pipeline) {
            return 1;
        }
        if (pipeline->Init() != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to init pipeline");
            return 1;
        }
        if (pipeline->Start() != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to start pipeline");
            pipeline->DeInit();
            return 1;
        }

        auto isLiveNetworkUri = [](const std::string& u) -> bool {
            return u.rfind("rtsp://", 0) == 0 || u.rfind("rtsps://", 0) == 0 || u.rfind("rtmp://", 0) == 0 ||
                   u.rfind("rtmps://", 0) == 0 || u.rfind("srt://", 0) == 0 || u.rfind("udp://", 0) == 0 ||
                   u.rfind("rtp://", 0) == 0 || u.rfind("http://", 0) == 0 || u.rfind("https://", 0) == 0;
        };

        int srcOutWidth = width;
        int srcOutHeight = height;
        if (routes > 1) {
            ComputeMultiRouteSourceSize(width, height, srcOutWidth, srcOutHeight);
        }
        const std::size_t maxPendingFrames = (routes > 16) ? 4u : 8u;
        for (int r = 0; r < routes; ++r) {
            StreamRouteConfig routeCfg;
            routeCfg.uri = uris[static_cast<std::size_t>(r) < uris.size() ? static_cast<std::size_t>(r) : 0u];
            routeCfg.outputWidth = srcOutWidth;
            routeCfg.outputHeight = srcOutHeight;
            const bool isLive = isLiveNetworkUri(routeCfg.uri);
            routeCfg.liveDropOldFrames = isLive;
            routeCfg.loopFile = !isLive;
            routeCfg.paceByPts = !isLive;
            routeCfg.skipInterval = skipInterval;
            routeCfg.maxPendingFrames = maxPendingFrames;
            const RouteOpStatus addStatus = handles.source->AddRoute(static_cast<std::uint32_t>(r), routeCfg);
            if (addStatus != RouteOpStatus::kOk) {
                LOG_ERROR("Failed to add route {} ('{}')", r, routeCfg.uri);
                pipeline->Stop();
                if (handles.displaySlot) {
                    handles.displaySlot->Clear();
                }
                pipeline->DeInit();
                return 1;
            }
            if (staggerMs > 0 && r + 1 < routes) {
                std::this_thread::sleep_for(std::chrono::milliseconds(staggerMs));
            }
        }

        view.source = handles.source.get();
        view.tilingOsd = handles.tilingOsd.get();
        view.structuredModule = handles.structuredModule.get();
        view.displaySlot = handles.displaySlot;
        view.gridCols = handles.gridCols;
        view.gridRows = handles.gridRows;
        view.tileWidth = handles.tileWidth;
        view.tileHeight = handles.tileHeight;
        view.pageSize = handles.pageSize;

        const GridLayout grid = ComputeGrid(visibleCells);
        winW = routes == 1 ? width : (grid.cols * tileWidth);
        winH = routes == 1 ? height : (grid.rows * tileHeight);
    }

    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);

    SdlDisplayWindow window;
    if (needWindow) {
        char title[192];
        if (routes == 1) {
            std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo (SDL3)");
        } else if (view.tilingOsd && view.tilingOsd->GetTotalPages() > 1) {
            std::snprintf(title,
                          sizeof(title),
                          "Nexusflow-gpu + NexStream demo (SDL3)  |  %d routes  |  Page 1/%d",
                          routes,
                          view.tilingOsd->GetTotalPages());
        } else {
            std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo (SDL3)  |  %d routes", routes);
        }
        if (!window.Open(title, winW, winH)) {
            pipeline->Stop();
            if (view.displaySlot) {
                view.displaySlot->Clear();
            }
            pipeline->DeInit();
            return 1;
        }
    }

    auto ctx = pipeline->GetContext();
    const auto runStart = std::chrono::steady_clock::now();
    auto lastFpsTime = runStart;
    std::uint64_t lastCanvasFrames = 0;
    std::uint64_t lastAggFrames = 0;
    std::string pinnedAggCounterName;
    DisplayFrame uiFrame;

    while (g_stopRequested == 0) {
        if (needWindow) {
            WindowAction action;
            window.PollEvents(action);
            if (action.quit) {
                break;
            }
            if (view.tilingOsd) {
                if (action.pageDelta < 0) {
                    for (int step = 0; step < -action.pageDelta; ++step) {
                        view.tilingOsd->PrevPage();
                    }
                } else if (action.pageDelta > 0) {
                    for (int step = 0; step < action.pageDelta; ++step) {
                        view.tilingOsd->NextPage();
                    }
                }
                if (action.rightClick) {
                    view.tilingOsd->ClearFocus();
                } else if (action.leftClick && action.windowWidth > 0 && action.windowHeight > 0) {
                    const int canvasW = view.tilingOsd->GetCanvasWidth();
                    const int canvasH = view.tilingOsd->GetCanvasHeight();
                    if (canvasW > 0 && canvasH > 0) {
                        const double scale =
                            std::min(static_cast<double>(action.windowWidth) / static_cast<double>(canvasW),
                                     static_cast<double>(action.windowHeight) / static_cast<double>(canvasH));
                        const double drawW = static_cast<double>(canvasW) * scale;
                        const double drawH = static_cast<double>(canvasH) * scale;
                        const double offsetX = (static_cast<double>(action.windowWidth) - drawW) * 0.5;
                        const double offsetY = (static_cast<double>(action.windowHeight) - drawH) * 0.5;
                        const double relX = static_cast<double>(action.clickX) - offsetX;
                        const double relY = static_cast<double>(action.clickY) - offsetY;
                        if (scale > 0.0 && relX >= 0.0 && relX < drawW && relY >= 0.0 && relY < drawH) {
                            const int cx = static_cast<int>(relX / scale);
                            const int cy = static_cast<int>(relY / scale);
                            if (view.tilingOsd->GetFocusedRoute() >= 0) {
                                view.tilingOsd->ClearFocus();
                            } else if (view.tileWidth > 0 && view.tileHeight > 0) {
                                const int col = cx / view.tileWidth;
                                const int row = cy / view.tileHeight;
                                const int slot = row * view.gridCols + col;
                                const int routeId = view.tilingOsd->GetCurrentPage() * view.pageSize + slot;
                                if (routeId >= 0 && routeId < routes) {
                                    view.tilingOsd->SetFocusedRoute(routeId);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (needWindow && view.displaySlot) {
            if (view.displaySlot->WaitTake(uiFrame, 4)) {
                window.Present(uiFrame);
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - lastFpsTime).count();
        if (elapsed >= 1.0) {
            const std::uint64_t canvasFrames = view.tilingOsd ? view.tilingOsd->GetTotalRenderedFrames() : 0u;
            const std::uint64_t aggFrames = QueryAggregateProcessedFrames(ctx, view, pinnedAggCounterName);
            std::size_t objects = 0;
            if (view.structuredModule) {
                objects = view.structuredModule->GetLastObjectCount();
            }

            const std::uint64_t deltaCanvas =
                (canvasFrames >= lastCanvasFrames) ? (canvasFrames - lastCanvasFrames) : 0u;
            const std::uint64_t deltaAgg = (aggFrames >= lastAggFrames) ? (aggFrames - lastAggFrames) : 0u;
            const double canvasFps = static_cast<double>(deltaCanvas) / elapsed;
            const double aggFps = static_cast<double>(deltaAgg) / elapsed;
            const double perRouteFps = routes > 0 ? aggFps / static_cast<double>(routes) : 0.0;
            if (!needWindow) {
                if (!view.tilingOsd) {
                    LOG_INFO("Headless [{}]: routes={} aggFrames={} aggFps={:.1f} perRouteFps={:.1f} objects={}",
                             modeLabel,
                             routes,
                             aggFrames,
                             aggFps,
                             perRouteFps,
                             objects);
                } else {
                    LOG_INFO(
                        "Headless [{}]: routes={} canvasFrames={} canvasFps={:.1f} "
                        "aggFrames={} aggFps={:.1f} perRouteFps={:.1f} objects={}",
                        modeLabel,
                        routes,
                        canvasFrames,
                        canvasFps,
                        aggFrames,
                        aggFps,
                        perRouteFps,
                        objects);
                }
            } else {
                char title[256];
                const int focused = view.tilingOsd ? view.tilingOsd->GetFocusedRoute() : -1;
                const int curPage = view.tilingOsd ? view.tilingOsd->GetCurrentPage() : 0;
                const int totalPages = view.tilingOsd ? view.tilingOsd->GetTotalPages() : 1;
                if (focused >= 0) {
                    std::snprintf(title,
                                  sizeof(title),
                                  "Nexusflow-gpu + NexStream (SDL3)  |  %d routes  |  Canvas %.1f FPS  |  Agg %.1f FPS "
                                  "(%.1f/ch)  |  Focus CH %02d",
                                  routes,
                                  canvasFps,
                                  aggFps,
                                  perRouteFps,
                                  focused);
                } else if (totalPages > 1) {
                    std::snprintf(title,
                                  sizeof(title),
                                  "Nexusflow-gpu + NexStream (SDL3)  |  %d routes  |  Canvas %.1f FPS  |  Agg %.1f FPS "
                                  "(%.1f/ch)  |  Page %d/%d",
                                  routes,
                                  canvasFps,
                                  aggFps,
                                  perRouteFps,
                                  curPage + 1,
                                  totalPages);
                } else {
                    std::snprintf(title,
                                  sizeof(title),
                                  "Nexusflow-gpu + NexStream (SDL3)  |  %d routes  |  Canvas %.1f FPS  |  Agg %.1f FPS "
                                  "(%.1f/ch)",
                                  routes,
                                  canvasFps,
                                  aggFps,
                                  perRouteFps);
                }
                window.SetTitle(title);
            }
            lastCanvasFrames = canvasFrames;
            lastAggFrames = aggFrames;
            lastFpsTime = now;
        }

        if (durationSec > 0.0 && std::chrono::duration<double>(now - runStart).count() >= durationSec) {
            break;
        }
    }

    if (needWindow) {
        window.Close();
    }

    const double totalElapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - runStart).count();
    pipeline->Stop();
    uiFrame = DisplayFrame();
    if (view.displaySlot) {
        view.displaySlot->Clear();
    }
    PrintRunSummary(ctx, view, modeLabel, routes, totalElapsedSec, pinnedAggCounterName);
    pipeline->DeInit();
    view = PipelineRuntimeView();
    handles = PipelineHandles();
    pipeline.reset();
    return 0;
}

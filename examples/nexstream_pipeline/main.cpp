#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>
#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>

#include "DisplaySink.hpp"
#include "FrameSlot.hpp"
#include "NexStreamSourceModule.hpp"
#include "SdlDisplayWindow.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>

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
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace nexusflow;
using namespace nexusflow::gpu;
using namespace nexusflow::gpu::demo;

namespace {

/// Maximum number of concurrent routes supported by this demo.
const int kMaxRoutes = 64;

/// Batch limit of the exported engine profile (tools/export_yolov8_trt.py is run
/// with --max-batch 16 for this demo).
const int kMaxEngineBatch = 16;

/// Maximum number of visible grid cells per display page (4x4 = 16).
const int kMaxPageSize = 16;

/// Number of routes grouped onto each shared GpuPreprocessModule instance.
const std::size_t kRoutesPerPreprocessGroup = 16u;

/// Largest composite GPU canvas size used for multi-route tiling.
const int kMaxCanvasWidth = 1920;
const int kMaxCanvasHeight = 1080;

/// Largest tile a multi-route grid uses before it is shrunk to fit the canvas.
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
/// `GpuFrame` emitted by the formal `GpuTilingOsdModule` and publishes to `FrameSlot`.
class GpuFrameToSlotSink final : public GpuModuleBase {
public:
    GpuFrameToSlotSink(std::string name, std::shared_ptr<FrameSlot> slot)
        : GpuModuleBase(std::move(name)), m_slot(std::move(slot)) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        const auto* frame = inputMessage.BorrowPtr<GpuFrame>();
        if (!frame || !frame->IsValid() || !m_slot) {
            return;
        }
        RequireInputReady(frame->readyEvent);
        const std::size_t rowBytes = static_cast<std::size_t>(frame->width) * 3u;
        const std::size_t dibPitch = (rowBytes + 3u) & ~static_cast<std::size_t>(3u);
        const std::size_t srcPitch = frame->pitch > 0 ? static_cast<std::size_t>(frame->pitch) : rowBytes;
        const std::size_t totalBytes = srcPitch * static_cast<std::size_t>(frame->height);
        std::vector<std::uint8_t> hostBuf(totalBytes);
        if (!frame->buffer->CopyToHost(hostBuf.data(), totalBytes, &stream) || !stream.Synchronize()) {
            return;
        }
        DisplayFrame disp;
        disp.width = frame->width;
        disp.height = frame->height;
        disp.frameId = frame->frameId;
        disp.rgb.assign(dibPitch * static_cast<std::size_t>(frame->height), 0u);
        for (int y = 0; y < frame->height; ++y) {
            std::memcpy(disp.rgb.data() + static_cast<std::size_t>(y) * dibPitch,
                        hostBuf.data() + static_cast<std::size_t>(y) * srcPitch,
                        rowBytes);
        }
        m_slot->Publish(std::move(disp));
    }

private:
    std::shared_ptr<FrameSlot> m_slot;
};

struct PipelineHandles {
    std::shared_ptr<FrameSlot> displaySlot;
    std::shared_ptr<GpuTilingOsdModule> tilingOsd;
    std::shared_ptr<GpuStructuredOutputModule> structuredModule;
    std::vector<std::shared_ptr<NexStreamSourceModule>> sources;
    int gridCols = 1;
    int gridRows = 1;
    int tileWidth = 640;
    int tileHeight = 360;
    int pageSize = 1;
    bool compositeMode = false;
};

std::atomic<bool> g_stopRequested{false};

void SignalHandler(int /*sig*/) {
    g_stopRequested.store(true, std::memory_order_release);
}

/// Strictly parses a base-10 signed 32-bit integer, rejecting empty strings,
/// trailing characters (e.g. "640px"), and out-of-range values.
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

/// Chooses the per-tile pixel size used for both the GPU tiling canvas and the
/// demo window. Single route keeps the full reference size; multi-route caps
/// the total canvas at 1920x1080 and aligns `tileWidth` to a multiple of 4 so
/// BGR24 scanlines are always 4-byte aligned.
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

/// Scales the multi-route source decode size proportionally so the long side is
/// at most 640 px and both dimensions are positive even integers.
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
        "  --uri <path_or_url>            Video file or RTSP/RTMP URI (repeatable for multi-route)\n"
        "  --engine <path>                TensorRT detection engine path\n"
        "  --pose                         Run single-route pose estimation topology\n"
        "  --pose-engine <path>           TensorRT pose engine path\n"
        "  --width <px>                   Source/display reference width (must be > 0)\n"
        "  --height <px>                  Source/display reference height (must be > 0)\n"
        "  --routes <N>                   Number of routes in [1, %d] (default 1)\n"
        "  --max-batch <N>                Max inference/batcher batch size in [1, %d] (default %d)\n"
        "  --skip-interval <N>            NexStream reader skipInterval >= 1 (1=no skip, 2=skip 1, default 1)\n"
        "  --page-size <N>                Max visible grid cells per page in [1, %d] (default %d)\n"
        "  --stagger-ms <ms>              Delay route i by i * ms after Init (default 0)\n"
        "  --output-mode <osd|raw|both>   Output topology: osd (GPU OSD + display),\n"
        "                                 raw (StructuredOutputSink lossless frame+meta),\n"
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

void PrintRunSummary(const std::shared_ptr<PipelineContext>& ctx,
                     const PipelineHandles& handles,
                     OutputMode outputMode,
                     int routes,
                     std::uint64_t singleRouteDisplayed,
                     double elapsedSec) {
    std::size_t routeCount = static_cast<std::size_t>(routes);
    std::uint64_t totalFrames = 0;
    std::uint64_t minRouteFrames = 0;
    std::uint64_t maxRouteFrames = 0;

    if (outputMode == OutputMode::kRaw && handles.structuredModule) {
        const std::vector<std::uint64_t> counts = handles.structuredModule->GetRouteFrameCounts();
        routeCount = counts.size();
        totalFrames = handles.structuredModule->GetTotalEmittedFrames();
        if (!counts.empty()) {
            minRouteFrames = std::numeric_limits<std::uint64_t>::max();
            for (std::uint64_t c : counts) {
                minRouteFrames = std::min(minRouteFrames, c);
                maxRouteFrames = std::max(maxRouteFrames, c);
            }
        }
    } else if (handles.compositeMode && handles.tilingOsd) {
        totalFrames = handles.tilingOsd->GetTotalRenderedFrames();
        if (handles.structuredModule) {
            const std::vector<std::uint64_t> counts = handles.structuredModule->GetRouteFrameCounts();
            routeCount = counts.size();
            if (!counts.empty()) {
                minRouteFrames = std::numeric_limits<std::uint64_t>::max();
                for (std::uint64_t c : counts) {
                    minRouteFrames = std::min(minRouteFrames, c);
                    maxRouteFrames = std::max(maxRouteFrames, c);
                }
            }
        }
    } else {
        totalFrames = singleRouteDisplayed;
        minRouteFrames = singleRouteDisplayed;
        maxRouteFrames = singleRouteDisplayed;
    }

    const double avgAggregateFps = elapsedSec > 0.0 ? static_cast<double>(totalFrames) / elapsedSec : 0.0;
    LOG_INFO(
        "Summary: mode={} elapsed={:.2f}s routes={} totalFrames={} avgAggregateFps={:.2f} "
        "routeFramesMin={} routeFramesMax={}",
        OutputModeName(outputMode),
        elapsedSec,
        routeCount,
        totalFrames,
        avgAggregateFps,
        minRouteFrames,
        maxRouteFrames);

    if (outputMode == OutputMode::kBoth && handles.structuredModule) {
        LOG_INFO("Summary (GpuStructuredOutputModule): emittedFrames={}",
                 handles.structuredModule->GetTotalEmittedFrames());
    }
    std::uint64_t totalPlaceholders = 0;
    std::uint64_t totalReconnects = 0;
    for (const auto& source : handles.sources) {
        if (source) {
            totalPlaceholders += source->GetPlaceholderFrameCount();
            totalReconnects += source->GetReconnectSuccessCount();
        }
    }
    if (totalPlaceholders > 0) {
        LOG_WARN("Summary: {} placeholder frame(s) were emitted across {} source(s)",
                 totalPlaceholders,
                 handles.sources.size());
    }
    if (totalReconnects > 0) {
        LOG_INFO("Summary: totalLiveReconnects={}", totalReconnects);
    }

    if (!ctx) {
        std::fflush(stdout);
        return;
    }
    const Metrics& metrics = ctx->GetMetrics();
    const auto counters = metrics.GetAllCounters();
    for (const auto& counter : counters) {
        if (counter.name.find("Display.") == 0 || counter.name.find("StructuredOutput.") == 0 ||
            counter.name.find("Batcher.") == 0 || counter.name.find("Infer.") == 0 ||
            counter.name.find("Postprocess.") == 0) {
            LOG_INFO("Metric counter {} = {}", counter.name, counter.total);
        }
    }
    const auto summaries = metrics.GetAllSummaries();
    for (const auto& summary : summaries) {
        if (summary.name.find("Display.") == 0 || summary.name.find("StructuredOutput.") == 0 ||
            summary.name.find("Batcher.") == 0 || summary.name.find("Infer.") == 0 ||
            summary.name.find("Postprocess.") == 0 ||
            (summary.name.find("Preprocess") == 0 && summary.name.find(".preprocessMs") != std::string::npos)) {
            LOG_INFO("Metric summary {} items={} avg={:.3f}ms p95={:.3f}ms p99={:.3f}ms max={:.3f}ms",
                     summary.name,
                     summary.itemsTotal,
                     summary.average,
                     summary.p95,
                     summary.p99,
                     summary.max);
        }
    }
    std::fflush(stdout);
}

std::unique_ptr<Pipeline> BuildSingleRoutePipeline(const std::string& uri,
                                                   const std::string& enginePath,
                                                   int width,
                                                   int height,
                                                   int skipInterval,
                                                   bool poseMode,
                                                   OutputMode outputMode,
                                                   const std::string& metaJsonlPath,
                                                   const std::string& metaUdpEndpoint,
                                                   PipelineHandles& handles) {
    auto source = std::make_shared<NexStreamSourceModule>("Source", uri);
    auto preprocess = std::make_shared<GpuPreprocessModule>("Preprocess");
    auto infer = std::make_shared<GpuInferModule>("Infer");
    std::shared_ptr<Module> postprocess;
    if (poseMode) {
        postprocess = std::make_shared<GpuPosePostprocessModule>("Postprocess");
    } else {
        postprocess = std::make_shared<GpuPostprocessModule>("Postprocess");
    }

    Config sourceCfg;
    sourceCfg.Add("outputWidth", width);
    sourceCfg.Add("outputHeight", height);
    sourceCfg.Add("liveDropOldFrames", false);
    sourceCfg.Add("loopFile", true);
    sourceCfg.Add("skipInterval", skipInterval);
    if (source->Configure(sourceCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Source");
        return nullptr;
    }

    Config preprocessCfg;
    preprocessCfg.Add("targetWidth", 640);
    preprocessCfg.Add("targetHeight", 640);
    preprocessCfg.Add("swapRB", false);
    preprocessCfg.Add("scale", 0.0039215686f);
    if (preprocess->Configure(preprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Preprocess");
        return nullptr;
    }

    Config inferCfg;
    inferCfg.Add("backend", std::string("tensorrt"));
    inferCfg.Add("modelPath", enginePath);
    inferCfg.Add("batchSize", 1);
    if (infer->Configure(inferCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Infer");
        return nullptr;
    }

    Config postprocessCfg;
    if (!poseMode) {
        postprocessCfg.Add("format", std::string("yolov8"));
    }
    postprocessCfg.Add("scoreThreshold", 0.25f);
    postprocessCfg.Add("nmsIouThreshold", 0.45f);
    postprocessCfg.Add("maxDetections", 100);
    if (postprocess->Configure(postprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Postprocess");
        return nullptr;
    }

    PipelineBuilder builder;
    builder.AddModules(source, preprocess, infer, postprocess)
        .Connect(source, preprocess)
        .Connect(preprocess, infer)
        .Connect(infer, postprocess);

    if (outputMode == OutputMode::kOsd || outputMode == OutputMode::kBoth) {
        auto slot = std::make_shared<FrameSlot>();
        auto display = std::make_shared<DisplaySink>("Display", slot);
        Config displayCfg;
        displayCfg.Add("modelWidth", 640);
        displayCfg.Add("modelHeight", 640);
        if (display->Configure(displayCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure Display");
            return nullptr;
        }
        builder.AddModule(display).Connect(postprocess, display);
        handles.displaySlot = slot;
    }

    if (outputMode == OutputMode::kRaw || outputMode == OutputMode::kBoth) {
        auto structured = std::make_shared<GpuStructuredOutputModule>("StructuredOutput");
        Config structCfg;
        structCfg.Add("routeCount", 1);
        structCfg.Add("modelWidth", 640);
        structCfg.Add("modelHeight", 640);
        if (!metaJsonlPath.empty()) {
            structCfg.Add("metaJsonlPath", metaJsonlPath);
        }
        if (!metaUdpEndpoint.empty()) {
            structCfg.Add("metaUdpEndpoint", metaUdpEndpoint);
        }
        if (structured->Configure(structCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure StructuredOutput");
            return nullptr;
        }
        builder.AddModule(structured).Connect(postprocess, structured);
        handles.structuredModule = structured;
    }

    auto pipeline = builder.Build(8);
    if (!pipeline) {
        LOG_ERROR("Failed to build pipeline");
        return nullptr;
    }
    handles.sources.push_back(source);
    handles.compositeMode = false;
    return pipeline;
}

std::unique_ptr<Pipeline> BuildMultiRoutePipeline(const std::vector<std::string>& uris,
                                                  int routes,
                                                  int maxBatch,
                                                  int skipInterval,
                                                  int pageSize,
                                                  const std::string& enginePath,
                                                  int width,
                                                  int height,
                                                  int tileWidth,
                                                  int tileHeight,
                                                  int staggerMs,
                                                  OutputMode outputMode,
                                                  bool needWindow,
                                                  const std::string& metaJsonlPath,
                                                  const std::string& metaUdpEndpoint,
                                                  PipelineHandles& handles) {
    const std::size_t routeCount = static_cast<std::size_t>(routes);
    const int effectiveBatch = std::min(routes, maxBatch);
    const int visibleCells = std::min(routes, pageSize);
    const GridLayout grid = ComputeGrid(visibleCells);
    const std::size_t preprocessGroupCount = (routeCount + kRoutesPerPreprocessGroup - 1u) / kRoutesPerPreprocessGroup;
    const int maxInFlightFrames = (routes > 16) ? 4 : 8;

    auto batcher = std::make_shared<GpuBatcherModule>("Batcher", static_cast<std::size_t>(effectiveBatch));
    auto infer = std::make_shared<GpuInferModule>("Infer");
    auto postprocess = std::make_shared<GpuPostprocessModule>("Postprocess");

    Config preprocessCfg;
    preprocessCfg.Add("targetWidth", 640);
    preprocessCfg.Add("targetHeight", 640);
    preprocessCfg.Add("swapRB", false);
    preprocessCfg.Add("scale", 0.0039215686f);
    preprocessCfg.Add<bool>("syncInputs", false);

    std::vector<std::shared_ptr<GpuPreprocessModule>> preprocesses;
    preprocesses.reserve(preprocessGroupCount);
    for (std::size_t g = 0; g < preprocessGroupCount; ++g) {
        const std::string prepName = "Preprocess" + std::to_string(g);
        auto prep = std::make_shared<GpuPreprocessModule>(prepName);
        if (prep->Configure(preprocessCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure {}", prepName);
            return nullptr;
        }
        preprocesses.push_back(std::move(prep));
    }

    Config batcherCfg;
    batcherCfg.Add("routeCount", routes);
    batcherCfg.Add("batchSize", effectiveBatch);
    batcherCfg.Add("maxWaitMs", 20);
    batcherCfg.Add<bool>("syncInputs", false);
    if (batcher->Configure(batcherCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Batcher");
        return nullptr;
    }

    Config inferCfg;
    inferCfg.Add("backend", std::string("tensorrt"));
    inferCfg.Add("modelPath", enginePath);
    inferCfg.Add("batchSize", effectiveBatch);
    if (infer->Configure(inferCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Infer");
        return nullptr;
    }

    Config postprocessCfg;
    postprocessCfg.Add("format", std::string("yolov8"));
    postprocessCfg.Add("nmsBackend", std::string("gpu"));
    postprocessCfg.Add("scoreThreshold", 0.25f);
    postprocessCfg.Add("nmsIouThreshold", 0.45f);
    postprocessCfg.Add("maxDetections", 100);
    if (postprocess->Configure(postprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Postprocess");
        return nullptr;
    }

    int srcOutWidth = 640;
    int srcOutHeight = 360;
    ComputeMultiRouteSourceSize(width, height, srcOutWidth, srcOutHeight);
    LOG_INFO(
        "Multi-route config: routes={} maxBatch={} skipInterval={} pageSize={} ({}x{} grid) "
        "preprocessGroups={} maxInFlight={} srcDecode={}x{} (ref {}x{})",
        routes,
        effectiveBatch,
        skipInterval,
        visibleCells,
        grid.cols,
        grid.rows,
        preprocessGroupCount,
        maxInFlightFrames,
        srcOutWidth,
        srcOutHeight,
        width,
        height);

    PipelineBuilder builder;
    builder.AddModules(batcher, infer, postprocess);
    for (const auto& prep : preprocesses) {
        builder.AddModule(prep);
    }

    auto isLiveNetworkUri = [](const std::string& u) -> bool {
        return u.rfind("rtsp://", 0) == 0 || u.rfind("rtsps://", 0) == 0 || u.rfind("rtmp://", 0) == 0 ||
               u.rfind("http://", 0) == 0 || u.rfind("https://", 0) == 0 || u.rfind("srt://", 0) == 0 ||
               u.rfind("udp://", 0) == 0;
    };

    for (std::size_t route = 0; route < routeCount; ++route) {
        const std::string suffix = std::to_string(route);
        const std::string& routeUri = uris[route < uris.size() ? route : 0];
        const bool isLive = isLiveNetworkUri(routeUri);

        auto source = std::make_shared<NexStreamSourceModule>("Source" + suffix, routeUri);

        Config sourceCfg;
        sourceCfg.Add("streamId", static_cast<int>(route));
        sourceCfg.Add("outputWidth", srcOutWidth);
        sourceCfg.Add("outputHeight", srcOutHeight);
        sourceCfg.Add("liveDropOldFrames", isLive);
        sourceCfg.Add("loopFile", true);
        sourceCfg.Add("fallbackPlaceholderOnFailure", true);
        sourceCfg.Add("startDelayMs", static_cast<int>(route) * staggerMs);
        sourceCfg.Add("skipInterval", skipInterval);
        sourceCfg.Add("maxInFlightFrames", maxInFlightFrames);
        if (source->Configure(sourceCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure Source{}", route);
            return nullptr;
        }

        const std::size_t groupIdx = route / kRoutesPerPreprocessGroup;
        builder.AddModule(source).Connect(source, preprocesses[groupIdx]);
        handles.sources.push_back(source);
    }

    for (const auto& prep : preprocesses) {
        builder.Connect(prep, batcher);
        builder.SetModuleConfig(prep->GetModuleName(), preprocessCfg);
    }
    builder.Connect(batcher, infer).Connect(infer, postprocess);

    if (outputMode == OutputMode::kOsd || outputMode == OutputMode::kBoth) {
        auto tiler = std::make_shared<GpuTilingOsdModule>("Display");
        Config displayCfg;
        displayCfg.Add("routeCount", routes);
        displayCfg.Add("modelWidth", 640);
        displayCfg.Add("modelHeight", 640);
        displayCfg.Add("gridCols", grid.cols);
        displayCfg.Add("gridRows", grid.rows);
        displayCfg.Add("pageSize", visibleCells);
        displayCfg.Add("tileWidth", tileWidth);
        displayCfg.Add("tileHeight", tileHeight);
        if (tiler->Configure(displayCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure Display (GpuTilingOsdModule)");
            return nullptr;
        }
        builder.AddModule(tiler).Connect(postprocess, tiler);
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
        structCfg.Add("routeCount", routes);
        structCfg.Add("modelWidth", 640);
        structCfg.Add("modelHeight", 640);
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
        builder.AddModule(structured).Connect(postprocess, structured);
        handles.structuredModule = structured;
    }

    builder.SetModuleConfig("Batcher", batcherCfg);

    const std::size_t queueCapacity = (routes > 16) ? 64u : 16u;
    auto pipeline = builder.Build(queueCapacity);
    if (!pipeline) {
        LOG_ERROR("Failed to build pipeline");
        return nullptr;
    }

    handles.compositeMode = (handles.tilingOsd != nullptr);
    return pipeline;
}

}  // namespace

int main(int argc, char** argv) {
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
    int skipInterval = 1;
    int pageSize = kMaxPageSize;
    int staggerMs = 0;
    bool pose = false;
    bool headless = false;
    double durationSec = 0.0;
    std::vector<std::string> uris;

    // Fall back to the bundled clip when the local 1080p capture is absent.
    {
        std::ifstream probe(uri.c_str());
        if (!probe.good()) {
            uri = "examples/nexstream_pipeline/assets/bus_loop_720p.mp4";
            width = 1280;
            height = 720;
        }
    }

    const char* argv0 = argc > 0 ? argv[0] : nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv0);
            return 0;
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

    if (uris.empty()) {
        uris.push_back(uri);
    }
    if (width <= 0 || height <= 0) {
        LOG_ERROR("--width and --height must be > 0, got {}x{}", width, height);
        return 1;
    }
    if (routes < 1 || routes > kMaxRoutes) {
        LOG_ERROR("--routes must be in [1, {}], got {}", kMaxRoutes, routes);
        return 1;
    }
    if (maxBatch < 1 || maxBatch > kMaxEngineBatch) {
        LOG_ERROR("--max-batch must be in [1, {}], got {}", kMaxEngineBatch, maxBatch);
        return 1;
    }
    if (skipInterval < 1) {
        LOG_ERROR("--skip-interval must be >= 1, got {}", skipInterval);
        return 1;
    }
    if (pageSize < 1 || pageSize > kMaxPageSize) {
        LOG_ERROR("--page-size must be in [1, {}], got {}", kMaxPageSize, pageSize);
        return 1;
    }
    if (pose && routes > 1) {
        LOG_ERROR("--pose currently supports a single route; drop --routes or run without --pose");
        return 1;
    }
    if (pose && outputMode != OutputMode::kOsd) {
        LOG_ERROR("--pose currently supports --output-mode osd only");
        return 1;
    }
    if (outputMode == OutputMode::kOsd && (!metaJsonlPath.empty() || !metaUdpEndpoint.empty())) {
        LOG_WARN(
            "--meta-jsonl / --meta-udp have no effect in --output-mode osd; "
            "use --output-mode raw or --output-mode both to emit structured metadata");
    }
    if (staggerMs < 0) {
        LOG_WARN("--stagger-ms must be >= 0, clamping {} to 0", staggerMs);
        staggerMs = 0;
    }
    if (routes > 1 && staggerMs > 0 && staggerMs > std::numeric_limits<int>::max() / (routes - 1)) {
        LOG_ERROR("--stagger-ms {} overflows int when multiplied by routes - 1 ({})", staggerMs, routes - 1);
        return 1;
    }

    const bool needWindow = (!headless && outputMode != OutputMode::kRaw);
    if (needWindow && !SdlDisplayWindow::IsSupported()) {
        LOG_ERROR(
            "GUI display requires SDL3, which was not found at configure time "
            "(NF_GPU_HAS_SDL3=0). Rebuild with -DSDL3_DIR=<path> or pass --headless.");
        return 1;
    }

#if NF_GPU_HAS_CUDA
    {
        const cudaError_t flagErr = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        if (flagErr != cudaSuccess) {
            LOG_WARN("cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) failed: {}", cudaGetErrorString(flagErr));
        }
    }
#endif

    const int visibleCells = std::min(routes, pageSize);
    int tileWidth = width;
    int tileHeight = height;
    ComputeTileSize(visibleCells, width, height, tileWidth, tileHeight);

    // Fail fast on missing local media files so benchmarks never silently fall
    // back to zero-decode placeholder frames.
    auto checkLocalUri = [](const std::string& path) -> bool {
        if (path.find("://") != std::string::npos) {
            return true;
        }
        std::ifstream f(path, std::ios::binary);
        return f.good();
    };
    if (routes == 1) {
        if (!checkLocalUri(uri)) {
            LOG_ERROR("Input media file does not exist or cannot be opened: '{}'", uri);
            return 1;
        }
    } else {
        for (const auto& u : uris) {
            if (!checkLocalUri(u)) {
                LOG_ERROR("Input media file does not exist or cannot be opened: '{}'", u);
                return 1;
            }
        }
    }

    RegisterBuiltinGpuModules();

    PipelineHandles handles;
    std::unique_ptr<Pipeline> pipeline;
    if (routes == 1) {
        const std::string& singleEnginePath = pose ? poseEnginePath : enginePath;
        pipeline = BuildSingleRoutePipeline(uri,
                                            singleEnginePath,
                                            width,
                                            height,
                                            skipInterval,
                                            pose,
                                            outputMode,
                                            metaJsonlPath,
                                            metaUdpEndpoint,
                                            handles);
    } else {
        pipeline = BuildMultiRoutePipeline(uris,
                                           routes,
                                           maxBatch,
                                           skipInterval,
                                           pageSize,
                                           enginePath,
                                           width,
                                           height,
                                           tileWidth,
                                           tileHeight,
                                           staggerMs,
                                           outputMode,
                                           needWindow,
                                           metaJsonlPath,
                                           metaUdpEndpoint,
                                           handles);
    }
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

    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);

    SdlDisplayWindow window;
    if (needWindow) {
        const GridLayout grid = ComputeGrid(visibleCells);
        const int winW = routes == 1 ? width : (grid.cols * tileWidth);
        const int winH = routes == 1 ? height : (grid.rows * tileHeight);
        char title[192];
        if (routes == 1) {
            std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo (SDL3)");
        } else if (handles.tilingOsd && handles.tilingOsd->GetTotalPages() > 1) {
            std::snprintf(title,
                          sizeof(title),
                          "Nexusflow-gpu + NexStream demo (SDL3)  |  %d routes  |  Page 1/%d",
                          routes,
                          handles.tilingOsd->GetTotalPages());
        } else {
            std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo (SDL3)  |  %d routes", routes);
        }
        if (!window.Open(title, winW, winH)) {
            for (const auto& source : handles.sources) {
                if (source) {
                    source->RequestStop();
                }
            }
            pipeline->Stop();
            pipeline->DeInit();
            return 1;
        }
    }

    const auto runStart = std::chrono::steady_clock::now();
    auto lastFpsTime = runStart;
    std::uint64_t lastFpsFrames = 0;
    std::uint64_t singleRouteDisplayed = 0;
    DisplayFrame latestFrame;
    bool hasLatestFrame = false;

    while (!g_stopRequested.load(std::memory_order_acquire)) {
        if (needWindow) {
            WindowAction action;
            window.PollEvents(action);
            if (action.quit) {
                break;
            }
            if (handles.tilingOsd) {
                if (action.pageDelta < 0) {
                    for (int step = 0; step < -action.pageDelta; ++step) {
                        handles.tilingOsd->PrevPage();
                    }
                } else if (action.pageDelta > 0) {
                    for (int step = 0; step < action.pageDelta; ++step) {
                        handles.tilingOsd->NextPage();
                    }
                }
                if (action.rightClick) {
                    handles.tilingOsd->ClearFocus();
                } else if (action.leftClick && action.windowWidth > 0 && action.windowHeight > 0) {
                    const int canvasW = handles.tilingOsd->GetCanvasWidth();
                    const int canvasH = handles.tilingOsd->GetCanvasHeight();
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
                            if (handles.tilingOsd->GetFocusedRoute() >= 0) {
                                handles.tilingOsd->ClearFocus();
                            } else if (handles.tileWidth > 0 && handles.tileHeight > 0) {
                                const int col = cx / handles.tileWidth;
                                const int row = cy / handles.tileHeight;
                                const int slot = row * handles.gridCols + col;
                                const int routeId = handles.tilingOsd->GetCurrentPage() * handles.pageSize + slot;
                                if (routeId >= 0 && routeId < routes) {
                                    handles.tilingOsd->SetFocusedRoute(routeId);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (handles.displaySlot) {
            DisplayFrame frame;
            if (handles.displaySlot->TryTake(frame)) {
                latestFrame = std::move(frame);
                hasLatestFrame = true;
                if (!handles.compositeMode) {
                    ++singleRouteDisplayed;
                }
                if (needWindow) {
                    window.Present(latestFrame);
                }
            }
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - lastFpsTime).count();
        if (elapsed >= 1.0) {
            std::uint64_t currentFrames = 0;
            std::size_t detections = 0;
            std::size_t poses = 0;

            if (outputMode == OutputMode::kRaw && handles.structuredModule) {
                currentFrames = handles.structuredModule->GetTotalEmittedFrames();
                detections = handles.structuredModule->GetLastDetectionCount();
            } else if (handles.compositeMode && handles.tilingOsd) {
                currentFrames = handles.tilingOsd->GetTotalRenderedFrames();
                if (handles.structuredModule) {
                    detections = handles.structuredModule->GetLastDetectionCount();
                }
            } else {
                currentFrames = singleRouteDisplayed;
                if (hasLatestFrame) {
                    detections = latestFrame.detections.size();
                    poses = latestFrame.poses.size();
                }
            }

            const double fps = static_cast<double>(currentFrames - lastFpsFrames) / elapsed;
            if (!needWindow) {
                LOG_INFO("Headless [{}]: routes={} frames={} fps={:.1f} detections={} poses={}",
                         OutputModeName(outputMode),
                         routes,
                         currentFrames,
                         fps,
                         detections,
                         poses);
            } else {
                char title[192];
                if (routes == 1) {
                    if (pose) {
                        std::snprintf(title,
                                      sizeof(title),
                                      "Nexusflow-gpu + NexStream (SDL3)  |  %.1f FPS  |  %zu poses",
                                      fps,
                                      poses);
                    } else {
                        std::snprintf(title,
                                      sizeof(title),
                                      "Nexusflow-gpu + NexStream (SDL3)  |  %.1f FPS  |  %zu detections",
                                      fps,
                                      detections);
                    }
                } else {
                    const int focused = handles.tilingOsd ? handles.tilingOsd->GetFocusedRoute() : -1;
                    const int curPage = handles.tilingOsd ? handles.tilingOsd->GetCurrentPage() : 0;
                    const int totalPages = handles.tilingOsd ? handles.tilingOsd->GetTotalPages() : 1;
                    if (focused >= 0) {
                        std::snprintf(title,
                                      sizeof(title),
                                      "Nexusflow-gpu + NexStream (SDL3)  |  %d routes  |  %.1f FPS  |  %zu detections  "
                                      "|  Focus CH %02d",
                                      routes,
                                      fps,
                                      detections,
                                      focused);
                    } else if (totalPages > 1) {
                        std::snprintf(title,
                                      sizeof(title),
                                      "Nexusflow-gpu + NexStream (SDL3)  |  %d routes  |  %.1f FPS  |  %zu detections  "
                                      "|  Page %d/%d",
                                      routes,
                                      fps,
                                      detections,
                                      curPage + 1,
                                      totalPages);
                    } else {
                        std::snprintf(title,
                                      sizeof(title),
                                      "Nexusflow-gpu + NexStream (SDL3)  |  %d routes  |  %.1f FPS  |  %zu detections",
                                      routes,
                                      fps,
                                      detections);
                    }
                }
                window.SetTitle(title);
            }
            lastFpsFrames = currentFrames;
            lastFpsTime = now;
        }

        if (durationSec > 0.0 && std::chrono::duration<double>(now - runStart).count() >= durationSec) {
            break;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if (needWindow) {
        window.Close();
    }

    const double totalElapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - runStart).count();
    auto ctx = pipeline->GetContext();
    for (const auto& source : handles.sources) {
        if (source) {
            source->RequestStop();
        }
    }
    pipeline->Stop();
    PrintRunSummary(ctx, handles, outputMode, routes, singleRouteDisplayed, totalElapsedSec);
    pipeline->DeInit();
    handles = PipelineHandles();
    return 0;
}

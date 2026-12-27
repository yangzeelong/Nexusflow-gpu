#include <nexusflow/Config.hpp>
#include <nexusflow/Logging.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/QueueFullPolicy.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>
#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>
#include <nexusflow_gpu/modules/MultiStreamSourceModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

struct CliOptions {
    std::vector<std::string> uris;
    std::string enginePath = "third_party/yolov8n_dynamic.engine";
    std::string mode = "baseline"; // "baseline" or "hotplug"
    int maxBatch = 16;
    int warmupSec = 15;
    int measureSec = 45;
    int hotplugRounds = 2;
    int hotplugRoutesPerRound = 4;
    int hotplugDownSec = 8;
    int postHotplugSettleSec = 10;
    int srcOutWidth = 640;
    int srcOutHeight = 360;
    int skipInterval = 1;
};

CliOptions ParseArgs(int argc, char** argv) {
    CliOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nextInt = [&](int& dst) {
            if (i + 1 < argc) {
                dst = std::atoi(argv[++i]);
            }
        };
        auto nextStr = [&](std::string& dst) {
            if (i + 1 < argc) {
                dst = argv[++i];
            }
        };
        if (arg == "--uri" && i + 1 < argc) {
            opt.uris.push_back(argv[++i]);
        } else if (arg == "--engine") {
            nextStr(opt.enginePath);
        } else if (arg == "--mode") {
            nextStr(opt.mode);
        } else if (arg == "--max-batch") {
            nextInt(opt.maxBatch);
        } else if (arg == "--warmup-sec") {
            nextInt(opt.warmupSec);
        } else if (arg == "--measure-sec") {
            nextInt(opt.measureSec);
        } else if (arg == "--hotplug-rounds") {
            nextInt(opt.hotplugRounds);
        } else if (arg == "--hotplug-routes") {
            nextInt(opt.hotplugRoutesPerRound);
        } else if (arg == "--hotplug-down-sec") {
            nextInt(opt.hotplugDownSec);
        } else if (arg == "--post-hotplug-settle-sec") {
            nextInt(opt.postHotplugSettleSec);
        } else if (arg == "--skip-interval") {
            nextInt(opt.skipInterval);
        }
    }
    return opt;
}

double Percentile(std::vector<double>& vals, double p) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const std::size_t idx =
        static_cast<std::size_t>(std::min(vals.size() - 1u,
                                          static_cast<std::size_t>(std::llround(p * static_cast<double>(vals.size() - 1u)))));
    return vals[idx];
}

/// Shared per-frame entry-timestamp tracker for exact full-window E2E latency
/// measurement (Preprocess entry -> StructuredOutput callback) without altering
/// production modules or adding extra pipeline queue hops.
struct E2ELatencyTracker {
    std::atomic<bool> active{false};
    std::mutex mutex;
    std::unordered_map<FrameKey, std::chrono::steady_clock::time_point, FrameKeyHash> entryTimes;

    void ResetAndStart() {
        {
            std::lock_guard<std::mutex> lk(mutex);
            entryTimes.clear();
        }
        active.store(true, std::memory_order_release);
    }

    void StopAndClear() {
        active.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mutex);
        entryTimes.clear();
    }

    void RecordEntry(const FrameKey& key, std::chrono::steady_clock::time_point tp) {
        if (!active.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lk(mutex);
        entryTimes[key] = tp;
    }

    bool ConsumeLatencyMs(const FrameKey& key,
                          std::chrono::steady_clock::time_point exitTp,
                          double& outMs) {
        std::lock_guard<std::mutex> lk(mutex);
        const auto it = entryTimes.find(key);
        if (it == entryTimes.end()) {
            return false;
        }
        outMs = std::chrono::duration<double, std::milli>(exitTp - it->second).count();
        entryTimes.erase(it);
        return true;
    }
};

class TimedPreprocessModule : public GpuPreprocessModule {
public:
    TimedPreprocessModule(std::string name, std::shared_ptr<E2ELatencyTracker> tracker)
        : GpuPreprocessModule(std::move(name)), m_tracker(std::move(tracker)) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& stream) override {
        if (m_tracker && m_tracker->active.load(std::memory_order_acquire)) {
            if (const auto* frame = inputMessage.BorrowPtr<GpuFrame>()) {
                m_tracker->RecordEntry(frame->EffectiveStamp().key, std::chrono::steady_clock::now());
            }
        }
        GpuPreprocessModule::ProcessGpu(inputMessage, stream);
    }

private:
    std::shared_ptr<E2ELatencyTracker> m_tracker;
};

class OsdDrainSink : public Module {
public:
    explicit OsdDrainSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        if (const auto* ctrl = msg.BorrowPtr<GpuRouteControlSignal>()) {
            if (ctrl->kind == GpuRouteControlKind::kRouteRemoved) {
                std::lock_guard<std::mutex> lk(m_mu);
                auto it = m_closed.find(ctrl->routeId);
                if (it == m_closed.end() || ctrl->routeEpoch > it->second) {
                    m_closed[ctrl->routeId] = ctrl->routeEpoch;
                }
                m_cv.notify_all();
            }
            return;
        }
        if (const auto* f = msg.BorrowPtr<GpuFrame>()) {
            std::lock_guard<std::mutex> lk(m_mu);
            m_lastEvent = f->readyEvent;
            ++m_frames;
        }
    }

    bool WaitAllClosed(const std::unordered_map<std::uint32_t, std::uint64_t>& expected,
                       std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(m_mu);
        return m_cv.wait_for(lk, timeout, [&]() {
            for (const auto& kv : expected) {
                const auto it = m_closed.find(kv.first);
                if (it == m_closed.end() || it->second < kv.second) {
                    return false;
                }
            }
            return true;
        });
    }

    void SyncAndRelease() {
        std::shared_ptr<GpuEvent> ev;
        {
            std::lock_guard<std::mutex> lk(m_mu);
            ev = std::move(m_lastEvent);
        }
        if (ev) {
            ev->Synchronize();
        }
    }

private:
    std::mutex m_mu;
    std::condition_variable m_cv;
    std::unordered_map<std::uint32_t, std::uint64_t> m_closed;
    std::shared_ptr<GpuEvent> m_lastEvent;
    std::uint64_t m_frames = 0;
};

} // namespace

int main(int argc, char** argv) {
    const CliOptions opt = ParseArgs(argc, argv);
    if (opt.uris.empty()) {
        std::cerr << "[ERROR] Provide at least one --uri <rtsp://...>\n";
        return 1;
    }
    if (!MultiStreamSourceModule::HasNexStreamBackend()) {
        std::cerr << "[ERROR] Built without NexStream backend (NF_GPU_HAS_NEXSTREAM=0)\n";
        return 1;
    }
    if (GpuDevice::GetDeviceCount() == 0) {
        std::cerr << "[ERROR] No CUDA GPU device available\n";
        return 1;
    }

#if NF_GPU_HAS_CUDA
    // Align CUDA primary context scheduling flags with FFmpeg's CUDA hwcontext
    // BEFORE TensorRT / GpuModuleBase initialize the primary context, ensuring
    // all 16 initial routes and dynamically re-added routes consistently use
    // CUDA hardware decoding (matching examples/nexstream_pipeline/main.cpp).
    {
        const cudaError_t flagErr = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        if (flagErr != cudaSuccess) {
            std::cerr << "[WARN] cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) failed: "
                      << cudaGetErrorString(flagErr) << "\n";
        }
    }
#endif

    RegisterBuiltinGpuModules();

    const std::size_t routeCount = opt.uris.size();
    auto src = std::make_shared<MultiStreamSourceModule>("RtspSource");
    Config srcCfg;
    srcCfg.Add("perRouteStagingCapacity", 4);
    srcCfg.Add("dispatchWaitMs", 2);
    if (src->Configure(srcCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto e2eTracker = std::make_shared<E2ELatencyTracker>();
    auto pre = std::make_shared<TimedPreprocessModule>("Preprocess", e2eTracker);
    Config preCfg;
    preCfg.Add("targetWidth", 640);
    preCfg.Add("targetHeight", 640);
    preCfg.Add("swapRB", false);
    preCfg.Add("scale", 0.0039215686f);
    if (pre->Configure(preCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto batcher = std::make_shared<GpuBatcherModule>("Batcher", static_cast<std::size_t>(opt.maxBatch));
    Config bCfg;
    bCfg.Add("routeCount", 0);
    bCfg.Add("dynamicRoutes", true);
    bCfg.Add("maxBatchSize", opt.maxBatch);
    bCfg.Add("maxWaitMs", 20);
    if (batcher->Configure(bCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto infer = std::make_shared<GpuInferModule>("Infer");
    Config iCfg;
    iCfg.Add("backend", std::string("tensorrt"));
    iCfg.Add("modelPath", opt.enginePath);
    iCfg.Add("maxBatchSize", opt.maxBatch);
    if (infer->Configure(iCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto post = std::make_shared<GpuPostprocessModule>("Postprocess");
    Config pCfg;
    pCfg.Add("format", std::string("yolov8"));
    pCfg.Add("nmsBackend", std::string("gpu"));
    pCfg.Add("scoreThreshold", 0.25f);
    pCfg.Add("nmsIouThreshold", 0.45f);
    pCfg.Add("maxDetections", 100);
    if (post->Configure(pCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto structOut = std::make_shared<GpuStructuredOutputModule>("StructuredOutput");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    sCfg.Add("modelWidth", 640);
    sCfg.Add("modelHeight", 640);
    if (structOut->Configure(sCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto osd = std::make_shared<GpuTilingOsdModule>("Display");
    Config oCfg;
    oCfg.Add("routeCount", 0);
    oCfg.Add("gridCols", 4);
    oCfg.Add("gridRows", 4);
    oCfg.Add("tileWidth", 480);
    oCfg.Add("tileHeight", 270);
    oCfg.Add("modelWidth", 640);
    oCfg.Add("modelHeight", 640);
    if (osd->Configure(oCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto osdSink = std::make_shared<OsdDrainSink>("DisplaySink");

    std::mutex sinkMu;
    std::condition_variable sinkCv;
    std::unordered_map<std::uint32_t, std::uint64_t> closedEpochs;
    std::atomic<std::uint64_t> staleOutputs{0};
    std::atomic<bool> measureActive{false};
    std::atomic<std::uint64_t> steadyFrames{0};
    std::vector<std::uint64_t> steadyPerRouteFrames(routeCount, 0u);
    std::vector<std::chrono::steady_clock::time_point> lastRouteArrival(routeCount);
    std::vector<bool> hasLastRouteArrival(routeCount, false);
    std::vector<double> interFrameIntervalsMs;
    interFrameIntervalsMs.reserve(65536);
    std::vector<double> e2eLatenciesMs;
    e2eLatenciesMs.reserve(65536);

    structOut->SetCallback([&](const StructuredFrameResult& res) {
        const auto now = std::chrono::steady_clock::now();
        double e2eMs = 0.0;
        const bool hasE2e = measureActive.load(std::memory_order_acquire) &&
                            e2eTracker->ConsumeLatencyMs(res.stamp.key, now, e2eMs);
        std::lock_guard<std::mutex> lk(sinkMu);
        const auto it = closedEpochs.find(res.routeId);
        if (it != closedEpochs.end() && res.stamp.key.routeEpoch <= it->second) {
            staleOutputs.fetch_add(1, std::memory_order_relaxed);
        }
        if (measureActive.load(std::memory_order_acquire) && res.routeId < routeCount) {
            steadyFrames.fetch_add(1, std::memory_order_relaxed);
            ++steadyPerRouteFrames[res.routeId];
            if (hasLastRouteArrival[res.routeId]) {
                const double dtMs =
                    std::chrono::duration<double, std::milli>(now - lastRouteArrival[res.routeId]).count();
                interFrameIntervalsMs.push_back(dtMs);
            }
            lastRouteArrival[res.routeId] = now;
            hasLastRouteArrival[res.routeId] = true;
            if (hasE2e) {
                e2eLatenciesMs.push_back(e2eMs);
            }
        }
    });
    structOut->SetControlCallback([&](const GpuRouteControlSignal& ctrl) {
        if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
            std::lock_guard<std::mutex> lk(sinkMu);
            auto it = closedEpochs.find(ctrl.routeId);
            if (it == closedEpochs.end() || ctrl.routeEpoch > it->second) {
                closedEpochs[ctrl.routeId] = ctrl.routeEpoch;
            }
            sinkCv.notify_all();
        }
    });

    PipelineBuilder builder;
    builder.AddModules(src, pre, batcher, infer, post, structOut, osd, osdSink)
        .Connect(src, pre)
        .Connect(pre, batcher)
        .Connect(batcher, infer)
        .Connect(infer, post)
        .Connect(post, structOut)
        .Connect(post, osd)
        .Connect(osd, osdSink);

    auto pipeline = builder.Build(64);
    if (!pipeline) {
        std::cerr << "[ERROR] Failed to build RTSP pipeline\n";
        return 1;
    }
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    if (pipeline->Init() != ErrorCode::SUCCESS || pipeline->Start() != ErrorCode::SUCCESS) {
        std::cerr << "[ERROR] Failed to init/start RTSP pipeline\n";
        return 1;
    }

    auto makeRouteCfg = [&](std::size_t idx) {
        StreamRouteConfig cfg;
        cfg.uri = opt.uris[idx];
        cfg.outputWidth = opt.srcOutWidth;
        cfg.outputHeight = opt.srcOutHeight;
        cfg.liveDropOldFrames = true;
        cfg.skipInterval = opt.skipInterval;
        cfg.maxInFlightFrames = 4;
        return cfg;
    };

    std::unordered_map<std::uint32_t, std::uint64_t> lastAssignedEpoch;
    std::uint64_t addOk = 0, addFail = 0, removeOk = 0, removeFail = 0;

    for (std::size_t r = 0; r < routeCount; ++r) {
        std::uint64_t ep = 0;
        if (src->AddRoute(static_cast<std::uint32_t>(r), makeRouteCfg(r), &ep) == RouteOpStatus::kOk) {
            ++addOk;
            lastAssignedEpoch[static_cast<std::uint32_t>(r)] = ep;
        } else {
            ++addFail;
        }
    }

    // Warmup all 16 live RTSP routes.
    std::this_thread::sleep_for(std::chrono::seconds(std::max(1, opt.warmupSec)));

    // Optional hotplug phase: dynamically remove & re-add 4 live RTSP routes.
    std::uint64_t hotplugRemoveOk = 0, hotplugRemoveFail = 0;
    std::uint64_t hotplugAddOk = 0, hotplugAddFail = 0;
    if (opt.mode == "hotplug") {
        const std::size_t batchRemove =
            std::min<std::size_t>(static_cast<std::size_t>(std::max(1, opt.hotplugRoutesPerRound)), routeCount);
        for (int round = 0; round < opt.hotplugRounds; ++round) {
            const std::size_t startRoute =
                (routeCount >= batchRemove)
                    ? (routeCount - batchRemove - (static_cast<std::size_t>(round) * batchRemove) % routeCount) % routeCount
                    : 0u;
            std::vector<std::uint32_t> targets;
            for (std::size_t k = 0; k < batchRemove; ++k) {
                targets.push_back(static_cast<std::uint32_t>((startRoute + k) % routeCount));
            }
            for (std::size_t k = 0; k < targets.size(); ++k) {
                if (src->RemoveRoute(targets[k], 3000) == RouteOpStatus::kOk) {
                    ++hotplugRemoveOk;
                } else {
                    ++hotplugRemoveFail;
                }
            }
            std::this_thread::sleep_for(std::chrono::seconds(std::max(1, opt.hotplugDownSec)));
            for (std::size_t k = 0; k < targets.size(); ++k) {
                std::uint64_t ep = 0;
                if (src->AddRoute(targets[k], makeRouteCfg(targets[k]), &ep) == RouteOpStatus::kOk) {
                    ++hotplugAddOk;
                    lastAssignedEpoch[targets[k]] = ep;
                } else {
                    ++hotplugAddFail;
                }
            }
            std::this_thread::sleep_for(std::chrono::seconds(std::max(1, opt.postHotplugSettleSec)));
        }
    }

    // Steady 16-route measurement window.
    // Reset process metrics & dedicated per-frame collectors right before the window.
    auto ctx = pipeline->GetContext();
    ctx->GetMetrics().Reset();
    const std::uint64_t osdBefore = osd->GetTotalRenderedFrames();
    {
        std::lock_guard<std::mutex> lk(sinkMu);
        std::fill(steadyPerRouteFrames.begin(), steadyPerRouteFrames.end(), 0u);
        std::fill(hasLastRouteArrival.begin(), hasLastRouteArrival.end(), false);
        interFrameIntervalsMs.clear();
        e2eLatenciesMs.clear();
    }
    steadyFrames.store(0, std::memory_order_release);
    const auto tMeasure0 = std::chrono::steady_clock::now();
    e2eTracker->ResetAndStart();
    measureActive.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::seconds(std::max(1, opt.measureSec)));
    measureActive.store(false, std::memory_order_release);
    e2eTracker->StopAndClear();
    const double steadySec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tMeasure0).count();
    const std::uint64_t osdAfter = osd->GetTotalRenderedFrames();

    // Recent-1024-sample per-stage diagnostics (post-Reset; NOT summed as E2E p99).
    Summary preSum, inferSum, postSum, displaySum;
    ctx->GetMetrics().GetSummary("Preprocess.preprocessMs", preSum);
    ctx->GetMetrics().GetSummary("Infer.inferMs", inferSum);
    ctx->GetMetrics().GetSummary("Postprocess.postprocessMs", postSum);
    ctx->GetMetrics().GetSummary("Display.gpuProcessMs", displaySum);

    std::vector<double> intervalsCopy;
    std::vector<double> e2eCopy;
    std::uint64_t minRouteFrames = 0;
    std::uint64_t maxRouteFrames = 0;
    {
        std::lock_guard<std::mutex> lk(sinkMu);
        intervalsCopy = interFrameIntervalsMs;
        e2eCopy = e2eLatenciesMs;
        if (!steadyPerRouteFrames.empty()) {
            minRouteFrames = steadyPerRouteFrames[0];
            maxRouteFrames = steadyPerRouteFrames[0];
            for (std::size_t i = 1; i < steadyPerRouteFrames.size(); ++i) {
                minRouteFrames = std::min(minRouteFrames, steadyPerRouteFrames[i]);
                maxRouteFrames = std::max(maxRouteFrames, steadyPerRouteFrames[i]);
            }
        }
    }

    const std::uint64_t steadyTotal = steadyFrames.load(std::memory_order_acquire);
    const double steadyAggregateFps = steadySec > 0.0 ? static_cast<double>(steadyTotal) / steadySec : 0.0;
    const double steadyOsdFps = steadySec > 0.0 ? static_cast<double>(osdAfter - osdBefore) / steadySec : 0.0;
    const double interFrameP50Ms = Percentile(intervalsCopy, 0.50);
    const double interFrameP99Ms = Percentile(intervalsCopy, 0.99);
    const std::size_t e2eSamples = e2eCopy.size();
    double e2eMeanMs = 0.0;
    if (!e2eCopy.empty()) {
        double sum = 0.0;
        for (double v : e2eCopy) {
            sum += v;
        }
        e2eMeanMs = sum / static_cast<double>(e2eCopy.size());
    }
    const double e2eP50Ms = Percentile(e2eCopy, 0.50);
    const double e2eP95Ms = Percentile(e2eCopy, 0.95);
    const double e2eP99Ms = Percentile(e2eCopy, 0.99);
    const double e2eCoveragePct =
        steadyTotal > 0 ? (100.0 * static_cast<double>(e2eSamples) / static_cast<double>(steadyTotal)) : 0.0;

    const std::size_t activeBeforeDrain = src->GetActiveRouteCount();

    // Cleanly remove all 16 routes and wait for sink control drain before Stop/DeInit.
    for (std::size_t r = 0; r < routeCount; ++r) {
        if (src->RemoveRoute(static_cast<std::uint32_t>(r), 3000) == RouteOpStatus::kOk) {
            ++removeOk;
        } else {
            ++removeFail;
        }
    }
    {
        std::unique_lock<std::mutex> lk(sinkMu);
        sinkCv.wait_for(lk, std::chrono::seconds(10), [&]() {
            for (const auto& kv : lastAssignedEpoch) {
                const auto it = closedEpochs.find(kv.first);
                if (it == closedEpochs.end() || it->second < kv.second) {
                    return false;
                }
            }
            return true;
        });
    }
    osdSink->WaitAllClosed(lastAssignedEpoch, std::chrono::milliseconds(10000));
    osdSink->SyncAndRelease();

    const ErrorCode stopCode = pipeline->Stop();
    const ErrorCode deinitCode = pipeline->DeInit();

    std::cout << "=== RTSP Hotplug Regression Run (" << opt.mode << ") ===\n"
              << "routes=" << routeCount
              << " steadySec=" << steadySec
              << " steadyFrames=" << steadyTotal
              << " steadyAggregateFps=" << steadyAggregateFps
              << " steadyOsdFps=" << steadyOsdFps << "\n"
              << "minRouteFrames=" << minRouteFrames
              << " maxRouteFrames=" << maxRouteFrames
              << " activeBeforeDrain=" << activeBeforeDrain
              << " activeAfterDrain=" << src->GetActiveRouteCount() << "\n"
              << "addOk=" << addOk << " addFail=" << addFail
              << " removeOk=" << removeOk << " removeFail=" << removeFail
              << " hotplugRemoveOk=" << hotplugRemoveOk << " hotplugRemoveFail=" << hotplugRemoveFail
              << " hotplugAddOk=" << hotplugAddOk << " hotplugAddFail=" << hotplugAddFail << "\n"
              << "staleOutputsAtSink=" << staleOutputs.load(std::memory_order_relaxed) << "\n"
              << "e2eSamples=" << e2eSamples
              << " e2eCoveragePct=" << e2eCoveragePct
              << " e2eMeanMs=" << e2eMeanMs
              << " e2eP50Ms=" << e2eP50Ms
              << " e2eP95Ms=" << e2eP95Ms
              << " e2eP99Ms=" << e2eP99Ms << "\n"
              << "preRecent1024P99Ms=" << preSum.p99
              << " inferRecent1024P99Ms=" << inferSum.p99
              << " postRecent1024P99Ms=" << postSum.p99
              << " displayRecent1024P99Ms=" << displaySum.p99 << "\n"
              << "interFrameP50Ms=" << interFrameP50Ms
              << " interFrameP99Ms=" << interFrameP99Ms << "\n"
              << "stopCode=" << static_cast<int>(stopCode)
              << " deinitCode=" << static_cast<int>(deinitCode) << "\n";

    const bool ok = (stopCode == ErrorCode::SUCCESS) &&
                    (deinitCode == ErrorCode::SUCCESS) &&
                    (addFail == 0) && (removeFail == 0) &&
                    (hotplugRemoveFail == 0) && (hotplugAddFail == 0) &&
                    (staleOutputs.load(std::memory_order_relaxed) == 0) &&
                    (activeBeforeDrain == routeCount) &&
                    (minRouteFrames > 0) &&
                    (e2eCoveragePct >= 95.0);
    return ok ? 0 : 2;
}

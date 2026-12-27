#include <nexusflow/Config.hpp>
#include <nexusflow/Logging.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/QueueFullPolicy.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuEvent.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuStructuredOutputModule.hpp>
#include <nexusflow_gpu/modules/GpuTilingOsdModule.hpp>
#include <nexusflow_gpu/modules/MultiStreamSourceModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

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
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class FastMockDetEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "stress_mock_det"; }
    ErrorCode Load(const InferenceEngineConfig& cfg) override {
        m_deviceId = cfg.deviceId;
        m_pool.reset(new GpuMemoryPool(m_deviceId));
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }
    void Unload() override {
        m_pool.reset();
        m_loaded = false;
    }
    bool IsLoaded() const override { return m_loaded; }
    std::vector<TensorBindingSpec> GetInputSpecs() const override { return {}; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return {}; }

    ErrorCode InferAsync(const std::vector<GpuTensor>& inputs,
                         std::vector<GpuTensor>& outputs,
                         GpuStream& stream) override {
        outputs.clear();
        outputs.reserve(inputs.size());
        const float row[6] = {12.0f, 12.0f, 44.0f, 36.0f, 0.90f, 0.0f};
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            GpuTensor out;
            out.name = "dets";
            out.dtype = DataType::kFloat32;
            out.shape = {1, 6};
            out.buffer = m_pool ? m_pool->Acquire(sizeof(row), MemoryType::kDevice)
                                : GpuBuffer::Allocate(sizeof(row), m_deviceId, MemoryType::kDevice);
            if (!out.buffer || !out.buffer->CopyFromHost(row, sizeof(row), &stream)) {
                return ErrorCode::FAILURE;
            }
            outputs.push_back(std::move(out));
        }
        return ErrorCode::SUCCESS;
    }

private:
    int m_deviceId = 0;
    bool m_loaded = false;
    std::unique_ptr<GpuMemoryPool> m_pool;
};

class DrainTrackingOsdSink : public Module {
public:
    explicit DrainTrackingOsdSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        if (const auto* ctrl = msg.BorrowPtr<GpuRouteControlSignal>()) {
            std::lock_guard<std::mutex> lk(m_mutex);
            if (ctrl->kind == GpuRouteControlKind::kRouteRemoved) {
                auto it = m_closedEpochs.find(ctrl->routeId);
                if (it == m_closedEpochs.end() || ctrl->routeEpoch > it->second) {
                    m_closedEpochs[ctrl->routeId] = ctrl->routeEpoch;
                }
                ++m_removedCount;
            } else {
                ++m_addedCount;
            }
            m_cv.notify_all();
            return;
        }
        if (const auto* frame = msg.BorrowPtr<GpuFrame>()) {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_lastEvent = frame->readyEvent;
            ++m_framesReceived;
            m_cv.notify_all();
        }
    }

    bool WaitAllClosed(const std::unordered_map<std::uint32_t, std::uint64_t>& expected,
                       std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(m_mutex);
        return m_cv.wait_for(lk, timeout, [&]() {
            for (const auto& kv : expected) {
                const auto it = m_closedEpochs.find(kv.first);
                if (it == m_closedEpochs.end() || it->second < kv.second) {
                    return false;
                }
            }
            return true;
        });
    }

    void SyncAndReleaseLastEvent() {
        std::shared_ptr<GpuEvent> ev;
        {
            std::lock_guard<std::mutex> lk(m_mutex);
            ev = std::move(m_lastEvent);
        }
        if (ev) {
            ev->Synchronize();
        }
    }

    std::uint64_t FramesReceived() const {
        std::lock_guard<std::mutex> lk(m_mutex);
        return m_framesReceived;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::unordered_map<std::uint32_t, std::uint64_t> m_closedEpochs;
    std::shared_ptr<GpuEvent> m_lastEvent;
    std::uint64_t m_framesReceived = 0;
    std::uint64_t m_addedCount = 0;
    std::uint64_t m_removedCount = 0;
};

struct CliOptions {
    int routes = 64;
    int maxBatch = 16;
    int durationSec = 30;
    int maxDurationSec = 0; // 0 = auto (durationSec + 120s hard safety cap)
    int minRandomOps = 3000;
    int burstRounds = 5;
    int burstSize = 16;
    int sameRouteCycles = 500;
    int faultRoutes = 8;
    int frameIntervalMs = 33;
    int opIntervalMs = 0;
    double maxHealthyFpsDeltaPct = 5.0;
    int width = 64;
    int height = 48;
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
        auto nextDouble = [&](double& dst) {
            if (i + 1 < argc) {
                dst = std::atof(argv[++i]);
            }
        };
        if (arg == "--routes") nextInt(opt.routes);
        else if (arg == "--max-batch") nextInt(opt.maxBatch);
        else if (arg == "--duration-sec") nextInt(opt.durationSec);
        else if (arg == "--max-duration-sec") nextInt(opt.maxDurationSec);
        else if (arg == "--min-random-ops") nextInt(opt.minRandomOps);
        else if (arg == "--burst-rounds") nextInt(opt.burstRounds);
        else if (arg == "--burst-size") nextInt(opt.burstSize);
        else if (arg == "--same-route-cycles") nextInt(opt.sameRouteCycles);
        else if (arg == "--fault-routes") nextInt(opt.faultRoutes);
        else if (arg == "--frame-interval-ms") nextInt(opt.frameIntervalMs);
        else if (arg == "--op-interval-ms") nextInt(opt.opIntervalMs);
        else if (arg == "--max-healthy-fps-delta-pct") nextDouble(opt.maxHealthyFpsDeltaPct);
        else if (arg == "--width") nextInt(opt.width);
        else if (arg == "--height") nextInt(opt.height);
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    const CliOptions opt = ParseArgs(argc, argv);
    if (GpuDevice::GetDeviceCount() == 0) {
        std::cerr << "[ERROR] No GPU device available\n";
        return 1;
    }

    RegisterBuiltinGpuModules();

    auto liveFrameRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto mockBufferPool = std::make_shared<GpuMemoryPool>(0);
    auto src = std::make_shared<MultiStreamSourceModule>("stress_src");
    Config srcCfg;
    srcCfg.Add("perRouteStagingCapacity", 4);
    srcCfg.Add("dispatchWaitMs", 2);
    if (src->Configure(srcCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    std::atomic<bool> faultOpenEnabled{false};
    src->SetReaderFactory([&](std::uint32_t routeId, const StreamRouteConfig& rcfg) {
        MockStreamReaderConfig mcfg;
        mcfg.width = opt.width;
        mcfg.height = opt.height;
        mcfg.fillByte = static_cast<std::uint8_t>(0x10 + (routeId % 16) * 14);
        mcfg.frameIntervalMs = opt.frameIntervalMs;
        mcfg.liveFrameRefs = liveFrameRefs;
        mcfg.bufferPool = mockBufferPool;
        if (rcfg.uri.find("fault_open") != std::string::npos &&
            faultOpenEnabled.load(std::memory_order_acquire)) {
            mcfg.failOpen = true;
        }
        return std::unique_ptr<IStreamReader>(new MockStreamReader(routeId, mcfg));
    });

    auto pre = std::make_shared<GpuPreprocessModule>("stress_pre");
    Config preCfg;
    preCfg.Add("targetWidth", 32);
    preCfg.Add("targetHeight", 32);
    if (pre->Configure(preCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto batcher = std::make_shared<GpuBatcherModule>("stress_batcher", static_cast<std::size_t>(opt.maxBatch));
    Config bCfg;
    bCfg.Add("maxBatchSize", opt.maxBatch);
    bCfg.Add("routeCount", 0);
    bCfg.Add("dynamicRoutes", true);
    bCfg.Add("maxWaitMs", 15);
    if (batcher->Configure(bCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto infer = std::make_shared<GpuInferModule>("stress_infer");
    infer->SetEngine(std::unique_ptr<IInferenceEngine>(new FastMockDetEngine()));

    auto post = std::make_shared<GpuPostprocessModule>("stress_post");
    Config pCfg;
    pCfg.Add("format", std::string("xyxy6"));
    if (post->Configure(pCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto structOut = std::make_shared<GpuStructuredOutputModule>("stress_struct");
    Config sCfg;
    sCfg.Add("routeCount", 0);
    sCfg.Add("modelWidth", 64);
    sCfg.Add("modelHeight", 48);
    if (structOut->Configure(sCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto osd = std::make_shared<GpuTilingOsdModule>("stress_osd");
    Config oCfg;
    oCfg.Add("routeCount", 0);
    oCfg.Add("gridCols", 4);
    oCfg.Add("gridRows", 4);
    oCfg.Add("tileWidth", 64);
    oCfg.Add("tileHeight", 48);
    oCfg.Add("modelWidth", 64);
    oCfg.Add("modelHeight", 48);
    if (osd->Configure(oCfg) != ErrorCode::SUCCESS) {
        return 1;
    }

    auto osdSink = std::make_shared<DrainTrackingOsdSink>("stress_osd_sink");

    std::mutex sinkMu;
    std::condition_variable sinkCv;
    std::unordered_map<std::uint32_t, std::uint64_t> structClosedEpochs;
    std::unordered_map<std::uint64_t, int> firstTrackIdForEpoch;
    std::atomic<std::uint64_t> staleOutputsAtSink{0};
    std::atomic<std::uint64_t> trackIdResetViolations{0};
    std::vector<std::atomic<std::uint64_t>> perRouteFrames(static_cast<std::size_t>(opt.routes + 16));
    for (std::size_t i = 0; i < perRouteFrames.size(); ++i) {
        perRouteFrames[i].store(0, std::memory_order_relaxed);
    }

    structOut->SetCallback([&](const StructuredFrameResult& res) {
        if (res.routeId < perRouteFrames.size()) {
            perRouteFrames[res.routeId].fetch_add(1, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(sinkMu);
        const auto closedIt = structClosedEpochs.find(res.routeId);
        if (closedIt != structClosedEpochs.end() && res.stamp.key.routeEpoch <= closedIt->second) {
            staleOutputsAtSink.fetch_add(1, std::memory_order_relaxed);
        }
        if (!res.trackIds.empty()) {
            auto it = firstTrackIdForEpoch.find(res.stamp.key.routeEpoch);
            if (it == firstTrackIdForEpoch.end()) {
                firstTrackIdForEpoch.emplace(res.stamp.key.routeEpoch, res.trackIds[0]);
                if (res.trackIds[0] != 1) {
                    trackIdResetViolations.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    });
    structOut->SetControlCallback([&](const GpuRouteControlSignal& ctrl) {
        if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
            std::lock_guard<std::mutex> lk(sinkMu);
            auto it = structClosedEpochs.find(ctrl.routeId);
            if (it == structClosedEpochs.end() || ctrl.routeEpoch > it->second) {
                structClosedEpochs[ctrl.routeId] = ctrl.routeEpoch;
            }
            firstTrackIdForEpoch.erase(ctrl.routeEpoch);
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

    auto pipeline = builder.Build(256);
    if (!pipeline) {
        std::cerr << "[ERROR] Failed to build pipeline\n";
        return 1;
    }
    pipeline->GetContext()->WithQueueFullPolicy(QueueFullPolicy::kBlock);
    if (pipeline->Init() != ErrorCode::SUCCESS || pipeline->Start() != ErrorCode::SUCCESS) {
        std::cerr << "[ERROR] Failed to init/start pipeline\n";
        return 1;
    }

    const auto startWall = std::chrono::steady_clock::now();
    std::unordered_map<std::uint32_t, std::uint64_t> lastAssignedEpoch;

    // 1. Bring up all N baseline routes.
    std::atomic<std::uint64_t> addSucceeded{0};
    std::atomic<std::uint64_t> addFailed{0};
    std::atomic<std::uint64_t> removeSucceeded{0};
    std::atomic<std::uint64_t> removeFailed{0};
    std::atomic<std::uint64_t> reloadSucceeded{0};
    std::atomic<std::uint64_t> reloadFailed{0};

    StreamRouteConfig baseCfg;
    baseCfg.uri = "mock://baseline";
    for (int r = 0; r < opt.routes; ++r) {
        std::uint64_t ep = 0;
        if (src->AddRoute(static_cast<std::uint32_t>(r), baseCfg, &ep) != RouteOpStatus::kOk) {
            addFailed.fetch_add(1, std::memory_order_relaxed);
            std::cerr << "[ERROR] Initial AddRoute failed for route " << r << "\n";
            return 1;
        }
        addSucceeded.fetch_add(1, std::memory_order_relaxed);
        lastAssignedEpoch[static_cast<std::uint32_t>(r)] = ep;
    }
    const std::size_t activeAfterInit = src->GetActiveRouteCount();

    std::uint64_t totalOps = 0;
    std::atomic<std::uint64_t> burstOps{0};
    std::uint64_t sameRouteOps = 0;

    // Healthy baseline window on routes [0, routes - faultRoutes) BEFORE fault/hotplug storms.
    const int healthyCount = std::max(1, opt.routes - opt.faultRoutes);
    auto sampleHealthyFps = [&](int windowMs) -> double {
        std::uint64_t before = 0;
        for (int r = 0; r < healthyCount; ++r) {
            before += perRouteFrames[static_cast<std::size_t>(r)].load(std::memory_order_relaxed);
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(windowMs));
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::uint64_t after = 0;
        for (int r = 0; r < healthyCount; ++r) {
            after += perRouteFrames[static_cast<std::size_t>(r)].load(std::memory_order_relaxed);
        }
        return dt > 0.0 ? static_cast<double>(after - before) / dt : 0.0;
    };

    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const double baselineHealthyFps = sampleHealthyFps(1000);

    // 2. Phase A: >= 500 continuous same-route remove+add cycles on a dedicated fault route.
    const std::uint32_t sameRouteId = static_cast<std::uint32_t>(opt.routes - 1);
    for (int c = 0; c < opt.sameRouteCycles; ++c) {
        std::uint64_t ep = 0;
        if (src->RemoveRoute(sameRouteId, 1000) == RouteOpStatus::kOk) {
            removeSucceeded.fetch_add(1, std::memory_order_relaxed);
            ++sameRouteOps;
            ++totalOps;
        } else {
            removeFailed.fetch_add(1, std::memory_order_relaxed);
        }
        if (src->AddRoute(sameRouteId, baseCfg, &ep) == RouteOpStatus::kOk) {
            addSucceeded.fetch_add(1, std::memory_order_relaxed);
            lastAssignedEpoch[sameRouteId] = ep;
            ++sameRouteOps;
            ++totalOps;
        } else {
            addFailed.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // 3. Phase B: >= 5 burst rounds (each simultaneously removing & re-adding 16 routes).
    for (int round = 0; round < opt.burstRounds; ++round) {
        const int startIdx = (round * opt.burstSize) % opt.routes;
        std::vector<std::uint32_t> targets;
        for (int k = 0; k < opt.burstSize; ++k) {
            targets.push_back(static_cast<std::uint32_t>((startIdx + k) % opt.routes));
        }

        std::vector<std::thread> remThreads;
        for (std::size_t k = 0; k < targets.size(); ++k) {
            const std::uint32_t r = targets[k];
            remThreads.emplace_back([&, r]() {
                if (src->RemoveRoute(r, 1000) == RouteOpStatus::kOk) {
                    removeSucceeded.fetch_add(1, std::memory_order_relaxed);
                    burstOps.fetch_add(1, std::memory_order_relaxed);
                } else {
                    removeFailed.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::size_t k = 0; k < remThreads.size(); ++k) {
            remThreads[k].join();
        }

        std::mutex epMu;
        std::vector<std::thread> addThreads;
        for (std::size_t k = 0; k < targets.size(); ++k) {
            const std::uint32_t r = targets[k];
            addThreads.emplace_back([&, r]() {
                std::uint64_t ep = 0;
                if (src->AddRoute(r, baseCfg, &ep) == RouteOpStatus::kOk) {
                    addSucceeded.fetch_add(1, std::memory_order_relaxed);
                    burstOps.fetch_add(1, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(epMu);
                    lastAssignedEpoch[r] = ep;
                } else {
                    addFailed.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::size_t k = 0; k < addThreads.size(); ++k) {
            addThreads[k].join();
        }
    }
    totalOps += burstOps.load(std::memory_order_relaxed);

    // 4. Phase C: Fault isolation + sustained random add/remove/reload until BOTH
    //    `totalOps >= opt.minRandomOps` AND `elapsed >= opt.durationSec`.
    faultOpenEnabled.store(true, std::memory_order_release);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> faultRouteDist(healthyCount, opt.routes - 1);
    std::uniform_int_distribution<int> opDist(0, 2);

    StreamRouteConfig faultCfg = baseCfg;
    faultCfg.uri = "mock://fault_open";

    double healthyDuringFaultFpsSum = 0.0;
    int healthySamples = 0;
    auto lastFpsSample = std::chrono::steady_clock::now();
    std::uint64_t lastHealthyCount = 0;
    for (int r = 0; r < healthyCount; ++r) {
        lastHealthyCount += perRouteFrames[static_cast<std::size_t>(r)].load(std::memory_order_relaxed);
    }

    const double hardMaxDurationSec =
        static_cast<double>(opt.maxDurationSec > 0 ? opt.maxDurationSec : (opt.durationSec + 120));
    bool hitHardTimeout = false;

    while (true) {
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - startWall).count();
        if (elapsed >= hardMaxDurationSec) {
            hitHardTimeout = true;
            std::cerr << "[WARN] Phase C hit hardMaxDurationSec (" << hardMaxDurationSec
                      << "s) with totalOps=" << totalOps << "/" << opt.minRandomOps << "\n";
            break;
        }
        if (elapsed >= static_cast<double>(opt.durationSec) &&
            totalOps >= static_cast<std::uint64_t>(opt.minRandomOps)) {
            break;
        }

        const std::uint32_t r = static_cast<std::uint32_t>(faultRouteDist(rng));
        const int op = opDist(rng);
        if (op == 0) {
            if (src->RemoveRoute(r, 1000) == RouteOpStatus::kOk) {
                removeSucceeded.fetch_add(1, std::memory_order_relaxed);
                ++totalOps;
            } else {
                removeFailed.fetch_add(1, std::memory_order_relaxed);
            }
            std::uint64_t ep = 0;
            const StreamRouteConfig& useCfg = (r % 2 == 0) ? faultCfg : baseCfg;
            if (src->AddRoute(r, useCfg, &ep) == RouteOpStatus::kOk) {
                addSucceeded.fetch_add(1, std::memory_order_relaxed);
                lastAssignedEpoch[r] = ep;
                ++totalOps;
            } else {
                addFailed.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (op == 1) {
            std::uint64_t ep = 0;
            if (src->ReloadRoute(r, baseCfg, 1000, &ep) == RouteOpStatus::kOk) {
                reloadSucceeded.fetch_add(1, std::memory_order_relaxed);
                lastAssignedEpoch[r] = ep;
                totalOps += 2;
            } else {
                reloadFailed.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            if (src->RemoveRoute(r, 1000) == RouteOpStatus::kOk) {
                removeSucceeded.fetch_add(1, std::memory_order_relaxed);
                ++totalOps;
            } else {
                removeFailed.fetch_add(1, std::memory_order_relaxed);
            }
            std::uint64_t ep = 0;
            if (src->AddRoute(r, baseCfg, &ep) == RouteOpStatus::kOk) {
                addSucceeded.fetch_add(1, std::memory_order_relaxed);
                lastAssignedEpoch[r] = ep;
                ++totalOps;
            } else {
                addFailed.fetch_add(1, std::memory_order_relaxed);
            }
        }

        if (opt.opIntervalMs > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(opt.opIntervalMs));
        }

        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - lastFpsSample).count() >= 1000) {
            std::uint64_t curHealthy = 0;
            for (int h = 0; h < healthyCount; ++h) {
                curHealthy += perRouteFrames[static_cast<std::size_t>(h)].load(std::memory_order_relaxed);
            }
            const double dt = std::chrono::duration<double>(now - lastFpsSample).count();
            if (dt > 0.0) {
                healthyDuringFaultFpsSum += static_cast<double>(curHealthy - lastHealthyCount) / dt;
                ++healthySamples;
            }
            lastHealthyCount = curHealthy;
            lastFpsSample = now;
        }
    }

    const std::size_t activeBeforeDrain = src->GetActiveRouteCount();

    const double avgHealthyDuringFaultFps =
        healthySamples > 0 ? (healthyDuringFaultFpsSum / static_cast<double>(healthySamples)) : baselineHealthyFps;
    const double healthyFpsDeltaPct =
        baselineHealthyFps > 0.0
            ? (std::abs(avgHealthyDuringFaultFps - baselineHealthyFps) / baselineHealthyFps) * 100.0
            : 100.0;

    // 5. Exact §3.5 FrameRef = 0 measurement point:
    //    Remove ALL active routes, wait until BOTH StructuredOutput AND OSD sinks
    //    have processed every kRouteRemoved signal and GPU completionEvents are kReady,
    //    then read liveFrameRefs BEFORE Stop()/DeInit().
    for (int r = 0; r < opt.routes; ++r) {
        if (src->RemoveRoute(static_cast<std::uint32_t>(r), 1000) == RouteOpStatus::kOk) {
            removeSucceeded.fetch_add(1, std::memory_order_relaxed);
        } else {
            removeFailed.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const std::size_t activeAfterDrain = src->GetActiveRouteCount();

    {
        std::unique_lock<std::mutex> lk(sinkMu);
        sinkCv.wait_for(lk, std::chrono::seconds(10), [&]() {
            for (const auto& kv : lastAssignedEpoch) {
                const auto it = structClosedEpochs.find(kv.first);
                if (it == structClosedEpochs.end() || it->second < kv.second) {
                    return false;
                }
            }
            return true;
        });
    }
    osdSink->WaitAllClosed(lastAssignedEpoch, std::chrono::milliseconds(10000));
    osdSink->SyncAndReleaseLastEvent();

    // Send one sentinel control round-trip so GpuModuleBase::ReapRetainedInputs()
    // reaps any kReady input buffer retained by the final batch before Stop().
    {
        std::uint64_t sentinelEp = 0;
        const std::uint32_t sentinelRoute = static_cast<std::uint32_t>(opt.routes + 100);
        if (src->AddRoute(sentinelRoute, faultCfg, &sentinelEp) == RouteOpStatus::kOk) {
            src->RemoveRoute(sentinelRoute, 1000);
            std::unordered_map<std::uint32_t, std::uint64_t> sentMap;
            sentMap[sentinelRoute] = sentinelEp;
            osdSink->WaitAllClosed(sentMap, std::chrono::milliseconds(5000));
        }
    }

    const auto drainDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < drainDeadline &&
           liveFrameRefs->load(std::memory_order_acquire) != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const std::int64_t liveRefsAfterDrain = liveFrameRefs->load(std::memory_order_acquire);

    // 6. Stop + DeInit and verify post-teardown FrameRef == 0.
    const ErrorCode stopCode = pipeline->Stop();
    const ErrorCode deinitCode = pipeline->DeInit();
    mockBufferPool.reset();
    const std::int64_t liveRefsAfterDeinit = liveFrameRefs->load(std::memory_order_acquire);
    const double totalElapsedSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startWall).count();

    const std::uint64_t expectedBurstOps =
        static_cast<std::uint64_t>(2) * static_cast<std::uint64_t>(opt.burstRounds) *
        static_cast<std::uint64_t>(opt.burstSize);
    const std::uint64_t expectedSameRouteOps =
        static_cast<std::uint64_t>(2) * static_cast<std::uint64_t>(opt.sameRouteCycles);
    const std::uint64_t totalFailedOps =
        addFailed.load(std::memory_order_relaxed) +
        removeFailed.load(std::memory_order_relaxed) +
        reloadFailed.load(std::memory_order_relaxed);
    const std::uint64_t burstOpsVal = burstOps.load(std::memory_order_relaxed);

    const bool gateLifecycle = (stopCode == ErrorCode::SUCCESS) && (deinitCode == ErrorCode::SUCCESS);
    const bool gateNoStale = (staleOutputsAtSink.load(std::memory_order_relaxed) == 0);
    const bool gateTrackReset = (trackIdResetViolations.load(std::memory_order_relaxed) == 0);
    const bool gateFrameRefs = (liveRefsAfterDrain == 0) && (liveRefsAfterDeinit == 0);
    const bool gateFps = (baselineHealthyFps > 0.0) && (healthyFpsDeltaPct <= opt.maxHealthyFpsDeltaPct);
    const bool gateOps = (!hitHardTimeout) &&
                         (totalFailedOps == 0) &&
                         (totalOps >= static_cast<std::uint64_t>(opt.minRandomOps)) &&
                         (burstOpsVal >= expectedBurstOps) &&
                         (sameRouteOps >= expectedSameRouteOps) &&
                         (activeAfterInit == static_cast<std::size_t>(opt.routes)) &&
                         (activeBeforeDrain == static_cast<std::size_t>(opt.routes)) &&
                         (activeAfterDrain == 0u);

    std::cout << "=== NexusFlow-GPU v0.2.0 Hotplug Stress Summary ===\n"
              << "routes=" << opt.routes
              << " maxBatch=" << opt.maxBatch
              << " elapsedSec=" << totalElapsedSec << "\n"
              << "totalOps=" << totalOps
              << " opsPerSec=" << (totalElapsedSec > 0.0 ? static_cast<double>(totalOps) / totalElapsedSec : 0.0)
              << " burstRounds=" << opt.burstRounds
              << " burstOps=" << burstOpsVal << "/" << expectedBurstOps
              << " sameRouteCycles=" << opt.sameRouteCycles
              << " sameRouteOps=" << sameRouteOps << "/" << expectedSameRouteOps << "\n"
              << "addOk=" << addSucceeded.load(std::memory_order_relaxed)
              << " addFail=" << addFailed.load(std::memory_order_relaxed)
              << " removeOk=" << removeSucceeded.load(std::memory_order_relaxed)
              << " removeFail=" << removeFailed.load(std::memory_order_relaxed)
              << " reloadOk=" << reloadSucceeded.load(std::memory_order_relaxed)
              << " reloadFail=" << reloadFailed.load(std::memory_order_relaxed) << "\n"
              << "activeAfterInit=" << activeAfterInit
              << " activeBeforeDrain=" << activeBeforeDrain
              << " activeAfterDrain=" << activeAfterDrain << "\n"
              << "structEmittedFrames=" << structOut->GetTotalEmittedFrames()
              << " osdRenderedFrames=" << osd->GetTotalRenderedFrames()
              << " nextRouteEpoch=" << src->PeekNextRouteEpoch() << "\n"
              << "staleOutputsAtSink=" << staleOutputsAtSink.load(std::memory_order_relaxed)
              << " trackIdResetViolations=" << trackIdResetViolations.load(std::memory_order_relaxed) << "\n"
              << "liveFrameRefsAfterDrain=" << liveRefsAfterDrain
              << " liveFrameRefsAfterDeinit=" << liveRefsAfterDeinit << "\n"
              << "healthyBaselineFps=" << baselineHealthyFps
              << " healthyDuringFaultFps=" << avgHealthyDuringFaultFps
              << " healthyFpsDeltaPct=" << healthyFpsDeltaPct
              << " (gate<=" << opt.maxHealthyFpsDeltaPct << "%)\n"
              << "stopCode=" << static_cast<int>(stopCode)
              << " deinitCode=" << static_cast<int>(deinitCode) << "\n"
              << "gates: lifecycle=" << (gateLifecycle ? "PASS" : "FAIL")
              << " noStale=" << (gateNoStale ? "PASS" : "FAIL")
              << " trackReset=" << (gateTrackReset ? "PASS" : "FAIL")
              << " frameRefs=" << (gateFrameRefs ? "PASS" : "FAIL")
              << " healthyFps=" << (gateFps ? "PASS" : "FAIL")
              << " opsAndRoutes=" << (gateOps ? "PASS" : "FAIL") << "\n";

    const bool ok = gateLifecycle && gateNoStale && gateTrackReset && gateFrameRefs && gateFps && gateOps;
    return ok ? 0 : 2;
}

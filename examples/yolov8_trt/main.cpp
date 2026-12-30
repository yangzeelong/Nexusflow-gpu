#include <nexusflow_gpu/GpuExtension.hpp>

#include "core/GpuDevice.hpp"
#include "core/GpuMemoryPool.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace nexusflow;
using namespace nexusflow::gpu;

namespace {

const char* CocoClassName(int classId) {
    static const char* const kNames[80] = {
        "person",        "bicycle",      "car",
        "motorcycle",    "airplane",     "bus",
        "train",         "truck",        "boat",
        "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench",        "bird",
        "cat",           "dog",          "horse",
        "sheep",         "cow",          "elephant",
        "bear",          "zebra",        "giraffe",
        "backpack",      "umbrella",     "handbag",
        "tie",           "suitcase",     "frisbee",
        "skis",          "snowboard",    "sports ball",
        "kite",          "baseball bat", "baseball glove",
        "skateboard",    "surfboard",    "tennis racket",
        "bottle",        "wine glass",   "cup",
        "fork",          "knife",        "spoon",
        "bowl",          "banana",       "apple",
        "sandwich",      "orange",       "broccoli",
        "carrot",        "hot dog",      "pizza",
        "donut",         "cake",         "chair",
        "couch",         "potted plant", "bed",
        "dining table",  "toilet",       "tv",
        "laptop",        "mouse",        "remote",
        "keyboard",      "cell phone",   "microwave",
        "oven",          "toaster",      "sink",
        "refrigerator",  "book",         "clock",
        "vase",          "scissors",     "teddy bear",
        "hair drier",    "toothbrush",
    };
    if (classId >= 0 && classId < 80) {
        return kNames[classId];
    }
    return "unknown";
}

std::int64_t NowUs() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

struct BenchmarkState {
    int warmupFrames = 50;
    int measuredFrames = 500;
    std::atomic<int> received{0};
    std::promise<void> warmupDone;
    std::promise<void> allDone;
    std::mutex mutex;
    FrameResult sampleResult;
    bool hasSampleResult = false;
    std::int64_t measureStartUs = 0;
    std::int64_t measureEndUs = 0;
};

BenchmarkState* g_bench = nullptr;

class YoloPassiveSource : public Module {
public:
    explicit YoloPassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class YoloDetectionSink : public Module {
public:
    explicit YoloDetectionSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        const auto* batch = inputMessage.BorrowPtr<FrameResultBatch>();
        if (batch == nullptr || g_bench == nullptr) {
            return;
        }
        const std::int64_t nowUs = NowUs();
        for (std::size_t i = 0; i < batch->size(); ++i) {
            const FrameResult& fr = (*batch)[i];
            const int idx = g_bench->received.fetch_add(1) + 1;

            if (idx == g_bench->warmupFrames) {
                g_bench->warmupDone.set_value();
                continue;
            }

            if (idx > g_bench->warmupFrames) {
                std::lock_guard<std::mutex> lock(g_bench->mutex);
                if (!g_bench->hasSampleResult) {
                    g_bench->sampleResult = fr;
                    g_bench->sampleResult.ReleaseImageRef();
                    g_bench->hasSampleResult = true;
                }
                g_bench->measureEndUs = nowUs;
                if (idx == g_bench->warmupFrames + g_bench->measuredFrames) {
                    g_bench->allDone.set_value();
                }
            }
        }
    }
};

bool LoadRawFile(const std::string& path, std::vector<std::uint8_t>& out, std::size_t expectedBytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    out.resize(expectedBytes);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expectedBytes));
    return static_cast<std::size_t>(f.gcount()) == expectedBytes;
}

}  // namespace

int main(int argc, char** argv) {
    std::string yamlPath = "examples/yolov8_trt/pipeline.yaml";
    std::string imagePath = "third_party/bus_640x640.rgb";
    int width = 640;
    int height = 640;
    int warmupFrames = 50;
    int measuredFrames = 500;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--yaml" && i + 1 < argc) {
            yamlPath = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            imagePath = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            height = std::atoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmupFrames = std::atoi(argv[++i]);
        } else if (arg == "--frames" && i + 1 < argc) {
            measuredFrames = std::atoi(argv[++i]);
        } else if (i == 1 && arg.find("--") != 0) {
            yamlPath = arg;
        }
    }

    RegisterBuiltinGpuModules();
    if (!ModelBackendFactory::GetInstance().HasBackend("tensorrt")) {
        LOG_ERROR("TensorRT backend is not enabled. Rebuild with -DNF_GPU_ENABLE_CUDA=ON -DNF_GPU_ENABLE_TENSORRT=ON");
        return 1;
    }

    ModuleFactory::GetInstance().Register<YoloPassiveSource>("YoloPassiveSource");
    ModuleFactory::GetInstance().Register<YoloDetectionSink>("YoloDetectionSink");

    const std::size_t frameBytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    std::vector<std::uint8_t> rgbHost;
    bool usingRealImage = LoadRawFile(imagePath, rgbHost, frameBytes);
    if (!usingRealImage) {
        LOG_WARN("Raw image '{}' ({} bytes) not found; falling back to synthetic frame", imagePath, frameBytes);
        rgbHost.assign(frameBytes, 128);
    } else {
        LOG_INFO("Loaded real RGB24 image '{}' ({}x{}, {} bytes)", imagePath, width, height, frameBytes);
    }

    BenchmarkState bench;
    bench.warmupFrames = warmupFrames;
    bench.measuredFrames = measuredFrames;
    g_bench = &bench;

    ErrorCode err = ErrorCode::SUCCESS;
    auto pipeline = Pipeline::CreateFromYaml(yamlPath, &err);
    if (!pipeline) {
        LOG_ERROR("Failed to create pipeline from '{}'", yamlPath);
        return 1;
    }
    if (pipeline->Init() != ErrorCode::SUCCESS || pipeline->Start() != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to Init/Start pipeline");
        return 1;
    }

    auto warmupFuture = bench.warmupDone.get_future();
    auto allFuture = bench.allDone.get_future();

    GpuMemoryPool pool(0);

    LOG_INFO("Running {} warmup frames + {} measured frames...", warmupFrames, measuredFrames);
    for (int f = 1; f <= warmupFrames; ++f) {
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(f);
        frame.width = width;
        frame.height = height;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = pool.Acquire(frameBytes, MemoryType::kDevice);
        frame.buffer->CopyFromHost(rgbHost.data(), frameBytes);
        pipeline->Push("Source", MakeMessage(std::move(frame)));
    }
    warmupFuture.wait_for(std::chrono::seconds(30));

    pipeline->GetContext()->GetMetrics().Reset();
    bench.measureStartUs = NowUs();

    for (int f = 1; f <= measuredFrames; ++f) {
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(warmupFrames + f);
        frame.ptsUs = NowUs();
        frame.width = width;
        frame.height = height;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = pool.Acquire(frameBytes, MemoryType::kDevice);
        frame.buffer->CopyFromHost(rgbHost.data(), frameBytes);
        pipeline->Push("Source", MakeMessage(std::move(frame)));
    }

    if (allFuture.wait_for(std::chrono::seconds(60)) != std::future_status::ready) {
        LOG_ERROR("Timed out waiting for measured frames to complete");
        pipeline->Stop();
        pipeline->DeInit();
        return 1;
    }

    const double wallMs = static_cast<double>(bench.measureEndUs - bench.measureStartUs) / 1000.0;
    const double fps = (wallMs > 0.0) ? (static_cast<double>(measuredFrames) * 1000.0 / wallMs) : 0.0;

    pipeline->Stop();

    std::cout << "\n================ YOLOv8n TensorRT Real Flow Results ================\n";
    std::cout << "Device         : " << GpuDevice::GetDeviceInfo(0).name << "\n";
    std::cout << "Input Image    : " << (usingRealImage ? imagePath : "synthetic") << " (" << width << "x" << height
              << " RGB8)\n";
    std::cout << "Measured       : " << measuredFrames << " frames (after " << warmupFrames << " warmup)\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Wall Time      : " << wallMs << " ms\n";
    std::cout << "Throughput     : " << fps << " FPS (" << (wallMs / measuredFrames) << " ms/frame)\n";

    std::cout << "\nSample Detections (Frame #" << bench.sampleResult.stamp.key.frameIndex << ", "
              << bench.sampleResult.objects.size() << " objects):\n";
    for (std::size_t i = 0; i < bench.sampleResult.objects.size(); ++i) {
        const ObjectInfo& obj = bench.sampleResult.objects[i];
        std::cout << "  [" << i << "] " << CocoClassName(obj.classId) << " (id=" << obj.classId
                  << ") score=" << std::setprecision(3) << obj.score << std::setprecision(1) << " box=(" << obj.box.x1
                  << ", " << obj.box.y1 << ", " << obj.box.x2 << ", " << obj.box.y2 << ")\n";
    }

    std::cout << "\nModule Metrics (Steady-State Window):\n";
    auto& metrics = pipeline->GetContext()->GetMetrics();
    Summary batchLatency;
    if (metrics.GetSummary("Infer.batchLatencyMs", batchLatency)) {
        std::cout << "  " << std::left << std::setw(28) << batchLatency.name << std::right << std::setprecision(3)
                  << "avg=" << batchLatency.average << " ms  p95=" << batchLatency.p95
                  << " ms  p99=" << batchLatency.p99 << " ms  (items=" << batchLatency.itemsTotal << ")\n";
    }

    auto poolStats = pool.GetStats();
    std::cout << "\nMemoryPool Stats:\n";
    std::cout << "  allocations=" << poolStats.allocationsTotal << "  hits=" << poolStats.hitsTotal
              << "  recycled=" << poolStats.recycledTotal << "  inUse=" << poolStats.inUseBuffers
              << "  peakMiB=" << std::setprecision(2)
              << (static_cast<double>(poolStats.peakInUseBytes) / (1024.0 * 1024.0)) << "\n";
    std::cout << "====================================================================\n";

    pipeline->DeInit();
    return 0;
}

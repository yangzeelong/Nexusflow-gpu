#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>
#include <nexusflow_gpu/inference/TensorRtInferenceEngine.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include "cuda/GpuKernels.hpp"

#include <nexusflow/Logging.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace nexusflow;
using namespace nexusflow::gpu;

namespace {

std::int64_t NowUs() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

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
    std::string enginePath = "third_party/yolov8n.engine";
    std::string imagePath = "third_party/bus_640x640.rgb";
    int width = 640;
    int height = 640;
    int warmupFrames = 50;
    int measuredFrames = 500;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--engine" && i + 1 < argc) {
            enginePath = argv[++i];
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
        }
    }

    const std::size_t frameBytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
    std::vector<std::uint8_t> rgbHost;
    if (!LoadRawFile(imagePath, rgbHost, frameBytes)) {
        LOG_ERROR("Failed to read raw RGB image '{}' ({} bytes)", imagePath, frameBytes);
        return 1;
    }

    ScopedDeviceGuard devGuard(0);
    auto stream = GpuStream::Create(0);
    cudaStream_t rawStream = static_cast<cudaStream_t>(stream->NativeHandle());

    TensorRtInferenceEngine engine;
    InferenceEngineConfig cfg;
    cfg.modelPath = enginePath;
    cfg.deviceId = 0;
    cfg.maxBatchSize = 1;
    if (engine.Load(cfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to load TensorRT engine '{}'", enginePath);
        return 1;
    }

    GpuMemoryPool pool(0);
    const int dstW = 640;
    const int dstH = 640;
    const float scale = 1.0f / 255.0f;
    const float mean[3] = {0.0f, 0.0f, 0.0f};
    const float invStd[3] = {1.0f, 1.0f, 1.0f};
    const std::size_t tensorBytes =
        3u * static_cast<std::size_t>(dstW) * static_cast<std::size_t>(dstH) * sizeof(float);

    // Pre-allocate decode buffers for YOLOv8 [1, 84, 8400]
    const std::size_t kAnchors = 8400;
    const std::size_t kChannels = 84;
    auto candBuf = GpuBuffer::Allocate(kAnchors * 6u * sizeof(float), 0, MemoryType::kDevice);
    auto countBuf = GpuBuffer::Allocate(sizeof(unsigned int), 0, MemoryType::kDevice);

    std::vector<Detection> lastDets;

    auto runOneFrame = [&]() {
        // 1. Ingest H2D (same as NexusFlow Source push)
        auto frameBuf = pool.Acquire(frameBytes, MemoryType::kDevice);
        frameBuf->CopyFromHost(rgbHost.data(), frameBytes);

        // 2. CUDA Preprocess (1920x1080 or 640x640 RGB8 -> 640x640 FP32 NCHW)
        auto inBuf = pool.Acquire(tensorBytes, MemoryType::kDevice);
        nexusflow::gpu::cuda::LaunchPreprocess(static_cast<const std::uint8_t*>(frameBuf->Data()),
                                               width,
                                               height,
                                               static_cast<std::size_t>(width) * 3u,
                                               3,
                                               false,
                                               static_cast<float*>(inBuf->Data()),
                                               dstW,
                                               dstH,
                                               scale,
                                               mean,
                                               invStd,
                                               rawStream);

        GpuTensor inTensor;
        inTensor.name = "images";
        inTensor.shape = {1, 3, dstH, dstW};
        inTensor.dtype = DataType::kFloat32;
        inTensor.buffer = inBuf;

        // 3. TensorRT FP16 Inference
        std::vector<GpuTensor> outputs;
        engine.InferAsync({inTensor}, outputs, *stream);

        // 4. CUDA YOLOv8 Decode + Host NMS (matching GpuPostprocessModule)
        cudaMemsetAsync(countBuf->Data(), 0, sizeof(unsigned int), rawStream);
        nexusflow::gpu::cuda::LaunchDecodeYoloV8(static_cast<const float*>(outputs[0].buffer->Data()),
                                                 1,
                                                 kChannels,
                                                 kAnchors,
                                                 0.25f,
                                                 static_cast<float*>(candBuf->Data()),
                                                 static_cast<unsigned int*>(countBuf->Data()),
                                                 rawStream);

        unsigned int candCount = 0;
        cudaMemcpyAsync(&candCount, countBuf->Data(), sizeof(unsigned int), cudaMemcpyDeviceToHost, rawStream);
        stream->Synchronize();

        std::vector<Detection> raw;
        if (candCount > 0) {
            if (candCount > kAnchors) {
                candCount = static_cast<unsigned int>(kAnchors);
            }
            std::vector<float> hostCands(static_cast<std::size_t>(candCount) * 6u);
            cudaMemcpyAsync(
                hostCands.data(), candBuf->Data(), hostCands.size() * sizeof(float), cudaMemcpyDeviceToHost, rawStream);
            stream->Synchronize();
            raw.reserve(candCount);
            for (unsigned int i = 0; i < candCount; ++i) {
                const float* row = &hostCands[static_cast<std::size_t>(i) * 6u];
                Detection d;
                d.box.x1 = row[0];
                d.box.y1 = row[1];
                d.box.x2 = row[2];
                d.box.y2 = row[3];
                d.score = row[4];
                d.classId = static_cast<int>(std::lround(row[5]));
                raw.push_back(d);
            }
        }
        lastDets = GpuPostprocessModule::ApplyNms(raw, 0.25f, 0.45f, 100);
    };

    for (int f = 0; f < warmupFrames; ++f) {
        runOneFrame();
    }

    const std::int64_t t0 = NowUs();
    for (int f = 0; f < measuredFrames; ++f) {
        runOneFrame();
    }
    const std::int64_t t1 = NowUs();

    const double wallMs = static_cast<double>(t1 - t0) / 1000.0;
    const double fps = (wallMs > 0.0) ? (static_cast<double>(measuredFrames) * 1000.0 / wallMs) : 0.0;

    std::cout << "\n================ RAW Serial Baseline (No NexusFlow) ================\n";
    std::cout << "Device         : " << GpuDevice::GetDeviceInfo(0).name << "\n";
    std::cout << "Input Image    : " << imagePath << " (" << width << "x" << height << " RGB8)\n";
    std::cout << "Measured       : " << measuredFrames << " frames (after " << warmupFrames << " warmup)\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Wall Time      : " << wallMs << " ms\n";
    std::cout << "Throughput     : " << fps << " FPS (" << (wallMs / measuredFrames) << " ms/frame)\n";
    std::cout << "Detections     : " << lastDets.size() << " objects\n";
    auto stats = pool.GetStats();
    std::cout << "MemoryPool     : allocations=" << stats.allocationsTotal << " hits=" << stats.hitsTotal
              << " inUse=" << stats.inUseBuffers
              << " peakMiB=" << (static_cast<double>(stats.peakInUseBytes) / (1024.0 * 1024.0)) << "\n";
    std::cout << "====================================================================\n";

    engine.Unload();
    return 0;
}

#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#include "../src/cuda/GpuKernels.hpp"
#endif

using namespace nexusflow::gpu;

namespace {

struct BenchConfig {
    const char* label;
    std::size_t candidates;
    std::size_t classes;
    std::size_t maxDetections;
    int repeats;
};

void GenerateCandidates(std::size_t n,
                        std::size_t classes,
                        std::vector<Detection>& raw,
                        std::vector<float>& rows) {
    raw.clear();
    rows.clear();
    raw.reserve(n);
    rows.reserve(n * 6u);

    std::uint32_t state = 0x12345678u;
    auto nextFloat = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>((state >> 8) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    };

    for (std::size_t i = 0; i < n; ++i) {
        const float cx = nextFloat() * 640.0f;
        const float cy = nextFloat() * 640.0f;
        const float w = 24.0f + nextFloat() * 140.0f;
        const float h = 24.0f + nextFloat() * 140.0f;
        const float score = nextFloat();
        const int cls = static_cast<int>(nextFloat() * static_cast<float>(classes)) % static_cast<int>(classes);

        Detection det;
        det.box.x1 = cx - 0.5f * w;
        det.box.y1 = cy - 0.5f * h;
        det.box.x2 = cx + 0.5f * w;
        det.box.y2 = cy + 0.5f * h;
        det.score = score;
        det.classId = cls;
        raw.push_back(det);

        rows.push_back(det.box.x1);
        rows.push_back(det.box.y1);
        rows.push_back(det.box.x2);
        rows.push_back(det.box.y2);
        rows.push_back(score);
        rows.push_back(static_cast<float>(cls));
    }
}

double TimeCpuNms(const std::vector<Detection>& raw,
                  float scoreThreshold,
                  float iouThreshold,
                  std::size_t maxDetections,
                  int repeats,
                  std::size_t& keptOut) {
    for (int i = 0; i < 3; ++i) {
        keptOut = GpuPostprocessModule::ApplyNms(raw, scoreThreshold, iouThreshold, maxDetections).size();
    }
    std::size_t keptSum = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        keptSum += GpuPostprocessModule::ApplyNms(raw, scoreThreshold, iouThreshold, maxDetections).size();
    }
    const auto t1 = std::chrono::steady_clock::now();
    keptOut = keptSum / static_cast<std::size_t>(repeats);
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(repeats);
}

#if NF_GPU_HAS_CUDA
struct GpuTiming {
    double kernelMs = 0.0;
    double endToEndMs = 0.0;
    std::size_t kept = 0;
    std::vector<Detection> detections;
};

bool RunGpuNms(const std::vector<float>& rows,
               float scoreThreshold,
               float iouThreshold,
               std::size_t maxDetections,
               int repeats,
               GpuTiming& out) {
    const std::size_t n = rows.size() / 6u;
    const std::size_t keptBytes = maxDetections * 6u * sizeof(float);
    const std::size_t workspaceBytes = cuda::NmsWorkspaceBytes(1, n, maxDetections);

    float* dCandidates = nullptr;
    unsigned int* dCount = nullptr;
    float* dKept = nullptr;
    unsigned int* dKeptCount = nullptr;
    void* dWorkspace = nullptr;
    const unsigned int hostCount = static_cast<unsigned int>(n);

    auto cleanup = [&]() {
        if (dCandidates) cudaFree(dCandidates);
        if (dCount) cudaFree(dCount);
        if (dKept) cudaFree(dKept);
        if (dKeptCount) cudaFree(dKeptCount);
        if (dWorkspace) cudaFree(dWorkspace);
    };

    if (cudaMalloc(&dCandidates, rows.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dCount, sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc(&dKept, keptBytes) != cudaSuccess ||
        cudaMalloc(&dKeptCount, sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc(&dWorkspace, workspaceBytes) != cudaSuccess) {
        cleanup();
        return false;
    }

    if (cudaMemcpy(dCandidates, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dCount, &hostCount, sizeof(hostCount), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
    }

    auto launch = [&]() {
        return cuda::LaunchNms(dCandidates,
                               dCount,
                               n * 6u,
                               1,
                               n,
                               scoreThreshold,
                               iouThreshold,
                               maxDetections,
                               dKept,
                               dKeptCount,
                               dWorkspace,
                               workspaceBytes,
                               0);
    };

    for (int i = 0; i < 10; ++i) {
        if (launch() != cudaSuccess) {
            cleanup();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        return false;
    }

    // Kernel throughput: back-to-back launches, one sync at the end.
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        if (launch() != cudaSuccess) {
            cleanup();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        return false;
    }
    auto t1 = std::chrono::steady_clock::now();
    out.kernelMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(repeats);

    // End-to-end per call: launch + copy kept results back + sync.
    std::vector<float> hostKept(maxDetections * 6u, 0.0f);
    unsigned int hostKeptCount = 0;
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        if (launch() != cudaSuccess ||
            cudaMemcpyAsync(&hostKeptCount, dKeptCount, sizeof(unsigned int), cudaMemcpyDeviceToHost, 0) != cudaSuccess ||
            cudaMemcpyAsync(hostKept.data(), dKept, keptBytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess ||
            cudaStreamSynchronize(0) != cudaSuccess) {
            cleanup();
            return false;
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    out.endToEndMs = std::chrono::duration<double, std::milli>(t3 - t2).count() / static_cast<double>(repeats);

    const std::size_t kept = std::min<std::size_t>(static_cast<std::size_t>(hostKeptCount), maxDetections);
    out.kept = kept;
    out.detections.clear();
    out.detections.reserve(kept);
    for (std::size_t i = 0; i < kept; ++i) {
        const float* row = &hostKept[i * 6u];
        Detection det;
        det.box.x1 = row[0];
        det.box.y1 = row[1];
        det.box.x2 = row[2];
        det.box.y2 = row[3];
        det.score = row[4];
        det.classId = static_cast<int>(std::lround(row[5]));
        out.detections.push_back(det);
    }

    cleanup();
    return true;
}
#endif

} // namespace

int main() {
    const float scoreThreshold = 0.25f;
    const float iouThreshold = 0.45f;

    const BenchConfig configs[] = {
        {"N=1000  classes=80  maxDet=100", 1000, 80, 100, 200},
        {"N=8400  classes=80  maxDet=100", 8400, 80, 100, 50},
        {"N=8400  classes=1   maxDet=100", 8400, 1, 100, 50},
        {"N=20000 classes=80  maxDet=300", 20000, 80, 300, 20},
    };

#if NF_GPU_HAS_CUDA
    const GpuDeviceInfo info = GpuDevice::GetDeviceInfo(0);
    std::printf("NMS A/B benchmark (device: %s, CUDA=%s)\n",
                info.name.c_str(), GpuDevice::HasHardwareDevice() ? "hardware" : "none");
#else
    std::printf("NMS A/B benchmark (CUDA disabled, CPU only)\n");
#endif
    std::printf("scoreThreshold=%.2f nmsIouThreshold=%.2f\n\n", scoreThreshold, iouThreshold);
    std::printf("%-32s %8s %9s %10s %14s %13s %12s %10s\n",
                "config", "kept", "CPU(ms)", "GPU-kern(ms)", "GPU-e2e(ms)", "speedup(e2e)", "speedup(kern)", "parity");

    for (const BenchConfig& cfg : configs) {
        std::vector<Detection> raw;
        std::vector<float> rows;
        GenerateCandidates(cfg.candidates, cfg.classes, raw, rows);

        std::size_t cpuKept = 0;
        const double cpuMs = TimeCpuNms(raw, scoreThreshold, iouThreshold, cfg.maxDetections, cfg.repeats, cpuKept);
        const auto cpuDetections = GpuPostprocessModule::ApplyNms(raw, scoreThreshold, iouThreshold, cfg.maxDetections);

#if NF_GPU_HAS_CUDA
        GpuTiming gpu;
        if (!RunGpuNms(rows, scoreThreshold, iouThreshold, cfg.maxDetections, cfg.repeats, gpu)) {
            std::printf("%-32s GPU benchmark failed\n", cfg.label);
            continue;
        }
        bool parity = (gpu.kept == cpuDetections.size());
        if (parity) {
            for (std::size_t i = 0; i < cpuDetections.size(); ++i) {
                const Detection& a = cpuDetections[i];
                const Detection& b = gpu.detections[i];
                if (a.classId != b.classId || a.score != b.score ||
                    a.box.x1 != b.box.x1 || a.box.y1 != b.box.y1 ||
                    a.box.x2 != b.box.x2 || a.box.y2 != b.box.y2) {
                    parity = false;
                    break;
                }
            }
        }
        std::printf("%-32s %8zu %9.4f %10.4f %14.4f %13.2fx %12.2fx %10s\n",
                    cfg.label,
                    cpuKept,
                    cpuMs,
                    gpu.kernelMs,
                    gpu.endToEndMs,
                    gpu.endToEndMs > 0.0 ? cpuMs / gpu.endToEndMs : 0.0,
                    gpu.kernelMs > 0.0 ? cpuMs / gpu.kernelMs : 0.0,
                    parity ? "OK" : "MISMATCH");
#else
        (void)cpuDetections;
        std::printf("%-32s %8zu %9.4f %10s %14s %13s %12s %10s\n",
                    cfg.label, cpuKept, cpuMs, "n/a", "n/a", "n/a", "n/a", "n/a");
#endif
    }

    return 0;
}

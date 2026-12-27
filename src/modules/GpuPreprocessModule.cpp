#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#include "../cuda/GpuKernels.hpp"
#endif

namespace nexusflow {
namespace gpu {

namespace {

int ChannelsForFormat(PixelFormat fmt) {
    switch (fmt) {
        case PixelFormat::kRGB8:
        case PixelFormat::kBGR8:
            return 3;
        case PixelFormat::kRGBA8:
        case PixelFormat::kBGRA8:
            return 4;
        default:
            return 0;
    }
}

} // namespace

GpuPreprocessModule::GpuPreprocessModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricPreprocessedTotal(GetModuleName() + ".preprocessedTotal"),
      m_metricPreprocessMs(GetModuleName() + ".preprocessMs") {}

ErrorCode GpuPreprocessModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    m_targetWidth = config.GetValueOrDefault<int>("targetWidth", m_targetWidth);
    m_targetHeight = config.GetValueOrDefault<int>("targetHeight", m_targetHeight);
    m_swapRB = config.GetValueOrDefault<bool>("swapRB", m_swapRB);
    m_scale = config.GetValueOrDefault<float>("scale", m_scale);
    m_mean[0] = config.GetValueOrDefault<float>("meanR", m_mean[0]);
    m_mean[1] = config.GetValueOrDefault<float>("meanG", m_mean[1]);
    m_mean[2] = config.GetValueOrDefault<float>("meanB", m_mean[2]);
    m_std[0] = config.GetValueOrDefault<float>("stdR", m_std[0]);
    m_std[1] = config.GetValueOrDefault<float>("stdG", m_std[1]);
    m_std[2] = config.GetValueOrDefault<float>("stdB", m_std[2]);
    m_outputName = config.GetValueOrDefault<std::string>("outputName", m_outputName);

    if (m_targetWidth <= 0 || m_targetHeight <= 0 ||
        m_std[0] == 0.0f || m_std[1] == 0.0f || m_std[2] == 0.0f) {
        LOG_ERROR("GpuPreprocessModule '{}': invalid target size ({}x{}) or zero std",
                  GetModuleName(), m_targetWidth, m_targetHeight);
        return ErrorCode::FAILURE;
    }
    return ErrorCode::SUCCESS;
}

ErrorCode GpuPreprocessModule::OnGpuInit() {
    m_outputPool.reset(new GpuMemoryPool(GetDeviceId()));
    return ErrorCode::SUCCESS;
}

ErrorCode GpuPreprocessModule::OnGpuDeInit() {
    m_outputPool.reset();
    return ErrorCode::SUCCESS;
}

void GpuPreprocessModule::ProcessGpu(Message& inputMessage, GpuStream& stream) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        Broadcast(MakeMessage(*ctrl, GetModuleName()));
        return;
    }

    if (!inputMessage.HasType<GpuFrame>()) {
        LOG_WARN("GpuPreprocessModule '{}': ignoring unsupported message ({})",
                 GetModuleName(), inputMessage.ToString());
        return;
    }

    const auto& frame = inputMessage.Borrow<GpuFrame>();
    if (!frame.IsValid() || frame.width <= 0 || frame.height <= 0) {
        throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() + "' received invalid GpuFrame");
    }

    const int channels = ChannelsForFormat(frame.format);
    if (channels == 0) {
        throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() + "' unsupported pixel format");
    }

    auto t0 = std::chrono::steady_clock::now();

    RequireInputReady(frame.readyEvent);

    const std::size_t rowStride = (frame.pitch > 0)
                                      ? static_cast<std::size_t>(frame.pitch)
                                      : static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(channels);
    const std::size_t minRowBytes = static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(channels);
    if (rowStride < minRowBytes) {
        throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() + "' GpuFrame pitch smaller than row width");
    }
    const std::size_t requiredSrcBytes = rowStride * static_cast<std::size_t>(frame.height);
    if (frame.buffer->SizeBytes() < requiredSrcBytes) {
        throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() + "' GpuFrame buffer smaller than geometry");
    }

    const std::size_t planeSize =
        static_cast<std::size_t>(m_targetWidth) * static_cast<std::size_t>(m_targetHeight);
    const std::size_t outBytes = 3u * planeSize * sizeof(float);
    auto outBuf = m_outputPool->Acquire(outBytes, MemoryType::kDevice);
    if (!outBuf) {
        throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() + "' failed to acquire output buffer");
    }

    const bool implicitBgr = (frame.format == PixelFormat::kBGR8 || frame.format == PixelFormat::kBGRA8);
    const bool swapChannels = (m_swapRB != implicitBgr);

    bool gpuPathCompleted = false;
#if NF_GPU_HAS_CUDA
    if (frame.buffer->Type() == MemoryType::kDevice && outBuf->Type() == MemoryType::kDevice) {
        const float invStd[3] = {1.0f / m_std[0], 1.0f / m_std[1], 1.0f / m_std[2]};
        const cudaError_t err = cuda::LaunchPreprocess(
            static_cast<const std::uint8_t*>(frame.buffer->Data()),
            frame.width,
            frame.height,
            rowStride,
            channels,
            swapChannels,
            static_cast<float*>(outBuf->Data()),
            m_targetWidth,
            m_targetHeight,
            m_scale,
            m_mean.data(),
            invStd,
            static_cast<cudaStream_t>(stream.NativeHandle()));
        if (err != cudaSuccess) {
            throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() +
                                     "' CUDA preprocess kernel failed: " + cudaGetErrorString(err));
        }
        gpuPathCompleted = true;
    }
#endif

    if (!gpuPathCompleted) {
        std::vector<std::uint8_t> hostSrc(requiredSrcBytes);
        if (!frame.buffer->CopyToHost(hostSrc.data(), requiredSrcBytes, &stream) || !stream.Synchronize()) {
            throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() + "' failed to read GpuFrame");
        }

        std::vector<float> hostDst(3u * planeSize, 0.0f);

        for (int dy = 0; dy < m_targetHeight; ++dy) {
            int sy = (dy * frame.height) / m_targetHeight;
            if (sy >= frame.height) {
                sy = frame.height - 1;
            }
            const std::uint8_t* srcRow = hostSrc.data() + static_cast<std::size_t>(sy) * rowStride;

            for (int dx = 0; dx < m_targetWidth; ++dx) {
                int sx = (dx * frame.width) / m_targetWidth;
                if (sx >= frame.width) {
                    sx = frame.width - 1;
                }
                const std::uint8_t* px = srcRow + static_cast<std::size_t>(sx) * static_cast<std::size_t>(channels);

                const float c0 = static_cast<float>(swapChannels ? px[2] : px[0]);
                const float c1 = static_cast<float>(px[1]);
                const float c2 = static_cast<float>(swapChannels ? px[0] : px[2]);

                const std::size_t dstIdx =
                    static_cast<std::size_t>(dy) * static_cast<std::size_t>(m_targetWidth) + static_cast<std::size_t>(dx);
                hostDst[0u * planeSize + dstIdx] = (c0 * m_scale - m_mean[0]) / m_std[0];
                hostDst[1u * planeSize + dstIdx] = (c1 * m_scale - m_mean[1]) / m_std[1];
                hostDst[2u * planeSize + dstIdx] = (c2 * m_scale - m_mean[2]) / m_std[2];
            }
        }

        if (!outBuf->CopyFromHost(hostDst.data(), outBytes, &stream) || !stream.Synchronize()) {
            throw std::runtime_error("GpuPreprocessModule '" + GetModuleName() + "' failed to upload output tensor");
        }
    }

    const FrameStamp stamp = frame.EffectiveStamp();
    auto readyEvent = RecordOutputReady();
    outBuf->AttachCompletionEvent(readyEvent);
    RetainInputUntil(frame.buffer, readyEvent);

    GpuTensor tensor;
    tensor.name = m_outputName;
    tensor.shape = {1, 3, m_targetHeight, m_targetWidth};
    tensor.dtype = DataType::kFloat32;
    tensor.stamp = stamp;
    tensor.frameRef = frame.frameRef;
    tensor.frameId = stamp.key.frameIndex;
    tensor.streamId = stamp.key.sourceId;
    tensor.buffer = std::move(outBuf);
    tensor.readyEvent = std::move(readyEvent);

    Broadcast(MakeMessage(std::move(tensor), GetModuleName()));

    auto ctx = GetContext();
    if (ctx) {
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ctx->GetMetrics().IncrementCounter(m_metricPreprocessedTotal, 1);
        ctx->GetMetrics().AddSample(m_metricPreprocessMs, ms, 1);
    }
}

} // namespace gpu
} // namespace nexusflow

#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <chrono>
#include <stdexcept>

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

}  // namespace

GpuPreprocessModule::GpuPreprocessModule(std::string name, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_metricPreprocessedTotal(GetModuleName() + ".preprocessedTotal"),
      m_metricPreprocessMs(GetModuleName() + ".preprocessMs") {}

ErrorCode GpuPreprocessModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    PreprocessConfig opConfig = m_preprocess.GetConfig();
    opConfig.targetWidth = config.GetValueOrDefault<int>("targetWidth", opConfig.targetWidth);
    opConfig.targetHeight = config.GetValueOrDefault<int>("targetHeight", opConfig.targetHeight);
    opConfig.swapRB = config.GetValueOrDefault<bool>("swapRB", opConfig.swapRB);
    opConfig.scale = config.GetValueOrDefault<float>("scale", opConfig.scale);
    opConfig.mean[0] = config.GetValueOrDefault<float>("meanR", opConfig.mean[0]);
    opConfig.mean[1] = config.GetValueOrDefault<float>("meanG", opConfig.mean[1]);
    opConfig.mean[2] = config.GetValueOrDefault<float>("meanB", opConfig.mean[2]);
    opConfig.std[0] = config.GetValueOrDefault<float>("stdR", opConfig.std[0]);
    opConfig.std[1] = config.GetValueOrDefault<float>("stdG", opConfig.std[1]);
    opConfig.std[2] = config.GetValueOrDefault<float>("stdB", opConfig.std[2]);
    opConfig.outputName = config.GetValueOrDefault<std::string>("outputName", opConfig.outputName);

    if (m_preprocess.Configure(opConfig) != ErrorCode::SUCCESS) {
        LOG_ERROR("GpuPreprocessModule '{}': invalid target size ({}x{}) or zero std",
                  GetModuleName(),
                  opConfig.targetWidth,
                  opConfig.targetHeight);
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
        LOG_WARN(
            "GpuPreprocessModule '{}': ignoring unsupported message ({})", GetModuleName(), inputMessage.ToString());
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

    PreprocessOutput preprocessed = m_preprocess.RunSingle(frame, *m_outputPool, stream);
    auto readyEvent = RecordOutputReady();
    preprocessed.tensor.buffer->AttachCompletionEvent(readyEvent);
    RetainInputUntil(frame.buffer, readyEvent);
    preprocessed.tensor.readyEvent = std::move(readyEvent);

    Broadcast(MakeMessage(std::move(preprocessed.tensor), GetModuleName()));

    auto ctx = GetContext();
    if (ctx) {
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ctx->GetMetrics().IncrementCounter(m_metricPreprocessedTotal, 1);
        ctx->GetMetrics().AddSample(m_metricPreprocessMs, ms, 1);
    }
}

}  // namespace gpu
}  // namespace nexusflow

#include <nexusflow_gpu/GpuExtension.hpp>

#include "core/GpuDevice.hpp"
#include "core/GpuMemoryPool.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace nexusflow;
using namespace nexusflow::gpu;

namespace {

std::promise<void> g_donePromise;
std::atomic<int> g_batchesReceived{0};
const int kExpectedBatches = 2;

class DemoPassiveSource : public Module {
public:
    explicit DemoPassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class DemoDetectionSink : public Module {
public:
    explicit DemoDetectionSink(std::string name) : Module(std::move(name)) {}

    void Process(Message& inputMessage) override {
        const auto* batch = inputMessage.BorrowPtr<FrameResultBatch>();
        if (batch == nullptr) {
            return;
        }
        const int batchIdx = g_batchesReceived.fetch_add(1) + 1;
        LOG_INFO("Sink received FrameResultBatch #{} with {} frames", batchIdx, batch->size());
        for (std::size_t i = 0; i < batch->size(); ++i) {
            const FrameResult& item = (*batch)[i];
            LOG_INFO("  frame {}: {} objects", item.stamp.key.frameIndex, item.objects.size());
        }
        if (batchIdx == kExpectedBatches) {
            g_donePromise.set_value();
        }
    }
};

/// Demonstration detector context emitting 3 synthetic candidate boxes per sample
/// (2 overlapping boxes of the same class + 1 low-score box) so postprocess NMS
/// and coordinate mapping are exercised end-to-end.
class DemoDetectorContextBackend : public IInferContextBackend {
public:
    InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                           std::vector<GpuTensor>& outputs,
                           GpuStream& stream,
                           GpuMemoryPool& pool,
                           const std::shared_ptr<GpuEvent>& completionEvent,
                           std::string* error) override {
        if (inputs.size() != 1u || inputs[0].shape.empty() || inputs[0].shape[0] <= 0) {
            if (error != nullptr) {
                *error = "DemoDetectorContextBackend expects 1 batched input tensor";
            }
            return InferStatus::kInvalidInput;
        }
        const std::int64_t batchSize = inputs[0].shape[0];
        const float kSampleRows[3 * 6] = {
            10.0f,
            10.0f,
            50.0f,
            50.0f,
            0.92f,
            0.0f,  // kept
            12.0f,
            12.0f,
            52.0f,
            52.0f,
            0.75f,
            0.0f,  // suppressed by NMS
            60.0f,
            60.0f,
            90.0f,
            90.0f,
            0.20f,
            1.0f,  // filtered by scoreThreshold
        };

        std::vector<float> host(static_cast<std::size_t>(batchSize) * 3u * 6u);
        for (std::int64_t b = 0; b < batchSize; ++b) {
            const std::size_t dstOffset = static_cast<std::size_t>(b) * 18u;
            for (std::size_t k = 0; k < 18u; ++k) {
                host[dstOffset + k] = kSampleRows[k];
            }
        }

        const std::size_t bytes = host.size() * sizeof(float);
        std::shared_ptr<GpuBuffer> outBuf = pool.Acquire(bytes, MemoryType::kDevice);
        if (!outBuf || !outBuf->CopyFromHost(host.data(), bytes, &stream)) {
            if (error != nullptr) {
                *error = "DemoDetectorContextBackend failed to allocate or upload output buffer";
            }
            return InferStatus::kExecutionError;
        }
        if (completionEvent) {
            outBuf->AttachCompletionEvent(completionEvent);
        }

        GpuTensor out;
        out.name = "detections";
        out.shape = {batchSize, 3, 6};
        out.dtype = DataType::kFloat32;
        out.buffer = std::move(outBuf);
        outputs.clear();
        outputs.push_back(std::move(out));
        return InferStatus::kOk;
    }
};

class DemoDetectorBackend : public IModelBackend {
public:
    std::string BackendName() const override { return "demo_detector"; }

    ErrorCode LoadModel(const ModelEngineConfig& config, std::string* /*error*/) override {
        m_deviceId = config.deviceId;
        m_maxBatch = config.maxBatchSize > 0 ? config.maxBatchSize : 1;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    bool IsLoaded() const override { return m_loaded; }
    int DeviceId() const override { return m_deviceId; }
    int MaxBatchSize() const override { return m_maxBatch; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override {
        TensorBindingSpec spec;
        spec.name = "input";
        spec.dtype = DataType::kFloat32;
        spec.shape = {-1, 3, 64, 64};
        spec.isInput = true;
        return {spec};
    }

    std::vector<TensorBindingSpec> GetOutputSpecs() const override {
        TensorBindingSpec spec;
        spec.name = "detections";
        spec.dtype = DataType::kFloat32;
        spec.shape = {-1, 3, 6};
        spec.isInput = false;
        return {spec};
    }

    std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& /*stream*/, std::string* /*error*/) override {
        return std::unique_ptr<IInferContextBackend>(new DemoDetectorContextBackend());
    }

private:
    int m_deviceId = 0;
    int m_maxBatch = 1;
    bool m_loaded = false;
};

}  // namespace

int main(int argc, char** argv) {
    std::string yamlPath = (argc > 1) ? argv[1] : "examples/vision_pipeline/pipeline.yaml";

    RegisterBuiltinGpuModules();
    ModuleFactory::GetInstance().Register<DemoPassiveSource>("DemoPassiveSource");
    ModuleFactory::GetInstance().Register<DemoDetectionSink>("DemoDetectionSink");
    ModelBackendFactory::GetInstance().Register(
        "demo_detector", []() { return std::unique_ptr<IModelBackend>(new DemoDetectorBackend()); });

    LOG_INFO("Loading YAML vision pipeline from '{}' (CUDA={})", yamlPath, HasCudaSupport() ? "ON" : "OFF");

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

    auto doneFuture = g_donePromise.get_future();
    GpuMemoryPool pool(0);

    // Push 4 synthetic 16x16 RGB8 frames -> 2 batches of 2.
    for (int f = 1; f <= 4; ++f) {
        std::vector<std::uint8_t> rgb(16u * 16u * 3u, static_cast<std::uint8_t>(f * 40));
        GpuFrame frame;
        frame.frameId = static_cast<std::uint64_t>(f);
        frame.width = 16;
        frame.height = 16;
        frame.format = PixelFormat::kRGB8;
        frame.buffer = pool.Acquire(rgb.size(), MemoryType::kDevice);
        frame.buffer->CopyFromHost(rgb.data(), rgb.size());
        pipeline->Push("Source", MakeMessage(std::move(frame)));
    }

    const bool completed = (doneFuture.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    if (!completed) {
        LOG_ERROR("Timed out waiting for {} batches (received {})", kExpectedBatches, g_batchesReceived.load());
    }
    pipeline->Stop();
    pipeline->GetContext()->GetMetrics().Print();
    pipeline->DeInit();
    return completed ? 0 : 1;
}

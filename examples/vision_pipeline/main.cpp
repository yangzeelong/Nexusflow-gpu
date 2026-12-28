#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuMemoryPool.hpp>
#include <nexusflow_gpu/inference/IInferenceEngine.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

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
        if (!inputMessage.HasType<DetectionBatch>()) {
            return;
        }
        const auto& batch = inputMessage.Borrow<DetectionBatch>();
        LOG_INFO("Sink received DetectionBatch #{} with {} frames", batch.batchId, batch.items.size());
        for (std::size_t i = 0; i < batch.items.size(); ++i) {
            const auto& item = batch.items[i];
            LOG_INFO("  frame {}: {} detections", item.frameId, item.detections.size());
        }
        if (g_batchesReceived.fetch_add(1) + 1 == kExpectedBatches) {
            g_donePromise.set_value();
        }
    }
};

/// Demonstration detector engine emitting 3 synthetic candidate boxes per input tensor
/// (2 overlapping boxes of the same class + 1 low-score box) so Postprocess NMS is exercised.
class DemoDetectorEngine : public IInferenceEngine {
public:
    std::string BackendName() const override { return "demo_detector"; }

    ErrorCode Load(const InferenceEngineConfig& config) override {
        m_deviceId = config.deviceId;
        m_loaded = true;
        return ErrorCode::SUCCESS;
    }

    void Unload() override { m_loaded = false; }
    bool IsLoaded() const override { return m_loaded; }

    std::vector<TensorBindingSpec> GetInputSpecs() const override { return {}; }
    std::vector<TensorBindingSpec> GetOutputSpecs() const override { return {}; }

    ErrorCode
    InferAsync(const std::vector<GpuTensor>& inputs, std::vector<GpuTensor>& outputs, GpuStream& stream) override {
        if (!m_loaded) {
            return ErrorCode::FAILURE;
        }
        outputs.clear();
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            // [3, 6] -> (x1, y1, x2, y2, score, classId)
            const float rows[3 * 6] = {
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

            GpuTensor out;
            out.name = "detections";
            out.shape = {3, 6};
            out.dtype = DataType::kFloat32;
            out.frameId = inputs[i].frameId;
            out.streamId = inputs[i].streamId;
            out.buffer = GpuBuffer::Allocate(sizeof(rows), m_deviceId, MemoryType::kDevice);
            if (!out.buffer || !out.buffer->CopyFromHost(rows, sizeof(rows), &stream)) {
                return ErrorCode::FAILURE;
            }
            stream.Synchronize();
            outputs.push_back(std::move(out));
        }
        return ErrorCode::SUCCESS;
    }

private:
    int m_deviceId = 0;
    bool m_loaded = false;
};

}  // namespace

int main(int argc, char** argv) {
    std::string yamlPath = (argc > 1) ? argv[1] : "examples/vision_pipeline/pipeline.yaml";

    RegisterBuiltinGpuModules();
    ModuleFactory::GetInstance().Register<DemoPassiveSource>("DemoPassiveSource");
    ModuleFactory::GetInstance().Register<DemoDetectionSink>("DemoDetectionSink");
    InferenceEngineFactory::GetInstance().Register(
        "demo_detector", []() { return std::unique_ptr<IInferenceEngine>(new DemoDetectorEngine()); });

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

    doneFuture.wait_for(std::chrono::seconds(5));
    pipeline->Stop();
    pipeline->GetContext()->GetMetrics().Print();
    pipeline->DeInit();
    return 0;
}

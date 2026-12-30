#include <nexusflow_gpu/GpuExtension.hpp>

#include "app/AppCli.hpp"
#include "app/AppRunner.hpp"
#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "ops/PostprocessorFactory.hpp"
#include "ops/PreprocessorFactory.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/framework/ConfigReader.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"
#include "pipeline/infer/GpuInferModule.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

class PassiveSourceModule : public Module {
public:
    explicit PassiveSourceModule(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class CountingSinkModule : public Module {
public:
    explicit CountingSinkModule(std::string name, std::atomic<int>& counter, std::promise<void>& done)
        : Module(std::move(name)), m_counter(counter), m_done(done) {}

    void Process(Message& inputMessage) override {
        if (inputMessage.HasType<int>()) {
            m_counter.fetch_add(inputMessage.Borrow<int>(), std::memory_order_relaxed);
            m_done.set_value();
        }
    }

private:
    std::atomic<int>& m_counter;
    std::promise<void>& m_done;
};

class FrameResultBatchSink : public Module {
public:
    FrameResultBatchSink(std::string name, std::promise<FrameResultBatch>& promise)
        : Module(std::move(name)), m_promise(promise) {}

    void Process(Message& inputMessage) override {
        const FrameResultBatch* batch = inputMessage.BorrowPtr<FrameResultBatch>();
        if (batch != nullptr) {
            m_promise.set_value(*batch);
        }
    }

private:
    std::promise<FrameResultBatch>& m_promise;
};

/// Example custom accelerator/NPU backend demonstrating how third-party NPU
/// runtimes integrate purely through IModelBackend + IInferContextBackend +
/// ModelBackendFactory without modifying core or GpuInferModule.
class FakeNpuContextBackend : public IInferContextBackend {
public:
    InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                           std::vector<GpuTensor>& outputs,
                           GpuStream& stream,
                           GpuMemoryPool& pool,
                           const std::shared_ptr<GpuEvent>& completionEvent,
                           std::string* error) override {
        if (inputs.size() != 1u || inputs[0].shape.empty() || inputs[0].shape[0] <= 0) {
            if (error != nullptr) {
                *error = "FakeNpuContextBackend expects 1 batched input tensor";
            }
            return InferStatus::kInvalidInput;
        }
        const std::int64_t batch = inputs[0].shape[0];
        // Emit deterministic 3-class logits per sample where class 2 has score 7.0f.
        std::vector<float> logits(static_cast<std::size_t>(batch) * 3u, 0.0f);
        for (std::int64_t b = 0; b < batch; ++b) {
            logits[static_cast<std::size_t>(b) * 3u + 0u] = 1.0f;
            logits[static_cast<std::size_t>(b) * 3u + 1u] = 3.5f;
            logits[static_cast<std::size_t>(b) * 3u + 2u] = 7.0f;
        }
        const std::size_t bytes = logits.size() * sizeof(float);
        std::shared_ptr<GpuBuffer> outBuf = pool.Acquire(bytes, MemoryType::kDevice);
        if (!outBuf || !outBuf->CopyFromHost(logits.data(), bytes, &stream)) {
            if (error != nullptr) {
                *error = "FakeNpuContextBackend output buffer upload failed";
            }
            return InferStatus::kExecutionError;
        }
        if (completionEvent) {
            outBuf->AttachCompletionEvent(completionEvent);
        }

        GpuTensor out;
        out.name = "npu_logits";
        out.shape = {batch, 3};
        out.dtype = DataType::kFloat32;
        out.buffer = std::move(outBuf);
        outputs.clear();
        outputs.push_back(std::move(out));
        return InferStatus::kOk;
    }
};

class FakeNpuModelBackend : public IModelBackend {
public:
    std::string BackendName() const override { return "fake_npu"; }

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
        spec.shape = {-1, 3, 4, 4};
        spec.isInput = true;
        return {spec};
    }

    std::vector<TensorBindingSpec> GetOutputSpecs() const override {
        TensorBindingSpec spec;
        spec.name = "npu_logits";
        spec.dtype = DataType::kFloat32;
        spec.shape = {-1, 3};
        spec.isInput = false;
        return {spec};
    }

    std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& /*stream*/, std::string* /*error*/) override {
        return std::unique_ptr<IInferContextBackend>(new FakeNpuContextBackend());
    }

private:
    int m_deviceId = 0;
    int m_maxBatch = 1;
    bool m_loaded = false;
};

struct ScopedBackendGuard {
    std::string name;
    ScopedBackendGuard(std::string n, ModelBackendFactory::CreatorFunc creator) : name(std::move(n)) {
        ModelBackendFactory::GetInstance().Register(name, std::move(creator));
    }
    ~ScopedBackendGuard() { ModelBackendFactory::GetInstance().Unregister(name); }
};

const ParamSchema* FindSchemaParam(const ModuleSchema& schema, const std::string& name) {
    for (std::size_t i = 0; i < schema.params.size(); ++i) {
        if (schema.params[i].name == name) {
            return &schema.params[i];
        }
    }
    return nullptr;
}

void ExpectSchemaParam(const ModuleSchema& schema,
                       const std::string& name,
                       ParamType type,
                       const std::string& defaultValue) {
    SCOPED_TRACE(name);
    const ParamSchema* param = FindSchemaParam(schema, name);
    ASSERT_NE(nullptr, param) << "missing schema parameter in " << schema.typeName;
    EXPECT_EQ(static_cast<int>(type), static_cast<int>(param->type));
    EXPECT_EQ(defaultValue, param->defaultValue);
    EXPECT_FALSE(param->required);
}

TEST(GpuExtensionTest, ReportsVersionAndLinksCore) {
    EXPECT_STREQ(NF_GPU_VERSION, ExtensionVersion());
    EXPECT_FALSE(CoreReleaseVersion().empty());
#if NF_GPU_HAS_CUDA
    EXPECT_TRUE(HasCudaSupport());
#else
    EXPECT_FALSE(HasCudaSupport());
#endif
}

TEST(GpuExtensionTest, ExtensionVersionUsesBuildVersionMacro) {
    EXPECT_STREQ(NF_GPU_VERSION, ExtensionVersion());
    EXPECT_NE(std::string(), std::string(ExtensionVersion()));
}

TEST(GpuExtensionTest, RunsMinimalPipelineThroughGpuTarget) {
    std::atomic<int> sum{0};
    std::promise<void> done;
    auto future = done.get_future();

    auto src = std::make_shared<PassiveSourceModule>("src");
    auto sink = std::make_shared<CountingSinkModule>("sink", sum, done);

    PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(42)));
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    EXPECT_EQ(42, sum.load());
}

TEST(GpuExtensionTest, BuiltinSchemasCoverAllFiveV040ModulesAndExactRegistrySet) {
    RegisterBuiltinGpuModules();
    const GpuModuleSchemaRegistry& registry = GpuModuleSchemaRegistry::GetInstance();

    const std::set<std::string> expectedModules = {
        "ByteTrackModule",
        "GpuInferModule",
        "GpuStructuredOutputModule",
        "GpuTilingOsdModule",
        "MultiStreamSourceModule",
    };

    const std::vector<ModuleSchema> allSchemas = registry.GetAll();
    std::set<std::string> registeredNames;
    for (std::size_t i = 0; i < allSchemas.size(); ++i) {
        registeredNames.insert(allSchemas[i].typeName);
    }
    EXPECT_EQ(expectedModules, registeredNames);

    ModuleSchema inferSchema;
    ASSERT_TRUE(registry.Find("GpuInferModule", inferSchema));
    ExpectSchemaParam(inferSchema, "backend", ParamType::kString, "tensorrt");
    ExpectSchemaParam(inferSchema, "modelPath", ParamType::kString, "");
    ExpectSchemaParam(inferSchema, "modelVersion", ParamType::kString, "");
    ExpectSchemaParam(inferSchema, "deviceId", ParamType::kInt, "0");
    ExpectSchemaParam(inferSchema, "maxBatchSize", ParamType::kInt, "1");
    ExpectSchemaParam(inferSchema, "numContexts", ParamType::kInt, "1");
    ExpectSchemaParam(inferSchema, "overflowPolicy", ParamType::kString, "dropOldest");
    ExpectSchemaParam(inferSchema, "maxBufferedFramesPerRoute", ParamType::kInt, "0");
    ExpectSchemaParam(inferSchema, "maxBatchWaitMs", ParamType::kInt, "5");
    ExpectSchemaParam(inferSchema, "pollIntervalMs", ParamType::kInt, "1");
    ExpectSchemaParam(inferSchema, "blockWaitTimeoutMs", ParamType::kInt, "5000");
    ExpectSchemaParam(inferSchema, "reloadSwitchTimeoutMs", ParamType::kInt, "5000");
    ExpectSchemaParam(inferSchema, "idleWakeMs", ParamType::kInt, "10");
    ExpectSchemaParam(inferSchema, "cropFromObjects", ParamType::kBool, "false");
    ExpectSchemaParam(inferSchema, "filterClassIds", ParamType::kString, "");
    ExpectSchemaParam(inferSchema, "filterModelName", ParamType::kString, "");
    ExpectSchemaParam(inferSchema, "maxPendingCropBatches", ParamType::kInt, "4");
    ExpectSchemaParam(inferSchema, "preprocessor", ParamType::kString, "resize_norm");
    ExpectSchemaParam(inferSchema, "preprocess.<key>", ParamType::kString, "");
    ExpectSchemaParam(inferSchema, "postprocessor", ParamType::kString, "yolov8_det");
    ExpectSchemaParam(inferSchema, "postprocess.<key>", ParamType::kString, "");
    ExpectSchemaParam(inferSchema, "backendOption.<name>", ParamType::kString, "");

    // Verify all 5 formal modules are constructible via ModuleFactory.
    Config inferCfg;
    inferCfg.Add("backend", std::string("mock"));
    inferCfg.Add("preprocessor", std::string("resize_norm"));
    inferCfg.Add("postprocessor", std::string("classification"));
    auto inferMod = ModuleFactory::GetInstance().CreateModule("GpuInferModule", "infer_factory", inferCfg);
    ASSERT_NE(nullptr, inferMod);
    EXPECT_EQ("infer_factory", inferMod->GetModuleName());

    Config emptyCfg;
    EXPECT_NE(nullptr, ModuleFactory::GetInstance().CreateModule("ByteTrackModule", "bt_factory", emptyCfg));
    EXPECT_NE(nullptr, ModuleFactory::GetInstance().CreateModule("GpuTilingOsdModule", "osd_factory", emptyCfg));
    EXPECT_NE(nullptr,
              ModuleFactory::GetInstance().CreateModule("GpuStructuredOutputModule", "struct_factory", emptyCfg));
    EXPECT_NE(nullptr, ModuleFactory::GetInstance().CreateModule("MultiStreamSourceModule", "src_factory", emptyCfg));
}

TEST(GpuExtensionTest, ThreeFactoriesSelfRegisterBuiltinsAndConfigReaderWorks) {
    auto& backendFactory = ModelBackendFactory::GetInstance();
    EXPECT_TRUE(backendFactory.HasBackend("mock"));
#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
    EXPECT_TRUE(backendFactory.HasBackend("tensorrt"));
#endif

    auto& preFactory = PreprocessorFactory::GetInstance();
    EXPECT_TRUE(preFactory.HasPreprocessor("resize_norm"));

    auto& postFactory = PostprocessorFactory::GetInstance();
    EXPECT_TRUE(postFactory.HasPostprocessor("yolov8_det"));
    EXPECT_TRUE(postFactory.HasPostprocessor("xyxy6_det"));
    EXPECT_TRUE(postFactory.HasPostprocessor("yolov8_pose"));
    EXPECT_TRUE(postFactory.HasPostprocessor("classification"));

    Config cfg;
    cfg.Add("preprocess.targetWidth", 320);
    cfg.Add("preprocess.scale", 1);  // integer widened to float
    Config sub = ConfigReader::SubConfig(cfg, "preprocess");
    ConfigReader reader(sub);
    int w = 0;
    float s = 0.0f;
    ASSERT_TRUE(reader.ReadInt("targetWidth", 0, &w));
    ASSERT_TRUE(reader.ReadFloat("scale", 0.0f, &s));
    EXPECT_EQ(320, w);
    EXPECT_FLOAT_EQ(1.0f, s);
}

TEST(GpuExtensionTest, FactoryRegistersAndCreatesCustomNpuBackend) {
    auto& factory = ModelBackendFactory::GetInstance();

    EXPECT_TRUE(factory.HasBackend("mock"));
    EXPECT_FALSE(factory.HasBackend("nonexistent_npu"));
    EXPECT_EQ(nullptr, factory.Create("nonexistent_npu"));

    ScopedBackendGuard guard("fake_npu", []() { return std::unique_ptr<IModelBackend>(new FakeNpuModelBackend()); });
    EXPECT_TRUE(factory.HasBackend("fake_npu"));

    auto npuBackend = factory.Create("fake_npu");
    ASSERT_NE(nullptr, npuBackend);
    EXPECT_EQ("fake_npu", npuBackend->BackendName());
}

TEST(GpuExtensionTest, CustomNpuEnginePlugsIntoGpuInferModule) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    RegisterBuiltinGpuModules();
    ScopedBackendGuard guard("fake_npu", []() { return std::unique_ptr<IModelBackend>(new FakeNpuModelBackend()); });

    std::promise<FrameResultBatch> resultPromise;
    auto resultFuture = resultPromise.get_future();

    Config inferCfg;
    inferCfg.Add("backend", std::string("fake_npu"));
    inferCfg.Add("modelVersion", std::string("npu-v1"));
    inferCfg.Add("maxBatchSize", 1);
    inferCfg.Add("preprocessor", std::string("resize_norm"));
    inferCfg.Add("preprocess.targetWidth", 4);
    inferCfg.Add("preprocess.targetHeight", 4);
    inferCfg.Add("postprocessor", std::string("classification"));

    auto src = std::make_shared<PassiveSourceModule>("src");
    auto infer = ModuleFactory::GetInstance().CreateModule("GpuInferModule", "npu_infer", inferCfg);
    ASSERT_NE(nullptr, infer);
    auto sink = std::make_shared<FrameResultBatchSink>("sink", resultPromise);

    PipelineBuilder builder;
    builder.AddModules(src, infer, sink).Connect(src, infer).Connect(infer, sink);
    auto pipeline = builder.Build(8);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    GpuFrame frame;
    frame.frameId = 17u;
    frame.width = 4;
    frame.height = 4;
    frame.format = PixelFormat::kRGB8;
    frame.buffer = GpuBuffer::Allocate(4u * 4u * 3u, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, frame.buffer);
    std::vector<std::uint8_t> pixels(4u * 4u * 3u, 64u);
    ASSERT_TRUE(frame.buffer->CopyFromHost(pixels.data(), pixels.size()));

    ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(frame))));
    ASSERT_EQ(std::future_status::ready, resultFuture.wait_for(std::chrono::seconds(5)));

    const FrameResultBatch batch = resultFuture.get();
    ASSERT_EQ(1u, batch.size());
    EXPECT_EQ(17u, batch[0].stamp.key.frameIndex);
    ASSERT_EQ(1u, batch[0].attrs.size());
    EXPECT_EQ(2, batch[0].attrs[0].classId);
    EXPECT_FLOAT_EQ(7.0f, batch[0].attrs[0].score);
    EXPECT_EQ("npu_infer", batch[0].attrs[0].modelName);
    EXPECT_EQ("npu-v1", batch[0].attrs[0].modelVersion);

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

struct ScopedTempFile {
    std::string path;

    ScopedTempFile(const std::string& fileName, const std::string& content) {
        const char* tempDir = std::getenv("TEMP");
        if (tempDir == nullptr || *tempDir == '\0') {
            tempDir = std::getenv("TMP");
        }
        if (tempDir == nullptr || *tempDir == '\0') {
            tempDir = std::getenv("TMPDIR");
        }
        std::string dir = (tempDir != nullptr && *tempDir != '\0') ? std::string(tempDir) : std::string(".");
        if (!dir.empty() && dir[dir.size() - 1] != '/' && dir[dir.size() - 1] != '\\') {
            dir.push_back('/');
        }
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        std::ostringstream oss;
        oss << dir << "nf_gpu_test_" << stamp << "_" << fileName;
        path = oss.str();

        std::ofstream out(path.c_str(), std::ios::binary | std::ios::trunc);
        out << content;
        out.close();
    }

    ~ScopedTempFile() {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
};

bool ParseCliHelper(const std::vector<std::string>& args, AppCliOptions& options, std::string& error) {
    std::vector<const char*> argv;
    argv.reserve(args.size());
    for (std::size_t i = 0; i < args.size(); ++i) {
        argv.push_back(args[i].c_str());
    }
    return ParseAppCli(static_cast<int>(argv.size()), argv.empty() ? nullptr : argv.data(), options, &error);
}

std::string EscapeYamlDoubleQuoted(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8u);
    for (std::size_t i = 0; i < value.size(); ++i) {
        const char ch = value[i];
        if (ch == '\\' || ch == '"') {
            out.push_back('\\');
        }
        out.push_back(ch);
    }
    return out;
}

TEST(GpuExtensionTest, AppCliParsesValidFlagsAndEqualsSyntax) {
    AppCliOptions options;
    std::string error;

    // Minimal valid invocation with defaults.
    ASSERT_TRUE(ParseCliHelper({"nexusflow_gpu_app", "--config", "pipeline.yaml"}, options, error)) << error;
    EXPECT_TRUE(error.empty());
    EXPECT_FALSE(options.help);
    EXPECT_EQ("pipeline.yaml", options.configPath);
    EXPECT_EQ("info", options.logLevel);
    EXPECT_DOUBLE_EQ(0.0, options.durationSec);

    // Full invocation using --flag=value and mixed-case log level.
    ASSERT_TRUE(ParseCliHelper(
        {"nexusflow_gpu_app", "--config=configs/my_dag.yaml", "--log-level=DEBUG", "--duration-sec=1.25"},
        options,
        error))
        << error;
    EXPECT_FALSE(options.help);
    EXPECT_EQ("configs/my_dag.yaml", options.configPath);
    EXPECT_EQ("debug", options.logLevel);
    EXPECT_DOUBLE_EQ(1.25, options.durationSec);

    // Duplicate flags follow last-wins semantics.
    ASSERT_TRUE(ParseCliHelper({"nexusflow_gpu_app",
                                "--config",
                                "first.yaml",
                                "--config=second.yaml",
                                "--log-level",
                                "debug",
                                "--log-level=warn",
                                "--duration-sec",
                                "1.0",
                                "--duration-sec=2.5"},
                               options,
                               error))
        << error;
    EXPECT_EQ("second.yaml", options.configPath);
    EXPECT_EQ("warn", options.logLevel);
    EXPECT_DOUBLE_EQ(2.5, options.durationSec);

    // --help and -h succeed without --config.
    ASSERT_TRUE(ParseCliHelper({"nexusflow_gpu_app", "--help"}, options, error)) << error;
    EXPECT_TRUE(options.help);
    ASSERT_TRUE(ParseCliHelper({"nexusflow_gpu_app", "-h"}, options, error)) << error;
    EXPECT_TRUE(options.help);

    // Usage text documents all supported flags.
    const std::string usage = FormatAppUsage("nexusflow_gpu_app");
    EXPECT_NE(std::string::npos, usage.find("--config"));
    EXPECT_NE(std::string::npos, usage.find("--log-level"));
    EXPECT_NE(std::string::npos, usage.find("--duration-sec"));
    EXPECT_NE(std::string::npos, usage.find("--help"));

    // All 7 log levels are supported; unsupported strings are rejected.
    const std::vector<std::pair<std::string, nexusflow::log::Level>> validLevels = {
        {"trace", nexusflow::log::Level::TRACE},
        {"debug", nexusflow::log::Level::DEBUG},
        {"info", nexusflow::log::Level::INFO},
        {"warn", nexusflow::log::Level::WARN},
        {"error", nexusflow::log::Level::ERR},
        {"critical", nexusflow::log::Level::CRITICAL},
        {"off", nexusflow::log::Level::OFF},
    };
    for (std::size_t i = 0; i < validLevels.size(); ++i) {
        nexusflow::log::Level parsed = nexusflow::log::Level::INFO;
        std::string canonical;
        EXPECT_TRUE(ParseAppLogLevel(validLevels[i].first, &parsed, &canonical)) << validLevels[i].first;
        EXPECT_EQ(validLevels[i].second, parsed);
        EXPECT_EQ(validLevels[i].first, canonical);
    }
    EXPECT_FALSE(ParseAppLogLevel(""));
    EXPECT_FALSE(ParseAppLogLevel("warning"));
    EXPECT_FALSE(ParseAppLogLevel("verbose"));
}

TEST(GpuExtensionTest, AppCliRejectsMalformedArguments) {
    // argc == 0 and argv == nullptr edge cases.
    {
        AppCliOptions options;
        std::string error;
        EXPECT_FALSE(ParseAppCli(0, static_cast<const char* const*>(nullptr), options, &error));
        EXPECT_FALSE(error.empty());
    }
    {
        AppCliOptions options;
        std::string error;
        EXPECT_FALSE(ParseAppCli(1, static_cast<const char* const*>(nullptr), options, &error));
        EXPECT_FALSE(error.empty());
    }
    {
        AppCliOptions options;
        std::string error;
        EXPECT_FALSE(ParseAppCli(1, static_cast<char**>(nullptr), options, &error));
        EXPECT_FALSE(error.empty());
    }

    const std::vector<std::vector<std::string>> invalidCases = {
        {"nexusflow_gpu_app"},
        {"nexusflow_gpu_app", "--config"},
        {"nexusflow_gpu_app", "--config", ""},
        {"nexusflow_gpu_app", "--config="},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--unknown"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "extra_positional"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--log-level"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--log-level", "bogus"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec", "-0.5"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec", "nan"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec", "inf"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec", "1e309"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec", "abc"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec=1.5s"},
        {"nexusflow_gpu_app", "--config", "a.yaml", "--duration-sec="},
    };

    for (std::size_t i = 0; i < invalidCases.size(); ++i) {
        AppCliOptions options;
        std::string error;
        EXPECT_FALSE(ParseCliHelper(invalidCases[i], options, error)) << "case index " << i;
        EXPECT_FALSE(error.empty()) << "case index " << i;
    }
}

TEST(GpuExtensionTest, AppRunnerHandlesMissingAndInvalidConfigWithoutCrash) {
    const nexusflow::log::Level initialLevel = nexusflow::log::GetLogLevel();
    AppCliOptions options;
    options.configPath = "this_pipeline_config_definitely_does_not_exist_12345.yaml";
    options.logLevel = (initialLevel == nexusflow::log::Level::OFF) ? "warn" : "off";
    options.durationSec = 0.05;

    std::string error;
    EXPECT_NE(0, RunGpuApp(options, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(initialLevel, nexusflow::log::GetLogLevel());

    ScopedTempFile malformedYaml("malformed.yaml", "graph: [\n  unclosed: {");
    options.configPath = malformedYaml.path;
    error.clear();
    EXPECT_NE(0, RunGpuApp(options, &error));
    EXPECT_FALSE(error.empty());

    ScopedTempFile incompleteYaml("incomplete.yaml",
                                  "graph:\n"
                                  "  name: MissingCapacity\n"
                                  "  modules:\n"
                                  "    - name: Src\n"
                                  "      class: NonExistentModuleClass\n");
    options.configPath = incompleteYaml.path;
    error.clear();
    EXPECT_NE(0, RunGpuApp(options, &error));
    EXPECT_FALSE(error.empty());
}

TEST(GpuExtensionTest, AppRunnerRunsMockYamlDagEndToEnd) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    const std::string yaml =
        "graph:\n"
        "  name: AppRunnerMockDag\n"
        "  messageQueueCapacity: 8\n"
        "  queueFullPolicy: block\n"
        "  modules:\n"
        "    - name: Source\n"
        "      class: MultiStreamSourceModule\n"
        "      config:\n"
        "        dispatchWaitMs: 5\n"
        "    - name: Infer\n"
        "      class: GpuInferModule\n"
        "      config:\n"
        "        backend: mock\n"
        "        maxBatchSize: 2\n"
        "        numContexts: 1\n"
        "        maxBatchWaitMs: 5\n"
        "        preprocessor: resize_norm\n"
        "        preprocess.targetWidth: 16\n"
        "        preprocess.targetHeight: 16\n"
        "        postprocessor: classification\n"
        "    - name: Sink\n"
        "      class: GpuStructuredOutputModule\n"
        "  connections:\n"
        "    - from: Source\n"
        "      to: Infer\n"
        "    - from: Infer\n"
        "      to: Sink\n";

    ScopedTempFile yamlFile("mock_dag.yaml", yaml);

    const nexusflow::log::Level initialLevel = nexusflow::log::GetLogLevel();

    AppCliOptions options;
    options.configPath = yamlFile.path;
    options.logLevel = (initialLevel == nexusflow::log::Level::ERR) ? "warn" : "error";
    options.durationSec = 0.25;

    std::string error;
    EXPECT_EQ(0, RunGpuApp(options, &error)) << error;
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(initialLevel, nexusflow::log::GetLogLevel());

    // Also verify durationSec == 0.0 stops cleanly via external stop flag.
    options.durationSec = 0.0;
    std::atomic<bool> stopFlag{false};
    std::thread stopper([&stopFlag]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        stopFlag.store(true, std::memory_order_release);
    });
    EXPECT_EQ(0, RunGpuApp(options, &error, &stopFlag)) << error;
    stopper.join();
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(initialLevel, nexusflow::log::GetLogLevel());

    // Verify huge finite durationSec does not overflow into an immediate exit.
    options.durationSec = 1e20;
    std::atomic<bool> hugeStopFlag{false};
    const auto hugeStart = std::chrono::steady_clock::now();
    std::thread hugeStopper([&hugeStopFlag]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        hugeStopFlag.store(true, std::memory_order_release);
    });
    EXPECT_EQ(0, RunGpuApp(options, &error, &hugeStopFlag)) << error;
    hugeStopper.join();
    const auto hugeElapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - hugeStart).count();
    EXPECT_GE(hugeElapsedMs, 30);
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(initialLevel, nexusflow::log::GetLogLevel());
}

#if NF_GPU_HAS_TENSORRT && NF_GPU_HAS_CUDA
TEST(GpuExtensionTest, AppRunnerRunsTensorRtYamlDagWhenFixtureAvailable) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto fileReadable = [](const std::string& p) {
        if (p.empty()) {
            return false;
        }
        std::ifstream f(p.c_str(), std::ios::binary);
        return f.good();
    };

    std::string enginePath;
    int targetSize = 640;
    std::string postprocessor = "yolov8_det";

    const char* dynamicEnv = std::getenv("NF_GPU_TENSORRT_DYNAMIC_ENGINE");
    const std::string yoloCandidates[] = {
        "third_party/yolov8n_dynamic.engine",
        "../third_party/yolov8n_dynamic.engine",
        "../../third_party/yolov8n_dynamic.engine",
    };
    for (std::size_t i = 0; i < sizeof(yoloCandidates) / sizeof(yoloCandidates[0]); ++i) {
        if (fileReadable(yoloCandidates[i])) {
            enginePath = yoloCandidates[i];
            targetSize = 640;
            postprocessor = "yolov8_det";
            break;
        }
    }
    if (enginePath.empty() && dynamicEnv != nullptr && fileReadable(dynamicEnv)) {
        enginePath = dynamicEnv;
        targetSize = 4;
        postprocessor = "classification";
    }
    if (enginePath.empty()) {
        GTEST_SKIP() << "No TensorRT engine fixture available (third_party/yolov8n_dynamic.engine or "
                        "NF_GPU_TENSORRT_DYNAMIC_ENGINE)";
    }

    std::ostringstream yaml;
    yaml << "graph:\n"
         << "  name: AppRunnerTrtDag\n"
         << "  messageQueueCapacity: 8\n"
         << "  queueFullPolicy: block\n"
         << "  modules:\n"
         << "    - name: Source\n"
         << "      class: MultiStreamSourceModule\n"
         << "      config:\n"
         << "        dispatchWaitMs: 5\n"
         << "    - name: Infer\n"
         << "      class: GpuInferModule\n"
         << "      config:\n"
         << "        backend: tensorrt\n"
         << "        modelPath: \"" << EscapeYamlDoubleQuoted(enginePath) << "\"\n"
         << "        maxBatchSize: 1\n"
         << "        numContexts: 1\n"
         << "        maxBatchWaitMs: 5\n"
         << "        preprocessor: resize_norm\n"
         << "        preprocess.targetWidth: " << targetSize << "\n"
         << "        preprocess.targetHeight: " << targetSize << "\n"
         << "        postprocessor: " << postprocessor << "\n"
         << "    - name: Sink\n"
         << "      class: GpuStructuredOutputModule\n"
         << "  connections:\n"
         << "    - from: Source\n"
         << "      to: Infer\n"
         << "    - from: Infer\n"
         << "      to: Sink\n";

    ScopedTempFile yamlFile("trt_dag.yaml", yaml.str());

    AppCliOptions options;
    options.configPath = yamlFile.path;
    options.logLevel = "warn";
    options.durationSec = 0.3;

    std::string error;
    EXPECT_EQ(0, RunGpuApp(options, &error)) << error;
    EXPECT_TRUE(error.empty());
}
#endif

}  // namespace

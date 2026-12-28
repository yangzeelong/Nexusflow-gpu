// NexusFlow-GPU v0.3.0 pipeline benchmark driver.
//
// Two real execution paths, same engine/asset and the same synthetic-but-real
// input frames, driven through NexusFlow pipelines on real TensorRT/GPU:
//
//   staged : PassiveSource -> GpuPreprocessModule -> GpuBatcherModule
//           -> GpuInferModule(TensorRT) -> GpuPostprocessModule -> sink
//   fused: PassiveSource -> GpuModelInferModule(standalone detection) -> sink
//
// This program never substitutes a mock engine or fake frames/results/timing.
// Every accepted frame is a real GpuFrame backed by device memory, passes
// through real preprocess/inference/postprocess work and is counted at the
// output sink. The staged baseline uses the batcher's single-route FIFO mode
// (routeCount == 0) so B can exceed the number of input routes; fused batches
// per camera inside GpuModelInferModule. See tools/benchmarks/README.md.

#include "pipeline_benchmark_support.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Module.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow/Stats.hpp>

#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/inference/ModelEngine.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuModelInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>
#include <nexusflow_gpu/ops/PostprocessTypes.hpp>
#include <nexusflow_gpu/payload/GpuPayload.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace nf_ab_driver {

using namespace nexusflow;
using namespace nexusflow::gpu;
using namespace nexusflow::gpu::pipelinebench;

static const std::uint32_t kCameraIdBase = 1000;
static const int kQueueCapacity = 64;
static const int kDrainTimeoutMs = 60000;
static const int kFrameWidth = 64;
static const int kFrameHeight = 64;
static const int kBatcherMaxWaitMs = 5;
static const int kFusedBatchWaitMs = 5;
static const int kBlockWaitTimeoutMs = 5000;
static const std::size_t kProgressCheckEvery = 32;

// ---------------------------------------------------------------------------
// Small formatting helpers
// ---------------------------------------------------------------------------
template <typename T>
static typename std::enable_if<std::is_integral<T>::value && !std::is_same<T, bool>::value,
                               std::string>::type
Integer(T value) {
    std::ostringstream os;
    os << value;
    return os.str();
}

static std::string Real(double value) {
    std::ostringstream os;
    os << std::setprecision(6) << value;
    return os.str();
}

static std::string BoolText(bool value) { return value ? "true" : "false"; }

static bool EndsWith(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::string LocalTimestamp() {
    const std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    const std::chrono::milliseconds millis =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    std::tm local;
#ifdef _WIN32
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    char buffer[64];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &local);
    std::ostringstream os;
    os << buffer << '.' << std::setw(3) << std::setfill('0') << millis.count();
    return os.str();
}

// ---------------------------------------------------------------------------
// Raw log
// ---------------------------------------------------------------------------
class RawLog {
public:
    bool Open(const std::string& path, std::string& error) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_path = path;
        m_file.open(path.c_str(), std::ios::out | std::ios::trunc | std::ios::binary);
        if (!m_file.is_open()) {
            error = "cannot open raw log '" + path + "' for writing";
            return false;
        }
        return true;
    }

    void Line(const std::string& level, const std::string& text) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_file.is_open()) {
            return;
        }
        m_file << LocalTimestamp() << " [" << level << "] " << text << '\n';
        m_file.flush();
    }

    // Verbatim line without timestamp/level prefix.
    void BareLine(const std::string& text) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_file.is_open()) {
            return;
        }
        m_file << text << '\n';
        m_file.flush();
    }

    bool IsOpen() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_file.is_open();
    }

    void Close() {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_file.is_open()) {
            m_file.flush();
            m_file.close();
        }
    }

private:
    mutable std::mutex m_mutex;
    std::ofstream m_file;
    std::string m_path;
};

static const char* FrameworkLevelName(nexusflow::log::Level level) {
    switch (level) {
        case nexusflow::log::Level::TRACE: return "TRACE";
        case nexusflow::log::Level::DEBUG: return "DEBUG";
        case nexusflow::log::Level::INFO: return "INFO";
        case nexusflow::log::Level::WARN: return "WARN";
        case nexusflow::log::Level::ERR: return "ERR";
        case nexusflow::log::Level::CRITICAL: return "CRITICAL";
        case nexusflow::log::Level::OFF: return "OFF";
    }
    return "LOG";
}

// Copies NexusFlow framework log records into our raw log and still forwards
// them to the previously installed sink (the default console/file logger).
class FrameworkLogSink : public nexusflow::log::LogSink {
public:
    FrameworkLogSink(std::shared_ptr<RawLog> raw, std::shared_ptr<nexusflow::log::LogSink> previous)
        : m_raw(std::move(raw)), m_previous(std::move(previous)) {}

    void Write(const nexusflow::log::LogRecord& record) override {
        if (m_raw) {
            m_raw->Line(std::string("framework-") + FrameworkLevelName(record.level), record.message);
        }
        if (m_previous) {
            m_previous->Write(record);
        }
    }

private:
    std::shared_ptr<RawLog> m_raw;
    std::shared_ptr<nexusflow::log::LogSink> m_previous;
};

// ---------------------------------------------------------------------------
// Path / filesystem helpers (C++14, no std::filesystem)
// ---------------------------------------------------------------------------
static std::string JoinPath(const std::string& directory, const std::string& name) {
    if (directory.empty() || directory == ".") {
        return name;
    }
    const char last = directory[directory.size() - 1];
    if (last == '/' || last == '\\') {
        return directory + name;
    }
    return directory + "/" + name;
}

static bool PathIsDirectory(const std::string& path) {
#ifdef _WIN32
    struct _stat info;
    return _stat(path.c_str(), &info) == 0 && (info.st_mode & _S_IFDIR) != 0;
#else
    struct stat info;
    return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
#endif
}

static bool EnsureDirectory(const std::string& path, std::string& error) {
    if (path.empty() || path == ".") {
        return true;
    }
    std::string normalized = path;
    while (normalized.size() > 1 && (normalized[normalized.size() - 1] == '/' ||
                                     normalized[normalized.size() - 1] == '\\')) {
        normalized.erase(normalized.size() - 1);
    }
    if (PathIsDirectory(normalized)) {
        return true;
    }
    const std::size_t separator = normalized.find_last_of("/\\");
    if (separator != std::string::npos && separator > 0) {
        const std::string parent = normalized.substr(0, separator);
        const bool isDriveRoot = parent.size() == 2 && parent[1] == ':';
        if (!isDriveRoot && !EnsureDirectory(parent, error)) {
            return false;
        }
    }
#ifdef _WIN32
    const int created = _mkdir(normalized.c_str());
#else
    const int created = mkdir(normalized.c_str(), 0777);
#endif
    if (created != 0 && errno != EEXIST) {
        error = "cannot create directory '" + normalized + "': " + std::strerror(errno);
        return false;
    }
    if (!PathIsDirectory(normalized)) {
        error = "directory path is not a directory: '" + normalized + "'";
        return false;
    }
    return true;
}

static bool FileSizeBytes(const std::string& path, std::uint64_t& sizeOut, std::string& error) {
    std::ifstream file(path.c_str(), std::ios::in | std::ios::binary | std::ios::ate);
    if (!file) {
        error = "cannot open file: " + path;
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        error = "cannot determine file size: " + path;
        return false;
    }
    sizeOut = static_cast<std::uint64_t>(size);
    return true;
}

static std::string CurrentDirectoryPath() {
    char buffer[4096];
#ifdef _WIN32
    if (_getcwd(buffer, sizeof(buffer)) != nullptr) {
        return std::string(buffer);
    }
#else
    if (getcwd(buffer, sizeof(buffer)) != nullptr) {
        return std::string(buffer);
    }
#endif
    return "<unknown>";
}

static std::string FormatCommandLine(int argc, char** argv) {
    std::ostringstream os;
    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i] ? std::string(argv[i]) : std::string();
        if (i != 0) {
            os << ' ';
        }
        const bool needsQuotes = arg.empty() || arg.find_first_of(" \t\"") != std::string::npos;
        if (!needsQuotes) {
            os << arg;
            continue;
        }
        os << '"';
        for (std::size_t c = 0; c < arg.size(); ++c) {
            if (arg[c] == '"') {
                os << '\\';
            }
            os << arg[c];
        }
        os << '"';
    }
    return os.str();
}

// ---------------------------------------------------------------------------
// Engine binding helpers
// ---------------------------------------------------------------------------
static std::string ShapeToString(const std::vector<std::int64_t>& shape) {
    std::ostringstream os;
    os << '[';
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            os << ',';
        }
        os << shape[i];
    }
    os << ']';
    return os.str();
}

static std::string DataTypeName(DataType dtype) {
    switch (dtype) {
        case DataType::kUnknown: return "unknown";
        case DataType::kUInt8: return "uint8";
        case DataType::kInt8: return "int8";
        case DataType::kInt32: return "int32";
        case DataType::kFloat16: return "float16";
        case DataType::kFloat32: return "float32";
    }
    return "unrecognized";
}

static std::string SpecToString(const TensorBindingSpec& spec) {
    std::ostringstream os;
    os << "name=" << spec.name << " dtype=" << DataTypeName(spec.dtype)
       << " shape=" << ShapeToString(spec.shape);
    return os.str();
}

static const char* PushResultName(PushResult result) {
    switch (result) {
        case PushResult::kOk: return "kOk";
        case PushResult::kNotRunning: return "kNotRunning";
        case PushResult::kUnknownModule: return "kUnknownModule";
        case PushResult::kNotSource: return "kNotSource";
        case PushResult::kNotPassiveSource: return "kNotPassiveSource";
        case PushResult::kQueueFull: return "kQueueFull";
        case PushResult::kClosed: return "kClosed";
    }
    return "unrecognized";
}

struct EngineInfo {
    std::string inputName;
    std::string outputName;
    std::string format;
    std::string backend = "tensorrt";
    std::vector<std::int64_t> inputShape;
    std::vector<std::int64_t> outputShape;
    int targetWidth = 0;
    int targetHeight = 0;
    int maxBatchSize = 0;
};

static bool ProbeEngine(const AbOptions& options, RawLog& log, EngineInfo& info, std::string& error) {
    info = EngineInfo();
    ModelEngine engine;
    ModelEngineConfig config;
    config.backend = "tensorrt";
    config.modelPath = options.engine;
    config.deviceId = 0;
    config.maxBatchSize = options.batch;
    config.modelVersion = "ab-benchmark";

    const ErrorCode loadCode = engine.Load(config);
    if (loadCode != ErrorCode::SUCCESS) {
        const std::string detail = engine.GetLastError();
        error = "TensorRT engine load failed for '" + options.engine + "': " +
                std::string(ToString(loadCode)) + (detail.empty() ? "" : " (" + detail + ")");
        log.Line("ERROR", error);
        return false;
    }
    log.Line("INFO", "engine.loaded=true backend=" + engine.BackendName() +
                         " max_batch_size=" + Integer(engine.MaxBatchSize()) +
                         " model_version=" + engine.ModelVersion());

    const std::vector<TensorBindingSpec> inputs = engine.GetInputSpecs();
    const std::vector<TensorBindingSpec> outputs = engine.GetOutputSpecs();
    log.Line("INFO", "engine.input_count=" + Integer(inputs.size()) +
                         " engine.output_count=" + Integer(outputs.size()));
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        log.Line("INFO", "engine.input[" + Integer(i) + "]=" + SpecToString(inputs[i]));
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        log.Line("INFO", "engine.output[" + Integer(i) + "]=" + SpecToString(outputs[i]));
    }

    if (inputs.size() != 1) {
        error = "engine probe: expected exactly 1 input binding, got " + Integer(inputs.size());
        log.Line("ERROR", error);
        return false;
    }
    if (outputs.size() != 1) {
        error = "engine probe: expected exactly 1 output binding, got " + Integer(outputs.size());
        log.Line("ERROR", error);
        return false;
    }

    const TensorBindingSpec& input = inputs[0];
    const TensorBindingSpec& output = outputs[0];
    if (input.dtype != DataType::kFloat32 && input.dtype != DataType::kUnknown) {
        error = "engine probe: input '" + input.name + "' dtype " + DataTypeName(input.dtype) +
                " is not float32";
        log.Line("ERROR", error);
        return false;
    }
    if (input.shape.size() != 4) {
        error = "engine probe: input '" + input.name + "' must be rank 4 [B,3,H,W], got " +
                ShapeToString(input.shape);
        log.Line("ERROR", error);
        return false;
    }
    if (input.shape[1] != 3) {
        error = "engine probe: input '" + input.name + "' must have 3 channels (shape[1] == 3), got " +
                ShapeToString(input.shape);
        log.Line("ERROR", error);
        return false;
    }
    if (input.shape[0] > 0 && input.shape[0] != options.batch) {
        error = "engine probe: static input batch dimension " + Integer(input.shape[0]) +
                " does not match --batch " + Integer(options.batch);
        log.Line("ERROR", error);
        return false;
    }
    if (input.shape[2] == 0 || input.shape[3] == 0) {
        error = "engine probe: input '" + input.name + "' has a zero spatial dimension: " +
                ShapeToString(input.shape);
        log.Line("ERROR", error);
        return false;
    }
    if (engine.MaxBatchSize() < options.batch) {
        error = "engine probe: engine max batch size " + Integer(engine.MaxBatchSize()) +
                " is smaller than requested --batch " + Integer(options.batch);
        log.Line("ERROR", error);
        return false;
    }
    if (output.dtype != DataType::kFloat32 && output.dtype != DataType::kUnknown) {
        error = "engine probe: output '" + output.name + "' dtype " + DataTypeName(output.dtype) +
                " is not float32";
        log.Line("ERROR", error);
        return false;
    }

    const int targetWidth = input.shape[3] > 0 ? static_cast<int>(input.shape[3]) : 640;
    const int targetHeight = input.shape[2] > 0 ? static_cast<int>(input.shape[2]) : 640;
    const std::size_t outputRank = output.shape.size();
    std::string format;

    auto reject = [&](const std::string& message) {
        error = "engine probe: " + message;
        log.Line("ERROR", error);
    };

    if (options.format == "auto") {
        if (outputRank == 2) {
            if (output.shape[1] == 6 || output.shape[1] < 0) {
                format = "xyxy6";
            }
        } else if (outputRank == 3) {
            if (output.shape[2] == 6 || output.shape[2] < 0) {
                format = "xyxy6";
            } else if ((output.shape[1] >= 5 || output.shape[1] < 0) &&
                       (output.shape[2] > 6 || output.shape[2] < 0)) {
                format = "yolov8";
            }
        }
        if (format.empty()) {
            reject("cannot auto-detect detection output format from output shape " +
                   ShapeToString(output.shape) + "; pass --format xyxy6|yolov8 only if the layout is known");
            return false;
        }
    } else {
        format = options.format;
    }

    if (format == "xyxy6") {
        if (outputRank == 2) {
            if (output.shape[1] != 6 && output.shape[1] >= 0) {
                reject("output shape " + ShapeToString(output.shape) + " is not [R,6]");
                return false;
            }
        } else if (outputRank == 3) {
            if (output.shape[2] != 6 && output.shape[2] >= 0) {
                reject("output shape " + ShapeToString(output.shape) + " is not [B,R,6]");
                return false;
            }
        } else {
            reject("xyxy6 requires output rank 2 or 3, got " + ShapeToString(output.shape));
            return false;
        }
        if (outputRank == 2 && options.batch != 1) {
            reject("output shape " + ShapeToString(output.shape) +
                   " has no batch dimension and cannot serve --batch " + Integer(options.batch));
            return false;
        }
    } else {
        // yolov8: [B, 4 + numClasses, numAnchors]
        if (outputRank != 3) {
            reject("yolov8 requires output rank 3 [B,4+C,A], got " + ShapeToString(output.shape));
            return false;
        }
        if (output.shape[1] >= 0 && output.shape[1] < 5) {
            reject("yolov8 output shape " + ShapeToString(output.shape) +
                   " has fewer than 5 channels (4 box + at least 1 class score)");
            return false;
        }
    }
    if (outputRank == 3 && output.shape[0] > 0 && output.shape[0] != options.batch) {
        reject("static output batch dimension " + Integer(output.shape[0]) +
               " does not match --batch " + Integer(options.batch));
        return false;
    }

    info.inputName = input.name.empty() ? "input" : input.name;
    info.outputName = output.name;
    info.format = format;
    info.inputShape = input.shape;
    info.outputShape = output.shape;
    info.targetWidth = targetWidth;
    info.targetHeight = targetHeight;
    info.maxBatchSize = engine.MaxBatchSize();
    log.Line("INFO", "engine.probe_result=ok format=" + info.format +
                         " target_width=" + Integer(info.targetWidth) +
                         " target_height=" + Integer(info.targetHeight) +
                         " input_name=" + info.inputName + " output_name=" + info.outputName);
    return true;
}

// ---------------------------------------------------------------------------
// Real frame feeder: one device buffer per independent channel/camera.
// ---------------------------------------------------------------------------
class FrameFeeder {
public:
    FrameFeeder()
        : m_channels(0), m_width(0), m_height(0), m_deviceId(0), m_cameraBase(0), m_bytesPerChannel(0) {}

    bool Init(int channels, int width, int height, int deviceId, std::uint32_t cameraBase,
              std::string& error) {
        m_channels = channels;
        m_width = width;
        m_height = height;
        m_deviceId = deviceId;
        m_cameraBase = cameraBase;
        m_bytesPerChannel = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u;
        if (!GpuDevice::SetCurrentDevice(deviceId)) {
            error = "GpuDevice::SetCurrentDevice(" + Integer(deviceId) + ") failed";
            return false;
        }
        m_buffers.clear();
        m_records.clear();
        m_nextSeq.assign(static_cast<std::size_t>(channels), 0);

        for (int c = 0; c < channels; ++c) {
            // Distinct constant RGB fill per channel: the frame content is real
            // input to the preprocessing/inference path and differs per route.
            std::vector<std::uint8_t> pixels(m_bytesPerChannel);
            const std::uint8_t baseR = static_cast<std::uint8_t>((c * 53 + 17) & 0xff);
            const std::uint8_t baseG = static_cast<std::uint8_t>((c * 97 + 41) & 0xff);
            const std::uint8_t baseB = static_cast<std::uint8_t>((c * 29 + 71) & 0xff);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const std::size_t offset =
                        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(x)) * 3u;
                    pixels[offset + 0] = static_cast<std::uint8_t>((baseR + x * 3 + y * 5) & 0xff);
                    pixels[offset + 1] = static_cast<std::uint8_t>((baseG + x * 7 + y * 2) & 0xff);
                    pixels[offset + 2] = static_cast<std::uint8_t>((baseB + x * 11 + y * 3) & 0xff);
                }
            }
            std::shared_ptr<GpuBuffer> buffer =
                GpuBuffer::Allocate(m_bytesPerChannel, deviceId, MemoryType::kDevice);
            if (!buffer || !buffer->IsValid()) {
                error = "GpuBuffer::Allocate failed for channel " + Integer(c) + " (" +
                        Integer(m_bytesPerChannel) + " bytes, device " + Integer(deviceId) + ")";
                return false;
            }
            if (!buffer->CopyFromHost(&pixels[0], m_bytesPerChannel, nullptr)) {
                error = "GpuBuffer::CopyFromHost failed for channel " + Integer(c);
                return false;
            }
            std::shared_ptr<FrameRecord> record = std::make_shared<FrameRecord>();
            record->stamp.key.sourceId = m_cameraBase + static_cast<std::uint32_t>(c);
            record->stamp.key.frameIndex = 0;
            record->buffer = buffer;
            record->width = width;
            record->height = height;
            record->pitch = width * 3;
            record->format = PixelFormat::kRGB8;
            m_buffers.push_back(buffer);
            m_records.push_back(record);
        }
        return true;
    }

    GpuFrame MakeFrame(int channel) {
        const std::size_t index = static_cast<std::size_t>(channel);
        const std::uint64_t sequence = ++m_nextSeq[index];
        const std::uint32_t cameraId = m_cameraBase + static_cast<std::uint32_t>(channel);
        FrameStamp stamp;
        stamp.key.sourceId = cameraId;
        stamp.key.epoch = 0;
        stamp.key.frameIndex = sequence;
        stamp.key.routeEpoch = 0;
        stamp.ptsUs = static_cast<std::int64_t>(sequence * 33333ULL);

        GpuFrame frame;
        frame.buffer = m_buffers[index];
        frame.frameId = sequence;
        frame.ptsUs = stamp.ptsUs;
        frame.streamId = cameraId;
        frame.stamp = stamp;
        frame.frameRef = m_records[index];
        frame.width = m_width;
        frame.height = m_height;
        frame.pitch = m_width * 3;
        frame.format = PixelFormat::kRGB8;
        return frame;
    }

    std::size_t BytesPerChannel() const { return m_bytesPerChannel; }
    std::size_t TotalBytes() const { return m_bytesPerChannel * static_cast<std::size_t>(m_channels); }

private:
    int m_channels;
    int m_width;
    int m_height;
    int m_deviceId;
    std::uint32_t m_cameraBase;
    std::size_t m_bytesPerChannel;
    std::vector<std::shared_ptr<GpuBuffer> > m_buffers;
    std::vector<std::shared_ptr<FrameRecord> > m_records;
    std::vector<std::uint64_t> m_nextSeq;
};

// ---------------------------------------------------------------------------
// Sink state & sink modules
// ---------------------------------------------------------------------------
class SinkState {
public:
    struct Snapshot {
        std::uint64_t emitted = 0;
        std::uint64_t duplicates = 0;
        std::uint64_t invalid = 0;
        std::uint64_t detections = 0;
        std::uint64_t messages = 0;
        std::string invalidSample;
    };

    SinkState(std::uint32_t cameraBase, int channels)
        : m_cameraBase(cameraBase), m_channels(channels) {}

    void Add(const FrameStamp& rawStamp, std::uint64_t legacyFrameId, std::uint32_t legacyStreamId,
             std::size_t detections) {
        const FrameStamp stamp = ResolveFrameStamp(rawStamp, legacyFrameId, legacyStreamId, 0);
        std::lock_guard<std::mutex> lock(m_mutex);
        ++m_messages;
        m_detections += static_cast<std::uint64_t>(detections);
        const bool validSource = stamp.key.sourceId >= m_cameraBase &&
                                 stamp.key.sourceId < m_cameraBase +
                                                           static_cast<std::uint32_t>(m_channels);
        if (!validSource || stamp.key.frameIndex == 0 || stamp.key.epoch != 0 ||
            stamp.key.routeEpoch != 0) {
            ++m_invalid;
            if (m_invalidSample.empty()) {
                m_invalidSample = "sourceId=" + Integer(stamp.key.sourceId) +
                                  " frameIndex=" + Integer(stamp.key.frameIndex) +
                                  " epoch=" + Integer(stamp.key.epoch) +
                                  " routeEpoch=" + Integer(stamp.key.routeEpoch);
            }
            return;
        }
        if (!m_seen.insert(stamp.key).second) {
            ++m_duplicates;
            return;
        }
        ++m_emitted;
    }

    void AddInvalidMessage(const std::string& reason) {
        std::lock_guard<std::mutex> lock(m_mutex);
        ++m_messages;
        ++m_invalid;
        if (m_invalidSample.empty()) {
            m_invalidSample = reason;
        }
    }

    Snapshot Get() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        Snapshot snapshot;
        snapshot.emitted = m_emitted;
        snapshot.duplicates = m_duplicates;
        snapshot.invalid = m_invalid;
        snapshot.detections = m_detections;
        snapshot.messages = m_messages;
        snapshot.invalidSample = m_invalidSample;
        return snapshot;
    }

private:
    mutable std::mutex m_mutex;
    std::uint32_t m_cameraBase;
    int m_channels;
    std::unordered_set<FrameKey> m_seen;
    std::uint64_t m_emitted = 0;
    std::uint64_t m_duplicates = 0;
    std::uint64_t m_invalid = 0;
    std::uint64_t m_detections = 0;
    std::uint64_t m_messages = 0;
    std::string m_invalidSample;
};

class PassiveSource : public Module {
public:
    explicit PassiveSource(const std::string& name) : Module(name) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message&) override {}
};

class FusedSink : public Module {
public:
    FusedSink(const std::string& name, std::shared_ptr<SinkState> state)
        : Module(name), m_state(std::move(state)) {}

    void Process(Message& inputMessage) override {
        if (!inputMessage.HasType<DetectBatchResult>()) {
            m_state->AddInvalidMessage("fused sink: message is not DetectBatchResult");
            return;
        }
        const DetectBatchResult& batch = inputMessage.Borrow<DetectBatchResult>();
        for (std::size_t i = 0; i < batch.size(); ++i) {
            m_state->Add(batch[i].stamp, batch[i].frameId, batch[i].streamId,
                         batch[i].detections.size());
        }
    }

private:
    std::shared_ptr<SinkState> m_state;
};

class StagedSink : public Module {
public:
    StagedSink(const std::string& name, std::shared_ptr<SinkState> state)
        : Module(name), m_state(std::move(state)) {}

    void Process(Message& inputMessage) override {
        if (!inputMessage.HasType<DetectionBatch>()) {
            m_state->AddInvalidMessage("staged sink: message is not DetectionBatch");
            return;
        }
        const DetectionBatch& batch = inputMessage.Borrow<DetectionBatch>();
        for (std::size_t i = 0; i < batch.items.size(); ++i) {
            const FrameDetections& item = batch.items[i];
            m_state->Add(item.stamp, item.frameId, item.streamId, item.detections.size());
        }
    }

private:
    std::shared_ptr<SinkState> m_state;
};

// ---------------------------------------------------------------------------
// Cell outcome & runtime helpers
// ---------------------------------------------------------------------------
struct CellOutcome {
    int exitCode = kExitOk;
    double durationMs = 0.0;
    std::uint64_t framesIn = 0;
    std::uint64_t framesOut = 0;
    std::uint64_t warmupFrames = 0;
    std::uint64_t baselineEmitted = 0;
    std::uint64_t sinkEmittedTotal = 0;
    std::uint64_t sinkDuplicates = 0;
    std::uint64_t sinkInvalid = 0;
    std::uint64_t sinkMessages = 0;
    std::uint64_t detections = 0;
    std::uint64_t moduleDropped = 0;
    std::uint64_t moduleErrors = 0;
    bool measurementCompleted = false;
    bool fusedFailed = false;
    std::string fusedError;
    std::string error;
    std::vector<CounterSnapshot> counters;
    std::vector<Summary> summaries;
    PipelineSnapshot finalSnapshot;
    bool hasFinalSnapshot = false;
};

static bool CheckRuntimeFailure(const Pipeline& pipeline,
                                const std::shared_ptr<GpuModelInferModule>& fused,
                                std::string& error) {
    if (fused) {
        std::string moduleError;
        if (fused->IsFailed(&moduleError)) {
            error = "GpuModelInferModule terminal failure: " + moduleError;
            return true;
        }
    }
    const PipelineSnapshot snapshot = pipeline.GetSnapshot();
    if (snapshot.code != ErrorCode::SUCCESS) {
        error = "pipeline execution failed: code=" + std::string(ToString(snapshot.code)) +
                " msg=" + snapshot.msg;
        return true;
    }
    return false;
}

static bool WaitForEmitted(Pipeline& pipeline,
                           const std::shared_ptr<GpuModelInferModule>& fused,
                           const std::shared_ptr<SinkState>& sink, std::uint64_t target,
                           const std::string& phase, int timeoutMs, int& exitCode,
                           std::string& error) {
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    for (;;) {
        const SinkState::Snapshot state = sink->Get();
        if (state.duplicates != 0 || state.invalid != 0) {
            exitCode = kExitMeasurement;
            error = phase + ": unexpected sink state duplicates=" + Integer(state.duplicates) +
                    " invalid=" + Integer(state.invalid) +
                    (state.invalidSample.empty() ? "" : " (" + state.invalidSample + ")");
            return false;
        }
        if (state.emitted >= target) {
            return true;
        }
        std::string runtimeError;
        if (CheckRuntimeFailure(pipeline, fused, runtimeError)) {
            exitCode = kExitRuntime;
            error = phase + ": " + runtimeError;
            return false;
        }
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (elapsedMs > static_cast<double>(timeoutMs)) {
            exitCode = kExitMeasurement;
            error = phase + ": drain timed out after " + Real(elapsedMs) + " ms (target=" +
                    Integer(target) + ", emitted=" + Integer(state.emitted) + ")";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

static bool IsDropCounterName(const std::string& name) {
    return name.find("Dropped") != std::string::npos || name.find("dropped") != std::string::npos ||
           name.find("Abandoned") != std::string::npos;
}

static bool IsErrorCounterName(const std::string& name) {
    return name.find("ErrorsTotal") != std::string::npos || EndsWith(name, "errorsTotal") ||
           EndsWith(name, "inferFailedTotal");
}

static void AddPreprocessConfig(Config& config, const EngineInfo& info) {
    config.Add("targetWidth", info.targetWidth);
    config.Add("targetHeight", info.targetHeight);
    config.Add("swapRB", false);
    config.Add("scale", 1.0f / 255.0f);
    config.Add("meanR", 0.0f);
    config.Add("meanG", 0.0f);
    config.Add("meanB", 0.0f);
    config.Add("stdR", 1.0f);
    config.Add("stdG", 1.0f);
    config.Add("stdB", 1.0f);
    config.Add("outputName", info.inputName);
    config.Add("deviceId", 0);
    config.Add("enableGpuTiming", false);
}

// ---------------------------------------------------------------------------
// One measured cell
// ---------------------------------------------------------------------------
static bool RunCell(const AbOptions& options, const EngineInfo& info, RawLog& log, CellOutcome& out) {
    out = CellOutcome();
    bool ok = true;
    auto Fail = [&out, &ok](int code, const std::string& message) {
        ok = false;
        if (out.exitCode == kExitOk) {
            out.exitCode = code;
        }
        if (!out.error.empty()) {
            out.error += "; ";
        }
        out.error += message;
    };

    RegisterBuiltinGpuModules();

    log.Line("INFO", "cell.begin mode=" + options.mode + " model=" + options.model +
                         " task=" + options.task + " engine=" + options.engine +
                         " pattern=" + options.pattern + " channels=" + Integer(options.channels) +
                         " batch=" + Integer(options.batch) +
                         " warmup_sec=" + Real(options.warmupSec) +
                         " measure_sec=" + Real(options.measureSec) +
                         " burst_busy_ms=" + Real(options.burstBusyMs) +
                         " burst_idle_ms=" + Real(options.burstIdleMs) +
                         " format=" + info.format + " target_width=" + Integer(info.targetWidth) +
                         " target_height=" + Integer(info.targetHeight));

    FrameFeeder feeder;
    std::string feederError;
    if (!feeder.Init(options.channels, kFrameWidth, kFrameHeight, 0, kCameraIdBase, feederError)) {
        Fail(kExitGpu, feederError);
        log.Line("ERROR", feederError);
        return false;
    }
    log.Line("INFO", "frames.source=rgb8 width=" + Integer(kFrameWidth) +
                         " height=" + Integer(kFrameHeight) +
                         " channels=" + Integer(options.channels) +
                         " camera_id_base=" + Integer(kCameraIdBase) +
                         " distinct_frame_content_per_channel=true device_buffers=" +
                         Integer(static_cast<std::uint64_t>(options.channels)) +
                         " bytes_per_channel=" + Integer(feeder.BytesPerChannel()) +
                         " total_device_bytes=" + Integer(feeder.TotalBytes()));

    const std::shared_ptr<SinkState> sinkState =
        std::make_shared<SinkState>(kCameraIdBase, options.channels);
    const std::shared_ptr<PassiveSource> source = std::make_shared<PassiveSource>("src");
    std::shared_ptr<GpuModelInferModule> fused;
    std::shared_ptr<Module> sinkModule;
    PipelineBuilder builder;

    if (options.mode == "fused") {
        fused = std::make_shared<GpuModelInferModule>("infer");
        Config config;
        config.Add("backend", std::string("tensorrt"));
        config.Add("modelPath", std::string(options.engine));
        config.Add("modelVersion", std::string("ab-benchmark"));
        config.Add("deviceId", 0);
        config.Add("maxBatchSize", options.batch);
        config.Add("numContexts", 1);
        const int perCameraBuffer = options.batch + 1;
        config.Add("maxBufferedFramesPerCamera", perCameraBuffer);
        config.Add("blockWaitTimeoutMs", kBlockWaitTimeoutMs);
        config.Add("maxBatchWaitMs", kFusedBatchWaitMs);
        config.Add("pollIntervalMs", 1);
        config.Add("idleWakeMs", 10);
        config.Add("reloadSwitchTimeoutMs", 5000);
        config.Add("cascadeRole", std::string("standalone"));
        config.Add("maxPendingCascadeBatches", 4);
        config.Add("bufferPolicy", std::string("block"));
        config.Add("targetWidth", info.targetWidth);
        config.Add("targetHeight", info.targetHeight);
        config.Add("swapRB", false);
        config.Add("scale", 1.0f / 255.0f);
        config.Add("meanR", 0.0f);
        config.Add("meanG", 0.0f);
        config.Add("meanB", 0.0f);
        config.Add("stdR", 1.0f);
        config.Add("stdG", 1.0f);
        config.Add("stdB", 1.0f);
        config.Add("outputName", info.inputName);
        config.Add("postprocessKind", std::string("detection"));
        config.Add("format", info.format);
        config.Add("scoreThreshold", 0.25f);
        config.Add("nmsIouThreshold", 0.45f);
        config.Add("maxDetections", 100);
        // GPU NMS keeps the staged and fused paths comparable at B>1; the CPU
        // NMS path in GpuPostprocessModule is far too slow for 16-64 routes
        // and large batches.
        config.Add("nmsBackend", std::string("gpu"));
        config.Add("enableGpuTiming", false);

        const ErrorCode configured = fused->Configure(config);
        if (configured != ErrorCode::SUCCESS) {
            const std::string message =
                "GpuModelInferModule::Configure failed: " + std::string(ToString(configured));
            Fail(kExitRuntime, message);
            log.Line("ERROR", message);
            return false;
        }
        sinkModule = std::make_shared<FusedSink>("sink", sinkState);
        builder.AddModules(source, fused, sinkModule)
            .Connect("src", "infer")
            .Connect("infer", "sink");
        log.Line("INFO", "pipeline.topology=src->infer(GpuModelInferModule standalone detection)->sink");
        log.Line("INFO", "runtime.fused.max_batch_size=" + Integer(options.batch) +
                             " num_contexts=1 buffer_policy=block block_wait_timeout_ms=" +
                             Integer(kBlockWaitTimeoutMs) + " max_buffered_frames_per_camera=" +
                             Integer(perCameraBuffer) + " max_batch_wait_ms=" +
                             Integer(kFusedBatchWaitMs) + " output_name=" + info.outputName);
    } else {
        const std::shared_ptr<GpuPreprocessModule> preprocess =
            std::make_shared<GpuPreprocessModule>("pre", 0);
        Config preprocessConfig;
        AddPreprocessConfig(preprocessConfig, info);
        ErrorCode configured = preprocess->Configure(preprocessConfig);
        if (configured != ErrorCode::SUCCESS) {
            const std::string message =
                "GpuPreprocessModule::Configure failed: " + std::string(ToString(configured));
            Fail(kExitRuntime, message);
            log.Line("ERROR", message);
            return false;
        }

        const std::shared_ptr<GpuBatcherModule> batcher =
            std::make_shared<GpuBatcherModule>("batch", static_cast<std::size_t>(options.batch), 0);
        Config batcherConfig;
        batcherConfig.Add("maxBatchSize", options.batch);
        batcherConfig.Add("routeCount", 0);
        batcherConfig.Add("dynamicRoutes", false);
        batcherConfig.Add("maxWaitMs", kBatcherMaxWaitMs);
        batcherConfig.Add("deviceId", 0);
        batcherConfig.Add("enableGpuTiming", false);
        configured = batcher->Configure(batcherConfig);
        if (configured != ErrorCode::SUCCESS) {
            const std::string message =
                "GpuBatcherModule::Configure failed: " + std::string(ToString(configured));
            Fail(kExitRuntime, message);
            log.Line("ERROR", message);
            return false;
        }

        const std::shared_ptr<GpuInferModule> infer = std::make_shared<GpuInferModule>("infer", 0);
        Config inferConfig;
        inferConfig.Add("backend", std::string("tensorrt"));
        inferConfig.Add("modelPath", std::string(options.engine));
        inferConfig.Add("maxBatchSize", options.batch);
        inferConfig.Add("deviceId", 0);
        inferConfig.Add("enableGpuTiming", false);
        configured = infer->Configure(inferConfig);
        if (configured != ErrorCode::SUCCESS) {
            const std::string message =
                "GpuInferModule::Configure failed: " + std::string(ToString(configured));
            Fail(kExitRuntime, message);
            log.Line("ERROR", message);
            return false;
        }

        const std::shared_ptr<GpuPostprocessModule> postprocess =
            std::make_shared<GpuPostprocessModule>("post", 0);
        Config postprocessConfig;
        postprocessConfig.Add("format", info.format);
        postprocessConfig.Add("scoreThreshold", 0.25f);
        postprocessConfig.Add("nmsIouThreshold", 0.45f);
        postprocessConfig.Add("maxDetections", 100);
        postprocessConfig.Add("nmsBackend", std::string("gpu"));
        postprocessConfig.Add("deviceId", 0);
        postprocessConfig.Add("enableGpuTiming", false);
        configured = postprocess->Configure(postprocessConfig);
        if (configured != ErrorCode::SUCCESS) {
            const std::string message =
                "GpuPostprocessModule::Configure failed: " + std::string(ToString(configured));
            Fail(kExitRuntime, message);
            log.Line("ERROR", message);
            return false;
        }

        sinkModule = std::make_shared<StagedSink>("sink", sinkState);
        builder.AddModules(source, preprocess, batcher, infer, postprocess, sinkModule)
            .Connect("src", "pre")
            .Connect("pre", "batch")
            .Connect("batch", "infer")
            .Connect("infer", "post")
            .Connect("post", "sink");
        log.Line("INFO", "pipeline.topology=src->pre(GpuPreprocessModule)->batch(GpuBatcherModule)->"
                             "infer(GpuInferModule TensorRT)->post(GpuPostprocessModule)->sink");
        log.Line("INFO", "runtime.staged.batcher_mode=single-route-fifo route_count=0 max_batch_size=" +
                             Integer(options.batch) + " max_wait_ms=" + Integer(kBatcherMaxWaitMs) +
                             " postprocess_format=" + info.format + " nms_backend=gpu");
    }

    ErrorCode buildCode = ErrorCode::SUCCESS;
    std::unique_ptr<Pipeline> pipeline = builder.Build(kQueueCapacity, &buildCode);
    if (!pipeline) {
        const std::string message =
            "PipelineBuilder::Build failed: " + std::string(ToString(buildCode));
        Fail(kExitRuntime, message);
        log.Line("ERROR", message);
        return false;
    }
    if (options.threads > 0) {
        pipeline->GetContext()->WithThreadPoolSize(static_cast<std::size_t>(options.threads));
    }
    log.Line("INFO", "scheduler.threads=" + Integer(options.threads) +
                         " (0 means one thread per module)");

    const ErrorCode initCode = pipeline->Init();
    if (initCode != ErrorCode::SUCCESS) {
        std::string message =
            "pipeline Init failed: " + std::string(ToString(initCode));
        const PipelineSnapshot snapshot = pipeline->GetSnapshot();
        if (!snapshot.msg.empty()) {
            message += " snapshot_msg=" + snapshot.msg;
        }
        if (fused) {
            std::string moduleError;
            if (fused->IsFailed(&moduleError)) {
                message += " fused_failure=" + moduleError;
            }
        }
        Fail(kExitRuntime, message);
        log.Line("ERROR", message);
        const ErrorCode deinitCode = pipeline->DeInit();
        log.Line("INFO", "pipeline.init_failed.cleanup_deinit=" + std::string(ToString(deinitCode)));
        return false;
    }

    const ErrorCode startCode = pipeline->Start();
    if (startCode != ErrorCode::SUCCESS) {
        std::string message =
            "pipeline Start failed: " + std::string(ToString(startCode));
        const PipelineSnapshot snapshot = pipeline->GetSnapshot();
        if (!snapshot.msg.empty()) {
            message += " snapshot_msg=" + snapshot.msg;
        }
        Fail(kExitRuntime, message);
        log.Line("ERROR", message);
        const ErrorCode stopCode = pipeline->Stop();
        const ErrorCode deinitCode = pipeline->DeInit();
        log.Line("INFO", "pipeline.start_failed.cleanup_stop=" + std::string(ToString(stopCode)) +
                             " cleanup_deinit=" + std::string(ToString(deinitCode)));
        return false;
    }
    log.Line("INFO", "pipeline.init=SUCCESS pipeline.start=SUCCESS edge_queue_capacity=" +
                         Integer(kQueueCapacity));

    std::uint64_t baselineEmitted = 0;

    // ---- warm-up load (pattern applies to both warm-up and measure) ----
    if (ok) {
        log.Line("INFO", "phase.warmup.start planned_sec=" + Real(options.warmupSec) +
                             " pattern=" + options.pattern);
        const std::chrono::steady_clock::time_point phaseStart =
            std::chrono::steady_clock::now();
        const std::chrono::steady_clock::time_point deadline =
            phaseStart + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                             std::chrono::duration<double>(options.warmupSec));
        std::uint64_t pushed = 0;
        std::uint64_t channelIndex = 0;
        while (ok) {
            const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                break;
            }
            if (options.pattern == "burst") {
                const double elapsed = std::chrono::duration<double>(now - phaseStart).count();
                if (!BurstBusyAt(elapsed, options.burstBusyMs, options.burstIdleMs)) {
                    const double waitMs =
                        BurstMsUntilBusy(elapsed, options.burstBusyMs, options.burstIdleMs);
                    const double remainMs =
                        std::chrono::duration<double, std::milli>(deadline - now).count();
                    const double sleepMs = std::min(waitMs, remainMs);
                    if (sleepMs > 0.0) {
                        std::this_thread::sleep_for(
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(sleepMs / 1000.0)));
                    }
                    continue;
                }
            }
            const int channel =
                static_cast<int>(channelIndex % static_cast<std::uint64_t>(options.channels));
            ++channelIndex;
            GpuFrame frame = feeder.MakeFrame(channel);
            const PushResult pushResult = pipeline->Push("src", MakeMessage(frame));
            if (pushResult != PushResult::kOk) {
                Fail(kExitRuntime, "warmup: Pipeline::Push returned " +
                                       std::string(PushResultName(pushResult)) + " after " +
                                       Integer(pushed) + " accepted frames");
                break;
            }
            ++pushed;
            if (pushed % kProgressCheckEvery == 0) {
                std::string runtimeError;
                if (CheckRuntimeFailure(*pipeline, fused, runtimeError)) {
                    Fail(kExitRuntime, "warmup: " + runtimeError);
                    break;
                }
            }
        }
        const double generationMs = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - phaseStart)
                                        .count();
        out.warmupFrames = pushed;
        log.Line("INFO", "phase.warmup.generated frames=" + Integer(pushed) +
                             " elapsed_ms=" + Real(generationMs));
        if (ok && pushed == 0) {
            Fail(kExitMeasurement, "warmup generated 0 frames");
        }
        if (ok) {
            int waitExit = kExitOk;
            std::string waitError;
            if (!WaitForEmitted(*pipeline, fused, sinkState,
                                static_cast<std::uint64_t>(out.warmupFrames), "warmup",
                                kDrainTimeoutMs, waitExit, waitError)) {
                Fail(waitExit, waitError);
            } else {
                const SinkState::Snapshot state = sinkState->Get();
                baselineEmitted = state.emitted;
                out.baselineEmitted = baselineEmitted;
                log.Line("INFO", "phase.warmup.drained emitted=" + Integer(state.emitted) +
                                     " duplicates=" + Integer(state.duplicates) +
                                     " invalid=" + Integer(state.invalid));
                log.Line("INFO", "measure.baseline_emitted=" + Integer(baselineEmitted));
            }
        }
    }

    // ---- measured load ----
    if (ok) {
        log.Line("INFO", "phase.measure.start planned_sec=" + Real(options.measureSec) +
                             " pattern=" + options.pattern);
        const std::chrono::steady_clock::time_point measureStart =
            std::chrono::steady_clock::now();
        const std::chrono::steady_clock::time_point deadline =
            measureStart + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                               std::chrono::duration<double>(options.measureSec));
        std::uint64_t pushed = 0;
        std::uint64_t channelIndex = 0;
        while (ok) {
            const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                break;
            }
            if (options.pattern == "burst") {
                const double elapsed = std::chrono::duration<double>(now - measureStart).count();
                if (!BurstBusyAt(elapsed, options.burstBusyMs, options.burstIdleMs)) {
                    const double waitMs =
                        BurstMsUntilBusy(elapsed, options.burstBusyMs, options.burstIdleMs);
                    const double remainMs =
                        std::chrono::duration<double, std::milli>(deadline - now).count();
                    const double sleepMs = std::min(waitMs, remainMs);
                    if (sleepMs > 0.0) {
                        std::this_thread::sleep_for(
                            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(sleepMs / 1000.0)));
                    }
                    continue;
                }
            }
            const int channel =
                static_cast<int>(channelIndex % static_cast<std::uint64_t>(options.channels));
            ++channelIndex;
            GpuFrame frame = feeder.MakeFrame(channel);
            const PushResult pushResult = pipeline->Push("src", MakeMessage(frame));
            if (pushResult != PushResult::kOk) {
                Fail(kExitRuntime, "measure: Pipeline::Push returned " +
                                       std::string(PushResultName(pushResult)) + " after " +
                                       Integer(pushed) + " accepted frames");
                break;
            }
            ++pushed;
            if (pushed % kProgressCheckEvery == 0) {
                std::string runtimeError;
                if (CheckRuntimeFailure(*pipeline, fused, runtimeError)) {
                    Fail(kExitRuntime, "measure: " + runtimeError);
                    break;
                }
            }
        }
        const std::chrono::steady_clock::time_point generationEnd =
            std::chrono::steady_clock::now();
        const double generationMs =
            std::chrono::duration<double, std::milli>(generationEnd - measureStart).count();
        out.framesIn = pushed;
        log.Line("INFO", "phase.measure.generated frames_in=" + Integer(pushed) +
                             " elapsed_ms=" + Real(generationMs));

        if (!ok) {
            const SinkState::Snapshot state = sinkState->Get();
            out.framesOut =
                state.emitted >= baselineEmitted ? state.emitted - baselineEmitted : 0;
            out.durationMs = generationMs;
        } else if (pushed == 0) {
            out.framesOut = 0;
            out.durationMs = generationMs;
            Fail(kExitMeasurement, "measure generated 0 frames");
        } else {
            const std::uint64_t target = baselineEmitted + pushed;
            int waitExit = kExitOk;
            std::string waitError;
            const bool waited = WaitForEmitted(*pipeline, fused, sinkState, target, "measure",
                                               kDrainTimeoutMs, waitExit, waitError);
            const std::chrono::steady_clock::time_point measureDone =
                std::chrono::steady_clock::now();
            out.durationMs =
                std::chrono::duration<double, std::milli>(measureDone - measureStart).count();
            const SinkState::Snapshot state = sinkState->Get();
            out.framesOut =
                state.emitted >= baselineEmitted ? state.emitted - baselineEmitted : 0;
            if (!waited) {
                Fail(waitExit, waitError);
            }
            if (ok && out.framesOut != out.framesIn) {
                Fail(kExitMeasurement, "frames_out (" + Integer(out.framesOut) +
                                           ") != frames_in (" + Integer(out.framesIn) + ")");
            }
            log.Line("INFO", "phase.measure.finished frames_in=" + Integer(out.framesIn) +
                                 " frames_out=" + Integer(out.framesOut) +
                                 " duration_ms=" + FormatDurationMs(out.durationMs) +
                                 " measurement_ok=" + BoolText(ok));
            if (ok) {
                out.measurementCompleted = true;
            }
        }
    }

    // ---- cleanup, snapshots, metrics and final validation ----
    const PipelineSnapshot snapshotBeforeStop = pipeline->GetSnapshot();
    log.Line("INFO", "pipeline.snapshot.before_stop code=" +
                         std::string(ToString(snapshotBeforeStop.code)) +
                         " msg=" + snapshotBeforeStop.msg);
    if (fused) {
        std::string moduleError;
        if (fused->IsFailed(&moduleError)) {
            out.fusedFailed = true;
            out.fusedError = moduleError;
        }
    }
    const ErrorCode stopCode = pipeline->Stop();
    log.Line("INFO", "pipeline.stop code=" + std::string(ToString(stopCode)));
    if (stopCode != ErrorCode::SUCCESS) {
        Fail(kExitRuntime, "pipeline Stop failed: " + std::string(ToString(stopCode)));
    }
    if (fused) {
        std::string moduleError;
        if (fused->IsFailed(&moduleError)) {
            out.fusedFailed = true;
            out.fusedError = moduleError;
        }
    }

    const SinkState::Snapshot finalSink = sinkState->Get();
    out.sinkEmittedTotal = finalSink.emitted;
    out.sinkDuplicates = finalSink.duplicates;
    out.sinkInvalid = finalSink.invalid;
    out.sinkMessages = finalSink.messages;
    out.detections = finalSink.detections;

    const PipelineSnapshot snapshotAfterStop = pipeline->GetSnapshot();
    out.finalSnapshot = snapshotAfterStop;
    out.hasFinalSnapshot = true;
    log.Line("INFO", "pipeline.snapshot.after_stop=" + snapshotAfterStop.ToString());
    if (snapshotAfterStop.code != ErrorCode::SUCCESS) {
        Fail(kExitRuntime, "pipeline execution failed: code=" +
                               std::string(ToString(snapshotAfterStop.code)) +
                               " msg=" + snapshotAfterStop.msg);
    }
    if (out.fusedFailed) {
        Fail(kExitRuntime, "GpuModelInferModule terminal failure: " + out.fusedError);
    }

    {
        const std::shared_ptr<PipelineContext> context = pipeline->GetContext();
        if (context) {
            out.counters = context->GetMetrics().GetAllCounters();
            out.summaries = context->GetMetrics().GetAllSummaries();
        }
    }

    const ErrorCode deinitCode = pipeline->DeInit();
    log.Line("INFO", "pipeline.deinit code=" + std::string(ToString(deinitCode)));
    if (deinitCode != ErrorCode::SUCCESS) {
        Fail(kExitRuntime, "pipeline DeInit failed: " + std::string(ToString(deinitCode)));
    }

    // Drain/count contract. Any missed, duplicate or invalid output fails the cell.
    if (ok) {
        if (out.framesIn == 0) {
            Fail(kExitMeasurement, "frames_in == 0");
        }
        if (out.framesOut != out.framesIn) {
            Fail(kExitMeasurement, "frames_out (" + Integer(out.framesOut) +
                                       ") != frames_in (" + Integer(out.framesIn) + ")");
        }
        if (!out.measurementCompleted) {
            Fail(kExitMeasurement, "measurement did not complete");
        }
    }
    if (out.sinkDuplicates != 0) {
        Fail(kExitMeasurement, "duplicate output frames observed: " +
                                   Integer(out.sinkDuplicates));
    }
    if (out.sinkInvalid != 0) {
        Fail(kExitMeasurement, "invalid output frames observed: " +
                                   Integer(out.sinkInvalid) +
                                   (finalSink.invalidSample.empty() ? ""
                                                                    : " (" + finalSink.invalidSample + ")"));
    }

    for (std::size_t i = 0; i < out.counters.size(); ++i) {
        const CounterSnapshot& counter = out.counters[i];
        log.Line("INFO", "metric." + counter.name + "=" + Integer(counter.total));
        if (IsDropCounterName(counter.name)) {
            out.moduleDropped += counter.total;
        }
        if (IsErrorCounterName(counter.name)) {
            out.moduleErrors += counter.total;
        }
    }
    for (std::size_t i = 0; i < out.summaries.size(); ++i) {
        const Summary& summary = out.summaries[i];
        log.Line("INFO", "summary." + summary.name + " items_total=" + Integer(summary.itemsTotal) +
                             " last_ms=" + Real(summary.last) + " mean_ms=" + Real(summary.average) +
                             " p95_ms=" + Real(summary.p95) + " p99_ms=" + Real(summary.p99));
    }
    for (std::size_t i = 0; i < snapshotAfterStop.edges.size(); ++i) {
        const EdgeSnapshot& edge = snapshotAfterStop.edges[i];
        log.Line("INFO", "edge." + edge.Name() + " pushed_total=" + Integer(edge.pushedTotal) +
                             " popped_total=" + Integer(edge.poppedTotal) +
                             " dropped_total=" + Integer(edge.droppedTotal) +
                             " discarded_total=" + Integer(edge.discardedTotal) +
                             " size=" + Integer(edge.size));
        out.moduleDropped += edge.droppedTotal + edge.discardedTotal;
    }
    if (out.moduleDropped != 0) {
        Fail(kExitMeasurement, "drop counters are non-zero: " + Integer(out.moduleDropped));
    }
    if (out.moduleErrors != 0) {
        Fail(kExitRuntime, "module error counters are non-zero: " + Integer(out.moduleErrors));
    }

    log.Line("INFO", "warmup_frames=" + Integer(out.warmupFrames));
    log.Line("INFO", "measurement_completed=" + BoolText(out.measurementCompleted));
    log.Line("INFO", "frames_in=" + Integer(out.framesIn));
    log.Line("INFO", "frames_out=" + Integer(out.framesOut));
    const std::uint64_t inferredMissing =
        out.framesIn >= out.framesOut ? out.framesIn - out.framesOut : 0;
    log.Line("INFO", "frames_dropped=" + Integer(out.moduleDropped + inferredMissing));
    log.Line("INFO", "sink.emitted_total=" + Integer(out.sinkEmittedTotal) +
                         " sink.messages=" + Integer(out.sinkMessages) +
                         " sink.duplicates=" + Integer(out.sinkDuplicates) +
                         " sink.invalid=" + Integer(out.sinkInvalid) +
                         " detections_total=" + Integer(out.detections));
    log.Line("INFO", "module_dropped_total=" + Integer(out.moduleDropped) +
                         " module_errors_total=" + Integer(out.moduleErrors) +
                         " fused_failed=" + BoolText(out.fusedFailed));

    if (!ok) {
        if (out.exitCode == kExitOk) {
            out.exitCode = kExitRuntime;
        }
        log.Line("ERROR", "cell.failed exit_code=" + Integer(out.exitCode) + " error=" + out.error);
    } else {
        out.exitCode = kExitOk;
        log.Line("INFO", "cell.ok frames_in=" + Integer(out.framesIn) +
                             " frames_out=" + Integer(out.framesOut) +
                             " duration_ms=" + FormatDurationMs(out.durationMs));
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Result / metrics files
// ---------------------------------------------------------------------------
struct Provenance {
    std::string engineSha256;
    std::uint64_t engineSizeBytes = 0;
    bool onnxPresent = false;
    std::string onnxSha256;
    std::string onnxStatus;
};

static bool WriteResultsCsvFile(const std::string& path, const AbResult& row, std::string& error) {
    std::ofstream file(path.c_str(), std::ios::out | std::ios::trunc | std::ios::binary);
    if (!file) {
        error = "cannot open results CSV '" + path + "' for writing";
        return false;
    }
    file << kCsvHeader << '\n' << BuildCsvRow(row) << '\n';
    file.flush();
    if (!file) {
        error = "write error while writing results CSV '" + path + "'";
        return false;
    }
    return true;
}

static bool WriteTextFile(const std::string& path, const std::string& content, std::string& error) {
    std::ofstream file(path.c_str(), std::ios::out | std::ios::trunc | std::ios::binary);
    if (!file) {
        error = "cannot open '" + path + "' for writing";
        return false;
    }
    file << content;
    file.flush();
    if (!file) {
        error = "write error while writing '" + path + "'";
        return false;
    }
    return true;
}

static std::string ShapeJson(const std::vector<std::int64_t>& shape) {
    return ShapeToString(shape);
}

static bool WriteMetricsJson(const std::string& path, const AbResult& result,
                             const AbOptions& options, const EngineInfo& info,
                             const Provenance& provenance, const CellOutcome& outcome,
                             const std::string& errorText, std::string& error) {
    std::ofstream file(path.c_str(), std::ios::out | std::ios::trunc | std::ios::binary);
    if (!file) {
        error = "cannot open metrics JSON '" + path + "' for writing";
        return false;
    }
    const std::uint64_t missing =
        outcome.framesIn >= outcome.framesOut ? outcome.framesIn - outcome.framesOut : 0;
    const std::uint64_t gpuErrors =
        outcome.moduleErrors + (outcome.fusedFailed ? 1u : 0u) +
        ((outcome.hasFinalSnapshot && outcome.finalSnapshot.code != ErrorCode::SUCCESS) ? 1u : 0u);
    file << "{\n";
    file << "  \"driver\": \"nexusflow_gpu_pipeline_benchmark\",\n";
    file << "  \"mode\": \"" << JsonEscape(result.mode) << "\",\n";
    file << "  \"model\": \"" << JsonEscape(result.model) << "\",\n";
    file << "  \"task\": \"" << JsonEscape(result.task) << "\",\n";
    file << "  \"pattern\": \"" << JsonEscape(result.pattern) << "\",\n";
    file << "  \"engine\": \"" << JsonEscape(options.engine) << "\",\n";
    file << "  \"engine_sha256\": \"" << JsonEscape(provenance.engineSha256) << "\",\n";
    file << "  \"engine_size_bytes\": " << provenance.engineSizeBytes << ",\n";
    file << "  \"onnx\": \"" << JsonEscape(options.onnx) << "\",\n";
    file << "  \"onnx_present\": " << (provenance.onnxPresent ? "true" : "false") << ",\n";
    file << "  \"onnx_sha256\": \"" << JsonEscape(provenance.onnxSha256) << "\",\n";
    file << "  \"onnx_status\": \"" << JsonEscape(provenance.onnxStatus) << "\",\n";
    file << "  \"format\": \"" << JsonEscape(info.format) << "\",\n";
    file << "  \"input_name\": \"" << JsonEscape(info.inputName) << "\",\n";
    file << "  \"output_name\": \"" << JsonEscape(info.outputName) << "\",\n";
    file << "  \"input_shape\": " << ShapeJson(info.inputShape) << ",\n";
    file << "  \"output_shape\": " << ShapeJson(info.outputShape) << ",\n";
    file << "  \"target_width\": " << info.targetWidth << ",\n";
    file << "  \"target_height\": " << info.targetHeight << ",\n";
    file << "  \"engine_max_batch_size\": " << info.maxBatchSize << ",\n";
    file << "  \"channels\": " << result.channels << ",\n";
    file << "  \"batch\": " << result.batch << ",\n";
    file << "  \"warmup_sec\": " << Real(options.warmupSec) << ",\n";
    file << "  \"measure_sec\": " << Real(options.measureSec) << ",\n";
    file << "  \"burst_busy_ms\": " << Real(options.burstBusyMs) << ",\n";
    file << "  \"burst_idle_ms\": " << Real(options.burstIdleMs) << ",\n";
    file << "  \"exit_code\": " << result.exitCode << ",\n";
    file << "  \"status\": \"" << JsonEscape(result.status) << "\",\n";
    file << "  \"duration_ms\": " << FormatDurationMs(result.durationMs) << ",\n";
    file << "  \"frames_in\": " << outcome.framesIn << ",\n";
    file << "  \"frames_out\": " << outcome.framesOut << ",\n";
    file << "  \"frames_dropped\": " << (outcome.moduleDropped + missing) << ",\n";
    file << "  \"module_dropped_total\": " << outcome.moduleDropped << ",\n";
    file << "  \"module_errors_total\": " << outcome.moduleErrors << ",\n";
    file << "  \"gpu_errors_total\": " << gpuErrors << ",\n";
    file << "  \"measurement_completed\": "
         << (outcome.measurementCompleted ? "true" : "false") << ",\n";
    file << "  \"warmup_frames\": " << outcome.warmupFrames << ",\n";
    file << "  \"baseline_emitted\": " << outcome.baselineEmitted << ",\n";
    file << "  \"sink_emitted_total\": " << outcome.sinkEmittedTotal << ",\n";
    file << "  \"sink_duplicates\": " << outcome.sinkDuplicates << ",\n";
    file << "  \"sink_invalid\": " << outcome.sinkInvalid << ",\n";
    file << "  \"detections_total\": " << outcome.detections << ",\n";
    file << "  \"pipeline_code\": \""
         << JsonEscape(outcome.hasFinalSnapshot
                           ? std::string(ToString(outcome.finalSnapshot.code))
                           : std::string("NOT_RUN"))
         << "\",\n";
    file << "  \"pipeline_msg\": \""
         << JsonEscape(outcome.hasFinalSnapshot ? outcome.finalSnapshot.msg : std::string())
         << "\",\n";
    file << "  \"fused_failed\": " << (outcome.fusedFailed ? "true" : "false") << ",\n";
    file << "  \"fused_error\": \"" << JsonEscape(outcome.fusedError) << "\",\n";
    file << "  \"error\": \"" << JsonEscape(errorText) << "\",\n";
    file << "  \"log\": \"" << JsonEscape(kRawLogName) << "\",\n";
    file << "  \"counters\": [";
    for (std::size_t i = 0; i < outcome.counters.size(); ++i) {
        if (i != 0) {
            file << ", ";
        }
        file << "{\"name\": \"" << JsonEscape(outcome.counters[i].name) << "\", \"total\": "
             << outcome.counters[i].total << "}";
    }
    file << "]\n}\n";
    file.flush();
    if (!file) {
        error = "write error while writing metrics JSON '" + path + "'";
        return false;
    }
    return true;
}

} // namespace nf_ab_driver

int main(int argc, char** argv) {
    using namespace nf_ab_driver;

    const std::chrono::steady_clock::time_point toolStart = std::chrono::steady_clock::now();

    static const char* const kEnvNames[] = {
        "NF_AB_MODE",          "NF_AB_MODEL",          "NF_AB_TASK",
        "NF_AB_ENGINE",        "NF_AB_ONNX",           "NF_AB_CHANNELS",
        "NF_AB_BATCH",         "NF_AB_PATTERN",        "NF_AB_FORMAT",
        "NF_AB_WARMUP_SEC",    "NF_AB_MEASURE_SEC",    "NF_AB_BURST_BUSY_MS",
        "NF_AB_BURST_IDLE_MS", "NF_AB_THREADS",        "NF_AB_OUT_DIR",
    };

    AbEnv env;
    for (std::size_t i = 0; i < sizeof(kEnvNames) / sizeof(kEnvNames[0]); ++i) {
        const char* value = std::getenv(kEnvNames[i]);
        if (value != nullptr) {
            env.set(kEnvNames[i], std::string(value));
        }
    }

    AbOptions options;
    std::string optionError;
    const bool parsed = ParseAbOptions(argc, argv, env, options, optionError);
    if (parsed && options.help) {
        std::fputs(AbUsage().c_str(), stdout);
        return 0;
    }

    AbResult result;
    result.mode = options.mode;
    result.model = options.model;
    result.task = options.task;
    result.pattern = options.pattern;
    result.channels = options.channels;
    result.batch = options.batch;
    result.log = kRawLogName;
    result.durationMs = 0.0;

    const std::string outDir = options.outDir.empty() ? std::string(".") : options.outDir;
    std::string directoryError;
    const bool directoryOk = EnsureDirectory(outDir, directoryError);

    std::shared_ptr<RawLog> raw = std::make_shared<RawLog>();
    std::string logError;
    const bool logOpen = directoryOk && raw->Open(JoinPath(outDir, kRawLogName), logError);

    auto Log = [&raw](const std::string& level, const std::string& text) {
        raw->Line(level, text);
    };

    if (!directoryOk) {
        std::fprintf(stderr, "[nexusflow-gpu ab] %s\n", directoryError.c_str());
    }
    if (directoryOk && !logOpen) {
        std::fprintf(stderr, "[nexusflow-gpu ab] %s\n", logError.c_str());
    }

    const std::shared_ptr<nexusflow::log::LogSink> previousSink = nexusflow::log::GetSink();
    std::shared_ptr<FrameworkLogSink> frameworkSink;
    if (logOpen) {
        frameworkSink = std::make_shared<FrameworkLogSink>(raw, previousSink);
        nexusflow::log::SetSink(frameworkSink);
    }
    struct SinkRestorer {
        explicit SinkRestorer(std::shared_ptr<nexusflow::log::LogSink> sink)
            : previous(std::move(sink)) {}
        ~SinkRestorer() { nexusflow::log::SetSink(previous); }
        std::shared_ptr<nexusflow::log::LogSink> previous;
    } sinkRestorer(previousSink);

    EngineInfo engineInfo;
    Provenance provenance;
    CellOutcome outcome;

    auto Finish = [&](int exitCode, bool passed, const std::string& errorText) -> int {
        if (!std::isfinite(result.durationMs) || result.durationMs <= 0.0) {
            const double elapsedMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - toolStart)
                    .count();
            result.durationMs = (std::isfinite(elapsedMs) && elapsedMs > 0.0) ? elapsedMs : 0.001;
        }
        // Match the three decimals written to results.csv.
        result.durationMs = std::round(result.durationMs * 1000.0) / 1000.0;
        if (!std::isfinite(result.durationMs) || result.durationMs <= 0.0) {
            result.durationMs = 0.001;
        }
        result.exitCode = exitCode;
        result.status = passed ? "passed" : "failed";
        result.framesIn = outcome.framesIn;
        result.framesOut = outcome.framesOut;

        if (passed && !PassedRowEligible(result)) {
            passed = false;
            exitCode = kExitMeasurement;
            result.exitCode = exitCode;
            result.status = "failed";
            Log("ERROR", "internal: a passed row failed the measurement-contract eligibility check");
        }

        if (!errorText.empty()) {
            Log("ERROR", errorText);
            std::fprintf(stderr, "[nexusflow-gpu ab] %s\n", errorText.c_str());
        } else if (!outcome.error.empty()) {
            Log("ERROR", outcome.error);
            std::fprintf(stderr, "[nexusflow-gpu ab] %s\n", outcome.error.c_str());
        }

        std::uint64_t gpuErrors = outcome.moduleErrors;
        if (outcome.fusedFailed) {
            ++gpuErrors;
        }
        if (outcome.hasFinalSnapshot && outcome.finalSnapshot.code != ErrorCode::SUCCESS) {
            ++gpuErrors;
        }
        std::uint64_t drops = outcome.moduleDropped;
        if (outcome.framesIn > outcome.framesOut) {
            drops += outcome.framesIn - outcome.framesOut;
        }
        Log("INFO", "measurement_completed=" + BoolText(outcome.measurementCompleted));
        Log("INFO", "frames_in=" + Integer(outcome.framesIn) + " frames_out=" +
                         Integer(outcome.framesOut));
        Log("INFO", "frames_dropped=" + Integer(drops) + " module_dropped_total=" +
                         Integer(outcome.moduleDropped));
        Log("INFO", "gpu_errors_total=" + Integer(gpuErrors) +
                         " module_errors_total=" + Integer(outcome.moduleErrors) +
                         " fused_failed=" + BoolText(outcome.fusedFailed));
        Log("INFO", "detections_total=" + Integer(outcome.detections));
        Log("INFO", "duration_ms=" + FormatDurationMs(result.durationMs));
        Log("INFO", "status=" + result.status);

        const std::string effectiveError = !errorText.empty() ? errorText : outcome.error;
        std::string jsonError;
        if (!WriteMetricsJson(JoinPath(outDir, kMetricsJsonName), result, options, engineInfo,
                              provenance, outcome, effectiveError, jsonError)) {
            Log("WARN", "metrics_json_write_failed: " + jsonError);
        }

        std::string csvError;
        const bool csvWritten =
            WriteResultsCsvFile(JoinPath(outDir, kResultsCsvName), result, csvError);
        int returnCode = exitCode;
        if (!csvWritten) {
            Log("ERROR", csvError);
            std::fprintf(stderr, "[nexusflow-gpu ab] %s\n", csvError.c_str());
            returnCode = kExitRuntime;
        }

        std::string metricsError;
        std::ostringstream contractJson;
        contractJson << "{\n"
                     << "  \"frames_in\": " << outcome.framesIn << ",\n"
                     << "  \"frames_out\": " << outcome.framesOut << ",\n"
                     << "  \"drops\": " << drops << ",\n"
                     << "  \"gpu_errors\": " << gpuErrors << "\n"
                     << "}\n";
        if (!WriteTextFile(JoinPath(outDir, kMetricsContractJsonName), contractJson.str(),
                           metricsError)) {
            Log("WARN", "metrics_contract_json_write_failed: " + metricsError);
        }
        Log("INFO", "driver_completed=true");
        Log("INFO", "exit_code=" + Integer(returnCode));
        raw->Close();
        std::printf("pipeline_benchmark mode=%s model=%s status=%s exit_code=%d duration_ms=%s "
                    "frames_in=%llu frames_out=%llu log=%s\n",
                    result.mode.c_str(), result.model.c_str(), result.status.c_str(), returnCode,
                    FormatDurationMs(result.durationMs).c_str(),
                    static_cast<unsigned long long>(outcome.framesIn),
                    static_cast<unsigned long long>(outcome.framesOut), kRawLogName);
        std::fflush(stdout);
        std::fflush(stderr);
        return returnCode;
    };

    // Always identify the driver and its environment in the raw log.
    Log("INFO", "driver=nexusflow_gpu_pipeline_benchmark");
    Log("INFO", "driver.version=1.0.0");
    Log("INFO", "build.extension_version=" + std::string(ExtensionVersion()));
    Log("INFO", "build.core_release=" + CoreReleaseVersion());
    Log("INFO", "build.cuda_support=" + BoolText(HasCudaSupport()));
    Log("INFO", "command_line=" + FormatCommandLine(argc, argv));
    Log("INFO", "cwd=" + CurrentDirectoryPath());
    for (std::size_t i = 0; i < env.entries.size(); ++i) {
        Log("INFO", "env." + env.entries[i].first + "=" + env.entries[i].second);
    }
    for (std::size_t i = 0; i < sizeof(kEnvNames) / sizeof(kEnvNames[0]); ++i) {
        if (env.get(kEnvNames[i]).empty() && std::getenv(kEnvNames[i]) == nullptr) {
            // Keep explicit "unset" markers for the benchmark environment variables.
            bool alreadyLogged = false;
            for (std::size_t j = 0; j < env.entries.size(); ++j) {
                if (env.entries[j].first == kEnvNames[i]) {
                    alreadyLogged = true;
                    break;
                }
            }
            if (!alreadyLogged) {
                Log("INFO", std::string("env.") + kEnvNames[i] + "=<unset>");
            }
        }
    }
    Log("INFO", "options.mode=" + options.mode + " options.model=" + options.model +
                     " options.task=" + options.task + " options.engine=" + options.engine +
                     " options.onnx=" + (options.onnx.empty() ? std::string("<none>") : options.onnx) +
                     " options.pattern=" + options.pattern + " options.format=" + options.format +
                     " options.channels=" + Integer(options.channels) +
                     " options.batch=" + Integer(options.batch) +
                     " options.warmup_sec=" + Real(options.warmupSec) +
                     " options.measure_sec=" + Real(options.measureSec) +
                     " options.burst_busy_ms=" + Real(options.burstBusyMs) +
                     " options.burst_idle_ms=" + Real(options.burstIdleMs) +
                     " options.out_dir=" + outDir);

    if (!directoryOk) {
        return Finish(kExitRuntime, false, "cannot prepare output directory: " + directoryError);
    }
    if (!logOpen) {
        return Finish(kExitRuntime, false, "cannot open raw log: " + logError);
    }
    if (!parsed) {
        Log("ERROR", "option error: " + optionError);
        return Finish(kExitUsage, false, "option error: " + optionError);
    }

    if (!GpuDevice::HasHardwareDevice() || GpuDevice::GetDeviceCount() < 1) {
        const std::string message =
            "no real CUDA GPU device is available (HasHardwareDevice=false or device count 0); "
            "refusing to run with the mock device";
        Log("ERROR", message);
        return Finish(kExitGpu, false, message);
    }
    const GpuDeviceInfo deviceInfo = GpuDevice::GetDeviceInfo(0);
    Log("INFO", "gpu.device_count=" + Integer(GpuDevice::GetDeviceCount()));
    Log("INFO", "gpu.device0.id=" + Integer(deviceInfo.deviceId) +
                     " gpu.device0.name=" + deviceInfo.name +
                     " gpu.device0.total_memory_bytes=" + Integer(deviceInfo.totalMemoryBytes) +
                     " gpu.device0.compute_capability=" + Integer(deviceInfo.computeMajor) + "." +
                     Integer(deviceInfo.computeMinor) +
                     " gpu.device0.is_mock=" + BoolText(deviceInfo.isMock));
    if (deviceInfo.isMock) {
        const std::string message = "GPU device 0 reports is_mock=true; refusing to run";
        Log("ERROR", message);
        return Finish(kExitGpu, false, message);
    }

    // Engine provenance (required) and optional ONNX provenance.
    std::string fileError;
    if (!FileSizeBytes(options.engine, provenance.engineSizeBytes, fileError)) {
        Log("ERROR", fileError);
        return Finish(kExitAsset, false, fileError);
    }
    if (!Sha256FileHex(options.engine, provenance.engineSha256, fileError)) {
        Log("ERROR", fileError);
        return Finish(kExitAsset, false, fileError);
    }
    Log("INFO", "engine.path=" + options.engine);
    Log("INFO", "engine.size_bytes=" + Integer(provenance.engineSizeBytes));
    Log("INFO", "engine.sha256=" + provenance.engineSha256);
    if (!options.onnx.empty()) {
        std::string onnxError;
        if (Sha256FileHex(options.onnx, provenance.onnxSha256, onnxError)) {
            provenance.onnxPresent = true;
            provenance.onnxStatus = "hashed";
            Log("INFO", "onnx.path=" + options.onnx);
            Log("INFO", "onnx.sha256=" + provenance.onnxSha256);
        } else {
            provenance.onnxPresent = false;
            provenance.onnxStatus = "unavailable: " + onnxError;
            Log("WARN", "onnx.sha256=unavailable reason=" + onnxError);
        }
    } else {
        provenance.onnxStatus = "not provided";
        Log("INFO", "onnx.path=<none>");
    }

    std::string probeError;
    if (!ProbeEngine(options, *raw, engineInfo, probeError)) {
        return Finish(kExitAsset, false, probeError);
    }

    const bool cellOk = RunCell(options, engineInfo, *raw, outcome);
    if (outcome.durationMs > 0.0 && std::isfinite(outcome.durationMs)) {
        result.durationMs = outcome.durationMs;
    }
    if (!cellOk) {
        const int code = outcome.exitCode != kExitOk ? outcome.exitCode : kExitRuntime;
        return Finish(code, false, outcome.error.empty() ? std::string("cell failed") : outcome.error);
    }
    return Finish(kExitOk, true, std::string());
}

#include <nexusflow_gpu/GpuExtension.hpp>

#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuEvent.hpp"
#include "core/GpuStream.hpp"
#include "inference/IModelBackend.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "payload/FrameIdentity.hpp"
#include "payload/GpuPayload.hpp"
#include "payload/ObjectInfoTypes.hpp"
#include "pipeline/framework/GpuModuleSchema.hpp"
#include "pipeline/infer/GpuInferModule.hpp"
#include "pipeline/sink/GpuStructuredOutputModule.hpp"
#include "pipeline/sink/GpuTilingOsdModule.hpp"
#include "pipeline/tracker/ByteTrackModule.hpp"
#include "processing/ByteTracker.hpp"

#include <nexusflow/Config.hpp>
#include <nexusflow/Logging.hpp>
#include <nexusflow/Message.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/ModuleFactory.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <netinet/in.h>
#endif

#include <gtest/gtest.h>

namespace {

using namespace nexusflow;
using namespace nexusflow::gpu;

struct SinkTestUnknownPayload {
    int marker = 123;
};

// =============================================================================
// Strict RFC 8259 Recursive-Descent JSON Parser (C++14, zero dependencies)
// =============================================================================

struct JsonValue {
    enum class Kind {
        kNull,
        kBool,
        kNumber,
        kString,
        kArray,
        kObject
    };

    Kind kind = Kind::kNull;
    bool boolVal = false;
    double numVal = 0.0;
    std::string strVal;
    std::vector<JsonValue> arrVal;
    std::map<std::string, JsonValue> objVal;

    bool IsObject() const { return kind == Kind::kObject; }
    bool IsArray() const { return kind == Kind::kArray; }
    bool IsString() const { return kind == Kind::kString; }
    bool IsNumber() const { return kind == Kind::kNumber; }
    bool HasKey(const std::string& k) const { return IsObject() && objVal.find(k) != objVal.end(); }
    const JsonValue& At(const std::string& k) const { return objVal.at(k); }
};

class StrictJsonParser {
public:
    explicit StrictJsonParser(const std::string& input) : m_s(input), m_pos(0) {}

    bool Parse(JsonValue& out, std::string* error = nullptr) {
        SkipWs();
        if (!ParseValue(out, error)) {
            return false;
        }
        SkipWs();
        if (m_pos != m_s.size()) {
            if (error) {
                *error = "unexpected trailing characters at pos " + std::to_string(m_pos);
            }
            return false;
        }
        return true;
    }

private:
    void SkipWs() {
        while (m_pos < m_s.size()) {
            const char c = m_s[m_pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++m_pos;
            } else {
                break;
            }
        }
    }

    bool ParseValue(JsonValue& out, std::string* error) {
        SkipWs();
        if (m_pos >= m_s.size()) {
            if (error) {
                *error = "unexpected EOF";
            }
            return false;
        }
        const char c = m_s[m_pos];
        if (c == '{') {
            return ParseObject(out, error);
        }
        if (c == '[') {
            return ParseArray(out, error);
        }
        if (c == '"') {
            out = JsonValue();
            out.kind = JsonValue::Kind::kString;
            return ParseString(out.strVal, error);
        }
        if (c == 't') {
            if (m_s.compare(m_pos, 4, "true") == 0) {
                m_pos += 4;
                out = JsonValue();
                out.kind = JsonValue::Kind::kBool;
                out.boolVal = true;
                return true;
            }
            if (error) {
                *error = "invalid literal";
            }
            return false;
        }
        if (c == 'f') {
            if (m_s.compare(m_pos, 5, "false") == 0) {
                m_pos += 5;
                out = JsonValue();
                out.kind = JsonValue::Kind::kBool;
                out.boolVal = false;
                return true;
            }
            if (error) {
                *error = "invalid literal";
            }
            return false;
        }
        if (c == 'n') {
            if (m_s.compare(m_pos, 4, "null") == 0) {
                m_pos += 4;
                out = JsonValue();
                out.kind = JsonValue::Kind::kNull;
                return true;
            }
            if (error) {
                *error = "invalid literal";
            }
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return ParseNumber(out, error);
        }
        if (error) {
            *error = std::string("unexpected char '") + c + "' at pos " + std::to_string(m_pos);
        }
        return false;
    }

    bool ParseString(std::string& out, std::string* error) {
        if (m_pos >= m_s.size() || m_s[m_pos] != '"') {
            if (error) {
                *error = "expected '\"'";
            }
            return false;
        }
        ++m_pos;
        out.clear();
        while (m_pos < m_s.size()) {
            const unsigned char uc = static_cast<unsigned char>(m_s[m_pos++]);
            if (uc == '"') {
                return true;
            }
            if (uc < 0x20u) {
                if (error) {
                    *error = "unescaped control character in string";
                }
                return false;
            }
            if (uc == '\\') {
                if (m_pos >= m_s.size()) {
                    if (error) {
                        *error = "truncated escape sequence";
                    }
                    return false;
                }
                const char esc = m_s[m_pos++];
                switch (esc) {
                    case '"':
                        out.push_back('"');
                        break;
                    case '\\':
                        out.push_back('\\');
                        break;
                    case '/':
                        out.push_back('/');
                        break;
                    case 'b':
                        out.push_back('\b');
                        break;
                    case 'f':
                        out.push_back('\f');
                        break;
                    case 'n':
                        out.push_back('\n');
                        break;
                    case 'r':
                        out.push_back('\r');
                        break;
                    case 't':
                        out.push_back('\t');
                        break;
                    case 'u': {
                        if (m_pos + 4 > m_s.size()) {
                            if (error) {
                                *error = "truncated \\uXXXX escape";
                            }
                            return false;
                        }
                        unsigned int code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = m_s[m_pos++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') {
                                code |= static_cast<unsigned int>(h - '0');
                            } else if (h >= 'a' && h <= 'f') {
                                code |= static_cast<unsigned int>(10 + (h - 'a'));
                            } else if (h >= 'A' && h <= 'F') {
                                code |= static_cast<unsigned int>(10 + (h - 'A'));
                            } else {
                                if (error) {
                                    *error = "invalid hex digit in \\uXXXX";
                                }
                                return false;
                            }
                        }
                        if (code <= 0x7Fu) {
                            out.push_back(static_cast<char>(code));
                        } else {
                            out.push_back('?');
                        }
                        break;
                    }
                    default:
                        if (error) {
                            *error = "invalid escape character";
                        }
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(uc));
            }
        }
        if (error) {
            *error = "unterminated string";
        }
        return false;
    }

    bool ParseNumber(JsonValue& out, std::string* error) {
        const std::size_t start = m_pos;
        if (m_s[m_pos] == '-') {
            ++m_pos;
        }
        if (m_pos >= m_s.size() || !std::isdigit(static_cast<unsigned char>(m_s[m_pos]))) {
            if (error) {
                *error = "invalid number";
            }
            return false;
        }
        if (m_s[m_pos] == '0') {
            ++m_pos;
        } else {
            while (m_pos < m_s.size() && std::isdigit(static_cast<unsigned char>(m_s[m_pos]))) {
                ++m_pos;
            }
        }
        if (m_pos < m_s.size() && m_s[m_pos] == '.') {
            ++m_pos;
            if (m_pos >= m_s.size() || !std::isdigit(static_cast<unsigned char>(m_s[m_pos]))) {
                if (error) {
                    *error = "invalid fractional number";
                }
                return false;
            }
            while (m_pos < m_s.size() && std::isdigit(static_cast<unsigned char>(m_s[m_pos]))) {
                ++m_pos;
            }
        }
        if (m_pos < m_s.size() && (m_s[m_pos] == 'e' || m_s[m_pos] == 'E')) {
            ++m_pos;
            if (m_pos < m_s.size() && (m_s[m_pos] == '+' || m_s[m_pos] == '-')) {
                ++m_pos;
            }
            if (m_pos >= m_s.size() || !std::isdigit(static_cast<unsigned char>(m_s[m_pos]))) {
                if (error) {
                    *error = "invalid exponent";
                }
                return false;
            }
            while (m_pos < m_s.size() && std::isdigit(static_cast<unsigned char>(m_s[m_pos]))) {
                ++m_pos;
            }
        }
        const std::string token = m_s.substr(start, m_pos - start);
        char* endPtr = nullptr;
        const double val = std::strtod(token.c_str(), &endPtr);
        if (endPtr != token.c_str() + token.size() || !std::isfinite(val)) {
            if (error) {
                *error = "number conversion failed";
            }
            return false;
        }
        out = JsonValue();
        out.kind = JsonValue::Kind::kNumber;
        out.numVal = val;
        return true;
    }

    bool ParseArray(JsonValue& out, std::string* error) {
        ++m_pos;  // '['
        out = JsonValue();
        out.kind = JsonValue::Kind::kArray;
        SkipWs();
        if (m_pos < m_s.size() && m_s[m_pos] == ']') {
            ++m_pos;
            return true;
        }
        for (;;) {
            JsonValue elem;
            if (!ParseValue(elem, error)) {
                return false;
            }
            out.arrVal.push_back(std::move(elem));
            SkipWs();
            if (m_pos >= m_s.size()) {
                if (error) {
                    *error = "unterminated array";
                }
                return false;
            }
            if (m_s[m_pos] == ']') {
                ++m_pos;
                return true;
            }
            if (m_s[m_pos] != ',') {
                if (error) {
                    *error = "expected ',' or ']' in array";
                }
                return false;
            }
            ++m_pos;
        }
    }

    bool ParseObject(JsonValue& out, std::string* error) {
        ++m_pos;  // '{'
        out = JsonValue();
        out.kind = JsonValue::Kind::kObject;
        SkipWs();
        if (m_pos < m_s.size() && m_s[m_pos] == '}') {
            ++m_pos;
            return true;
        }
        for (;;) {
            SkipWs();
            std::string key;
            if (!ParseString(key, error)) {
                return false;
            }
            SkipWs();
            if (m_pos >= m_s.size() || m_s[m_pos] != ':') {
                if (error) {
                    *error = "expected ':' after object key";
                }
                return false;
            }
            ++m_pos;
            JsonValue val;
            if (!ParseValue(val, error)) {
                return false;
            }
            if (out.objVal.find(key) != out.objVal.end()) {
                if (error) {
                    *error = "duplicate JSON object key: " + key;
                }
                return false;
            }
            out.objVal.emplace(std::move(key), std::move(val));
            SkipWs();
            if (m_pos >= m_s.size()) {
                if (error) {
                    *error = "unterminated object";
                }
                return false;
            }
            if (m_s[m_pos] == '}') {
                ++m_pos;
                return true;
            }
            if (m_s[m_pos] != ',') {
                if (error) {
                    *error = "expected ',' or '}' in object";
                }
                return false;
            }
            ++m_pos;
        }
    }

    const std::string& m_s;
    std::size_t m_pos = 0;
};

bool ParseStrictJson(const std::string& text, JsonValue& out, std::string* error = nullptr) {
    StrictJsonParser parser(text);
    return parser.Parse(out, error);
}

// =============================================================================
// Shared Test Helpers
// =============================================================================

class SinkTestPassiveSource : public Module {
public:
    explicit SinkTestPassiveSource(std::string name) : Module(std::move(name)) {}
    bool IsPassiveSource() const override { return true; }
    void Process(Message& /*inputMessage*/) override {}
};

class FrameResultBatchCollector : public Module {
public:
    explicit FrameResultBatchCollector(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (const auto* batch = msg.BorrowPtr<FrameResultBatch>()) {
            m_batches.push_back(*batch);
        } else if (const auto* ctrl = msg.BorrowPtr<GpuRouteControlSignal>()) {
            m_controls.push_back(*ctrl);
        }
        m_cv.notify_all();
    }

    bool WaitBatches(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_batches.size() >= n; });
    }

    bool WaitControls(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_controls.size() >= n; });
    }

    std::vector<FrameResultBatch> Batches() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_batches;
    }

    std::vector<GpuRouteControlSignal> Controls() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_controls;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<FrameResultBatch> m_batches;
    std::vector<GpuRouteControlSignal> m_controls;
};

class GpuFrameCollector : public Module {
public:
    explicit GpuFrameCollector(std::string name) : Module(std::move(name)) {}

    void Process(Message& msg) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (const auto* frame = msg.BorrowPtr<GpuFrame>()) {
            m_frames.push_back(*frame);
        } else if (const auto* ctrl = msg.BorrowPtr<GpuRouteControlSignal>()) {
            m_controls.push_back(*ctrl);
        }
        m_cv.notify_all();
    }

    bool WaitFrames(std::size_t n, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_frames.size() >= n; });
    }

    std::vector<GpuFrame> Frames() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_frames;
    }

    void Clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_frames.clear();
        m_controls.clear();
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<GpuFrame> m_frames;
    std::vector<GpuRouteControlSignal> m_controls;
};

class ResultCapture {
public:
    void Add(const FrameResult& result) {
        std::lock_guard<std::mutex> lock(m_mutex);
        FrameResult copy = result;
        copy.ReleaseImageRef();
        m_results.push_back(std::move(copy));
        m_cv.notify_all();
    }

    bool WaitFor(std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [&]() { return m_results.size() >= count; });
    }

    std::vector<FrameResult> Snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_results;
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    std::vector<FrameResult> m_results;
};

class WarningCapture : public log::LogSink {
public:
    void Write(const log::LogRecord& record) override {
        if (record.level < log::Level::WARN) {
            return;
        }
        std::lock_guard<std::mutex> lock(m_mutex);
        m_messages.push_back(record.message);
    }

    bool Contains(const std::string& text) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (std::size_t i = 0; i < m_messages.size(); ++i) {
            if (m_messages[i].find(text) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

private:
    mutable std::mutex m_mutex;
    std::vector<std::string> m_messages;
};

FrameStamp MakeStamp(std::uint32_t route, std::uint64_t epoch, std::uint64_t frame, std::uint64_t routeEpoch = 0u) {
    FrameStamp stamp;
    stamp.key.sourceId = route;
    stamp.key.epoch = epoch;
    stamp.key.frameIndex = frame;
    stamp.key.routeEpoch = routeEpoch;
    stamp.ptsUs = static_cast<std::int64_t>(frame * 33333u);
    return stamp;
}

FrameRef MakeHostFrameRef(const FrameStamp& stamp,
                          int width,
                          int height,
                          std::shared_ptr<std::atomic<bool>> releasedFlag = nullptr) {
    const std::size_t bytes = static_cast<std::size_t>(width) * 3u * static_cast<std::size_t>(height);
    auto storage = std::make_shared<std::vector<std::uint8_t>>(bytes, 0x40u);
    auto buffer =
        GpuBuffer::WrapExternal(storage->data(), bytes, 0, MemoryType::kPinnedHost, [storage, releasedFlag](void*) {
            if (releasedFlag) {
                releasedFlag->store(true, std::memory_order_release);
            }
        });
    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    record->buffer = std::move(buffer);
    record->width = width;
    record->height = height;
    record->pitch = width * 3;
    record->format = PixelFormat::kBGR8;
    return record;
}

FrameRef MakeDeviceFrameRef(const FrameStamp& stamp,
                            int width,
                            int height,
                            std::uint8_t fillByte,
                            std::shared_ptr<std::atomic<bool>> releasedFlag = nullptr,
                            std::shared_ptr<GpuEvent> readyEvent = nullptr,
                            std::shared_ptr<std::atomic<std::int64_t>> liveCounter = nullptr) {
    const std::size_t pitch = static_cast<std::size_t>(width) * 3u;
    const std::size_t bytes = pitch * static_cast<std::size_t>(height);
    auto backing = GpuBuffer::Allocate(bytes, 0, MemoryType::kDevice);
    std::vector<std::uint8_t> host(bytes, fillByte);
    backing->CopyFromHost(host.data(), bytes);

    std::shared_ptr<GpuBuffer> buf = backing;
    if (releasedFlag || liveCounter) {
        if (liveCounter) {
            liveCounter->fetch_add(1, std::memory_order_acq_rel);
        }
        buf = GpuBuffer::WrapExternal(
            backing->Data(), bytes, 0, MemoryType::kDevice, [backing, releasedFlag, liveCounter](void*) mutable {
                backing.reset();
                if (releasedFlag) {
                    releasedFlag->store(true, std::memory_order_release);
                }
                if (liveCounter) {
                    liveCounter->fetch_sub(1, std::memory_order_acq_rel);
                }
            });
    }

    auto record = std::make_shared<FrameRecord>();
    record->stamp = stamp;
    record->buffer = std::move(buf);
    record->readyEvent = std::move(readyEvent);
    record->width = width;
    record->height = height;
    record->pitch = static_cast<int>(pitch);
    record->format = PixelFormat::kBGR8;
    return record;
}

ObjectInfo MakeObject(float x1,
                      float y1,
                      float x2,
                      float y2,
                      int classId,
                      float score,
                      int parentIndex = -1,
                      int trackId = -1,
                      const std::string& label = std::string(),
                      const std::string& modelName = "PersonDet",
                      const std::string& modelVersion = "v1") {
    ObjectInfo obj;
    obj.box = {x1, y1, x2, y2};
    obj.classId = classId;
    obj.label = label;
    obj.score = score;
    obj.trackId = trackId;
    obj.parentIndex = parentIndex;
    obj.modelName = modelName;
    obj.modelVersion = modelVersion;
    return obj;
}

std::uint64_t GetCounterTotal(const std::shared_ptr<PipelineContext>& ctx, const std::string& name) {
    CounterSnapshot snap;
    if (!ctx || !ctx->GetMetrics().GetCounter(name, snap)) {
        return 0u;
    }
    return snap.total;
}

// Deterministic xyxy6 IModelBackend for DAG fork E2E test.
class SinkTestXyxy6ContextBackend : public IInferContextBackend {
public:
    explicit SinkTestXyxy6ContextBackend(int deviceId) : m_deviceId(deviceId) {}

    InferStatus InferAsync(const std::vector<GpuTensor>& inputs,
                           std::vector<GpuTensor>& outputs,
                           GpuStream& stream,
                           GpuMemoryPool& pool,
                           const std::shared_ptr<GpuEvent>& completionEvent,
                           std::string* error) override {
        if (inputs.empty() || inputs[0].shape.empty() || inputs[0].shape[0] <= 0) {
            if (error) {
                *error = "invalid batch input";
            }
            return InferStatus::kInvalidInput;
        }
        const std::int64_t batch = inputs[0].shape[0];
        const std::size_t elems = static_cast<std::size_t>(batch) * 6u;
        std::vector<float> host(elems, 0.0f);
        for (std::int64_t b = 0; b < batch; ++b) {
            host[static_cast<std::size_t>(b) * 6u + 0u] = 8.0f;
            host[static_cast<std::size_t>(b) * 6u + 1u] = 8.0f;
            host[static_cast<std::size_t>(b) * 6u + 2u] = 48.0f;
            host[static_cast<std::size_t>(b) * 6u + 3u] = 40.0f;
            host[static_cast<std::size_t>(b) * 6u + 4u] = 0.92f;
            host[static_cast<std::size_t>(b) * 6u + 5u] = 0.0f;
        }

        const std::size_t bytes = elems * sizeof(float);
        auto outBuf = pool.Acquire(bytes, MemoryType::kDevice);
        if (!outBuf || !outBuf->CopyFromHost(host.data(), bytes, &stream)) {
            if (error) {
                *error = "failed to populate output tensor";
            }
            return InferStatus::kExecutionError;
        }
        if (completionEvent) {
            outBuf->AttachCompletionEvent(completionEvent);
        }

        GpuTensor out;
        out.name = "dets";
        out.dtype = DataType::kFloat32;
        out.shape = {batch, 1, 6};
        out.buffer = std::move(outBuf);
        outputs.clear();
        outputs.push_back(std::move(out));
        return InferStatus::kOk;
    }

private:
    int m_deviceId = 0;
};

class SinkTestXyxy6Backend : public IModelBackend {
public:
    std::string BackendName() const override { return "sink_test_xyxy6"; }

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
        spec.name = "dets";
        spec.dtype = DataType::kFloat32;
        spec.shape = {-1, 1, 6};
        spec.isInput = false;
        return {spec};
    }

    std::unique_ptr<IInferContextBackend> CreateContext(GpuStream& /*stream*/, std::string* /*error*/) override {
        return std::unique_ptr<IInferContextBackend>(new SinkTestXyxy6ContextBackend(m_deviceId));
    }

private:
    int m_deviceId = 0;
    int m_maxBatch = 1;
    bool m_loaded = false;
};

// Local loopback UDP receiver helper (Windows + POSIX).
class LoopbackUdpReceiver {
public:
    LoopbackUdpReceiver() = default;
    ~LoopbackUdpReceiver() { Close(); }

    bool Open(std::uint16_t& outPort) {
#ifdef _WIN32
        WSADATA wsa = {};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            return false;
        }
        m_wsaInit = true;
        SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (s == INVALID_SOCKET) {
            Close();
            return false;
        }
        m_sock = static_cast<std::intptr_t>(s);
#else
        int s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (s < 0) {
            return false;
        }
        m_sock = static_cast<std::intptr_t>(s);
#endif
        sockaddr_in addr = {};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (bind(static_cast<decltype(socket(0, 0, 0))>(m_sock), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) !=
            0) {
            Close();
            return false;
        }
#ifdef _WIN32
        int addrLen = sizeof(addr);
#else
        socklen_t addrLen = sizeof(addr);
#endif
        if (getsockname(static_cast<decltype(socket(0, 0, 0))>(m_sock), reinterpret_cast<sockaddr*>(&addr), &addrLen) !=
            0) {
            Close();
            return false;
        }
        outPort = ntohs(addr.sin_port);
        return true;
    }

    bool RecvPacket(std::string& out, int timeoutMs) {
        if (m_sock == -1) {
            return false;
        }
#ifdef _WIN32
        DWORD tv = static_cast<DWORD>(timeoutMs);
        setsockopt(
            static_cast<SOCKET>(m_sock), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
        struct timeval tv;
        tv.tv_sec = timeoutMs / 1000;
        tv.tv_usec = (timeoutMs % 1000) * 1000;
        setsockopt(static_cast<int>(m_sock), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
        std::vector<char> buf(65536u, 0);
#ifdef _WIN32
        const int n =
            recvfrom(static_cast<SOCKET>(m_sock), buf.data(), static_cast<int>(buf.size()), 0, nullptr, nullptr);
#else
        const ssize_t n = recvfrom(static_cast<int>(m_sock), buf.data(), buf.size(), 0, nullptr, nullptr);
#endif
        if (n <= 0) {
            return false;
        }
        out.assign(buf.data(), static_cast<std::size_t>(n));
        return true;
    }

    void Close() {
        if (m_sock != -1) {
#ifdef _WIN32
            closesocket(static_cast<SOCKET>(m_sock));
#else
            close(static_cast<int>(m_sock));
#endif
            m_sock = -1;
        }
#ifdef _WIN32
        if (m_wsaInit) {
            WSACleanup();
            m_wsaInit = false;
        }
#endif
    }

private:
    std::intptr_t m_sock = -1;
    bool m_wsaInit = false;
};

}  // namespace

// =============================================================================
// 1. Factory, Schema & ConfigReader Validation
// =============================================================================

TEST(GpuSinkModulesTest, FactoryAndSchemaExposeModulesWithoutLegacyModelSizeParams) {
    RegisterBuiltinGpuModules();

    auto& factory = ModuleFactory::GetInstance();
    auto& schemas = GpuModuleSchemaRegistry::GetInstance();

    const char* names[3] = {
        "ByteTrackModule",
        "GpuStructuredOutputModule",
        "GpuTilingOsdModule",
    };
    for (int i = 0; i < 3; ++i) {
        ModuleSchema schema;
        ASSERT_TRUE(schemas.Find(names[i], schema)) << "Missing schema for " << names[i];
        EXPECT_EQ(std::string(names[i]), schema.typeName);
        EXPECT_FALSE(schema.params.empty());
        for (std::size_t p = 0; p < schema.params.size(); ++p) {
            EXPECT_NE("modelWidth", schema.params[p].name) << names[i] << " still exposes legacy modelWidth";
            EXPECT_NE("modelHeight", schema.params[p].name) << names[i] << " still exposes legacy modelHeight";
        }

        Config cfg;
        auto mod = factory.CreateModule(names[i], std::string("inst_") + names[i], cfg);
        ASSERT_NE(nullptr, mod) << "ModuleFactory failed to create " << names[i];
    }
}

TEST(GpuSinkModulesTest, ConfigureValidationRejectsInvalidValuesWithoutClobbering) {
    ByteTrackModule bt("bt_cfg");
    Config badBt;
    badBt.Add("highThreshold", std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(ErrorCode::FAILURE, bt.Configure(badBt));

    Config badBtType;
    badBtType.Add("highThreshold", std::string("not_a_float"));
    EXPECT_EQ(ErrorCode::FAILURE, bt.Configure(badBtType));

    Config badBtRange;
    badBtRange.Add("highThreshold", 0.3f);
    badBtRange.Add("lowThreshold", 0.6f);  // low > high
    EXPECT_EQ(ErrorCode::FAILURE, bt.Configure(badBtRange));

    Config goodBt;
    goodBt.Add("highThreshold", 0.6);  // double widened cleanly by ConfigReader
    goodBt.Add("lowThreshold", 0.2);
    goodBt.Add("matchIou", 0.4);
    goodBt.Add("maxMissCount", 15);
    EXPECT_EQ(ErrorCode::SUCCESS, bt.Configure(goodBt));

    GpuTilingOsdModule tiler("tiler_cfg");
    Config badTiler;
    badTiler.Add("gridCols", 0);
    EXPECT_EQ(ErrorCode::FAILURE, tiler.Configure(badTiler));

    Config badTilerType;
    badTilerType.Add("tileWidth", std::string("wide"));
    EXPECT_EQ(ErrorCode::FAILURE, tiler.Configure(badTilerType));

    GpuStructuredOutputModule outMod("struct_cfg");
    Config badOut;
    badOut.Add("metaUdpEndpoint", std::string("bad-endpoint-no-port"));
    EXPECT_EQ(ErrorCode::FAILURE, outMod.Configure(badOut));

    Config badOutRoutes;
    badOutRoutes.Add("routeCount", -1);
    EXPECT_EQ(ErrorCode::FAILURE, outMod.Configure(badOutRoutes));
}

// =============================================================================
// 2. Pure ByteTracker Direct Unit Tests
// =============================================================================

TEST(GpuSinkModulesTest, ByteTrackerTracksOnlyTopLevelObjectsTwoStageAndExpires) {
    // Independent instances have zero shared static state.
    ByteTracker::Params params;
    params.highThreshold = 0.5f;
    params.lowThreshold = 0.1f;
    params.matchIou = 0.3f;
    params.maxMissCount = 1;

    ByteTracker tA(params);
    ByteTracker tB(params);

    ObjectInfo parent = MakeObject(10.0f, 10.0f, 50.0f, 50.0f, 0, 0.9f, -1);
    ObjectInfo child = MakeObject(12.0f, 12.0f, 25.0f, 25.0f, 1, 0.95f, 0);

    const std::vector<int> idsA = tA.Update({parent, child});
    const std::vector<int> idsB = tB.Update({parent});
    ASSERT_EQ(2u, idsA.size());
    EXPECT_EQ(1, idsA[0]);
    EXPECT_EQ(-1, idsA[1]);  // Child object (parentIndex >= 0) ignored.
    ASSERT_EQ(1u, idsB.size());
    EXPECT_EQ(1, idsB[0]);

    // Stage 2: low-confidence top-level object matches existing track 1; child still -1.
    ObjectInfo parentLow = parent;
    parentLow.score = 0.25f;
    const std::vector<int> ids2 = tA.Update({parentLow, child});
    ASSERT_EQ(2u, ids2.size());
    EXPECT_EQ(1, ids2[0]);
    EXPECT_EQ(-1, ids2[1]);

    // Miss expiry: 2 consecutive frames without top-level objects (even with child present)
    // exceed maxMissCount=1 and drop track 1, so next detection gets track ID 2.
    EXPECT_EQ(std::vector<int>{-1}, tA.Update({child}));
    EXPECT_TRUE(tA.Update({}).empty());
    const std::vector<int> ids3 = tA.Update({parent});
    ASSERT_EQ(1u, ids3.size());
    EXPECT_EQ(2, ids3[0]);

    // Reset clears tracks and restarts IDs at 1.
    tA.Reset();
    const std::vector<int> ids4 = tA.Update({parent});
    ASSERT_EQ(1u, ids4.size());
    EXPECT_EQ(1, ids4[0]);
}

TEST(GpuSinkModulesTest, ByteTrackerRejectsNanInfAndInvalidBoxesWithoutPollutingTracks) {
    ByteTracker tracker;

    ObjectInfo valid = MakeObject(10.0f, 20.0f, 50.0f, 60.0f, 0, 0.9f, -1);
    const auto ids1 = tracker.Update({valid});
    ASSERT_EQ(1u, ids1.size());
    ASSERT_GT(ids1[0], 0);
    const int expectedTrackId = ids1[0];

    ObjectInfo nanBox = valid;
    nanBox.box.x1 = std::numeric_limits<float>::quiet_NaN();
    ObjectInfo infScore = valid;
    infScore.score = std::numeric_limits<float>::infinity();
    ObjectInfo inverted = valid;
    inverted.box.x2 = 5.0f;

    const auto ids2 = tracker.Update({nanBox, infScore, inverted, valid});
    ASSERT_EQ(4u, ids2.size());
    EXPECT_EQ(-1, ids2[0]);
    EXPECT_EQ(-1, ids2[1]);
    EXPECT_EQ(-1, ids2[2]);
    EXPECT_EQ(expectedTrackId, ids2[3]);

    const auto ids3 = tracker.Update({valid});
    ASSERT_EQ(1u, ids3.size());
    EXPECT_EQ(expectedTrackId, ids3[0]);
}

// =============================================================================
// 3. ByteTrackModule Pipeline Tests
// =============================================================================

TEST(GpuSinkModulesTest, ByteTrackModuleTracksTopLevelPreservesChildAndSharesFrameRefZeroCopy) {
    RegisterBuiltinGpuModules();
    const auto oldSink = log::GetSink();
    auto warnings = std::make_shared<WarningCapture>();
    log::SetSink(warnings);

    {
        auto src = std::make_shared<SinkTestPassiveSource>("src");
        Config btCfg;
        btCfg.Add("highThreshold", 0.5f);
        btCfg.Add("lowThreshold", 0.1f);
        btCfg.Add("matchIou", 0.3f);
        btCfg.Add("maxMissCount", 10);
        auto tracker = ModuleFactory::GetInstance().CreateModule("ByteTrackModule", "bt", btCfg);
        ASSERT_NE(nullptr, tracker);
        auto sink = std::make_shared<FrameResultBatchCollector>("sink");

        PipelineBuilder builder;
        builder.AddModules(src, tracker, sink).Connect(src, tracker).Connect(tracker, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        // Route 0 frame 1: top-level + child object (child trackId must stay untouched!).
        FrameResult f0;
        f0.routeId = 0u;
        f0.stamp = MakeStamp(0u, 2u, 10u, 1u);
        f0.frameRef = MakeHostFrameRef(f0.stamp, 128, 96);
        f0.frameWidth = 128;
        f0.frameHeight = 96;
        f0.objects.push_back(MakeObject(10.0f, 10.0f, 60.0f, 60.0f, 0, 0.9f, -1, -1));
        f0.objects.push_back(MakeObject(15.0f, 15.0f, 30.0f, 30.0f, 1, 0.85f, 0, 99));
        const FrameRecord* origRecordPtr = f0.frameRef.get();
        const GpuBuffer* origBufPtr = f0.frameRef->buffer.get();

        // Route 1 frame 1 in same batch: isolated route tracker also starts at trackId 1.
        FrameResult f1;
        f1.routeId = 1u;
        f1.stamp = MakeStamp(1u, 2u, 10u, 1u);
        f1.frameRef = MakeHostFrameRef(f1.stamp, 128, 96);
        f1.frameWidth = 128;
        f1.frameHeight = 96;
        f1.objects.push_back(MakeObject(20.0f, 20.0f, 70.0f, 70.0f, 0, 0.88f, -1, -1));

        FrameResultBatch b1;
        b1.push_back(f0);
        b1.push_back(f1);
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(std::move(b1))));

        // Unknown payload must warn and increment unknownMessagesTotal.
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(SinkTestUnknownPayload{})));

        // Route 0 removed at epoch 1 -> stale epoch 1 dropped, then epoch 2 resets to trackId 1.
        ASSERT_EQ(
            PushResult::kOk,
            pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteRemoved, 0u, 1u, 1u})));
        FrameResult stale;
        stale.routeId = 0u;
        stale.stamp = MakeStamp(0u, 2u, 11u, 1u);
        stale.objects.push_back(MakeObject(10.0f, 10.0f, 60.0f, 60.0f, 0, 0.9f, -1, -1));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(FrameResultBatch{stale})));

        ASSERT_EQ(
            PushResult::kOk,
            pipeline->Push("src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 0u, 2u, 2u})));
        FrameResult f0New;
        f0New.routeId = 0u;
        f0New.stamp = MakeStamp(0u, 2u, 1u, 2u);
        f0New.objects.push_back(MakeObject(80.0f, 10.0f, 120.0f, 60.0f, 0, 0.9f, -1, -1));
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src", MakeMessage(FrameResultBatch{f0New})));

        ASSERT_TRUE(sink->WaitBatches(2u, std::chrono::milliseconds(1500)));
        ASSERT_TRUE(sink->WaitControls(2u, std::chrono::milliseconds(1500)));

        auto ctx = pipeline->GetContext();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        const auto batches = sink->Batches();
        ASSERT_EQ(2u, batches.size());
        ASSERT_EQ(2u, batches[0].size());
        // Zero-copy FrameRef sharing
        EXPECT_EQ(origRecordPtr, batches[0][0].frameRef.get());
        EXPECT_EQ(origBufPtr, batches[0][0].frameRef->buffer.get());
        ASSERT_EQ(2u, batches[0][0].objects.size());
        EXPECT_EQ(1, batches[0][0].objects[0].trackId);   // Top-level tracked
        EXPECT_EQ(99, batches[0][0].objects[1].trackId);  // Child untouched!
        ASSERT_EQ(1u, batches[0][1].objects.size());
        EXPECT_EQ(1, batches[0][1].objects[0].trackId);  // Route 1 isolated

        // Batch 2: stale epoch 1 was dropped, epoch 2 reset tracker to 1.
        ASSERT_EQ(1u, batches[1].size());
        EXPECT_EQ(2u, batches[1][0].stamp.key.routeEpoch);
        ASSERT_EQ(1u, batches[1][0].objects.size());
        EXPECT_EQ(1, batches[1][0].objects[0].trackId);

        EXPECT_EQ(1u, GetCounterTotal(ctx, "bt.unknownMessagesTotal"));
        EXPECT_EQ(1u, GetCounterTotal(ctx, "bt.staleRouteEpochDroppedTotal"));
        EXPECT_TRUE(warnings->Contains("expected FrameResultBatch"));
    }
    log::SetSink(oldSink);
}

// =============================================================================
// 4. GpuStructuredOutputModule: ParseHostPort & Strict JSON v2 Unit Tests
// =============================================================================

TEST(GpuSinkModulesTest, ParseHostPortValidatesIpv4Ipv6AndRejectsMalformed) {
    std::string host;
    std::uint16_t port = 0;

    EXPECT_TRUE(GpuStructuredOutputModule::ParseHostPort("127.0.0.1:9000", host, port));
    EXPECT_EQ("127.0.0.1", host);
    EXPECT_EQ(9000u, port);

    EXPECT_TRUE(GpuStructuredOutputModule::ParseHostPort("[::1]:65535", host, port));
    EXPECT_EQ("::1", host);
    EXPECT_EQ(65535u, port);

    EXPECT_TRUE(GpuStructuredOutputModule::ParseHostPort("localhost:1", host, port));
    EXPECT_EQ("localhost", host);
    EXPECT_EQ(1u, port);

    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("", host, port));
    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("127.0.0.1", host, port));
    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("127.0.0.1:0", host, port));
    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("127.0.0.1:65536", host, port));
    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("127.0.0.1:abc", host, port));
    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("::1:9000", host, port));
    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("[::1:9000", host, port));
    EXPECT_FALSE(GpuStructuredOutputModule::ParseHostPort("127.0.0.1 :9000", host, port));
}

TEST(GpuSinkModulesTest, FormatJsonLineProducesStrictValidSchemaV2AndOmitsFeature) {
    FrameResult fr;
    fr.routeId = 3u;
    fr.stamp = MakeStamp(3u, 5u, 42u, 7u);
    fr.stamp.ptsUs = 1680000;
    fr.frameWidth = 1280;
    fr.frameHeight = 720;

    AttrInfo sceneAttr;
    sceneAttr.modelName = "Scene\"Cls\\1";
    sceneAttr.modelVersion = "v1\nline";
    sceneAttr.classId = 2;
    sceneAttr.label = "in\tdoor\x01";
    sceneAttr.score = 0.91f;
    sceneAttr.feature = {0.1f, 0.2f, 0.3f};  // MUST be omitted from JSON!
    fr.attrs.push_back(sceneAttr);

    ObjectInfo person = MakeObject(100.5f, 50.0f, 260.0f, 420.5f, 0, 0.88f, -1, 7, "person", "PersonDet", "yolov8n-v1");
    Keypoint kp1{150.25f, 120.5f, 0.95f};
    Keypoint kp2{std::numeric_limits<float>::quiet_NaN(),
                 std::numeric_limits<float>::infinity(),
                 -std::numeric_limits<float>::infinity()};
    person.keypoints.push_back(kp1);
    person.keypoints.push_back(kp2);

    AttrInfo helmet;
    helmet.modelName = "HelmetCls";
    helmet.modelVersion = "v1";
    helmet.classId = 1;
    helmet.label = "helmet";
    helmet.score = 0.95f;
    helmet.feature = {9.0f, 8.0f, 7.0f};  // MUST be omitted from JSON!
    person.attrs.push_back(helmet);
    fr.objects.push_back(person);

    ObjectInfo plate = MakeObject(
        120.0f, 300.0f, 200.0f, 340.0f, 4, std::numeric_limits<float>::quiet_NaN(), 0, -1, "plate", "PlateDet", "v2");
    fr.objects.push_back(plate);

    const std::string line = GpuStructuredOutputModule::FormatJsonLine(fr);
    EXPECT_EQ(std::string::npos, line.find('\n'));
    EXPECT_EQ(std::string::npos, line.find("feature"));

    JsonValue root;
    std::string err;
    ASSERT_TRUE(ParseStrictJson(line, root, &err)) << "JSON parse error: " << err << "\nLine: " << line;
    ASSERT_TRUE(root.IsObject());
    EXPECT_DOUBLE_EQ(2.0, root.At("schemaVersion").numVal);
    EXPECT_DOUBLE_EQ(3.0, root.At("routeId").numVal);
    EXPECT_DOUBLE_EQ(42.0, root.At("frameIndex").numVal);
    EXPECT_DOUBLE_EQ(7.0, root.At("routeEpoch").numVal);
    EXPECT_DOUBLE_EQ(1680000.0, root.At("ptsUs").numVal);
    EXPECT_DOUBLE_EQ(1280.0, root.At("width").numVal);
    EXPECT_DOUBLE_EQ(720.0, root.At("height").numVal);

    const JsonValue& frameAttrs = root.At("attrs");
    ASSERT_TRUE(frameAttrs.IsArray());
    ASSERT_EQ(1u, frameAttrs.arrVal.size());
    EXPECT_EQ("Scene\"Cls\\1", frameAttrs.arrVal[0].At("model").strVal);
    EXPECT_EQ("v1\nline", frameAttrs.arrVal[0].At("version").strVal);
    EXPECT_DOUBLE_EQ(2.0, frameAttrs.arrVal[0].At("classId").numVal);
    EXPECT_EQ("in\tdoor\x01", frameAttrs.arrVal[0].At("label").strVal);
    EXPECT_NEAR(0.91, frameAttrs.arrVal[0].At("score").numVal, 1e-3);
    EXPECT_FALSE(frameAttrs.arrVal[0].HasKey("feature"));

    const JsonValue& objects = root.At("objects");
    ASSERT_TRUE(objects.IsArray());
    ASSERT_EQ(2u, objects.arrVal.size());

    const JsonValue& jObj0 = objects.arrVal[0];
    EXPECT_DOUBLE_EQ(0.0, jObj0.At("index").numVal);
    EXPECT_DOUBLE_EQ(-1.0, jObj0.At("parentIndex").numVal);
    EXPECT_DOUBLE_EQ(7.0, jObj0.At("trackId").numVal);
    EXPECT_EQ("PersonDet", jObj0.At("model").strVal);
    EXPECT_EQ("yolov8n-v1", jObj0.At("version").strVal);
    EXPECT_DOUBLE_EQ(0.0, jObj0.At("classId").numVal);
    EXPECT_EQ("person", jObj0.At("label").strVal);
    EXPECT_NEAR(0.88, jObj0.At("score").numVal, 1e-3);
    ASSERT_EQ(4u, jObj0.At("box").arrVal.size());
    EXPECT_NEAR(100.5, jObj0.At("box").arrVal[0].numVal, 1e-2);
    EXPECT_NEAR(50.0, jObj0.At("box").arrVal[1].numVal, 1e-2);
    EXPECT_NEAR(260.0, jObj0.At("box").arrVal[2].numVal, 1e-2);
    EXPECT_NEAR(420.5, jObj0.At("box").arrVal[3].numVal, 1e-2);

    const JsonValue& jKps = jObj0.At("keypoints");
    ASSERT_EQ(2u, jKps.arrVal.size());
    ASSERT_EQ(3u, jKps.arrVal[0].arrVal.size());
    EXPECT_NEAR(150.25, jKps.arrVal[0].arrVal[0].numVal, 1e-2);
    EXPECT_NEAR(120.5, jKps.arrVal[0].arrVal[1].numVal, 1e-2);
    EXPECT_NEAR(0.95, jKps.arrVal[0].arrVal[2].numVal, 1e-3);
    // Non-finite keypoint sanitized to 0.0
    EXPECT_DOUBLE_EQ(0.0, jKps.arrVal[1].arrVal[0].numVal);
    EXPECT_DOUBLE_EQ(0.0, jKps.arrVal[1].arrVal[1].numVal);
    EXPECT_DOUBLE_EQ(0.0, jKps.arrVal[1].arrVal[2].numVal);

    const JsonValue& jObj0Attrs = jObj0.At("attrs");
    ASSERT_EQ(1u, jObj0Attrs.arrVal.size());
    EXPECT_EQ("HelmetCls", jObj0Attrs.arrVal[0].At("model").strVal);
    EXPECT_EQ("helmet", jObj0Attrs.arrVal[0].At("label").strVal);
    EXPECT_FALSE(jObj0Attrs.arrVal[0].HasKey("feature"));

    const JsonValue& jObj1 = objects.arrVal[1];
    EXPECT_DOUBLE_EQ(1.0, jObj1.At("index").numVal);
    EXPECT_DOUBLE_EQ(0.0, jObj1.At("parentIndex").numVal);
    EXPECT_DOUBLE_EQ(-1.0, jObj1.At("trackId").numVal);
    EXPECT_DOUBLE_EQ(0.0, jObj1.At("score").numVal);  // NaN sanitized
    EXPECT_TRUE(jObj1.At("keypoints").arrVal.empty());
    EXPECT_TRUE(jObj1.At("attrs").arrVal.empty());
}

// =============================================================================
// 5. GpuStructuredOutputModule Pipeline Tests (GPU required)
// =============================================================================

TEST(GpuSinkModulesTest, StructuredOutputLosslessCallbackFeatureAndJsonlEarlyFrameRefRelease) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    RegisterBuiltinGpuModules();

    const std::string jsonlPath = ::testing::TempDir() + "nf_gpu_sink_modules_v2.jsonl";
    std::remove(jsonlPath.c_str());

    // Part A: Lossless C++ callback receives FrameRef + feature intact, then releases FrameRef.
    {
        auto src = std::make_shared<SinkTestPassiveSource>("src_cb");
        Config cfg;
        cfg.Add("routeCount", 2);
        cfg.Add("metaJsonlPath", jsonlPath);
        auto mod = ModuleFactory::GetInstance().CreateModule("GpuStructuredOutputModule", "struct_cb", cfg);
        auto structMod = std::dynamic_pointer_cast<GpuStructuredOutputModule>(mod);
        ASSERT_NE(nullptr, structMod);

        std::atomic<bool> sawValidRef{false};
        std::vector<float> capturedFeature;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        structMod->SetCallback([&](const FrameResult& res) {
            std::lock_guard<std::mutex> lk(mu);
            sawValidRef.store(res.frameRef && res.frameRef->IsValid(), std::memory_order_release);
            if (!res.objects.empty() && !res.objects[0].attrs.empty()) {
                capturedFeature = res.objects[0].attrs[0].feature;
            }
            done = true;
            cv.notify_all();
        });

        PipelineBuilder builder;
        builder.AddModules(src, mod).Connect(src, mod);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        std::weak_ptr<const FrameRecord> weakRef;
        {
            FrameResult fr;
            fr.routeId = 1u;
            fr.stamp = MakeStamp(1u, 3u, 42u, 2u);
            fr.frameRef = MakeHostFrameRef(fr.stamp, 1920, 1080);
            weakRef = fr.frameRef;
            fr.frameWidth = 1920;
            fr.frameHeight = 1080;
            ObjectInfo obj = MakeObject(100.0f, 200.0f, 400.0f, 600.0f, 0, 0.9f, -1, 5, "person");
            AttrInfo reid;
            reid.modelName = "ReID";
            reid.modelVersion = "v1";
            reid.classId = -1;
            reid.score = 1.0f;
            reid.feature = {0.25f, 0.5f, 0.75f, 1.0f};
            obj.attrs.push_back(reid);
            fr.objects.push_back(obj);
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src_cb", MakeMessage(FrameResultBatch{std::move(fr)})));
        }

        {
            std::unique_lock<std::mutex> lk(mu);
            ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(2), [&]() { return done; }));
        }
        const auto relDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!weakRef.expired() && std::chrono::steady_clock::now() < relDeadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        EXPECT_TRUE(sawValidRef.load(std::memory_order_acquire));
        ASSERT_EQ(4u, capturedFeature.size());
        EXPECT_FLOAT_EQ(0.25f, capturedFeature[0]);
        EXPECT_FLOAT_EQ(1.0f, capturedFeature[3]);
        EXPECT_TRUE(weakRef.expired());
        EXPECT_EQ(1u, structMod->GetLastObjectCount());
        EXPECT_EQ(1u, structMod->GetLastDetectionCount());

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }

    // Verify JSONL file strictly parses as schemaVersion=2 and omits feature.
    {
        std::ifstream in(jsonlPath.c_str());
        ASSERT_TRUE(in.is_open());
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        in.close();
        std::remove(jsonlPath.c_str());

        JsonValue root;
        std::string err;
        ASSERT_TRUE(ParseStrictJson(line, root, &err)) << err;
        EXPECT_DOUBLE_EQ(2.0, root.At("schemaVersion").numVal);
        EXPECT_DOUBLE_EQ(1.0, root.At("routeId").numVal);
        EXPECT_DOUBLE_EQ(42.0, root.At("frameIndex").numVal);
        EXPECT_DOUBLE_EQ(2.0, root.At("routeEpoch").numVal);
        EXPECT_DOUBLE_EQ(1920.0, root.At("width").numVal);
        EXPECT_DOUBLE_EQ(1080.0, root.At("height").numVal);
        ASSERT_EQ(1u, root.At("objects").arrVal.size());
        EXPECT_DOUBLE_EQ(5.0, root.At("objects").arrVal[0].At("trackId").numVal);
        EXPECT_FALSE(root.At("objects").arrVal[0].At("attrs").arrVal[0].HasKey("feature"));
    }

    // Part B: Non-visual JSONL exit (no callback) immediately releases device FrameRef before Stop().
    {
        const std::string nonVisPath = ::testing::TempDir() + "nf_gpu_sink_nonvis.jsonl";
        std::remove(nonVisPath.c_str());
        auto src = std::make_shared<SinkTestPassiveSource>("src_nonvis");
        Config cfg;
        cfg.Add("routeCount", 1);
        cfg.Add("metaJsonlPath", nonVisPath);
        auto mod = ModuleFactory::GetInstance().CreateModule("GpuStructuredOutputModule", "struct_nonvis", cfg);
        auto structMod = std::dynamic_pointer_cast<GpuStructuredOutputModule>(mod);
        ASSERT_NE(nullptr, structMod);

        PipelineBuilder builder;
        builder.AddModules(src, mod).Connect(src, mod);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        auto released = std::make_shared<std::atomic<bool>>(false);
        std::weak_ptr<const FrameRecord> weakRef;
        {
            FrameResult fr;
            fr.routeId = 0u;
            fr.stamp = MakeStamp(0u, 1u, 10u, 1u);
            fr.frameRef = MakeDeviceFrameRef(fr.stamp, 64, 48, 0x55, released);
            weakRef = fr.frameRef;
            fr.frameWidth = 64;
            fr.frameHeight = 48;
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src_nonvis", MakeMessage(FrameResultBatch{std::move(fr)})));
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline &&
               (!released->load(std::memory_order_acquire) || !weakRef.expired())) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        EXPECT_EQ(1u, structMod->GetTotalEmittedFrames());
        EXPECT_TRUE(released->load(std::memory_order_acquire));
        EXPECT_TRUE(weakRef.expired());

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
        std::remove(nonVisPath.c_str());
    }
}

TEST(GpuSinkModulesTest, StructuredOutputUdpLoopbackAndOversized60KbProtection) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    RegisterBuiltinGpuModules();

    LoopbackUdpReceiver receiver;
    std::uint16_t port = 0;
    ASSERT_TRUE(receiver.Open(port));

    const auto oldSink = log::GetSink();
    auto warnings = std::make_shared<WarningCapture>();
    log::SetSink(warnings);

    {
        auto src = std::make_shared<SinkTestPassiveSource>("src_udp");
        Config cfg;
        cfg.Add("routeCount", 1);
        cfg.Add("metaUdpEndpoint", std::string("127.0.0.1:") + std::to_string(port));
        auto mod = ModuleFactory::GetInstance().CreateModule("GpuStructuredOutputModule", "struct_udp", cfg);
        auto structMod = std::dynamic_pointer_cast<GpuStructuredOutputModule>(mod);
        ASSERT_NE(nullptr, structMod);

        PipelineBuilder builder;
        builder.AddModules(src, mod).Connect(src, mod);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        // 1. Send normal frame -> arrives over UDP and strictly parses as schemaVersion=2.
        {
            FrameResult fr;
            fr.routeId = 0u;
            fr.stamp = MakeStamp(0u, 1u, 1u, 1u);
            fr.frameRef = MakeHostFrameRef(fr.stamp, 320, 240);
            fr.frameWidth = 320;
            fr.frameHeight = 240;
            fr.objects.push_back(MakeObject(10.0f, 20.0f, 80.0f, 120.0f, 0, 0.9f, -1, 3, "person"));
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src_udp", MakeMessage(FrameResultBatch{std::move(fr)})));
        }

        std::string pkt1;
        ASSERT_TRUE(receiver.RecvPacket(pkt1, 2000));
        JsonValue j1;
        std::string err1;
        ASSERT_TRUE(ParseStrictJson(pkt1, j1, &err1)) << err1;
        EXPECT_DOUBLE_EQ(2.0, j1.At("schemaVersion").numVal);
        EXPECT_DOUBLE_EQ(1.0, j1.At("frameIndex").numVal);
        EXPECT_DOUBLE_EQ(3.0, j1.At("objects").arrVal[0].At("trackId").numVal);

        // 2. Send oversized frame (> 60 KB JSON) -> must be dropped without sending truncated packet!
        {
            FrameResult huge;
            huge.routeId = 0u;
            huge.stamp = MakeStamp(0u, 1u, 2u, 1u);
            huge.frameRef = MakeHostFrameRef(huge.stamp, 1920, 1080);
            huge.frameWidth = 1920;
            huge.frameHeight = 1080;
            for (int k = 0; k < 450; ++k) {
                huge.objects.push_back(MakeObject(1.0f,
                                                  2.0f,
                                                  30.0f,
                                                  40.0f,
                                                  k % 10,
                                                  0.8f,
                                                  -1,
                                                  k + 1,
                                                  "very_long_descriptive_label_name_for_udp_limit_check",
                                                  "DetectorModelLongName",
                                                  "v2026-release"));
            }
            ASSERT_GT(GpuStructuredOutputModule::FormatJsonLine(huge).size(),
                      GpuStructuredOutputModule::MaxUdpPayloadBytes());
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src_udp", MakeMessage(FrameResultBatch{std::move(huge)})));
        }

        // Wait until frame 2 has been processed.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline && structMod->GetTotalEmittedFrames() < 2u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        EXPECT_EQ(2u, structMod->GetTotalEmittedFrames());
        EXPECT_EQ(1u, structMod->GetUdpOversizedDroppedCount());

        // No datagram may have been sent for the oversized payload!
        std::string unexpected;
        EXPECT_FALSE(receiver.RecvPacket(unexpected, 150));

        // 3. Subsequent normal frame still sends and strictly parses!
        {
            FrameResult fr3;
            fr3.routeId = 0u;
            fr3.stamp = MakeStamp(0u, 1u, 3u, 1u);
            fr3.frameRef = MakeHostFrameRef(fr3.stamp, 320, 240);
            fr3.frameWidth = 320;
            fr3.frameHeight = 240;
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src_udp", MakeMessage(FrameResultBatch{std::move(fr3)})));
        }
        std::string pkt3;
        ASSERT_TRUE(receiver.RecvPacket(pkt3, 2000));
        JsonValue j3;
        std::string err3;
        ASSERT_TRUE(ParseStrictJson(pkt3, j3, &err3)) << err3;
        EXPECT_DOUBLE_EQ(3.0, j3.At("frameIndex").numVal);

        auto ctx = pipeline->GetContext();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        EXPECT_EQ(1u, GetCounterTotal(ctx, "struct_udp.udpOversizedDroppedTotal"));
        EXPECT_TRUE(warnings->Contains("oversized UDP"));
    }
    log::SetSink(oldSink);
}

TEST(GpuSinkModulesTest, StructuredOutputCallbackSynchronizesAsyncGpuWriteAndEnforcesAdr001) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    // Part A: Async producer stream + readyEvent is strictly synchronized before CPU callback reads pixels.
    {
        auto src = std::make_shared<SinkTestPassiveSource>("src_sync");
        auto outMod = std::make_shared<GpuStructuredOutputModule>("struct_sync");
        Config cfg;
        cfg.Add("routeCount", 1);
        ASSERT_EQ(ErrorCode::SUCCESS, outMod->Configure(cfg));

        constexpr int kW = 128;
        constexpr int kH = 128;
        constexpr std::size_t kBytes = static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH) * 3u;
        constexpr std::uint8_t kSentinel = 0x5Au;

        std::atomic<bool> callbackRan{false};
        std::atomic<bool> eventWasReady{false};
        std::atomic<bool> pixelsMatched{false};
        std::mutex cbMu;
        std::condition_variable cbCv;

        outMod->SetCallback([&](const FrameResult& res) {
            const bool ready = (res.frameRef && res.frameRef->readyEvent &&
                                res.frameRef->readyEvent->QueryStatus() == GpuEventStatus::kReady);
            bool matched = false;
            if (res.frameRef && res.frameRef->buffer) {
                std::vector<std::uint8_t> host(kBytes, 0);
                if (res.frameRef->buffer->CopyToHost(host.data(), kBytes)) {
                    matched = (host.front() == kSentinel && host[kBytes / 2] == kSentinel && host.back() == kSentinel);
                }
            }
            eventWasReady.store(ready, std::memory_order_release);
            pixelsMatched.store(matched, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(cbMu);
                callbackRan.store(true, std::memory_order_release);
            }
            cbCv.notify_all();
        });

        PipelineBuilder builder;
        builder.AddModules(src, outMod).Connect(src, outMod);
        auto pipeline = builder.Build(8);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        auto producerStream = GpuStream::Create(0);
        ASSERT_NE(nullptr, producerStream);
        auto devBuf = GpuBuffer::Allocate(kBytes, 0, MemoryType::kDevice);
        ASSERT_NE(nullptr, devBuf);
        std::vector<std::uint8_t> hostData(kBytes, kSentinel);
        ASSERT_TRUE(devBuf->CopyFromHost(hostData.data(), kBytes, producerStream.get()));
        auto readyEv = GpuEvent::Create(0, false);
        ASSERT_NE(nullptr, readyEv);
        ASSERT_TRUE(readyEv->Record(*producerStream));

        auto rec = std::make_shared<FrameRecord>();
        rec->stamp = MakeStamp(0u, 1u, 7u, 0u);
        rec->buffer = devBuf;
        rec->readyEvent = readyEv;
        rec->width = kW;
        rec->height = kH;
        rec->pitch = kW * 3;
        rec->format = PixelFormat::kBGR8;

        FrameResult fr;
        fr.routeId = 0u;
        fr.stamp = rec->stamp;
        fr.frameRef = rec;
        fr.frameWidth = kW;
        fr.frameHeight = kH;
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src_sync", MakeMessage(FrameResultBatch{std::move(fr)})));

        {
            std::unique_lock<std::mutex> lk(cbMu);
            ASSERT_TRUE(cbCv.wait_for(
                lk, std::chrono::milliseconds(2000), [&]() { return callbackRan.load(std::memory_order_acquire); }));
        }

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
        EXPECT_TRUE(eventWasReady.load(std::memory_order_acquire));
        EXPECT_TRUE(pixelsMatched.load(std::memory_order_acquire));
    }

    // Part B: Device FrameRef with null readyEvent rejected when CPU callback is set (ADR-001).
    {
        auto src = std::make_shared<SinkTestPassiveSource>("src_no_ev");
        auto outMod = std::make_shared<GpuStructuredOutputModule>("struct_no_ev");
        Config cfg;
        cfg.Add("routeCount", 1);
        ASSERT_EQ(ErrorCode::SUCCESS, outMod->Configure(cfg));

        std::atomic<int> cbCount{0};
        outMod->SetCallback([&](const FrameResult&) { cbCount.fetch_add(1, std::memory_order_relaxed); });

        PipelineBuilder builder;
        builder.AddModules(src, outMod).Connect(src, outMod);
        auto pipeline = builder.Build(4);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());

        FrameResult fr;
        fr.routeId = 0u;
        fr.stamp = MakeStamp(0u, 1u, 1u, 0u);
        fr.frameRef = MakeDeviceFrameRef(fr.stamp, 64, 64, 0x11, nullptr, nullptr);
        fr.frameWidth = 64;
        fr.frameHeight = 64;
        Message msg = MakeMessage(FrameResultBatch{std::move(fr)});
        EXPECT_THROW(outMod->Process(msg), std::runtime_error);
        EXPECT_EQ(0, cbCount.load(std::memory_order_relaxed));

        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
    }
}

TEST(GpuSinkModulesTest, StructuredOutputMissingFrameRefUnknownPayloadAndInstanceIsolation) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    const auto oldSink = log::GetSink();
    auto warnings = std::make_shared<WarningCapture>();
    log::SetSink(warnings);

    {
        auto srcA = std::make_shared<SinkTestPassiveSource>("srcA");
        auto srcB = std::make_shared<SinkTestPassiveSource>("srcB");
        auto outA = std::make_shared<GpuStructuredOutputModule>("outA");
        auto outB = std::make_shared<GpuStructuredOutputModule>("outB");
        Config cfg;
        cfg.Add("routeCount", 2);
        ASSERT_EQ(ErrorCode::SUCCESS, outA->Configure(cfg));
        ASSERT_EQ(ErrorCode::SUCCESS, outB->Configure(cfg));

        auto capA = std::make_shared<ResultCapture>();
        auto capB = std::make_shared<ResultCapture>();
        outA->SetCallback([capA](const FrameResult& r) { capA->Add(r); });
        outB->SetCallback([capB](const FrameResult& r) { capB->Add(r); });

        PipelineBuilder bA;
        bA.AddModules(srcA, outA).Connect(srcA, outA);
        auto pA = bA.Build(16);
        PipelineBuilder bB;
        bB.AddModules(srcB, outB).Connect(srcB, outB);
        auto pB = bB.Build(16);
        ASSERT_NE(nullptr, pA);
        ASSERT_NE(nullptr, pB);
        ASSERT_EQ(ErrorCode::SUCCESS, pA->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pA->Start());
        ASSERT_EQ(ErrorCode::SUCCESS, pB->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pB->Start());

        // Missing FrameRef + unknown payload on pipeline A.
        FrameResult missing;
        missing.routeId = 0u;
        missing.stamp = MakeStamp(0u, 1u, 10u, 0u);
        ASSERT_EQ(PushResult::kOk, pA->Push("srcA", MakeMessage(FrameResultBatch{missing})));
        ASSERT_EQ(PushResult::kOk, pA->Push("srcA", MakeMessage(SinkTestUnknownPayload{})));

        // Valid frame on pipeline A.
        FrameResult validA;
        validA.routeId = 0u;
        validA.stamp = MakeStamp(0u, 1u, 11u, 0u);
        validA.frameRef = MakeHostFrameRef(validA.stamp, 64, 48);
        validA.frameWidth = 64;
        validA.frameHeight = 48;
        ASSERT_EQ(PushResult::kOk, pA->Push("srcA", MakeMessage(FrameResultBatch{validA})));

        ASSERT_TRUE(capA->WaitFor(1u, std::chrono::seconds(2)));
        EXPECT_FALSE(capB->WaitFor(1u, std::chrono::milliseconds(120)));
        EXPECT_EQ(11u, capA->Snapshot().front().stamp.key.frameIndex);

        auto ctxA = pA->GetContext();
        ASSERT_EQ(ErrorCode::SUCCESS, pA->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pA->DeInit());
        ASSERT_EQ(ErrorCode::SUCCESS, pB->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pB->DeInit());

        EXPECT_EQ(1u, GetCounterTotal(ctxA, "outA.missingFrameRefTotal"));
        EXPECT_EQ(1u, GetCounterTotal(ctxA, "outA.unknownMessagesTotal"));
        EXPECT_TRUE(warnings->Contains("missing or invalid FrameRef"));
        EXPECT_TRUE(warnings->Contains("expected FrameResultBatch"));
    }
    log::SetSink(oldSink);
}

// =============================================================================
// 6. GpuTilingOsdModule Pipeline Tests (GPU required)
// =============================================================================

TEST(GpuSinkModulesTest, GpuTilingOsdRendersSourcePixelsUntrackedChildKeypointsAttrsAndReleasesFrameRef) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    RegisterBuiltinGpuModules();

    const auto oldSink = log::GetSink();
    auto warnings = std::make_shared<WarningCapture>();
    log::SetSink(warnings);

    {
        auto src = std::make_shared<SinkTestPassiveSource>("src_osd");
        Config cfg;
        cfg.Add("routeCount", 2);
        cfg.Add("gridCols", 2);
        cfg.Add("gridRows", 1);
        cfg.Add("tileWidth", 128);
        cfg.Add("tileHeight", 96);
        auto mod = ModuleFactory::GetInstance().CreateModule("GpuTilingOsdModule", "tiler", cfg);
        auto tiler = std::dynamic_pointer_cast<GpuTilingOsdModule>(mod);
        ASSERT_NE(nullptr, tiler);
        EXPECT_EQ(256, tiler->GetCanvasWidth());
        EXPECT_EQ(96, tiler->GetCanvasHeight());

        auto sink = std::make_shared<GpuFrameCollector>("osd_sink");
        PipelineBuilder builder;
        builder.AddModules(src, mod, sink).Connect(src, mod).Connect(mod, sink);
        auto pipeline = builder.Build(16);
        ASSERT_NE(nullptr, pipeline);
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

        // Unknown payload must warn + increment unknownMessagesTotal.
        ASSERT_EQ(PushResult::kOk, pipeline->Push("src_osd", MakeMessage(SinkTestUnknownPayload{})));

        // Construct rich FrameResultBatch in source pixels (256x192 -> scaled directly to 128x96 tile):
        // includes untracked object (trackId == -1 MUST NOT be filtered out!), child object,
        // 17 COCO keypoints, object attrs, and frame-level attrs.
        std::weak_ptr<const FrameRecord> weakRef0;
        {
            FrameResult fr0;
            fr0.routeId = 0u;
            fr0.stamp = MakeStamp(0u, 0u, 5u, 0u);
            fr0.frameRef = MakeDeviceFrameRef(fr0.stamp, 256, 192, 0x20);
            weakRef0 = fr0.frameRef;
            fr0.frameWidth = 256;
            fr0.frameHeight = 192;
            AttrInfo scene;
            scene.modelName = "SceneCls";
            scene.label = "hall";
            scene.classId = 0;
            scene.score = 0.9f;
            fr0.attrs.push_back(scene);

            // Top-level object with trackId == -1 (untracked!) + 17 keypoints + attr
            ObjectInfo person = MakeObject(32.0f, 32.0f, 160.0f, 160.0f, 0, 0.92f, -1, -1, "person");
            AttrInfo helmet;
            helmet.label = "helmet";
            helmet.classId = 1;
            helmet.score = 0.88f;
            person.attrs.push_back(helmet);
            for (int k = 0; k < 17; ++k) {
                Keypoint kp;
                kp.x = 60.0f + static_cast<float>((k % 5) * 16);
                kp.y = 50.0f + static_cast<float>((k / 5) * 24);
                kp.score = 0.9f;
                person.keypoints.push_back(kp);
            }
            fr0.objects.push_back(person);

            // Child object (parentIndex == 0)
            ObjectInfo badge = MakeObject(64.0f, 64.0f, 112.0f, 112.0f, 2, 0.8f, 0, -1, "badge");
            fr0.objects.push_back(badge);

            FrameResult fr1;
            fr1.routeId = 1u;
            fr1.stamp = MakeStamp(1u, 0u, 6u, 0u);
            fr1.frameRef = MakeDeviceFrameRef(fr1.stamp, 256, 192, 0xA0);
            fr1.frameWidth = 256;
            fr1.frameHeight = 192;
            fr1.objects.push_back(MakeObject(40.0f, 40.0f, 180.0f, 150.0f, 1, 0.85f, -1, 7, "car"));

            FrameResultBatch batch;
            batch.push_back(fr0);
            batch.push_back(fr1);
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src_osd", MakeMessage(batch)));
            ASSERT_EQ(PushResult::kOk, pipeline->Push("src_osd", MakeMessage(std::move(batch))));
        }

        ASSERT_TRUE(sink->WaitFrames(2u, std::chrono::milliseconds(2000)));

        // Synchronize output frames and verify FrameRef is NOT retained by TileSlot.
        const auto frames = sink->Frames();
        ASSERT_EQ(2u, frames.size());
        EXPECT_TRUE(frames[0].IsValid());
        EXPECT_TRUE(frames[1].IsValid());
        EXPECT_NE(frames[0].buffer->Data(), frames[1].buffer->Data());
        EXPECT_EQ(256, frames[0].width);
        EXPECT_EQ(96, frames[0].height);
        EXPECT_EQ(PixelFormat::kBGR8, frames[0].format);
        EXPECT_NE(nullptr, frames[0].readyEvent);
        if (frames[1].readyEvent) {
            ASSERT_TRUE(frames[1].readyEvent->Synchronize());
        }

        // Verify OSD actually drew pixels on tile 0 (not uniform 0x20 fill -- untracked object was rendered!).
        const std::size_t pitch =
            frames[0].pitch > 0 ? static_cast<std::size_t>(frames[0].pitch) : static_cast<std::size_t>(256) * 3u;
        std::vector<std::uint8_t> host(pitch * 96u, 0);
        ASSERT_TRUE(frames[0].buffer->CopyToHost(host.data(), host.size()));
        std::size_t alteredPixelsTile0 = 0;
        for (int y = 0; y < 96; ++y) {
            const std::uint8_t* row = host.data() + static_cast<std::size_t>(y) * pitch;
            for (int x = 0; x < 128; ++x) {
                if (row[x * 3 + 0] != 0x20 || row[x * 3 + 1] != 0x20 || row[x * 3 + 2] != 0x20) {
                    ++alteredPixelsTile0;
                }
            }
        }
        EXPECT_GT(alteredPixelsTile0, 50u);

        // Pagination / focus controls
        tiler->SetFocusedRoute(1);
        EXPECT_EQ(1, tiler->GetFocusedRoute());
        tiler->ClearFocus();
        EXPECT_EQ(-1, tiler->GetFocusedRoute());

        auto ctx = pipeline->GetContext();
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
        ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

        EXPECT_TRUE(weakRef0.expired());
        EXPECT_EQ(2u, tiler->GetTotalRenderedFrames());
        EXPECT_EQ(1u, GetCounterTotal(ctx, "tiler.unknownMessagesTotal"));
        EXPECT_TRUE(warnings->Contains("expected FrameResultBatch"));
    }
    log::SetSink(oldSink);
}

TEST(GpuSinkModulesTest, GpuTilingOsdMissingFrameRefAndPageSwitchNoStaleOverlay) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<SinkTestPassiveSource>("src_ps");
    auto tiler = std::make_shared<GpuTilingOsdModule>("tiler_ps");
    auto sink = std::make_shared<GpuFrameCollector>("sink_ps");
    Config cfg;
    cfg.Add("routeCount", 4);
    cfg.Add("gridCols", 2);
    cfg.Add("gridRows", 1);
    cfg.Add("pageSize", 2);
    cfg.Add("tileWidth", 64);
    cfg.Add("tileHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, tiler->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, tiler, sink).Connect(src, tiler).Connect(tiler, sink);
    auto pipeline = builder.Build(16);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    // Page 1 (routes 2 & 3): render route 3 with valid frame + object.
    tiler->SetPage(1);
    FrameResult fr3;
    fr3.routeId = 3u;
    fr3.stamp = MakeStamp(3u, 1u, 1u, 0u);
    fr3.frameRef = MakeDeviceFrameRef(fr3.stamp, 64, 48, 0x40);
    fr3.frameWidth = 64;
    fr3.frameHeight = 48;
    fr3.objects.push_back(MakeObject(8.0f, 8.0f, 56.0f, 40.0f, 0, 0.95f, -1, 1));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src_ps", MakeMessage(FrameResultBatch{fr3})));
    ASSERT_TRUE(sink->WaitFrames(1u, std::chrono::milliseconds(1500)));

    // Push missing FrameRef on visible route 3 -> must NOT emit and must increment missingFrameRefTotal.
    FrameResult fr3Missing;
    fr3Missing.routeId = 3u;
    fr3Missing.stamp = MakeStamp(3u, 1u, 2u, 0u);
    fr3Missing.objects.push_back(MakeObject(2.0f, 2.0f, 30.0f, 30.0f, 0, 0.95f, -1, 1));
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src_ps", MakeMessage(FrameResultBatch{fr3Missing})));

    // Synchronize before switching pages so tiler_ps observes fr3Missing while route 3 is still on page 1.
    auto ctx = pipeline->GetContext();
    const auto missingDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    while (std::chrono::steady_clock::now() < missingDeadline &&
           GetCounterTotal(ctx, "tiler_ps.missingFrameRefTotal") < 1u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_EQ(1u, GetCounterTotal(ctx, "tiler_ps.missingFrameRefTotal"));
    EXPECT_EQ(1u, sink->Frames().size());

    // Switch to page 0 and render route 0 (clears canvas).
    tiler->SetPage(0);
    FrameResult fr0;
    fr0.routeId = 0u;
    fr0.stamp = MakeStamp(0u, 1u, 3u, 0u);
    fr0.frameRef = MakeDeviceFrameRef(fr0.stamp, 64, 48, 0x20);
    fr0.frameWidth = 64;
    fr0.frameHeight = 48;
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src_ps", MakeMessage(FrameResultBatch{fr0})));
    ASSERT_TRUE(sink->WaitFrames(2u, std::chrono::milliseconds(1500)));

    // Switch back to page 1 and push route 2 ONLY -> right tile (route 3) must remain 100% pure black.
    tiler->SetPage(1);
    FrameResult fr2;
    fr2.routeId = 2u;
    fr2.stamp = MakeStamp(2u, 1u, 4u, 0u);
    fr2.frameRef = MakeDeviceFrameRef(fr2.stamp, 64, 48, 0x55);
    fr2.frameWidth = 64;
    fr2.frameHeight = 48;
    ASSERT_EQ(PushResult::kOk, pipeline->Push("src_ps", MakeMessage(FrameResultBatch{fr2})));
    ASSERT_TRUE(sink->WaitFrames(3u, std::chrono::milliseconds(1500)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    const auto frames = sink->Frames();
    ASSERT_EQ(3u, frames.size());
    const GpuFrame& last = frames[2];
    if (last.readyEvent) {
        ASSERT_TRUE(last.readyEvent->Synchronize());
    }
    const std::size_t pitch = last.pitch > 0 ? static_cast<std::size_t>(last.pitch) : 128u * 3u;
    std::vector<std::uint8_t> host(pitch * 48u, 0xFF);
    ASSERT_TRUE(last.buffer->CopyToHost(host.data(), host.size()));

    std::size_t nonZeroInBlankTile = 0;
    for (int y = 0; y < 48; ++y) {
        const std::uint8_t* row = host.data() + static_cast<std::size_t>(y) * pitch;
        for (int x = 64; x < 128; ++x) {
            if (row[x * 3 + 0] != 0 || row[x * 3 + 1] != 0 || row[x * 3 + 2] != 0) {
                ++nonZeroInBlankTile;
            }
        }
    }
    EXPECT_EQ(0u, nonZeroInBlankTile);
    EXPECT_EQ(1u, GetCounterTotal(ctx, "tiler_ps.missingFrameRefTotal"));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

// =============================================================================
// 7. End-to-End DAG Fork Concurrency Test:
//    GpuInferModule -> ByteTrackModule -> [GpuTilingOsdModule, GpuStructuredOutputModule]
// =============================================================================

TEST(GpuSinkModulesTest, DagForkConcurrencyZeroDataRaceZeroCopyFrameRefAndTrackPropagation) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }
    RegisterBuiltinGpuModules();

    const std::string kBackendName = "sink_test_xyxy6";
    ModelBackendFactory::GetInstance().Register(
        kBackendName, []() { return std::unique_ptr<IModelBackend>(new SinkTestXyxy6Backend()); });
    struct UnregisterGuard {
        std::string name;
        ~UnregisterGuard() { ModelBackendFactory::GetInstance().Unregister(name); }
    } unregisterGuard{kBackendName};

    auto src = std::make_shared<SinkTestPassiveSource>("fork_src");
    auto infer = std::make_shared<GpuInferModule>("fork_infer");
    Config inferCfg;
    inferCfg.Add("backend", kBackendName);
    inferCfg.Add("modelVersion", std::string("det-v1"));
    inferCfg.Add("deviceId", 0);
    inferCfg.Add("maxBatchSize", 2);
    inferCfg.Add("numContexts", 1);
    inferCfg.Add("overflowPolicy", std::string("block"));
    inferCfg.Add("maxBufferedFramesPerRoute", 8);
    inferCfg.Add("maxBatchWaitMs", 5);
    inferCfg.Add("pollIntervalMs", 1);
    inferCfg.Add("idleWakeMs", 2);
    inferCfg.Add("cropFromObjects", false);
    inferCfg.Add("preprocessor", std::string("resize_norm"));
    inferCfg.Add("preprocess.targetWidth", 64);
    inferCfg.Add("preprocess.targetHeight", 64);
    inferCfg.Add("preprocess.outputName", std::string("input"));
    inferCfg.Add("postprocessor", std::string("xyxy6_det"));
    inferCfg.Add("postprocess.scoreThreshold", 0.5f);
    inferCfg.Add("postprocess.nmsIouThreshold", 0.45f);
    inferCfg.Add("postprocess.maxDetections", 10);
    ASSERT_EQ(ErrorCode::SUCCESS, infer->Configure(inferCfg));

    auto tracker = std::make_shared<ByteTrackModule>("fork_bt");
    Config btCfg;
    btCfg.Add("highThreshold", 0.5f);
    btCfg.Add("lowThreshold", 0.1f);
    btCfg.Add("matchIou", 0.3f);
    ASSERT_EQ(ErrorCode::SUCCESS, tracker->Configure(btCfg));

    auto osd = std::make_shared<GpuTilingOsdModule>("fork_osd");
    Config osdCfg;
    osdCfg.Add("routeCount", 2);
    osdCfg.Add("gridCols", 2);
    osdCfg.Add("gridRows", 1);
    osdCfg.Add("tileWidth", 64);
    osdCfg.Add("tileHeight", 48);
    ASSERT_EQ(ErrorCode::SUCCESS, osd->Configure(osdCfg));
    auto osdCollector = std::make_shared<GpuFrameCollector>("fork_osd_sink");

    auto structOut = std::make_shared<GpuStructuredOutputModule>("fork_struct");
    Config sCfg;
    sCfg.Add("routeCount", 2);
    ASSERT_EQ(ErrorCode::SUCCESS, structOut->Configure(sCfg));

    std::mutex cbMu;
    std::condition_variable cbCv;
    std::unordered_map<std::uint64_t, const GpuBuffer*> expectedBuffers;
    std::vector<FrameResult> captured;
    std::atomic<std::size_t> bufferPointerMatches{0};
    structOut->SetCallback([&](const FrameResult& res) {
        std::lock_guard<std::mutex> lk(cbMu);
        const std::uint64_t key = (static_cast<std::uint64_t>(res.routeId) << 32) | res.stamp.key.frameIndex;
        const auto it = expectedBuffers.find(key);
        if (it != expectedBuffers.end() && res.frameRef && res.frameRef->buffer.get() == it->second) {
            bufferPointerMatches.fetch_add(1, std::memory_order_relaxed);
        }
        FrameResult copy = res;
        copy.ReleaseImageRef();
        captured.push_back(std::move(copy));
        cbCv.notify_all();
    });

    PipelineBuilder builder;
    builder.AddModules(src, infer, tracker, osd, osdCollector, structOut)
        .Connect(src, infer)
        .Connect(infer, tracker)
        .Connect(tracker, osd)
        .Connect(osd, osdCollector)
        .Connect(tracker, structOut);

    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    auto liveRefs = std::make_shared<std::atomic<std::int64_t>>(0);
    auto prodStream = GpuStream::Create(0);
    ASSERT_NE(nullptr, prodStream);

    constexpr int kFramesPerRoute = 6;
    for (int f = 1; f <= kFramesPerRoute; ++f) {
        for (std::uint32_t r = 0; r < 2u; ++r) {
            auto readyEv = GpuEvent::Create(0, false);
            ASSERT_NE(nullptr, readyEv);
            ASSERT_TRUE(readyEv->Record(*prodStream));

            FrameStamp st = MakeStamp(r, 1u, static_cast<std::uint64_t>(f), 0u);
            FrameRef ref =
                MakeDeviceFrameRef(st, 64, 48, static_cast<std::uint8_t>(0x30 + r * 0x40), nullptr, readyEv, liveRefs);
            {
                std::lock_guard<std::mutex> lk(cbMu);
                expectedBuffers[(static_cast<std::uint64_t>(r) << 32) | static_cast<std::uint64_t>(f)] =
                    ref->buffer.get();
            }

            GpuFrame frame;
            frame.buffer = ref->buffer;
            frame.readyEvent = ref->readyEvent;
            frame.frameRef = ref;
            frame.stamp = st;
            frame.frameId = st.key.frameIndex;
            frame.streamId = r;
            frame.width = 64;
            frame.height = 48;
            frame.pitch = 64 * 3;
            frame.format = PixelFormat::kBGR8;
            ASSERT_EQ(PushResult::kOk, pipeline->Push("fork_src", MakeMessage(std::move(frame))));
        }
    }

    const std::size_t totalExpected = static_cast<std::size_t>(kFramesPerRoute * 2);
    {
        std::unique_lock<std::mutex> lk(cbMu);
        ASSERT_TRUE(cbCv.wait_for(lk, std::chrono::seconds(5), [&]() { return captured.size() >= totalExpected; }));
    }

    // Wait for OSD branch to render at least one composite frame per batch.
    ASSERT_TRUE(osdCollector->WaitFrames(static_cast<std::size_t>(kFramesPerRoute), std::chrono::seconds(5)));

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    const auto osdFrames = osdCollector->Frames();
    for (std::size_t i = 0; i < osdFrames.size(); ++i) {
        if (osdFrames[i].readyEvent) {
            ASSERT_TRUE(osdFrames[i].readyEvent->Synchronize());
        }
    }
    osdCollector->Clear();
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());

    // Verify every single frame reached StructuredOutput with identical zero-copy GpuBuffer pointer
    // AND stable trackId == 1 assigned by ByteTrackModule on both routes!
    EXPECT_EQ(totalExpected, captured.size());
    EXPECT_EQ(totalExpected, bufferPointerMatches.load(std::memory_order_relaxed));
    for (std::size_t i = 0; i < captured.size(); ++i) {
        ASSERT_EQ(1u, captured[i].objects.size());
        EXPECT_EQ(1, captured[i].objects[0].trackId);
        EXPECT_EQ("fork_infer", captured[i].objects[0].modelName);
    }
    EXPECT_GE(osd->GetTotalRenderedFrames(), static_cast<std::uint64_t>(kFramesPerRoute));
    EXPECT_EQ(0, liveRefs->load(std::memory_order_acquire));
}

TEST(GpuSinkModulesTest, StructuredOutputDynamicModeGetRouteFrameCountsMatchesActiveRoutes) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto src = std::make_shared<SinkTestPassiveSource>("dyn_src");
    auto sink = std::make_shared<GpuStructuredOutputModule>("dyn_struct");
    Config cfg;
    cfg.Add("routeCount", 0);  // dynamic route table
    ASSERT_EQ(ErrorCode::SUCCESS, sink->Configure(cfg));

    PipelineBuilder builder;
    builder.AddModules(src, sink).Connect(src, sink);
    auto pipeline = builder.Build(32);
    ASSERT_NE(nullptr, pipeline);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Init());
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Start());

    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("dyn_src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 5u, 1u, 1u})));
    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("dyn_src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 2u, 2u, 2u})));
    ASSERT_EQ(
        PushResult::kOk,
        pipeline->Push("dyn_src", MakeMessage(GpuRouteControlSignal{GpuRouteControlKind::kRouteAdded, 10u, 3u, 3u})));

    auto pushFrames = [&](std::uint32_t routeId, std::uint64_t routeEpoch, int count) {
        for (int i = 0; i < count; ++i) {
            FrameStamp st = MakeStamp(routeId, 1u, static_cast<std::uint64_t>(i + 1), routeEpoch);
            FrameResult fr;
            fr.routeId = routeId;
            fr.stamp = st;
            fr.frameRef = MakeDeviceFrameRef(st, 32, 24, 0x22);
            fr.frameWidth = 32;
            fr.frameHeight = 24;
            ASSERT_EQ(PushResult::kOk, pipeline->Push("dyn_src", MakeMessage(FrameResultBatch{std::move(fr)})));
        }
    };

    pushFrames(5u, 1u, 3);
    pushFrames(2u, 2u, 1);
    pushFrames(10u, 3u, 2);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline && sink->GetTotalEmittedFrames() < 6u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->Stop());
    EXPECT_EQ(3u, sink->ActiveRouteCount());
    const std::vector<std::uint64_t> counts = sink->GetRouteFrameCounts();
    ASSERT_EQ(3u, counts.size());
    // Sorted by routeId: route 2 (1 frame), route 5 (3 frames), route 10 (2 frames).
    EXPECT_EQ(1u, counts[0]);
    EXPECT_EQ(3u, counts[1]);
    EXPECT_EQ(2u, counts[2]);
    ASSERT_EQ(ErrorCode::SUCCESS, pipeline->DeInit());
}

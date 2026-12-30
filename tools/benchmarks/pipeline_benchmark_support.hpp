#ifndef NEXUSFLOW_GPU_TOOLS_BENCHMARKS_PIPELINE_BENCHMARK_SUPPORT_HPP
#define NEXUSFLOW_GPU_TOOLS_BENCHMARKS_PIPELINE_BENCHMARK_SUPPORT_HPP

// Header-only pieces of the pipeline benchmark driver that do not need
// CUDA/TensorRT or NexusFlow: CLI/env parsing, CSV output, burst scheduling
// and a small SHA-256 implementation for artifact provenance. Kept
// dependency-free so tests/GpuPipelineBenchmarkTest.cpp can exercise the
// helpers without a GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {
namespace pipelinebench {

static const char* const kCsvHeader =
    "mode,model,task,pattern,channels,batch,exit_code,duration_ms,status,log,frames_in,frames_out";
static const std::size_t kCsvColumnCount = 12;
static const char* const kRawLogName = "pipeline_benchmark.log";
static const char* const kMetricsJsonName = "pipeline_benchmark.json";
static const char* const kMetricsContractJsonName = "metrics.json";
static const char* const kResultsCsvName = "results.csv";

enum ExitCode {
    kExitOk = 0,
    kExitUsage = 2,
    kExitAsset = 3,
    kExitGpu = 4,
    kExitRuntime = 5,
    kExitMeasurement = 6
};

struct AbOptions {
    std::string mode = "single";  // single (default)
    std::string model;            // manifest asset name / matrix model name (recorded verbatim)
    std::string task;             // detection (only implemented task)
    std::string engine;           // path to the TensorRT engine
    std::string onnx;             // optional path, hashed when present
    std::string pattern;          // steady | burst
    std::string outDir;           // directory for results.csv, pipeline_benchmark.log/json, metrics.json
    std::string format = "auto";  // auto | xyxy6 | yolov8
    int channels = 0;
    int batch = 0;
    double warmupSec = 1.0;
    double measureSec = 3.0;
    double burstBusyMs = 100.0;
    double burstIdleMs = 100.0;
    int threads = 0;  // 0 = one thread per module; >0 shares N worker threads in the pipeline
    bool help = false;
};

struct AbResult {
    std::string mode;
    std::string model;
    std::string task;
    std::string pattern;
    int channels = 0;
    int batch = 0;
    int exitCode = static_cast<int>(kExitRuntime);
    double durationMs = 0.0;
    std::string status = "failed";
    std::string log;
    std::uint64_t framesIn = 0;
    std::uint64_t framesOut = 0;
};

struct AbEnv {
    // Captures only the variables the driver reads; tests can build one directly.
    std::string get(const std::string& name) const {
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].first == name) {
                return entries[i].second;
            }
        }
        return std::string();
    }
    void set(const std::string& name, const std::string& value) {
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].first == name) {
                entries[i].second = value;
                return;
            }
        }
        entries.push_back(std::make_pair(name, value));
    }
    std::vector<std::pair<std::string, std::string>> entries;
};

inline std::string Trim(const std::string& value) {
    std::size_t begin = 0;
    std::size_t end = value.size();
    while (begin < end &&
           (value[begin] == ' ' || value[begin] == '\t' || value[begin] == '\r' || value[begin] == '\n')) {
        ++begin;
    }
    while (end > begin &&
           (value[end - 1] == ' ' || value[end - 1] == '\t' || value[end - 1] == '\r' || value[end - 1] == '\n')) {
        --end;
    }
    return value.substr(begin, end - begin);
}

inline bool ParseIntStrict(const std::string& text, int& out) {
    if (text.empty()) {
        return false;
    }
    std::size_t used = 0;
    long long parsed = 0;
    try {
        parsed = std::stoll(text, &used, 10);
    } catch (...) {
        return false;
    }
    if (used != text.size() || parsed < -2147483647LL || parsed > 2147483647LL) {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

inline bool ParseDoubleStrict(const std::string& text, double& out) {
    if (text.empty()) {
        return false;
    }
    std::size_t used = 0;
    double parsed = 0.0;
    try {
        parsed = std::stod(text, &used);
    } catch (...) {
        return false;
    }
    if (used != text.size() || !std::isfinite(parsed)) {
        return false;
    }
    out = parsed;
    return true;
}

inline std::string CsvEscape(const std::string& value) {
    bool needsQuotes = false;
    for (std::size_t i = 0; i < value.size(); ++i) {
        const char c = value[i];
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            needsQuotes = true;
            break;
        }
    }
    if (!needsQuotes) {
        return value;
    }
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '"') {
            out.push_back('"');
        }
        out.push_back(value[i]);
    }
    out.push_back('"');
    return out;
}

inline std::string FormatDurationMs(double ms) {
    double safe = ms;
    if (!std::isfinite(safe) || safe <= 0.0) {
        safe = 0.001;
    }
    if (safe < 0.001) {
        safe = 0.001;
    }
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << safe;
    return os.str();
}

inline std::string BuildCsvRow(const AbResult& row) {
    std::ostringstream os;
    os << CsvEscape(row.mode) << ',' << CsvEscape(row.model) << ',' << CsvEscape(row.task) << ','
       << CsvEscape(row.pattern) << ',' << row.channels << ',' << row.batch << ',' << row.exitCode << ','
       << FormatDurationMs(row.durationMs) << ',' << CsvEscape(row.status) << ',' << CsvEscape(row.log) << ','
       << row.framesIn << ',' << row.framesOut;
    return os.str();
}

// A results row may only be "passed" when the measurement contract is satisfied:
// exit code 0, a positive finite duration and positive frame counts.
inline bool PassedRowEligible(const AbResult& row) {
    return row.exitCode == 0 && row.status == "passed" && std::isfinite(row.durationMs) && row.durationMs > 0.0 &&
           row.framesIn > 0 && row.framesOut > 0;
}

// Burst schedule: busy for the first busyMs of every (busyMs + idleMs) cycle,
// starting at elapsed 0 with a busy window. The generator uses this so that a
// very short measure window still emits frames before the first idle period.
inline bool BurstBusyAt(double elapsedSeconds, double busyMs, double idleMs) {
    if (!std::isfinite(elapsedSeconds) || !std::isfinite(busyMs) || !std::isfinite(idleMs)) {
        return false;
    }
    const double safeBusy = busyMs > 0.0 ? busyMs : 0.0;
    const double safeIdle = idleMs > 0.0 ? idleMs : 0.0;
    const double cycle = safeBusy + safeIdle;
    if (cycle <= 0.0) {
        return safeBusy > 0.0;
    }
    double posMs = std::fmod(elapsedSeconds * 1000.0, cycle);
    if (posMs < 0.0) {
        posMs += cycle;
    }
    return posMs < safeBusy;
}

// Milliseconds until the next busy window starts; 0 when already busy.
inline double BurstMsUntilBusy(double elapsedSeconds, double busyMs, double idleMs) {
    const double safeBusy = busyMs > 0.0 ? busyMs : 0.0;
    const double safeIdle = idleMs > 0.0 ? idleMs : 0.0;
    const double cycle = safeBusy + safeIdle;
    if (cycle <= 0.0) {
        return 0.0;
    }
    double posMs = std::fmod(elapsedSeconds * 1000.0, cycle);
    if (posMs < 0.0) {
        posMs += cycle;
    }
    if (posMs < safeBusy) {
        return 0.0;
    }
    return cycle - posMs;
}

inline std::string JsonEscape(const std::string& value) {
    std::ostringstream os;
    for (std::size_t i = 0; i < value.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(value[i]);
        switch (c) {
            case '"':
                os << "\\\"";
                break;
            case '\\':
                os << "\\\\";
                break;
            case '\b':
                os << "\\b";
                break;
            case '\f':
                os << "\\f";
                break;
            case '\n':
                os << "\\n";
                break;
            case '\r':
                os << "\\r";
                break;
            case '\t':
                os << "\\t";
                break;
            default:
                if (c < 0x20) {
                    os << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec
                       << std::setfill(' ');
                } else {
                    os << static_cast<char>(c);
                }
                break;
        }
    }
    return os.str();
}

inline std::string JoinCsv(const std::vector<std::string>& fields) {
    std::string out;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += fields[i];
    }
    return out;
}

// Counts CSV fields with RFC-4180 quoting (used by tests to assert 12 columns).
inline std::size_t CountCsvColumns(const std::string& line) {
    std::size_t columns = 1;
    bool inQuotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') {
            if (inQuotes && i + 1 < line.size() && line[i + 1] == '"') {
                ++i;
            } else {
                inQuotes = !inQuotes;
            }
        } else if (c == ',' && !inQuotes) {
            ++columns;
        }
    }
    return columns;
}

// ---------------------------------------------------------------------------
// Small self-contained SHA-256 (FIPS 180-4), used to record artifact digests.
// ---------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() { Reset(); }

    void Reset() {
        m_state[0] = 0x6a09e667u;
        m_state[1] = 0xbb67ae85u;
        m_state[2] = 0x3c6ef372u;
        m_state[3] = 0xa54ff53au;
        m_state[4] = 0x510e527fu;
        m_state[5] = 0x9b05688cu;
        m_state[6] = 0x1f83d9abu;
        m_state[7] = 0x5be0cd19u;
        m_bitLength = 0;
        m_bufferLength = 0;
    }

    void Update(const unsigned char* data, std::size_t length) {
        for (std::size_t i = 0; i < length; ++i) {
            m_buffer[m_bufferLength++] = data[i];
            if (m_bufferLength == 64) {
                Transform(m_buffer);
                m_bitLength += 512;
                m_bufferLength = 0;
            }
        }
    }

    std::string HexFinal() {
        const std::uint64_t totalBits = m_bitLength + static_cast<std::uint64_t>(m_bufferLength) * 8u;
        m_buffer[m_bufferLength++] = 0x80u;
        if (m_bufferLength > 56) {
            while (m_bufferLength < 64) {
                m_buffer[m_bufferLength++] = 0;
            }
            Transform(m_buffer);
            m_bufferLength = 0;
        }
        while (m_bufferLength < 56) {
            m_buffer[m_bufferLength++] = 0;
        }
        for (int i = 7; i >= 0; --i) {
            m_buffer[m_bufferLength++] = static_cast<unsigned char>((totalBits >> (i * 8)) & 0xffu);
        }
        Transform(m_buffer);

        std::ostringstream os;
        os << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) {
            os << std::setw(8) << m_state[i];
        }
        return os.str();
    }

private:
    static std::uint32_t Rotr(std::uint32_t value, std::uint32_t count) {
        return (value >> count) | (value << (32 - count));
    }

    void Transform(const unsigned char block[64]) {
        static const std::uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) | static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = m_state[0];
        std::uint32_t b = m_state[1];
        std::uint32_t c = m_state[2];
        std::uint32_t d = m_state[3];
        std::uint32_t e = m_state[4];
        std::uint32_t f = m_state[5];
        std::uint32_t g = m_state[6];
        std::uint32_t h = m_state[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const std::uint32_t s0 = Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        m_state[0] += a;
        m_state[1] += b;
        m_state[2] += c;
        m_state[3] += d;
        m_state[4] += e;
        m_state[5] += f;
        m_state[6] += g;
        m_state[7] += h;
    }

    std::uint32_t m_state[8];
    std::uint64_t m_bitLength;
    unsigned char m_buffer[64];
    std::size_t m_bufferLength;
};

inline std::string Sha256Hex(const std::string& bytes) {
    Sha256 hasher;
    hasher.Update(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
    return hasher.HexFinal();
}

inline bool Sha256FileHex(const std::string& path, std::string& outHex, std::string& outError) {
    std::ifstream file(path.c_str(), std::ios::binary);
    if (!file) {
        outError = "cannot open file for SHA-256: " + path;
        return false;
    }
    Sha256 hasher;
    std::vector<char> chunk(64 * 1024);
    while (file) {
        file.read(&chunk[0], static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = file.gcount();
        if (got > 0) {
            hasher.Update(reinterpret_cast<const unsigned char*>(&chunk[0]), static_cast<std::size_t>(got));
        }
    }
    if (!file.eof()) {
        outError = "read error while hashing: " + path;
        return false;
    }
    outHex = hasher.HexFinal();
    return true;
}

inline std::string GetEnvOrEmpty(const char* name) {
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

inline bool ApplyAbEnv(const AbEnv& env, AbOptions& options, std::string& error) {
    const char* stringKeys[] = {
        "NF_AB_MODE", "NF_AB_MODEL", "NF_AB_TASK", "NF_AB_ENGINE", "NF_AB_ONNX", "NF_AB_PATTERN", "NF_AB_FORMAT"};
    std::string* stringFields[] = {&options.mode,
                                   &options.model,
                                   &options.task,
                                   &options.engine,
                                   &options.onnx,
                                   &options.pattern,
                                   &options.format};
    for (std::size_t i = 0; i < sizeof(stringKeys) / sizeof(stringKeys[0]); ++i) {
        const std::string value = env.get(stringKeys[i]);
        if (!value.empty()) {
            *stringFields[i] = value;
        }
    }
    const std::string outDir = env.get("NF_AB_OUT_DIR");
    if (!outDir.empty()) {
        options.outDir = outDir;
    }
    int parsedInt = 0;
    const std::string channels = env.get("NF_AB_CHANNELS");
    if (!channels.empty()) {
        if (!ParseIntStrict(channels, parsedInt)) {
            error = "invalid NF_AB_CHANNELS: '" + channels + "'";
            return false;
        }
        options.channels = parsedInt;
    }
    const std::string batch = env.get("NF_AB_BATCH");
    if (!batch.empty()) {
        if (!ParseIntStrict(batch, parsedInt)) {
            error = "invalid NF_AB_BATCH: '" + batch + "'";
            return false;
        }
        options.batch = parsedInt;
    }
    const std::string threads = env.get("NF_AB_THREADS");
    if (!threads.empty()) {
        if (!ParseIntStrict(threads, parsedInt)) {
            error = "invalid NF_AB_THREADS: '" + threads + "'";
            return false;
        }
        options.threads = parsedInt;
    }
    const char* doubleKeys[] = {"NF_AB_WARMUP_SEC", "NF_AB_MEASURE_SEC", "NF_AB_BURST_BUSY_MS", "NF_AB_BURST_IDLE_MS"};
    double* doubleFields[] = {&options.warmupSec, &options.measureSec, &options.burstBusyMs, &options.burstIdleMs};
    for (std::size_t i = 0; i < sizeof(doubleKeys) / sizeof(doubleKeys[0]); ++i) {
        const std::string value = env.get(doubleKeys[i]);
        if (value.empty()) {
            continue;
        }
        double parsed = 0.0;
        if (!ParseDoubleStrict(value, parsed)) {
            error = std::string("invalid ") + doubleKeys[i] + ": '" + value + "'";
            return false;
        }
        *doubleFields[i] = parsed;
    }
    return true;
}

inline bool AssignAbOption(const std::string& key, const std::string& value, AbOptions& options, std::string& error) {
    if (key == "mode") {
        options.mode = value;
    } else if (key == "model") {
        options.model = value;
    } else if (key == "task") {
        options.task = value;
    } else if (key == "engine") {
        options.engine = value;
    } else if (key == "onnx") {
        options.onnx = value;
    } else if (key == "pattern") {
        options.pattern = value;
    } else if (key == "out-dir") {
        options.outDir = value;
    } else if (key == "format") {
        options.format = value;
    } else if (key == "channels" || key == "batch" || key == "threads") {
        int parsed = 0;
        if (!ParseIntStrict(value, parsed)) {
            error = "invalid --" + key + " value: '" + value + "'";
            return false;
        }
        if (key == "channels") {
            options.channels = parsed;
        } else if (key == "threads") {
            options.threads = parsed;
        } else {
            options.batch = parsed;
        }
    } else if (key == "warmup-sec" || key == "measure-sec" || key == "burst-busy-ms" || key == "burst-idle-ms") {
        double parsed = 0.0;
        if (!ParseDoubleStrict(value, parsed)) {
            error = "invalid --" + key + " value: '" + value + "'";
            return false;
        }
        if (key == "warmup-sec") {
            options.warmupSec = parsed;
        } else if (key == "measure-sec") {
            options.measureSec = parsed;
        } else if (key == "burst-busy-ms") {
            options.burstBusyMs = parsed;
        } else {
            options.burstIdleMs = parsed;
        }
    } else {
        error = "unknown option --" + key;
        return false;
    }
    return true;
}

inline bool ParseAbOptions(int argc, char** argv, const AbEnv& env, AbOptions& options, std::string& error) {
    options = AbOptions();
    options.outDir = ".";
    if (!ApplyAbEnv(env, options, error)) {
        return false;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i] ? std::string(argv[i]) : std::string();
        if (arg == "--help" || arg == "-h") {
            options.help = true;
            continue;
        }
        if (arg.size() < 3 || arg.compare(0, 2, "--") != 0) {
            error = "unexpected argument: '" + arg + "' (options are --key value or --key=value)";
            return false;
        }
        const std::size_t eq = arg.find('=');
        std::string key;
        std::string value;
        if (eq != std::string::npos) {
            key = arg.substr(2, eq - 2);
            value = arg.substr(eq + 1);
        } else {
            key = arg.substr(2);
            if (i + 1 >= argc) {
                error = "option --" + key + " requires a value";
                return false;
            }
            value = argv[++i] ? std::string(argv[i]) : std::string();
        }
        if (!AssignAbOption(key, value, options, error)) {
            return false;
        }
    }
    if (options.help) {
        return true;
    }
    if (options.mode.empty()) {
        options.mode = "single";
    }
    if (options.mode != "single") {
        error = "invalid --mode '" + options.mode + "' (expected single; env NF_AB_MODE)";
        return false;
    }
    if (options.model.empty()) {
        error = "missing --model (asset/matrix name; env NF_AB_MODEL)";
        return false;
    }
    if (options.task.empty()) {
        error = "missing --task (only detection is implemented; env NF_AB_TASK)";
        return false;
    }
    if (options.task != "detection") {
        error = "unsupported --task '" + options.task + "' (only detection is implemented)";
        return false;
    }
    if (options.engine.empty()) {
        error = "missing --engine (TensorRT engine path; env NF_AB_ENGINE)";
        return false;
    }
    if (options.pattern != "steady" && options.pattern != "burst") {
        error = "missing or invalid --pattern (expected steady|burst; env NF_AB_PATTERN)";
        return false;
    }
    if (options.channels < 1 || options.channels > 64) {
        error = "--channels must be in [1, 64]";
        return false;
    }
    if (options.batch < 1 || options.batch > 32) {
        error = "--batch must be in [1, 32]";
        return false;
    }
    if (options.threads < 0 || options.threads > 64) {
        error = "--threads must be in [0, 64] (0 = one thread per module)";
        return false;
    }
    if (!(options.warmupSec > 0.0) || !(options.measureSec > 0.0)) {
        error = "--warmup-sec and --measure-sec must be finite and > 0";
        return false;
    }
    if (options.pattern == "burst" && (!(options.burstBusyMs > 0.0) || options.burstIdleMs < 0.0)) {
        error = "--burst-busy-ms must be > 0 and --burst-idle-ms must be >= 0";
        return false;
    }
    if (options.format != "auto" && options.format != "xyxy6" && options.format != "yolov8") {
        error = "--format must be auto, xyxy6 or yolov8";
        return false;
    }
    if (options.outDir.empty()) {
        options.outDir = ".";
    }
    return true;
}

inline std::string AbUsage() {
    return "NexusFlow-GPU pipeline benchmark driver (single-stack GpuInferModule)\n"
           "\n"
           "Usage:\n"
           "  nexusflow_gpu_pipeline_benchmark [--mode single] --model <asset> --task detection \\\n"
           "      --engine <model.engine> [--onnx <model.onnx>] --channels <1..64> --batch <1..32> \\\n"
           "      --pattern steady|burst [--warmup-sec N] [--measure-sec N] [--out-dir DIR] \\\n"
           "      [--format auto|xyxy6|yolov8] [--burst-busy-ms N] [--burst-idle-ms N] \\\n"
           "      [--threads N]  (0 = one thread per module; >0 = shared pipeline worker threads)\n"
           "\n"
           "Environment fallbacks: NF_AB_MODE, NF_AB_MODEL, NF_AB_TASK, NF_AB_ENGINE, NF_AB_ONNX,\n"
           "  NF_AB_CHANNELS, NF_AB_BATCH, NF_AB_PATTERN, NF_AB_FORMAT, NF_AB_WARMUP_SEC,\n"
           "  NF_AB_MEASURE_SEC, NF_AB_BURST_BUSY_MS, NF_AB_BURST_IDLE_MS, NF_AB_THREADS, NF_AB_OUT_DIR.\n"
           "\n"
           "Outputs in --out-dir: results.csv (header + one data row), pipeline_benchmark.log\n"
           "  (raw log), pipeline_benchmark.json (machine-readable metrics) and metrics.json\n"
           "  (frames/drops/GPU errors summary).\n"
           "Defaults: mode single, warmup 1.0 s, measure 3.0 s, burst busy 100 ms / idle 100 ms, format auto.\n";
}

}  // namespace pipelinebench
}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_TOOLS_BENCHMARKS_PIPELINE_BENCHMARK_SUPPORT_HPP

#include "app/AppRunner.hpp"
#include <nexusflow_gpu/GpuExtension.hpp>

#include <nexusflow/ErrorCode.hpp>
#include <nexusflow/Logging.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/Stats.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <exception>
#include <fstream>
#include <sstream>
#include <thread>

namespace nexusflow {
namespace gpu {

namespace {

volatile std::sig_atomic_t g_appSignalStop = 0;

void AppSignalHandler(int /*sig*/) {
    g_appSignalStop = 1;
}

class ScopedSignalHandlers {
public:
    ScopedSignalHandlers() {
        g_appSignalStop = 0;
        m_prevInt = std::signal(SIGINT, AppSignalHandler);
        m_prevTerm = std::signal(SIGTERM, AppSignalHandler);
    }

    ~ScopedSignalHandlers() {
        if (m_prevInt != SIG_ERR) {
            std::signal(SIGINT, m_prevInt);
        }
        if (m_prevTerm != SIG_ERR) {
            std::signal(SIGTERM, m_prevTerm);
        }
        g_appSignalStop = 0;
    }

    ScopedSignalHandlers(const ScopedSignalHandlers&) = delete;
    ScopedSignalHandlers& operator=(const ScopedSignalHandlers&) = delete;

private:
    typedef void (*SignalHandlerFunc)(int);
    SignalHandlerFunc m_prevInt = SIG_ERR;
    SignalHandlerFunc m_prevTerm = SIG_ERR;
};

class ScopedLogLevel {
public:
    explicit ScopedLogLevel(nexusflow::log::Level nextLevel) : m_prev(nexusflow::log::GetLogLevel()) {
        nexusflow::log::SetLogLevel(nextLevel);
    }

    ~ScopedLogLevel() { nexusflow::log::SetLogLevel(m_prev); }

    ScopedLogLevel(const ScopedLogLevel&) = delete;
    ScopedLogLevel& operator=(const ScopedLogLevel&) = delete;

private:
    nexusflow::log::Level m_prev;
};

void SetError(std::string* errorOut, const std::string& message) {
    if (errorOut != nullptr) {
        *errorOut = message;
    }
}

std::string FormatErrorCode(ErrorCode code) {
    std::ostringstream oss;
    oss << static_cast<int>(code);
    return oss.str();
}

}  // namespace

int RunGpuApp(const AppCliOptions& options, std::string* errorOut, const std::atomic<bool>* externalStopFlag) {
    if (errorOut != nullptr) {
        errorOut->clear();
    }

    if (options.configPath.empty()) {
        SetError(errorOut, "config path must not be empty");
        return 2;
    }

    nexusflow::log::Level logLevel = nexusflow::log::Level::INFO;
    if (!ParseAppLogLevel(options.logLevel, &logLevel)) {
        SetError(errorOut, "invalid log level: " + options.logLevel);
        return 2;
    }

    if (!std::isfinite(options.durationSec) || options.durationSec < 0.0) {
        SetError(errorOut, "durationSec must be finite and >= 0");
        return 2;
    }

    try {
        RegisterBuiltinGpuModules();
        ScopedLogLevel logLevelGuard(logLevel);

        {
            std::ifstream configFile(options.configPath.c_str());
            if (!configFile.is_open() || !configFile.good()) {
                SetError(errorOut, "failed to open pipeline config file: " + options.configPath);
                return 1;
            }
        }

        ErrorCode createCode = ErrorCode::SUCCESS;
        std::unique_ptr<Pipeline> pipeline = Pipeline::CreateFromYaml(options.configPath, &createCode);
        if (!pipeline) {
            SetError(errorOut,
                     "failed to create pipeline from '" + options.configPath +
                         "' (code=" + FormatErrorCode(createCode) + ")");
            return 1;
        }

        const ErrorCode initCode = pipeline->Init();
        if (initCode != ErrorCode::SUCCESS) {
            SetError(errorOut,
                     "failed to initialize pipeline from '" + options.configPath +
                         "' (code=" + FormatErrorCode(initCode) + ")");
            return 1;
        }

        const ErrorCode startCode = pipeline->Start();
        if (startCode != ErrorCode::SUCCESS) {
            pipeline->DeInit();
            SetError(
                errorOut,
                "failed to start pipeline from '" + options.configPath + "' (code=" + FormatErrorCode(startCode) + ")");
            return 1;
        }

        {
            ScopedSignalHandlers signalGuard;
            const auto pollSlice = std::chrono::milliseconds(20);
            const auto isStopRequested = [externalStopFlag]() {
                if (g_appSignalStop != 0) {
                    return true;
                }
                if (externalStopFlag != nullptr && externalStopFlag->load(std::memory_order_acquire)) {
                    return true;
                }
                return false;
            };

            if (options.durationSec > 0.0) {
                const auto runStart = std::chrono::steady_clock::now();
                while (!isStopRequested()) {
                    const double elapsedSec =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - runStart).count();
                    if (elapsedSec >= options.durationSec) {
                        break;
                    }
                    const double remainingSec = options.durationSec - elapsedSec;
                    const double sleepSec = std::max(0.0, std::min(remainingSec, 0.02));
                    const auto sleepFor =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(sleepSec));
                    if (sleepFor.count() > 0) {
                        std::this_thread::sleep_for(sleepFor);
                    }
                }
            } else {
                while (!isStopRequested()) {
                    std::this_thread::sleep_for(pollSlice);
                }
            }
        }

        const ErrorCode stopCode = pipeline->Stop();
        const PipelineSnapshot snapshot = pipeline->GetSnapshot();
        const ErrorCode deInitCode = pipeline->DeInit();

        if (stopCode != ErrorCode::SUCCESS) {
            SetError(errorOut, "failed to stop pipeline cleanly (code=" + FormatErrorCode(stopCode) + ")");
            return 1;
        }
        if (deInitCode != ErrorCode::SUCCESS) {
            SetError(errorOut, "failed to de-initialize pipeline cleanly (code=" + FormatErrorCode(deInitCode) + ")");
            return 1;
        }
        if (snapshot.code != ErrorCode::SUCCESS) {
            std::string message = "pipeline reported runtime error (code=" + FormatErrorCode(snapshot.code) + ")";
            if (!snapshot.msg.empty()) {
                message += ": " + snapshot.msg;
            }
            SetError(errorOut, message);
            return 1;
        }

        return 0;
    } catch (const std::exception& ex) {
        SetError(errorOut, std::string("unhandled exception: ") + ex.what());
        return 1;
    } catch (...) {
        SetError(errorOut, "unhandled unknown exception");
        return 1;
    }
}

}  // namespace gpu
}  // namespace nexusflow

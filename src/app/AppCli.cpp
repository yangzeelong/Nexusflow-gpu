#include "app/AppCli.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

std::string ToLowerAscii(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(input[i]);
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

bool ParseNonNegativeFiniteDouble(const std::string& text, double& outValue) {
    if (text.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (std::isspace(static_cast<unsigned char>(text[i]))) {
            return false;
        }
    }
    errno = 0;
    char* endPtr = nullptr;
    const double parsed = std::strtod(text.c_str(), &endPtr);
    if (errno == ERANGE || endPtr == text.c_str() || *endPtr != '\0') {
        return false;
    }
    if (!std::isfinite(parsed) || parsed < 0.0) {
        return false;
    }
    outValue = parsed;
    return true;
}

void SetError(std::string* errorOut, const std::string& message) {
    if (errorOut != nullptr) {
        *errorOut = message;
    }
}

bool ExtractFlagValue(int argc,
                      const char* const* argv,
                      int& index,
                      const std::string& arg,
                      const std::string& flagName,
                      std::string& valueOut,
                      std::string* errorOut) {
    if (arg == flagName) {
        if (index + 1 >= argc || argv[index + 1] == nullptr) {
            SetError(errorOut, "missing value for option: " + flagName);
            return false;
        }
        valueOut = argv[++index];
        return true;
    }
    const std::string prefix = flagName + "=";
    if (arg.compare(0, prefix.size(), prefix) == 0) {
        valueOut = arg.substr(prefix.size());
        return true;
    }
    return false;
}

}  // namespace

bool ParseAppLogLevel(const std::string& text, nexusflow::log::Level* outLevel, std::string* canonicalOut) {
    const std::string lower = ToLowerAscii(text);
    nexusflow::log::Level level = nexusflow::log::Level::INFO;
    if (lower == "trace") {
        level = nexusflow::log::Level::TRACE;
    } else if (lower == "debug") {
        level = nexusflow::log::Level::DEBUG;
    } else if (lower == "info") {
        level = nexusflow::log::Level::INFO;
    } else if (lower == "warn") {
        level = nexusflow::log::Level::WARN;
    } else if (lower == "error") {
        level = nexusflow::log::Level::ERR;
    } else if (lower == "critical") {
        level = nexusflow::log::Level::CRITICAL;
    } else if (lower == "off") {
        level = nexusflow::log::Level::OFF;
    } else {
        return false;
    }

    if (outLevel != nullptr) {
        *outLevel = level;
    }
    if (canonicalOut != nullptr) {
        *canonicalOut = lower;
    }
    return true;
}

bool ParseAppCli(int argc, const char* const* argv, AppCliOptions& outOptions, std::string* errorOut) {
    outOptions = AppCliOptions();
    if (errorOut != nullptr) {
        errorOut->clear();
    }

    if (argc < 0 || (argc > 0 && argv == nullptr)) {
        SetError(errorOut, "invalid command-line arguments");
        return false;
    }

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            SetError(errorOut, "null command-line argument");
            return false;
        }
        const std::string arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            outOptions.help = true;
            continue;
        }

        std::string value;
        if (arg == "--config" || arg.compare(0, 9, "--config=") == 0) {
            if (!ExtractFlagValue(argc, argv, i, arg, "--config", value, errorOut)) {
                return false;
            }
            if (value.empty()) {
                SetError(errorOut, "option --config must not be empty");
                return false;
            }
            outOptions.configPath = value;
            continue;
        }

        if (arg == "--log-level" || arg.compare(0, 12, "--log-level=") == 0) {
            if (!ExtractFlagValue(argc, argv, i, arg, "--log-level", value, errorOut)) {
                return false;
            }
            std::string canonical;
            if (!ParseAppLogLevel(value, nullptr, &canonical)) {
                SetError(errorOut,
                         "invalid --log-level '" + value +
                             "' (expected one of: trace, debug, info, warn, error, critical, off)");
                return false;
            }
            outOptions.logLevel = canonical;
            continue;
        }

        if (arg == "--duration-sec" || arg.compare(0, 15, "--duration-sec=") == 0) {
            if (!ExtractFlagValue(argc, argv, i, arg, "--duration-sec", value, errorOut)) {
                return false;
            }
            double seconds = 0.0;
            if (!ParseNonNegativeFiniteDouble(value, seconds)) {
                SetError(errorOut, "invalid --duration-sec '" + value + "' (expected a finite number >= 0)");
                return false;
            }
            outOptions.durationSec = seconds;
            continue;
        }

        SetError(errorOut, "unknown option or unexpected argument: " + arg);
        return false;
    }

    if (outOptions.help) {
        return true;
    }

    if (outOptions.configPath.empty()) {
        SetError(errorOut, "missing required option: --config <path>");
        return false;
    }

    return true;
}

bool ParseAppCli(int argc, char** argv, AppCliOptions& outOptions, std::string* errorOut) {
    if (argc < 0 || (argc > 0 && argv == nullptr)) {
        SetError(errorOut, "invalid command-line arguments");
        return false;
    }
    std::vector<const char*> constArgv(static_cast<std::size_t>(argc), nullptr);
    for (int i = 0; i < argc; ++i) {
        constArgv[static_cast<std::size_t>(i)] = argv[i];
    }
    return ParseAppCli(argc, constArgv.empty() ? nullptr : constArgv.data(), outOptions, errorOut);
}

std::string FormatAppUsage(const char* argv0) {
    const char* program = (argv0 != nullptr && *argv0 != '\0') ? argv0 : "nexusflow_gpu_app";
    std::ostringstream oss;
    oss << "Usage: " << program << " --config <path> [options]\n"
        << "\n"
        << "Options:\n"
        << "  --config <path>         Path to pipeline YAML configuration file (required)\n"
        << "  --log-level <level>     Log verbosity: trace|debug|info|warn|error|critical|off (default: info)\n"
        << "  --duration-sec <sec>    Run duration in seconds; 0 runs until SIGINT/SIGTERM (default: 0)\n"
        << "  -h, --help              Show this help message and exit\n";
    return oss.str();
}

}  // namespace gpu
}  // namespace nexusflow

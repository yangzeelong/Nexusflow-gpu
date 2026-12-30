#include "app/AppCli.hpp"

#include <cctype>
#include <cmath>
#include <string>
#include <vector>

#include <bbcore/cli/CommandParser.hpp>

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

void SetError(std::string* errorOut, const std::string& message) {
    if (errorOut != nullptr) {
        *errorOut = message;
    }
}

bbcore::CommandParser BuildAppCliParser(const char* argv0) {
    const char* program = (argv0 != nullptr && *argv0 != '\0') ? argv0 : "nexusflow_gpu_app";
    bbcore::CommandParser parser(program, "Nexusflow-gpu declarative YAML pipeline runtime");
    parser.addArgument<std::string>("--config").help("Path to pipeline YAML configuration file (required)");
    parser.addArgument<std::string>("--log-level")
        .defaultValue("info")
        .help("Log verbosity: trace|debug|info|warn|error|critical|off");
    parser.addArgument<double>("--duration-sec")
        .defaultValue(0.0)
        .help("Run duration in seconds; 0 runs until SIGINT/SIGTERM");
    return parser;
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

    std::vector<std::string> args;
    if (argc > 1) {
        args.reserve(static_cast<std::size_t>(argc - 1));
    }
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            SetError(errorOut, "null command-line argument");
            return false;
        }
        std::string token(argv[i]);
        if (token == "-h") {
            token = "--help";
        }
        args.push_back(std::move(token));
    }

    const char* argv0 = (argc > 0 && argv != nullptr) ? argv[0] : nullptr;
    bbcore::CommandParser parser = BuildAppCliParser(argv0);
    bbcore::Result<bbcore::CommandArgs, std::string> parsedRes = parser.parseArgs(args);
    if (parsedRes.isErr()) {
        SetError(errorOut, parsedRes.error());
        return false;
    }

    const bbcore::CommandArgs& parsed = parsedRes.value();
    if (parsed.helpRequested()) {
        outOptions.help = true;
        return true;
    }

    if (!parsed.isSet("config")) {
        SetError(errorOut, "missing required option: --config <path>");
        return false;
    }
    const std::string configPath = parsed.get<std::string>("config");
    if (configPath.empty()) {
        SetError(errorOut, "option --config must not be empty");
        return false;
    }

    const std::string rawLogLevel = parsed.get<std::string>("log-level");
    std::string canonicalLevel;
    if (!ParseAppLogLevel(rawLogLevel, nullptr, &canonicalLevel)) {
        SetError(errorOut,
                 "invalid --log-level '" + rawLogLevel +
                     "' (expected one of: trace, debug, info, warn, error, critical, off)");
        return false;
    }

    const double durationSec = parsed.get<double>("duration-sec");
    if (!std::isfinite(durationSec) || durationSec < 0.0) {
        SetError(errorOut, "invalid --duration-sec (expected a finite number >= 0)");
        return false;
    }

    outOptions.configPath = configPath;
    outOptions.logLevel = canonicalLevel;
    outOptions.durationSec = durationSec;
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
    return BuildAppCliParser(argv0).help();
}

}  // namespace gpu
}  // namespace nexusflow

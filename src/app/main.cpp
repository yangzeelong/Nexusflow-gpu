#include "app/AppCli.hpp"
#include "app/AppRunner.hpp"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    nexusflow::gpu::AppCliOptions options;
    std::string error;
    if (!nexusflow::gpu::ParseAppCli(argc, argv, options, &error)) {
        const std::string usage = nexusflow::gpu::FormatAppUsage(argc > 0 ? argv[0] : nullptr);
        std::fprintf(stderr, "error: %s\n\n%s", error.c_str(), usage.c_str());
        return 2;
    }

    if (options.help) {
        const std::string usage = nexusflow::gpu::FormatAppUsage(argc > 0 ? argv[0] : nullptr);
        std::fputs(usage.c_str(), stdout);
        return 0;
    }

    const int exitCode = nexusflow::gpu::RunGpuApp(options, &error);
    if (exitCode != 0 && !error.empty()) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
    }
    return exitCode;
}

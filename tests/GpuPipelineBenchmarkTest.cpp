// Unit tests for the helpers shared by the pipeline benchmark driver.
// These tests do not require a GPU or a TensorRT engine; the real GPU paths are
// exercised by the driver executable (see tools/benchmarks/README.md).

#include "pipeline_benchmark_support.hpp"

#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace pb = nexusflow::gpu::pipelinebench;

namespace {

bool ParseArgs(std::vector<std::string>& storage, const pb::AbEnv& env, pb::AbOptions& options, std::string& error) {
    std::vector<char*> argv;
    argv.reserve(storage.size() + 1);
    for (std::size_t i = 0; i < storage.size(); ++i) {
        argv.push_back(&storage[i][0]);
    }
    argv.push_back(nullptr);
    return pb::ParseAbOptions(static_cast<int>(storage.size()), &argv[0], env, options, error);
}

pb::AbResult MakePassedRow() {
    pb::AbResult row;
    row.mode = "single";
    row.model = "yolov8n";
    row.task = "detection";
    row.pattern = "steady";
    row.channels = 16;
    row.batch = 8;
    row.exitCode = 0;
    row.durationMs = 1234.5678;
    row.status = "passed";
    row.log = "pipeline_benchmark.log";
    row.framesIn = 100;
    row.framesOut = 100;
    return row;
}

pb::AbEnv FullEnv() {
    pb::AbEnv env;
    env.set("NF_AB_MODE", "single");
    env.set("NF_AB_MODEL", "env-model");
    env.set("NF_AB_TASK", "detection");
    env.set("NF_AB_ENGINE", "env.engine");
    env.set("NF_AB_CHANNELS", "16");
    env.set("NF_AB_BATCH", "4");
    env.set("NF_AB_PATTERN", "burst");
    env.set("NF_AB_WARMUP_SEC", "0.5");
    env.set("NF_AB_MEASURE_SEC", "2.5");
    return env;
}

}  // namespace

TEST(GpuPipelineBenchmarkTest, CsvHeaderHasTwelveColumns) {
    const std::string header(pb::kCsvHeader);
    EXPECT_EQ(12u, pb::kCsvColumnCount);
    EXPECT_EQ(12u, pb::CountCsvColumns(header));
    EXPECT_EQ(std::string("mode,model,task,pattern,channels,batch,exit_code,duration_ms,status,log,"
                          "frames_in,frames_out"),
              header);
}

TEST(GpuPipelineBenchmarkTest, CsvRowHasTwelveColumnsInOrder) {
    const pb::AbResult row = MakePassedRow();
    const std::string line = pb::BuildCsvRow(row);
    EXPECT_EQ(12u, pb::CountCsvColumns(line));
    EXPECT_EQ(std::string("single,yolov8n,detection,steady,16,8,0,1234.568,passed,"
                          "pipeline_benchmark.log,100,100"),
              line);
}

TEST(GpuPipelineBenchmarkTest, CsvEscapesCommasQuotesAndNewlines) {
    pb::AbResult row = MakePassedRow();
    row.model = "yolo,\"v8\"\nnext";
    row.log = "raw dir/pipeline_benchmark.log";
    const std::string line = pb::BuildCsvRow(row);
    EXPECT_EQ(12u, pb::CountCsvColumns(line));
    EXPECT_NE(std::string::npos, line.find("\"yolo,\"\"v8\"\"\nnext\""));
    EXPECT_NE(std::string::npos, line.find(",raw dir/pipeline_benchmark.log,"));
    EXPECT_EQ(std::string("\"a,b\""), pb::CsvEscape("a,b"));
    EXPECT_EQ(std::string("\"a\"\"b\""), pb::CsvEscape("a\"b"));
}

TEST(GpuPipelineBenchmarkTest, Sha256KnownVectors) {
    EXPECT_EQ(std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), pb::Sha256Hex("abc"));
    EXPECT_EQ(std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"), pb::Sha256Hex(""));
    EXPECT_EQ(std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
              pb::Sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"));
}

TEST(GpuPipelineBenchmarkTest, PassedRowRequiresCompleteContract) {
    pb::AbResult row = MakePassedRow();
    EXPECT_TRUE(pb::PassedRowEligible(row));

    pb::AbResult bad = row;
    bad.exitCode = 5;
    EXPECT_FALSE(pb::PassedRowEligible(bad));

    bad = row;
    bad.status = "failed";
    EXPECT_FALSE(pb::PassedRowEligible(bad));

    bad = row;
    bad.durationMs = 0.0;
    EXPECT_FALSE(pb::PassedRowEligible(bad));

    bad = row;
    bad.durationMs = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(pb::PassedRowEligible(bad));

    bad = row;
    bad.durationMs = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(pb::PassedRowEligible(bad));

    bad = row;
    bad.framesIn = 0;
    EXPECT_FALSE(pb::PassedRowEligible(bad));

    bad = row;
    bad.framesOut = 0;
    EXPECT_FALSE(pb::PassedRowEligible(bad));
}

TEST(GpuPipelineBenchmarkTest, DurationIsAlwaysPositiveAndFinite) {
    EXPECT_EQ(std::string("0.001"), pb::FormatDurationMs(0.0));
    EXPECT_EQ(std::string("0.001"), pb::FormatDurationMs(-5.0));
    EXPECT_EQ(std::string("0.001"), pb::FormatDurationMs(std::numeric_limits<double>::quiet_NaN()));
    EXPECT_EQ(std::string("0.001"), pb::FormatDurationMs(std::numeric_limits<double>::infinity()));
    EXPECT_EQ(std::string("0.001"), pb::FormatDurationMs(1e-9));
    EXPECT_EQ(std::string("12.500"), pb::FormatDurationMs(12.5));
    EXPECT_EQ(std::string("1234.568"), pb::FormatDurationMs(1234.5678));
}

TEST(GpuPipelineBenchmarkTest, BurstScheduleStartsBusyAndAlternates) {
    EXPECT_TRUE(pb::BurstBusyAt(0.0, 100.0, 100.0));
    EXPECT_TRUE(pb::BurstBusyAt(0.050, 100.0, 100.0));
    EXPECT_TRUE(pb::BurstBusyAt(0.0999, 100.0, 100.0));
    EXPECT_FALSE(pb::BurstBusyAt(0.100, 100.0, 100.0));
    EXPECT_FALSE(pb::BurstBusyAt(0.1999, 100.0, 100.0));
    EXPECT_TRUE(pb::BurstBusyAt(0.200, 100.0, 100.0));
    EXPECT_TRUE(pb::BurstBusyAt(0.2999, 100.0, 100.0));
    EXPECT_FALSE(pb::BurstBusyAt(0.350, 100.0, 100.0));

    EXPECT_DOUBLE_EQ(0.0, pb::BurstMsUntilBusy(0.0, 100.0, 100.0));
    EXPECT_DOUBLE_EQ(0.0, pb::BurstMsUntilBusy(0.050, 100.0, 100.0));
    EXPECT_NEAR(100.0, pb::BurstMsUntilBusy(0.100, 100.0, 100.0), 1e-6);
    EXPECT_NEAR(1.0, pb::BurstMsUntilBusy(0.199, 100.0, 100.0), 1e-6);
    EXPECT_NEAR(50.0, pb::BurstMsUntilBusy(0.350, 100.0, 100.0), 1e-6);

    // Zero idle time degenerates to always busy.
    EXPECT_TRUE(pb::BurstBusyAt(0.0, 10.0, 0.0));
    EXPECT_TRUE(pb::BurstBusyAt(5.0, 10.0, 0.0));
    EXPECT_DOUBLE_EQ(0.0, pb::BurstMsUntilBusy(5.0, 10.0, 0.0));

    // Invalid inputs never report busy.
    EXPECT_FALSE(pb::BurstBusyAt(std::numeric_limits<double>::quiet_NaN(), 100.0, 100.0));
    EXPECT_FALSE(pb::BurstBusyAt(0.0, std::numeric_limits<double>::infinity(), 100.0));
}

TEST(GpuPipelineBenchmarkTest, CliOverridesEnvironment) {
    pb::AbEnv env = FullEnv();
    env.set("NF_AB_OUT_DIR", "env-out");
    std::vector<std::string> args = {
        "prog",    "--mode", "single",     "--model", "cli-model",    "--engine", "cli.engine",        "--channels=1",
        "--batch", "32",     "--pattern",  "steady",  "--warmup-sec", "0.25",     "--measure-sec=1.5", "--out-dir",
        "out dir", "--onnx", "model.onnx", "--task",  "detection",
    };
    pb::AbOptions options;
    std::string error;
    ASSERT_TRUE(ParseArgs(args, env, options, error)) << error;
    EXPECT_EQ("single", options.mode);
    EXPECT_EQ("cli-model", options.model);
    EXPECT_EQ("cli.engine", options.engine);
    EXPECT_EQ("model.onnx", options.onnx);
    EXPECT_EQ("detection", options.task);
    EXPECT_EQ(1, options.channels);
    EXPECT_EQ(32, options.batch);
    EXPECT_EQ("steady", options.pattern);
    EXPECT_DOUBLE_EQ(0.25, options.warmupSec);
    EXPECT_DOUBLE_EQ(1.5, options.measureSec);
    EXPECT_EQ("out dir", options.outDir);
    EXPECT_EQ("auto", options.format);
    EXPECT_FALSE(options.help);
}

TEST(GpuPipelineBenchmarkTest, EnvironmentFallbackAndOutDirPrecedence) {
    pb::AbEnv env = FullEnv();
    env.set("NF_AB_OUT_DIR", "ab-out");
    std::vector<std::string> args(1, "prog");
    pb::AbOptions options;
    std::string error;
    ASSERT_TRUE(ParseArgs(args, env, options, error)) << error;
    EXPECT_EQ("single", options.mode);
    EXPECT_EQ("env-model", options.model);
    EXPECT_EQ("detection", options.task);
    EXPECT_EQ("env.engine", options.engine);
    EXPECT_EQ(16, options.channels);
    EXPECT_EQ(4, options.batch);
    EXPECT_EQ("burst", options.pattern);
    EXPECT_DOUBLE_EQ(0.5, options.warmupSec);
    EXPECT_DOUBLE_EQ(2.5, options.measureSec);
    EXPECT_EQ("ab-out", options.outDir);
    EXPECT_EQ("auto", options.format);

    // Explicit --out-dir wins over NF_AB_OUT_DIR.
    std::vector<std::string> args2 = {"prog", "--out-dir", "explicit"};
    ASSERT_TRUE(ParseArgs(args2, env, options, error)) << error;
    EXPECT_EQ("explicit", options.outDir);
}

TEST(GpuPipelineBenchmarkTest, ThreadsEnvironmentFallbackAndCliOverride) {
    pb::AbEnv env = FullEnv();
    env.set("NF_AB_THREADS", "6");
    std::vector<std::string> args(1, "prog");
    pb::AbOptions options;
    std::string error;
    ASSERT_TRUE(ParseArgs(args, env, options, error)) << error;
    EXPECT_EQ(6, options.threads);

    std::vector<std::string> overrideArgs = {"prog", "--threads", "3"};
    ASSERT_TRUE(ParseArgs(overrideArgs, env, options, error)) << error;
    EXPECT_EQ(3, options.threads);

    pb::AbEnv invalidEnv = FullEnv();
    invalidEnv.set("NF_AB_THREADS", "many");
    std::vector<std::string> noArgs(1, "prog");
    EXPECT_FALSE(ParseArgs(noArgs, invalidEnv, options, error));
    EXPECT_NE(std::string::npos, error.find("NF_AB_THREADS"));
}

TEST(GpuPipelineBenchmarkTest, DefaultsWhenNothingIsProvided) {
    pb::AbEnv env;
    // --mode is optional and defaults to "single".
    std::vector<std::string> args = {
        "prog",
        "--model",
        "tiny",
        "--task",
        "detection",
        "--engine",
        "x.engine",
        "--channels",
        "1",
        "--batch",
        "1",
        "--pattern",
        "steady",
    };
    pb::AbOptions options;
    std::string error;
    ASSERT_TRUE(ParseArgs(args, env, options, error)) << error;
    EXPECT_EQ("single", options.mode);
    EXPECT_EQ(".", options.outDir);
    EXPECT_DOUBLE_EQ(1.0, options.warmupSec);
    EXPECT_DOUBLE_EQ(3.0, options.measureSec);
    EXPECT_DOUBLE_EQ(100.0, options.burstBusyMs);
    EXPECT_DOUBLE_EQ(100.0, options.burstIdleMs);
    EXPECT_EQ("auto", options.format);
}

TEST(GpuPipelineBenchmarkTest, RejectsInvalidValues) {
    const std::vector<std::string> base = {
        "prog",
        "--mode",
        "single",
        "--model",
        "m",
        "--task",
        "detection",
        "--engine",
        "x.engine",
        "--channels",
        "1",
        "--batch",
        "1",
        "--pattern",
        "steady",
    };
    struct Mutation {
        std::string flag;
        std::string value;
    };
    const std::vector<Mutation> mutations = {
        {"--mode", "staged"},
        {"--mode", "fused"},
        {"--mode", "other"},
        {"--task", "pose"},
        {"--channels", "0"},
        {"--channels", "65"},
        {"--batch", "0"},
        {"--batch", "33"},
        {"--pattern", "random"},
        {"--warmup-sec", "0"},
        {"--measure-sec", "-1"},
        {"--warmup-sec", "nan"},
        {"--measure-sec", "inf"},
        {"--format", "bogus"},
    };
    pb::AbEnv env;
    for (std::size_t i = 0; i < mutations.size(); ++i) {
        std::vector<std::string> args = base;
        args.push_back(mutations[i].flag);
        args.push_back(mutations[i].value);
        if (mutations[i].flag == "--pattern") {
            args.push_back("--burst-busy-ms");
            args.push_back("10");
        }
        pb::AbOptions options;
        std::string error;
        EXPECT_FALSE(ParseArgs(args, env, options, error)) << mutations[i].flag << "=" << mutations[i].value;
    }

    // Burst timing validation only applies to the burst pattern.
    {
        std::vector<std::string> args = base;
        args[args.size() - 1] = "burst";
        args.push_back("--burst-busy-ms");
        args.push_back("0");
        pb::AbOptions options;
        std::string error;
        EXPECT_FALSE(ParseArgs(args, env, options, error));
    }
    {
        std::vector<std::string> args = base;
        args[args.size() - 1] = "burst";
        args.push_back("--burst-idle-ms");
        args.push_back("-1");
        pb::AbOptions options;
        std::string error;
        EXPECT_FALSE(ParseArgs(args, env, options, error));
    }
    {
        std::vector<std::string> args = base;
        args[args.size() - 1] = "burst";
        args.push_back("--burst-busy-ms");
        args.push_back("25");
        args.push_back("--burst-idle-ms");
        args.push_back("0");
        pb::AbOptions options;
        std::string error;
        ASSERT_TRUE(ParseArgs(args, env, options, error)) << error;
        EXPECT_DOUBLE_EQ(25.0, options.burstBusyMs);
        EXPECT_DOUBLE_EQ(0.0, options.burstIdleMs);
    }

    // Missing required options.
    const std::vector<std::vector<std::string>> incomplete = {
        {"prog"},
        {"prog",
         "--mode",
         "single",
         "--task",
         "detection",
         "--engine",
         "e",
         "--channels",
         "1",
         "--batch",
         "1",
         "--pattern",
         "steady"},
        {"prog",
         "--mode",
         "single",
         "--model",
         "m",
         "--task",
         "detection",
         "--engine",
         "e",
         "--channels",
         "1",
         "--batch",
         "1"},
        {"prog",
         "--mode",
         "single",
         "--model",
         "m",
         "--task",
         "detection",
         "--channels",
         "1",
         "--batch",
         "1",
         "--pattern",
         "steady"},
    };
    for (std::size_t i = 0; i < incomplete.size(); ++i) {
        std::vector<std::string> args = incomplete[i];
        pb::AbOptions options;
        std::string error;
        EXPECT_FALSE(ParseArgs(args, env, options, error));
    }
}

TEST(GpuPipelineBenchmarkTest, HelpNeedsNoMeasurementOptions) {
    pb::AbEnv env;
    std::vector<std::string> args = {"prog", "--help"};
    pb::AbOptions options;
    std::string error;
    ASSERT_TRUE(ParseArgs(args, env, options, error)) << error;
    EXPECT_TRUE(options.help);
    EXPECT_NE(std::string::npos, pb::AbUsage().find("[--mode single]"));
}

TEST(GpuPipelineBenchmarkTest, JsonEscapeHandlesQuotesSlashesAndControls) {
    EXPECT_EQ(std::string("a\\\"b\\\\c\\nd\\te"), pb::JsonEscape("a\"b\\c\nd\te"));
    EXPECT_EQ(std::string("\\u0001x"), pb::JsonEscape(std::string("\x01x", 2)));
    EXPECT_EQ(std::string("plain"), pb::JsonEscape("plain"));
}

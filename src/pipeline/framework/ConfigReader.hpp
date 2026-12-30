#ifndef NEXUSFLOW_GPU_PIPELINE_FRAMEWORK_CONFIG_READER_HPP
#define NEXUSFLOW_GPU_PIPELINE_FRAMEWORK_CONFIG_READER_HPP

#include <nexusflow/Config.hpp>
#include <nexusflow/common/Any.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nexusflow {
namespace gpu {

/// Type-safe, numeric-widening reader and scoped sub-config extractor for
/// nexusflow::Config.
///
/// Unlike Config::GetValueOrDefault<T>(), ConfigReader:
/// - widens/validates numeric values across int/int64_t/uint64_t/size_t/float/double
///   with finite, range, and integer-exactness checks;
/// - reads typed lists from both YAML sequences (std::vector<Any>) and
///   programmatic C++ vectors (std::vector<T>);
/// - reports explicit errors instead of silently falling back to defaults on
///   type mismatch;
/// - extracts scoped sub-configs (e.g. "preprocess", "postprocess",
///   "backendOption") from both flat dotted keys and nested YAML maps.
class ConfigReader {
public:
    explicit ConfigReader(const Config& config);

    bool HasKey(const std::string& key) const;
    std::vector<std::string> Keys() const;

    bool ReadBool(const std::string& key, bool defaultValue, bool* out, std::string* error = nullptr) const;
    bool ReadInt(const std::string& key, int defaultValue, int* out, std::string* error = nullptr) const;
    bool
    ReadInt64(const std::string& key, std::int64_t defaultValue, std::int64_t* out, std::string* error = nullptr) const;
    bool
    ReadSize(const std::string& key, std::size_t defaultValue, std::size_t* out, std::string* error = nullptr) const;
    bool ReadFloat(const std::string& key, float defaultValue, float* out, std::string* error = nullptr) const;
    bool ReadDouble(const std::string& key, double defaultValue, double* out, std::string* error = nullptr) const;
    bool ReadString(const std::string& key,
                    const std::string& defaultValue,
                    std::string* out,
                    std::string* error = nullptr) const;

    bool ReadIntList(const std::string& key,
                     const std::vector<int>& defaultValue,
                     std::vector<int>* out,
                     std::string* error = nullptr) const;
    bool ReadFloatList(const std::string& key,
                       const std::vector<float>& defaultValue,
                       std::vector<float>* out,
                       std::string* error = nullptr) const;
    bool ReadStringList(const std::string& key,
                        const std::vector<std::string>& defaultValue,
                        std::vector<std::string>* out,
                        std::string* error = nullptr) const;

    Config SubConfig(const std::string& prefix) const;

    static bool HasKey(const Config& config, const std::string& key);
    static std::vector<std::string> Keys(const Config& config);
    static Config SubConfig(const Config& config, const std::string& prefix);

    static bool TryConvertBool(const Any& value, bool* out, std::string* error = nullptr);
    static bool TryConvertInt(const Any& value, int* out, std::string* error = nullptr);
    static bool TryConvertInt64(const Any& value, std::int64_t* out, std::string* error = nullptr);
    static bool TryConvertSize(const Any& value, std::size_t* out, std::string* error = nullptr);
    static bool TryConvertFloat(const Any& value, float* out, std::string* error = nullptr);
    static bool TryConvertDouble(const Any& value, double* out, std::string* error = nullptr);
    static bool TryConvertString(const Any& value, std::string* out, std::string* error = nullptr);
    static bool TryConvertIntList(const Any& value, std::vector<int>* out, std::string* error = nullptr);
    static bool TryConvertFloatList(const Any& value, std::vector<float>* out, std::string* error = nullptr);
    static bool TryConvertStringList(const Any& value, std::vector<std::string>* out, std::string* error = nullptr);

private:
    const Config& m_config;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_PIPELINE_FRAMEWORK_CONFIG_READER_HPP

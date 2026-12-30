#include "pipeline/framework/ConfigReader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>

namespace nexusflow {
namespace gpu {

namespace {

void SetError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

void SetKeyError(std::string* error, const std::string& key, const std::string& detail) {
    if (error != nullptr) {
        *error = "Config key '" + key + "': " + detail;
    }
}

enum class NumericKind {
    kNone = 0,
    kSigned,
    kUnsigned,
    kFloat,
};

struct ExtractedNumeric {
    NumericKind kind = NumericKind::kNone;
    std::int64_t signedVal = 0;
    std::uint64_t unsignedVal = 0;
    double floatVal = 0.0;
};

ExtractedNumeric ExtractNumeric(const Any& value) {
    ExtractedNumeric out;
    if (!value.hasValue()) {
        return out;
    }
    if (const int* p = value.get<int>()) {
        out.kind = NumericKind::kSigned;
        out.signedVal = static_cast<std::int64_t>(*p);
        return out;
    }
    if (const long* p = value.get<long>()) {
        out.kind = NumericKind::kSigned;
        out.signedVal = static_cast<std::int64_t>(*p);
        return out;
    }
    if (const long long* p = value.get<long long>()) {
        out.kind = NumericKind::kSigned;
        out.signedVal = static_cast<std::int64_t>(*p);
        return out;
    }
    if (const unsigned int* p = value.get<unsigned int>()) {
        out.kind = NumericKind::kUnsigned;
        out.unsignedVal = static_cast<std::uint64_t>(*p);
        return out;
    }
    if (const unsigned long* p = value.get<unsigned long>()) {
        out.kind = NumericKind::kUnsigned;
        out.unsignedVal = static_cast<std::uint64_t>(*p);
        return out;
    }
    if (const unsigned long long* p = value.get<unsigned long long>()) {
        out.kind = NumericKind::kUnsigned;
        out.unsignedVal = static_cast<std::uint64_t>(*p);
        return out;
    }
    if (const float* p = value.get<float>()) {
        out.kind = NumericKind::kFloat;
        out.floatVal = static_cast<double>(*p);
        return out;
    }
    if (const double* p = value.get<double>()) {
        out.kind = NumericKind::kFloat;
        out.floatVal = *p;
        return out;
    }
    return out;
}

void FlattenEntry(const std::string& key, const Any& value, Config& dst);

template <typename MapType>
void FlattenMap(const std::string& prefix, const MapType& entries, Config& dst) {
    std::vector<std::string> sortedKeys;
    sortedKeys.reserve(entries.size());
    for (const auto& kv : entries) {
        sortedKeys.push_back(kv.first);
    }
    std::sort(sortedKeys.begin(), sortedKeys.end());
    for (std::size_t i = 0; i < sortedKeys.size(); ++i) {
        const std::string& childKey = sortedKeys[i];
        const auto it = entries.find(childKey);
        if (it == entries.end()) {
            continue;
        }
        const std::string fullKey = prefix.empty() ? childKey : (prefix + "." + childKey);
        FlattenEntry(fullKey, it->second, dst);
    }
}

void FlattenEntry(const std::string& key, const Any& value, Config& dst) {
    if (const auto* orderedMap = value.get<std::map<std::string, Any>>()) {
        FlattenMap(key, *orderedMap, dst);
        return;
    }
    if (const auto* unorderedMap = value.get<std::unordered_map<std::string, Any>>()) {
        FlattenMap(key, *unorderedMap, dst);
        return;
    }
    if (!key.empty()) {
        dst.Add(key, value);
    }
}

template <typename T, typename Converter>
bool ReadWithConverter(const Config& config,
                       const std::string& key,
                       const T& defaultValue,
                       T* out,
                       Converter converter,
                       std::string* error) {
    if (out == nullptr) {
        SetKeyError(error, key, "output pointer is null");
        return false;
    }
    const auto& map = config.GetConfigMap();
    const auto it = map.find(key);
    if (it == map.end()) {
        *out = defaultValue;
        return true;
    }
    std::string detail;
    if (!converter(it->second, out, &detail)) {
        SetKeyError(error, key, detail);
        return false;
    }
    return true;
}

}  // namespace

ConfigReader::ConfigReader(const Config& config) : m_config(config) {}

bool ConfigReader::HasKey(const std::string& key) const {
    return HasKey(m_config, key);
}

std::vector<std::string> ConfigReader::Keys() const {
    return Keys(m_config);
}

bool ConfigReader::HasKey(const Config& config, const std::string& key) {
    const auto& map = config.GetConfigMap();
    return map.find(key) != map.end();
}

std::vector<std::string> ConfigReader::Keys(const Config& config) {
    const auto& map = config.GetConfigMap();
    std::vector<std::string> keys;
    keys.reserve(map.size());
    for (const auto& kv : map) {
        keys.push_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

Config ConfigReader::SubConfig(const std::string& prefix) const {
    return SubConfig(m_config, prefix);
}

Config ConfigReader::SubConfig(const Config& config, const std::string& prefix) {
    Config out;
    if (prefix.empty()) {
        return out;
    }

    const auto& map = config.GetConfigMap();

    // 1. Nested map stored directly under `prefix` (e.g. YAML map).
    const auto nestedIt = map.find(prefix);
    if (nestedIt != map.end()) {
        if (const auto* orderedMap = nestedIt->second.get<std::map<std::string, Any>>()) {
            FlattenMap(std::string(), *orderedMap, out);
        } else if (const auto* unorderedMap = nestedIt->second.get<std::unordered_map<std::string, Any>>()) {
            FlattenMap(std::string(), *unorderedMap, out);
        }
    }

    // 2. Flat dotted keys `prefix + "." + subKey` (processed in sorted order so
    //    explicit dotted keys deterministically override nested map entries).
    const std::string dottedPrefix = prefix + ".";
    std::vector<std::string> matchingKeys;
    for (const auto& kv : map) {
        if (kv.first.size() > dottedPrefix.size() && kv.first.compare(0, dottedPrefix.size(), dottedPrefix) == 0) {
            matchingKeys.push_back(kv.first);
        }
    }
    std::sort(matchingKeys.begin(), matchingKeys.end());
    for (std::size_t i = 0; i < matchingKeys.size(); ++i) {
        const std::string& fullKey = matchingKeys[i];
        const std::string subKey = fullKey.substr(dottedPrefix.size());
        const auto it = map.find(fullKey);
        if (it != map.end()) {
            FlattenEntry(subKey, it->second, out);
        }
    }

    return out;
}

bool ConfigReader::TryConvertBool(const Any& value, bool* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected bool, got null/empty value");
        return false;
    }
    if (const bool* p = value.get<bool>()) {
        *out = *p;
        return true;
    }
    SetError(error, "expected bool");
    return false;
}

bool ConfigReader::TryConvertInt(const Any& value, int* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected int, got null/empty value");
        return false;
    }
    const ExtractedNumeric num = ExtractNumeric(value);
    if (num.kind == NumericKind::kNone) {
        SetError(error, "expected integer value");
        return false;
    }
    if (num.kind == NumericKind::kSigned) {
        if (num.signedVal < static_cast<std::int64_t>(std::numeric_limits<int>::min()) ||
            num.signedVal > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            SetError(error, "integer value out of int range");
            return false;
        }
        *out = static_cast<int>(num.signedVal);
        return true;
    }
    if (num.kind == NumericKind::kUnsigned) {
        if (num.unsignedVal > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            SetError(error, "unsigned value out of int range");
            return false;
        }
        *out = static_cast<int>(num.unsignedVal);
        return true;
    }
    // Floating-point source: require finite, exact integer, and in range.
    if (!std::isfinite(num.floatVal)) {
        SetError(error, "non-finite floating-point value for int");
        return false;
    }
    if (std::trunc(num.floatVal) != num.floatVal) {
        SetError(error, "fractional floating-point value cannot convert to int");
        return false;
    }
    if (num.floatVal < static_cast<double>(std::numeric_limits<int>::min()) ||
        num.floatVal > static_cast<double>(std::numeric_limits<int>::max())) {
        SetError(error, "floating-point value out of int range");
        return false;
    }
    *out = static_cast<int>(num.floatVal);
    return true;
}

bool ConfigReader::TryConvertInt64(const Any& value, std::int64_t* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected int64, got null/empty value");
        return false;
    }
    const ExtractedNumeric num = ExtractNumeric(value);
    if (num.kind == NumericKind::kNone) {
        SetError(error, "expected integer value");
        return false;
    }
    if (num.kind == NumericKind::kSigned) {
        *out = num.signedVal;
        return true;
    }
    if (num.kind == NumericKind::kUnsigned) {
        if (num.unsignedVal > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            SetError(error, "unsigned value out of int64 range");
            return false;
        }
        *out = static_cast<std::int64_t>(num.unsignedVal);
        return true;
    }
    if (!std::isfinite(num.floatVal)) {
        SetError(error, "non-finite floating-point value for int64");
        return false;
    }
    if (std::trunc(num.floatVal) != num.floatVal) {
        SetError(error, "fractional floating-point value cannot convert to int64");
        return false;
    }
    // -2^63 is exact in IEEE-754 double; strictly less than +2^63 avoids int64 overflow.
    if (num.floatVal < -9223372036854775808.0 || num.floatVal >= 9223372036854775808.0) {
        SetError(error, "floating-point value out of int64 range");
        return false;
    }
    *out = static_cast<std::int64_t>(num.floatVal);
    return true;
}

bool ConfigReader::TryConvertSize(const Any& value, std::size_t* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected size_t, got null/empty value");
        return false;
    }
    const ExtractedNumeric num = ExtractNumeric(value);
    if (num.kind == NumericKind::kNone) {
        SetError(error, "expected non-negative integer value");
        return false;
    }
    if (num.kind == NumericKind::kSigned) {
        if (num.signedVal < 0) {
            SetError(error, "negative integer cannot convert to size_t");
            return false;
        }
        const std::uint64_t asUint = static_cast<std::uint64_t>(num.signedVal);
        if (asUint > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            SetError(error, "integer value out of size_t range");
            return false;
        }
        *out = static_cast<std::size_t>(asUint);
        return true;
    }
    if (num.kind == NumericKind::kUnsigned) {
        if (num.unsignedVal > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            SetError(error, "unsigned value out of size_t range");
            return false;
        }
        *out = static_cast<std::size_t>(num.unsignedVal);
        return true;
    }
    if (!std::isfinite(num.floatVal)) {
        SetError(error, "non-finite floating-point value for size_t");
        return false;
    }
    if (std::trunc(num.floatVal) != num.floatVal) {
        SetError(error, "fractional floating-point value cannot convert to size_t");
        return false;
    }
    if (num.floatVal < 0.0) {
        SetError(error, "negative floating-point value cannot convert to size_t");
        return false;
    }
    if (sizeof(std::size_t) >= 8) {
        if (num.floatVal >= 18446744073709551616.0) {
            SetError(error, "floating-point value out of size_t range");
            return false;
        }
    } else if (num.floatVal > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        SetError(error, "floating-point value out of size_t range");
        return false;
    }
    *out = static_cast<std::size_t>(num.floatVal);
    return true;
}

bool ConfigReader::TryConvertFloat(const Any& value, float* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected float, got null/empty value");
        return false;
    }
    const ExtractedNumeric num = ExtractNumeric(value);
    if (num.kind == NumericKind::kNone) {
        SetError(error, "expected numeric value");
        return false;
    }
    if (num.kind == NumericKind::kSigned) {
        *out = static_cast<float>(num.signedVal);
        return true;
    }
    if (num.kind == NumericKind::kUnsigned) {
        *out = static_cast<float>(num.unsignedVal);
        return true;
    }
    if (!std::isfinite(num.floatVal)) {
        SetError(error, "non-finite floating-point value");
        return false;
    }
    if (num.floatVal < static_cast<double>(std::numeric_limits<float>::lowest()) ||
        num.floatVal > static_cast<double>(std::numeric_limits<float>::max())) {
        SetError(error, "floating-point value out of float range");
        return false;
    }
    *out = static_cast<float>(num.floatVal);
    return true;
}

bool ConfigReader::TryConvertDouble(const Any& value, double* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected double, got null/empty value");
        return false;
    }
    const ExtractedNumeric num = ExtractNumeric(value);
    if (num.kind == NumericKind::kNone) {
        SetError(error, "expected numeric value");
        return false;
    }
    if (num.kind == NumericKind::kSigned) {
        *out = static_cast<double>(num.signedVal);
        return true;
    }
    if (num.kind == NumericKind::kUnsigned) {
        *out = static_cast<double>(num.unsignedVal);
        return true;
    }
    if (!std::isfinite(num.floatVal)) {
        SetError(error, "non-finite floating-point value");
        return false;
    }
    *out = num.floatVal;
    return true;
}

bool ConfigReader::TryConvertString(const Any& value, std::string* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected string, got null/empty value");
        return false;
    }
    if (const std::string* p = value.get<std::string>()) {
        *out = *p;
        return true;
    }
    if (const char* const* p = value.get<const char*>()) {
        if (*p == nullptr) {
            SetError(error, "null C-string value");
            return false;
        }
        *out = *p;
        return true;
    }
    SetError(error, "expected string");
    return false;
}

bool ConfigReader::TryConvertIntList(const Any& value, std::vector<int>* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected int list, got null/empty value");
        return false;
    }
    if (const auto* vec = value.get<std::vector<int>>()) {
        *out = *vec;
        return true;
    }
    if (const auto* vec = value.get<std::vector<std::int64_t>>()) {
        std::vector<int> parsed;
        parsed.reserve(vec->size());
        for (std::size_t i = 0; i < vec->size(); ++i) {
            int item = 0;
            std::string itemErr;
            if (!TryConvertInt(Any((*vec)[i]), &item, &itemErr)) {
                SetError(error, "element[" + std::to_string(i) + "]: " + itemErr);
                return false;
            }
            parsed.push_back(item);
        }
        *out = std::move(parsed);
        return true;
    }
    if (const auto* vec = value.get<std::vector<std::size_t>>()) {
        std::vector<int> parsed;
        parsed.reserve(vec->size());
        for (std::size_t i = 0; i < vec->size(); ++i) {
            int item = 0;
            std::string itemErr;
            if (!TryConvertInt(Any((*vec)[i]), &item, &itemErr)) {
                SetError(error, "element[" + std::to_string(i) + "]: " + itemErr);
                return false;
            }
            parsed.push_back(item);
        }
        *out = std::move(parsed);
        return true;
    }
    if (const auto* vec = value.get<std::vector<Any>>()) {
        std::vector<int> parsed;
        parsed.reserve(vec->size());
        for (std::size_t i = 0; i < vec->size(); ++i) {
            int item = 0;
            std::string itemErr;
            if (!TryConvertInt((*vec)[i], &item, &itemErr)) {
                SetError(error, "element[" + std::to_string(i) + "]: " + itemErr);
                return false;
            }
            parsed.push_back(item);
        }
        *out = std::move(parsed);
        return true;
    }
    SetError(error, "expected int list");
    return false;
}

bool ConfigReader::TryConvertFloatList(const Any& value, std::vector<float>* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected float list, got null/empty value");
        return false;
    }
    if (const auto* vec = value.get<std::vector<float>>()) {
        for (std::size_t i = 0; i < vec->size(); ++i) {
            if (!std::isfinite((*vec)[i])) {
                SetError(error, "element[" + std::to_string(i) + "]: non-finite floating-point value");
                return false;
            }
        }
        *out = *vec;
        return true;
    }
    if (const auto* vec = value.get<std::vector<double>>()) {
        std::vector<float> parsed;
        parsed.reserve(vec->size());
        for (std::size_t i = 0; i < vec->size(); ++i) {
            float item = 0.0f;
            std::string itemErr;
            if (!TryConvertFloat(Any((*vec)[i]), &item, &itemErr)) {
                SetError(error, "element[" + std::to_string(i) + "]: " + itemErr);
                return false;
            }
            parsed.push_back(item);
        }
        *out = std::move(parsed);
        return true;
    }
    if (const auto* vec = value.get<std::vector<int>>()) {
        std::vector<float> parsed;
        parsed.reserve(vec->size());
        for (std::size_t i = 0; i < vec->size(); ++i) {
            parsed.push_back(static_cast<float>((*vec)[i]));
        }
        *out = std::move(parsed);
        return true;
    }
    if (const auto* vec = value.get<std::vector<Any>>()) {
        std::vector<float> parsed;
        parsed.reserve(vec->size());
        for (std::size_t i = 0; i < vec->size(); ++i) {
            float item = 0.0f;
            std::string itemErr;
            if (!TryConvertFloat((*vec)[i], &item, &itemErr)) {
                SetError(error, "element[" + std::to_string(i) + "]: " + itemErr);
                return false;
            }
            parsed.push_back(item);
        }
        *out = std::move(parsed);
        return true;
    }
    SetError(error, "expected float list");
    return false;
}

bool ConfigReader::TryConvertStringList(const Any& value, std::vector<std::string>* out, std::string* error) {
    if (out == nullptr) {
        SetError(error, "output pointer is null");
        return false;
    }
    if (!value.hasValue()) {
        SetError(error, "expected string list, got null/empty value");
        return false;
    }
    if (const auto* vec = value.get<std::vector<std::string>>()) {
        *out = *vec;
        return true;
    }
    if (const auto* vec = value.get<std::vector<Any>>()) {
        std::vector<std::string> parsed;
        parsed.reserve(vec->size());
        for (std::size_t i = 0; i < vec->size(); ++i) {
            std::string item;
            std::string itemErr;
            if (!TryConvertString((*vec)[i], &item, &itemErr)) {
                SetError(error, "element[" + std::to_string(i) + "]: " + itemErr);
                return false;
            }
            parsed.push_back(std::move(item));
        }
        *out = std::move(parsed);
        return true;
    }
    SetError(error, "expected string list");
    return false;
}

bool ConfigReader::ReadBool(const std::string& key, bool defaultValue, bool* out, std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertBool, error);
}

bool ConfigReader::ReadInt(const std::string& key, int defaultValue, int* out, std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertInt, error);
}

bool ConfigReader::ReadInt64(const std::string& key,
                             std::int64_t defaultValue,
                             std::int64_t* out,
                             std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertInt64, error);
}

bool ConfigReader::ReadSize(const std::string& key,
                            std::size_t defaultValue,
                            std::size_t* out,
                            std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertSize, error);
}

bool ConfigReader::ReadFloat(const std::string& key, float defaultValue, float* out, std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertFloat, error);
}

bool ConfigReader::ReadDouble(const std::string& key, double defaultValue, double* out, std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertDouble, error);
}

bool ConfigReader::ReadString(const std::string& key,
                              const std::string& defaultValue,
                              std::string* out,
                              std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertString, error);
}

bool ConfigReader::ReadIntList(const std::string& key,
                               const std::vector<int>& defaultValue,
                               std::vector<int>* out,
                               std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertIntList, error);
}

bool ConfigReader::ReadFloatList(const std::string& key,
                                 const std::vector<float>& defaultValue,
                                 std::vector<float>* out,
                                 std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertFloatList, error);
}

bool ConfigReader::ReadStringList(const std::string& key,
                                  const std::vector<std::string>& defaultValue,
                                  std::vector<std::string>* out,
                                  std::string* error) const {
    return ReadWithConverter(m_config, key, defaultValue, out, &ConfigReader::TryConvertStringList, error);
}

}  // namespace gpu
}  // namespace nexusflow

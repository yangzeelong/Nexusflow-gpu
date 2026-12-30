#include "ops/ClassificationPostprocessor.hpp"

#include "pipeline/framework/ConfigReader.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

bool CheckedMulSize(std::size_t a, std::size_t b, std::size_t* out) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

}  // namespace

ErrorCode ClassificationPostprocessor::Configure(const Config& config, std::string* error) {
    ConfigReader reader(config);
    ClassificationConfig candidate;
    const std::vector<std::string> defaultClassNames;
    if (!reader.ReadStringList("classNames", defaultClassNames, &candidate.classNames, error)) {
        return ErrorCode::FAILURE;
    }
    m_config = std::move(candidate);
    return ErrorCode::SUCCESS;
}

ErrorCode ClassificationPostprocessor::DecodeSampleOnHost(std::size_t /*sampleIndex*/,
                                                          const std::vector<HostTensorSlice>& sampleSlices,
                                                          const CoordTransform& /*transform*/,
                                                          PostprocessSample& outSample,
                                                          std::string* error) const {
    if (sampleSlices.size() != 1u) {
        if (error != nullptr) {
            *error = "classification: expected exactly one output tensor";
        }
        return ErrorCode::FAILURE;
    }
    const HostTensorSlice& slice = sampleSlices[0];
    if (slice.dtype != DataType::kFloat32) {
        if (error != nullptr) {
            *error = "classification: output tensor must be FP32";
        }
        return ErrorCode::FAILURE;
    }

    std::size_t numClasses = 0;
    if (slice.shape.size() == 1u) {
        if (slice.shape[0] <= 0) {
            if (error != nullptr) {
                *error = "classification: 1D tensor requires numClasses >= 1";
            }
            return ErrorCode::FAILURE;
        }
        numClasses = static_cast<std::size_t>(slice.shape[0]);
    } else if (slice.shape.size() == 2u) {
        if (slice.shape[0] != 1 || slice.shape[1] <= 0) {
            if (error != nullptr) {
                *error = "classification: 2D slice requires [1, numClasses >= 1]";
            }
            return ErrorCode::FAILURE;
        }
        numClasses = static_cast<std::size_t>(slice.shape[1]);
    } else if (slice.shape.size() == 3u) {
        if (slice.shape[0] != 1) {
            if (error != nullptr) {
                *error = "classification: 3D slice requires leading dim 1";
            }
            return ErrorCode::FAILURE;
        }
        if (slice.shape[2] == 1 && slice.shape[1] > 0) {
            numClasses = static_cast<std::size_t>(slice.shape[1]);
        } else if (slice.shape[1] == 1 && slice.shape[2] > 0) {
            numClasses = static_cast<std::size_t>(slice.shape[2]);
        } else {
            if (error != nullptr) {
                *error = "classification: 3D tensor must have shape [B, C, 1] or [B, 1, C] with C >= 1";
            }
            return ErrorCode::FAILURE;
        }
    } else {
        if (error != nullptr) {
            *error = "classification: tensor must be 1D [C], 2D [B, C], or 3D [B, C, 1]/[B, 1, C]";
        }
        return ErrorCode::FAILURE;
    }

    std::size_t requiredBytes = 0;
    if (!CheckedMulSize(numClasses, sizeof(float), &requiredBytes)) {
        if (error != nullptr) {
            *error = "classification: size overflow computing required slice bytes";
        }
        return ErrorCode::FAILURE;
    }
    if (slice.data == nullptr || slice.sizeBytes < requiredBytes) {
        if (error != nullptr) {
            *error = "classification: host slice is missing or smaller than expected";
        }
        return ErrorCode::FAILURE;
    }

    const float* row = static_cast<const float*>(slice.data);
    int bestClass = -1;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (std::size_t c = 0u; c < numClasses; ++c) {
        if (std::isnan(row[c])) {
            continue;
        }
        if (bestClass < 0 || row[c] > bestScore) {
            bestScore = row[c];
            bestClass = static_cast<int>(c);
        }
    }
    if (bestClass < 0) {
        if (error != nullptr) {
            *error = "classification: all class scores are NaN";
        }
        return ErrorCode::FAILURE;
    }

    AttrInfo attr;
    attr.classId = bestClass;
    attr.score = bestScore;
    attr.scores.assign(row, row + numClasses);
    if (bestClass >= 0 && static_cast<std::size_t>(bestClass) < m_config.classNames.size()) {
        attr.label = m_config.classNames[static_cast<std::size_t>(bestClass)];
    }

    outSample.objects.clear();
    outSample.attrs.clear();
    outSample.attrs.push_back(std::move(attr));
    return ErrorCode::SUCCESS;
}

}  // namespace gpu
}  // namespace nexusflow

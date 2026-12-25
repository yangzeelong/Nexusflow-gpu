#include "GpuKernels.hpp"

#include <cmath>

namespace nexusflow {
namespace gpu {
namespace cuda {

namespace {

__global__ void PreprocessKernel(const std::uint8_t* __restrict__ src,
                                 int srcWidth,
                                 int srcHeight,
                                 std::size_t srcPitchBytes,
                                 int srcChannels,
                                 bool swapChannels,
                                 float* __restrict__ dst,
                                 int dstWidth,
                                 int dstHeight,
                                 float scale,
                                 float mean0,
                                 float mean1,
                                 float mean2,
                                 float invStd0,
                                 float invStd1,
                                 float invStd2) {
    const int dx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int dy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (dx >= dstWidth || dy >= dstHeight) {
        return;
    }

    int sx = (dx * srcWidth) / dstWidth;
    if (sx >= srcWidth) {
        sx = srcWidth - 1;
    }
    int sy = (dy * srcHeight) / dstHeight;
    if (sy >= srcHeight) {
        sy = srcHeight - 1;
    }

    const std::uint8_t* px =
        src + static_cast<std::size_t>(sy) * srcPitchBytes +
        static_cast<std::size_t>(sx) * static_cast<std::size_t>(srcChannels);

    const float c0 = static_cast<float>(swapChannels ? px[2] : px[0]);
    const float c1 = static_cast<float>(px[1]);
    const float c2 = static_cast<float>(swapChannels ? px[0] : px[2]);

    const std::size_t plane = static_cast<std::size_t>(dstWidth) * static_cast<std::size_t>(dstHeight);
    const std::size_t idx =
        static_cast<std::size_t>(dy) * static_cast<std::size_t>(dstWidth) + static_cast<std::size_t>(dx);
    dst[idx] = (c0 * scale - mean0) * invStd0;
    dst[plane + idx] = (c1 * scale - mean1) * invStd1;
    dst[2u * plane + idx] = (c2 * scale - mean2) * invStd2;
}

__global__ void DecodeXyxy6Kernel(const float* __restrict__ src,
                                  std::size_t numRows,
                                  float scoreThreshold,
                                  float* __restrict__ dstCandidates,
                                  unsigned int* __restrict__ dstCount) {
    const std::size_t r = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= numRows) {
        return;
    }
    const float* row = src + r * 6u;
    const float score = row[4];
    if (score < scoreThreshold) {
        return;
    }

    const unsigned int slot = atomicAdd(dstCount, 1u);
    float* out = dstCandidates + static_cast<std::size_t>(slot) * 6u;
    out[0] = row[0];
    out[1] = row[1];
    out[2] = row[2];
    out[3] = row[3];
    out[4] = score;
    out[5] = static_cast<float>(lroundf(row[5]));
}

__global__ void DecodeYoloV8Kernel(const float* __restrict__ src,
                                   std::size_t batchSize,
                                   std::size_t channels,
                                   std::size_t numAnchors,
                                   float scoreThreshold,
                                   float* __restrict__ dstCandidates,
                                   unsigned int* __restrict__ dstCounts) {
    const std::size_t total = batchSize * numAnchors;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const std::size_t b = idx / numAnchors;
    const std::size_t a = idx % numAnchors;
    const std::size_t perBatchFloats = channels * numAnchors;
    const float* base = src + b * perBatchFloats;

    float bestScore = -1.0f;
    int bestClass = -1;
    for (std::size_t c = 4; c < channels; ++c) {
        const float score = base[c * numAnchors + a];
        if (score > bestScore) {
            bestScore = score;
            bestClass = static_cast<int>(c - 4);
        }
    }
    if (bestScore < scoreThreshold) {
        return;
    }

    const float cx = base[a];
    const float cy = base[numAnchors + a];
    const float halfW = 0.5f * base[2u * numAnchors + a];
    const float halfH = 0.5f * base[3u * numAnchors + a];

    const unsigned int slot = atomicAdd(&dstCounts[b], 1u);
    float* out = dstCandidates + (b * numAnchors + static_cast<std::size_t>(slot)) * 6u;
    out[0] = cx - halfW;
    out[1] = cy - halfH;
    out[2] = cx + halfW;
    out[3] = cy + halfH;
    out[4] = bestScore;
    out[5] = static_cast<float>(bestClass);
}

// --- GPU NMS: bucket candidates by class hash, run greedy NMS per bucket in
// parallel into per-bucket sorted lists, then merge the top-K heads. ---

constexpr unsigned int kNmsBlockThreads = 256;
constexpr unsigned int kNmsBucketBits = 8;
constexpr unsigned int kNmsBuckets = 1u << kNmsBucketBits;
constexpr unsigned int kNmsBucketMask = kNmsBuckets - 1u;

struct NmsWorkspaceLayout {
    std::size_t countsOffset = 0;
    std::size_t offsetsOffset = 0;
    std::size_t cursorsOffset = 0;
    std::size_t indicesOffset = 0;
    std::size_t suppressedOffset = 0;
    std::size_t keptOffset = 0;
    std::size_t keptOrigOffset = 0;
    std::size_t keptCountsOffset = 0;
    std::size_t totalBytes = 0;
};

inline std::size_t Align16(std::size_t value) {
    return (value + 15u) & ~static_cast<std::size_t>(15u);
}

NmsWorkspaceLayout ComputeNmsWorkspaceLayout(std::size_t batchSize,
                                             std::size_t maxCandidates,
                                             std::size_t maxDetections) {
    NmsWorkspaceLayout layout;
    const std::size_t bucketBytes = batchSize * kNmsBuckets * sizeof(int);
    const std::size_t indicesBytes = batchSize * maxCandidates * sizeof(int);
    const std::size_t flagBytes = batchSize * maxCandidates;
    const std::size_t keptRows = batchSize * kNmsBuckets * maxDetections;
    const std::size_t keptBytes = keptRows * 6u * sizeof(float);
    const std::size_t keptOrigBytes = keptRows * sizeof(int);

    std::size_t offset = 0;
    layout.countsOffset = offset;
    offset = Align16(offset + bucketBytes);
    layout.offsetsOffset = offset;
    offset = Align16(offset + bucketBytes);
    layout.cursorsOffset = offset;
    offset = Align16(offset + bucketBytes);
    layout.indicesOffset = offset;
    offset = Align16(offset + indicesBytes);
    layout.suppressedOffset = offset;
    offset = Align16(offset + flagBytes);
    layout.keptOffset = offset;
    offset = Align16(offset + keptBytes);
    layout.keptOrigOffset = offset;
    offset = Align16(offset + keptOrigBytes);
    layout.keptCountsOffset = offset;
    offset = Align16(offset + bucketBytes);
    layout.totalBytes = offset;
    return layout;
}

__device__ __forceinline__ float DeviceIoU(const float* a, const float* b) {
    const float ix1 = fmaxf(a[0], b[0]);
    const float iy1 = fmaxf(a[1], b[1]);
    const float ix2 = fminf(a[2], b[2]);
    const float iy2 = fminf(a[3], b[3]);

    const float iw = fmaxf(0.0f, ix2 - ix1);
    const float ih = fmaxf(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }

    const float areaA = fmaxf(0.0f, a[2] - a[0]) * fmaxf(0.0f, a[3] - a[1]);
    const float areaB = fmaxf(0.0f, b[2] - b[0]) * fmaxf(0.0f, b[3] - b[1]);
    const float uni = areaA + areaB - inter;
    if (uni <= 0.0f) {
        return 0.0f;
    }
    return inter / uni;
}

__device__ __forceinline__ int SelectBestBlock(float localScore,
                                               int localOrig,
                                               int localSlot,
                                               float* sScore,
                                               int* sOrig,
                                               int* sSlot) {
    const unsigned int tid = threadIdx.x;
    sScore[tid] = localScore;
    sOrig[tid] = localOrig;
    sSlot[tid] = localSlot;
    __syncthreads();

    for (unsigned int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            const float otherScore = sScore[tid + offset];
            const int otherOrig = sOrig[tid + offset];
            const bool takeOther =
                (otherScore > sScore[tid]) ||
                (otherScore == sScore[tid] && otherOrig >= 0 &&
                 (sOrig[tid] < 0 || otherOrig < sOrig[tid]));
            if (takeOther) {
                sScore[tid] = otherScore;
                sOrig[tid] = otherOrig;
                sSlot[tid] = sSlot[tid + offset];
            }
        }
        __syncthreads();
    }
    return sOrig[0];
}

__global__ void CountBucketsKernel(const float* __restrict__ candidates,
                                   const unsigned int* __restrict__ candidateCounts,
                                   std::size_t candidateStrideFloats,
                                   std::size_t batchSize,
                                   std::size_t maxCandidates,
                                   float scoreThreshold,
                                   int* __restrict__ bucketCounts) {
    const std::size_t total = batchSize * maxCandidates;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const std::size_t b = idx / maxCandidates;
    const std::size_t i = idx % maxCandidates;
    if (i >= static_cast<std::size_t>(candidateCounts[b])) {
        return;
    }
    const float* row = candidates + b * candidateStrideFloats + i * 6u;
    if (row[4] < scoreThreshold) {
        return;
    }
    const int cls = static_cast<int>(lroundf(row[5]));
    const unsigned int bucket = static_cast<unsigned int>(cls) & kNmsBucketMask;
    atomicAdd(&bucketCounts[b * kNmsBuckets + bucket], 1);
}

__global__ void PrefixScanBucketsKernel(const int* __restrict__ bucketCounts,
                                        int* __restrict__ bucketOffsets,
                                        int* __restrict__ bucketCursors,
                                        std::size_t batchSize) {
    const unsigned int b = blockIdx.x;
    if (b >= batchSize || threadIdx.x != 0) {
        return;
    }
    const std::size_t base = static_cast<std::size_t>(b) * kNmsBuckets;
    int running = 0;
    for (unsigned int c = 0; c < kNmsBuckets; ++c) {
        bucketOffsets[base + c] = running;
        bucketCursors[base + c] = running;
        running += bucketCounts[base + c];
    }
}

__global__ void ScatterBucketsKernel(const float* __restrict__ candidates,
                                     const unsigned int* __restrict__ candidateCounts,
                                     std::size_t candidateStrideFloats,
                                     std::size_t batchSize,
                                     std::size_t maxCandidates,
                                     float scoreThreshold,
                                     int* __restrict__ bucketCursors,
                                     int* __restrict__ bucketedIndices) {
    const std::size_t total = batchSize * maxCandidates;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const std::size_t b = idx / maxCandidates;
    const std::size_t i = idx % maxCandidates;
    if (i >= static_cast<std::size_t>(candidateCounts[b])) {
        return;
    }
    const float* row = candidates + b * candidateStrideFloats + i * 6u;
    if (row[4] < scoreThreshold) {
        return;
    }
    const int cls = static_cast<int>(lroundf(row[5]));
    const unsigned int bucket = static_cast<unsigned int>(cls) & kNmsBucketMask;
    const int pos = atomicAdd(&bucketCursors[b * kNmsBuckets + bucket], 1);
    bucketedIndices[b * maxCandidates + static_cast<std::size_t>(pos)] = static_cast<int>(i);
}

__global__ void PerBucketNmsKernel(const float* __restrict__ candidates,
                                   std::size_t candidateStrideFloats,
                                   std::size_t maxCandidates,
                                   std::size_t maxDetections,
                                   float iouThreshold,
                                   const int* __restrict__ bucketCounts,
                                   const int* __restrict__ bucketOffsets,
                                   const int* __restrict__ bucketedIndices,
                                   std::uint8_t* __restrict__ suppressed,
                                   float* __restrict__ bucketKept,
                                   int* __restrict__ bucketKeptOrig,
                                   int* __restrict__ bucketKeptCounts) {
    __shared__ float sBestScore[kNmsBlockThreads];
    __shared__ int sBestOrig[kNmsBlockThreads];
    __shared__ int sBestSlot[kNmsBlockThreads];

    const unsigned int linear = blockIdx.x;
    const unsigned int bucket = linear & kNmsBucketMask;
    const unsigned int b = linear >> kNmsBucketBits;
    const std::size_t bucketBase = static_cast<std::size_t>(b) * kNmsBuckets + bucket;
    const int count = bucketCounts[bucketBase];
    if (count <= 0) {
        if (threadIdx.x == 0) {
            bucketKeptCounts[bucketBase] = 0;
        }
        return;
    }
    const int start = bucketOffsets[bucketBase];
    const float* cands = candidates + static_cast<std::size_t>(b) * candidateStrideFloats;
    const int* indices = bucketedIndices + static_cast<std::size_t>(b) * maxCandidates;
    std::uint8_t* supp = suppressed + static_cast<std::size_t>(b) * maxCandidates + static_cast<std::size_t>(start);
    float* out = bucketKept + (bucketBase * maxDetections) * 6u;
    int* outOrig = bucketKeptOrig + bucketBase * maxDetections;
    const unsigned int tid = threadIdx.x;

    for (int k = static_cast<int>(tid); k < count; k += static_cast<int>(blockDim.x)) {
        supp[k] = 0;
    }
    __syncthreads();

    unsigned int keptCount = 0;
    while (keptCount < maxDetections) {
        float bestScore = -3.402823466e+38F;
        int bestOrig = -1;
        int bestSlot = -1;
        for (int k = static_cast<int>(tid); k < count; k += static_cast<int>(blockDim.x)) {
            if (supp[k]) {
                continue;
            }
            const int orig = indices[start + k];
            const float score = cands[static_cast<std::size_t>(orig) * 6u + 4u];
            if (score > bestScore || (score == bestScore && (bestOrig < 0 || orig < bestOrig))) {
                bestScore = score;
                bestOrig = orig;
                bestSlot = k;
            }
        }

        const int winnerOrig = SelectBestBlock(bestScore, bestOrig, bestSlot, sBestScore, sBestOrig, sBestSlot);
        if (winnerOrig < 0) {
            break;
        }
        const int winnerSlot = sBestSlot[0];
        const float* winnerRow = cands + static_cast<std::size_t>(winnerOrig) * 6u;
        const int winnerClass = static_cast<int>(lroundf(winnerRow[5]));
        if (tid == 0) {
            float* dst = out + static_cast<std::size_t>(keptCount) * 6u;
            dst[0] = winnerRow[0];
            dst[1] = winnerRow[1];
            dst[2] = winnerRow[2];
            dst[3] = winnerRow[3];
            dst[4] = winnerRow[4];
            dst[5] = winnerRow[5];
            outOrig[keptCount] = winnerOrig;
        }

        for (int k = static_cast<int>(tid); k < count; k += static_cast<int>(blockDim.x)) {
            if (k == winnerSlot) {
                supp[k] = 1;
                continue;
            }
            if (supp[k]) {
                continue;
            }
            const int orig = indices[start + k];
            const float* row = cands + static_cast<std::size_t>(orig) * 6u;
            if (static_cast<int>(lroundf(row[5])) != winnerClass) {
                continue;
            }
            if (DeviceIoU(winnerRow, row) > iouThreshold) {
                supp[k] = 1;
            }
        }
        ++keptCount;
        if (keptCount >= maxDetections) {
            break;
        }
        __syncthreads();
    }

    if (tid == 0) {
        bucketKeptCounts[bucketBase] = static_cast<int>(keptCount);
    }
}

__global__ void GlobalTopKKernel(const float* __restrict__ bucketKept,
                                 const int* __restrict__ bucketKeptOrig,
                                 const int* __restrict__ bucketKeptCounts,
                                 std::size_t maxDetections,
                                 float* __restrict__ kept,
                                 unsigned int* __restrict__ keptCounts) {
    __shared__ float sBestScore[kNmsBlockThreads];
    __shared__ int sBestOrig[kNmsBlockThreads];
    __shared__ int sBestBucket[kNmsBlockThreads];
    __shared__ int sUsed[kNmsBuckets];

    const unsigned int b = blockIdx.x;
    const std::size_t batchBucketBase = static_cast<std::size_t>(b) * kNmsBuckets;
    float* out = kept + static_cast<std::size_t>(b) * maxDetections * 6u;
    const unsigned int tid = threadIdx.x;

    for (unsigned int c = tid; c < kNmsBuckets; c += blockDim.x) {
        sUsed[c] = 0;
    }
    __syncthreads();

    unsigned int keptCount = 0;
    while (keptCount < maxDetections) {
        float bestScore = -3.402823466e+38F;
        int bestOrig = -1;
        int bestBucket = -1;
        for (unsigned int c = tid; c < kNmsBuckets; c += blockDim.x) {
            const std::size_t bucketBase = batchBucketBase + c;
            const int used = sUsed[c];
            if (used >= bucketKeptCounts[bucketBase]) {
                continue;
            }
            const std::size_t rowIdx = bucketBase * maxDetections + static_cast<std::size_t>(used);
            const float score = bucketKept[rowIdx * 6u + 4u];
            const int orig = bucketKeptOrig[rowIdx];
            if (score > bestScore || (score == bestScore && (bestOrig < 0 || orig < bestOrig))) {
                bestScore = score;
                bestOrig = orig;
                bestBucket = static_cast<int>(c);
            }
        }

        const int winnerOrig = SelectBestBlock(bestScore, bestOrig, bestBucket, sBestScore, sBestOrig, sBestBucket);
        if (winnerOrig < 0) {
            break;
        }
        const int winnerBucket = sBestBucket[0];
        if (tid == 0) {
            const std::size_t bucketBase = batchBucketBase + static_cast<std::size_t>(winnerBucket);
            const int used = sUsed[winnerBucket];
            const std::size_t rowIdx = bucketBase * maxDetections + static_cast<std::size_t>(used);
            const float* src = bucketKept + rowIdx * 6u;
            float* dst = out + static_cast<std::size_t>(keptCount) * 6u;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
            dst[4] = src[4];
            dst[5] = src[5];
            sUsed[winnerBucket] = used + 1;
        }
        ++keptCount;
        __syncthreads();
    }

    if (tid == 0) {
        keptCounts[b] = keptCount;
    }
}

__global__ void ResizeBlitBgr24Kernel(const std::uint8_t* __restrict__ src,
                                      int srcWidth,
                                      int srcHeight,
                                      std::size_t srcPitchBytes,
                                      std::uint8_t* __restrict__ dstCanvas,
                                      std::size_t dstPitchBytes,
                                      int dstX,
                                      int dstY,
                                      int dstTileWidth,
                                      int dstTileHeight) {
    const int tx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int ty = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (tx >= dstTileWidth || ty >= dstTileHeight) {
        return;
    }

    const float fx = (static_cast<float>(tx) + 0.5f) * static_cast<float>(srcWidth) /
                         static_cast<float>(dstTileWidth) -
                     0.5f;
    const float fy = (static_cast<float>(ty) + 0.5f) * static_cast<float>(srcHeight) /
                         static_cast<float>(dstTileHeight) -
                     0.5f;

    const float clampedX = fminf(fmaxf(fx, 0.0f), static_cast<float>(srcWidth - 1));
    const float clampedY = fminf(fmaxf(fy, 0.0f), static_cast<float>(srcHeight - 1));
    const int x0 = static_cast<int>(floorf(clampedX));
    const int y0 = static_cast<int>(floorf(clampedY));
    const int x1 = (x0 + 1 < srcWidth) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < srcHeight) ? (y0 + 1) : y0;
    const float wx = clampedX - static_cast<float>(x0);
    const float wy = clampedY - static_cast<float>(y0);
    const float invWx = 1.0f - wx;
    const float invWy = 1.0f - wy;

    const float w00 = invWx * invWy;
    const float w10 = wx * invWy;
    const float w01 = invWx * wy;
    const float w11 = wx * wy;

    const std::uint8_t* row0 = src + static_cast<std::size_t>(y0) * srcPitchBytes;
    const std::uint8_t* row1 = src + static_cast<std::size_t>(y1) * srcPitchBytes;
    const std::uint8_t* p00 = row0 + static_cast<std::size_t>(x0) * 3u;
    const std::uint8_t* p10 = row0 + static_cast<std::size_t>(x1) * 3u;
    const std::uint8_t* p01 = row1 + static_cast<std::size_t>(x0) * 3u;
    const std::uint8_t* p11 = row1 + static_cast<std::size_t>(x1) * 3u;

    std::uint8_t* dstPx = dstCanvas +
                          static_cast<std::size_t>(dstY + ty) * dstPitchBytes +
                          static_cast<std::size_t>(dstX + tx) * 3u;

    for (int c = 0; c < 3; ++c) {
        const float val = w00 * static_cast<float>(p00[c]) +
                          w10 * static_cast<float>(p10[c]) +
                          w01 * static_cast<float>(p01[c]) +
                          w11 * static_cast<float>(p11[c]);
        int rounded = static_cast<int>(val + 0.5f);
        if (rounded < 0) {
            rounded = 0;
        } else if (rounded > 255) {
            rounded = 255;
        }
        dstPx[c] = static_cast<std::uint8_t>(rounded);
    }
}

} // namespace

std::size_t NmsWorkspaceBytes(std::size_t batchSize,
                              std::size_t maxCandidatesPerBatch,
                              std::size_t maxDetections) {
    return ComputeNmsWorkspaceLayout(batchSize, maxCandidatesPerBatch, maxDetections).totalBytes;
}

cudaError_t LaunchPreprocess(const std::uint8_t* src,
                             int srcWidth,
                             int srcHeight,
                             std::size_t srcPitchBytes,
                             int srcChannels,
                             bool swapChannels,
                             float* dst,
                             int dstWidth,
                             int dstHeight,
                             float scale,
                             const float mean[3],
                             const float invStd[3],
                             cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || mean == nullptr || invStd == nullptr ||
        srcWidth <= 0 || srcHeight <= 0 || dstWidth <= 0 || dstHeight <= 0 ||
        (srcChannels != 3 && srcChannels != 4)) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned int>((dstWidth + static_cast<int>(block.x) - 1) / static_cast<int>(block.x)),
                    static_cast<unsigned int>((dstHeight + static_cast<int>(block.y) - 1) / static_cast<int>(block.y)));
    PreprocessKernel<<<grid, block, 0, stream>>>(src,
                                                 srcWidth,
                                                 srcHeight,
                                                 srcPitchBytes,
                                                 srcChannels,
                                                 swapChannels,
                                                 dst,
                                                 dstWidth,
                                                 dstHeight,
                                                 scale,
                                                 mean[0],
                                                 mean[1],
                                                 mean[2],
                                                 invStd[0],
                                                 invStd[1],
                                                 invStd[2]);
    return cudaGetLastError();
}

cudaError_t LaunchDecodeXyxy6(const float* src,
                              std::size_t numRows,
                              float scoreThreshold,
                              float* dstCandidates,
                              unsigned int* dstCount,
                              cudaStream_t stream) {
    if (src == nullptr || dstCandidates == nullptr || dstCount == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (numRows == 0) {
        return cudaSuccess;
    }

    const unsigned int block = 256;
    const unsigned int grid = static_cast<unsigned int>((numRows + block - 1) / block);
    DecodeXyxy6Kernel<<<grid, block, 0, stream>>>(src, numRows, scoreThreshold, dstCandidates, dstCount);
    return cudaGetLastError();
}

cudaError_t LaunchDecodeYoloV8(const float* src,
                               std::size_t batchSize,
                               std::size_t channels,
                               std::size_t numAnchors,
                               float scoreThreshold,
                               float* dstCandidates,
                               unsigned int* dstCounts,
                               cudaStream_t stream) {
    if (src == nullptr || dstCandidates == nullptr || dstCounts == nullptr ||
        batchSize == 0 || channels < 5 || numAnchors == 0) {
        return cudaErrorInvalidValue;
    }

    const std::size_t total = batchSize * numAnchors;
    const unsigned int block = 256;
    const unsigned int grid = static_cast<unsigned int>((total + block - 1) / block);
    DecodeYoloV8Kernel<<<grid, block, 0, stream>>>(
        src, batchSize, channels, numAnchors, scoreThreshold, dstCandidates, dstCounts);
    return cudaGetLastError();
}

cudaError_t LaunchNms(const float* candidates,
                      const unsigned int* candidateCounts,
                      std::size_t candidateStrideFloats,
                      std::size_t batchSize,
                      std::size_t maxCandidatesPerBatch,
                      float scoreThreshold,
                      float iouThreshold,
                      std::size_t maxDetections,
                      float* kept,
                      unsigned int* keptCounts,
                      void* workspace,
                      std::size_t workspaceBytes,
                      cudaStream_t stream) {
    if (candidates == nullptr || candidateCounts == nullptr || kept == nullptr ||
        keptCounts == nullptr || workspace == nullptr || batchSize == 0 ||
        maxCandidatesPerBatch == 0 || maxDetections == 0 ||
        candidateStrideFloats < maxCandidatesPerBatch * 6u) {
        return cudaErrorInvalidValue;
    }

    const NmsWorkspaceLayout layout =
        ComputeNmsWorkspaceLayout(batchSize, maxCandidatesPerBatch, maxDetections);
    if (workspaceBytes < layout.totalBytes) {
        return cudaErrorInvalidValue;
    }

    char* ws = static_cast<char*>(workspace);
    int* bucketCounts = reinterpret_cast<int*>(ws + layout.countsOffset);
    int* bucketOffsets = reinterpret_cast<int*>(ws + layout.offsetsOffset);
    int* bucketCursors = reinterpret_cast<int*>(ws + layout.cursorsOffset);
    int* bucketedIndices = reinterpret_cast<int*>(ws + layout.indicesOffset);
    std::uint8_t* suppressed = reinterpret_cast<std::uint8_t*>(ws + layout.suppressedOffset);
    float* bucketKept = reinterpret_cast<float*>(ws + layout.keptOffset);
    int* bucketKeptOrig = reinterpret_cast<int*>(ws + layout.keptOrigOffset);
    int* bucketKeptCounts = reinterpret_cast<int*>(ws + layout.keptCountsOffset);

    cudaError_t err = cudaMemsetAsync(bucketCounts, 0, batchSize * kNmsBuckets * sizeof(int), stream);
    if (err != cudaSuccess) {
        return err;
    }

    const std::size_t total = batchSize * maxCandidatesPerBatch;
    const unsigned int block = 256;
    const unsigned int grid = static_cast<unsigned int>((total + block - 1) / block);
    if (total > 0) {
        CountBucketsKernel<<<grid, block, 0, stream>>>(candidates,
                                                       candidateCounts,
                                                       candidateStrideFloats,
                                                       batchSize,
                                                       maxCandidatesPerBatch,
                                                       scoreThreshold,
                                                       bucketCounts);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
    }

    PrefixScanBucketsKernel<<<static_cast<unsigned int>(batchSize), 1, 0, stream>>>(
        bucketCounts, bucketOffsets, bucketCursors, batchSize);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    if (total > 0) {
        ScatterBucketsKernel<<<grid, block, 0, stream>>>(candidates,
                                                         candidateCounts,
                                                         candidateStrideFloats,
                                                         batchSize,
                                                         maxCandidatesPerBatch,
                                                         scoreThreshold,
                                                         bucketCursors,
                                                         bucketedIndices);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
    }

    const unsigned int nmsGrid = static_cast<unsigned int>(batchSize * kNmsBuckets);
    PerBucketNmsKernel<<<nmsGrid, kNmsBlockThreads, 0, stream>>>(candidates,
                                                                 candidateStrideFloats,
                                                                 maxCandidatesPerBatch,
                                                                 maxDetections,
                                                                 iouThreshold,
                                                                 bucketCounts,
                                                                 bucketOffsets,
                                                                 bucketedIndices,
                                                                 suppressed,
                                                                 bucketKept,
                                                                 bucketKeptOrig,
                                                                 bucketKeptCounts);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    GlobalTopKKernel<<<static_cast<unsigned int>(batchSize), kNmsBlockThreads, 0, stream>>>(bucketKept,
                                                                                            bucketKeptOrig,
                                                                                            bucketKeptCounts,
                                                                                            maxDetections,
                                                                                            kept,
                                                                                            keptCounts);
    return cudaGetLastError();
}

cudaError_t LaunchResizeBlitBgr24(const std::uint8_t* src,
                                  int srcWidth,
                                  int srcHeight,
                                  std::size_t srcPitchBytes,
                                  std::uint8_t* dstCanvas,
                                  int dstCanvasWidth,
                                  int dstCanvasHeight,
                                  std::size_t dstPitchBytes,
                                  int dstX,
                                  int dstY,
                                  int dstTileWidth,
                                  int dstTileHeight,
                                  cudaStream_t stream) {
    if (src == nullptr || dstCanvas == nullptr ||
        srcWidth <= 0 || srcHeight <= 0 ||
        dstCanvasWidth <= 0 || dstCanvasHeight <= 0 ||
        dstTileWidth <= 0 || dstTileHeight <= 0 ||
        dstX < 0 || dstY < 0 ||
        dstTileWidth > dstCanvasWidth - dstX ||
        dstTileHeight > dstCanvasHeight - dstY ||
        srcPitchBytes < static_cast<std::size_t>(srcWidth) * 3u ||
        dstPitchBytes < static_cast<std::size_t>(dstCanvasWidth) * 3u) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(16, 16);
    const dim3 grid(
        static_cast<unsigned int>((dstTileWidth + static_cast<int>(block.x) - 1) / static_cast<int>(block.x)),
        static_cast<unsigned int>((dstTileHeight + static_cast<int>(block.y) - 1) / static_cast<int>(block.y)));
    ResizeBlitBgr24Kernel<<<grid, block, 0, stream>>>(src,
                                                      srcWidth,
                                                      srcHeight,
                                                      srcPitchBytes,
                                                      dstCanvas,
                                                      dstPitchBytes,
                                                      dstX,
                                                      dstY,
                                                      dstTileWidth,
                                                      dstTileHeight);
    return cudaGetLastError();
}

} // namespace cuda
} // namespace gpu
} // namespace nexusflow

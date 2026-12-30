#include "ops/IPostprocessor.hpp"

#include "core/GpuDevice.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

namespace {

std::size_t CheckedMultiply(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(std::string("IPostprocessor: size overflow while computing ") + what);
    }
    return a * b;
}

void RetainUniqueBuffer(std::vector<std::shared_ptr<GpuBuffer>>& retained, const std::shared_ptr<GpuBuffer>& buffer) {
    if (!buffer) {
        return;
    }
    for (std::size_t i = 0; i < retained.size(); ++i) {
        if (retained[i].get() == buffer.get()) {
            return;
        }
    }
    retained.push_back(buffer);
}

void StampModelMetadata(PostprocessSample& sample, const std::string& modelName, const std::string& modelVersion) {
    for (std::size_t i = 0; i < sample.objects.size(); ++i) {
        ObjectInfo& obj = sample.objects[i];
        if (obj.modelName.empty()) {
            obj.modelName = modelName;
        }
        if (obj.modelVersion.empty()) {
            obj.modelVersion = modelVersion;
        }
        for (std::size_t j = 0; j < obj.attrs.size(); ++j) {
            if (obj.attrs[j].modelName.empty()) {
                obj.attrs[j].modelName = modelName;
            }
            if (obj.attrs[j].modelVersion.empty()) {
                obj.attrs[j].modelVersion = modelVersion;
            }
        }
    }
    for (std::size_t i = 0; i < sample.attrs.size(); ++i) {
        if (sample.attrs[i].modelName.empty()) {
            sample.attrs[i].modelName = modelName;
        }
        if (sample.attrs[i].modelVersion.empty()) {
            sample.attrs[i].modelVersion = modelVersion;
        }
    }
}

struct DefaultOutputPlan {
    std::string name;
    DataType dtype = DataType::kFloat32;
    std::vector<std::int64_t> sliceShape;
    std::size_t totalBytes = 0;
    std::size_t sampleBytes = 0;
    std::shared_ptr<GpuBuffer> hostBuffer;
};

struct DefaultPostprocessState : public PostprocessStateBase {
    std::size_t sampleCount = 0;
    std::string modelName;
    std::string modelVersion;
    std::vector<CoordTransform> transforms;
    std::vector<DefaultOutputPlan> outputPlans;
};

}  // namespace

PostprocessStateBase::~PostprocessStateBase() {
    DetachCompletionEvents();
}

void PostprocessStateBase::DetachCompletionEvents() {
    if (!completionEvent) {
        return;
    }
    for (std::size_t i = 0; i < retainedBuffers.size(); ++i) {
        if (retainedBuffers[i]) {
            (void)retainedBuffers[i]->RemoveCompletionEvent(completionEvent);
        }
    }
}

PostprocessAsyncHandle IPostprocessor::ProcessBatchAsync(const PostprocessRequest& request,
                                                         GpuStream& stream,
                                                         GpuMemoryPool& scratchPool) const {
    if (!stream.IsValid()) {
        throw std::runtime_error("IPostprocessor: ProcessBatchAsync requires a valid GpuStream");
    }
    if (request.sampleCount == 0) {
        throw std::runtime_error("IPostprocessor: sampleCount must be > 0");
    }
    if (request.outputs.empty()) {
        throw std::runtime_error("IPostprocessor: outputs must not be empty");
    }
    if (!request.transforms.empty() && request.transforms.size() != request.sampleCount) {
        throw std::runtime_error("IPostprocessor: transforms size must be empty or equal to sampleCount");
    }

    // Validate all output tensors and build the default slicing plan before
    // acquiring any pool buffers or touching the stream.
    std::vector<DefaultOutputPlan> plans;
    plans.reserve(request.outputs.size());
    for (std::size_t o = 0; o < request.outputs.size(); ++o) {
        const GpuTensor& tensor = request.outputs[o];
        const std::size_t elemSize = DataTypeSizeBytes(tensor.dtype);
        if (elemSize == 0) {
            throw std::runtime_error("IPostprocessor: output tensor has unknown DataType");
        }
        if (tensor.shape.empty()) {
            throw std::runtime_error("IPostprocessor: output tensor shape must not be empty");
        }

        std::size_t elementCount = 1;
        bool hasZeroDim = false;
        for (std::size_t d = 0; d < tensor.shape.size(); ++d) {
            if (tensor.shape[d] < 0) {
                throw std::runtime_error("IPostprocessor: output tensor has negative dimension");
            }
            if (tensor.shape[d] == 0) {
                hasZeroDim = true;
            } else if (!hasZeroDim) {
                elementCount = CheckedMultiply(elementCount, static_cast<std::size_t>(tensor.shape[d]), "tensor elems");
            }
        }
        if (hasZeroDim) {
            elementCount = 0;
        }
        const std::size_t totalBytes = CheckedMultiply(elementCount, elemSize, "tensor bytes");

        DefaultOutputPlan plan;
        plan.name = tensor.name;
        plan.dtype = tensor.dtype;
        plan.totalBytes = totalBytes;

        if (totalBytes == 0) {
            // Rule 1: zero-byte tensor skips D2H copy and passes empty slice.
            plan.sampleBytes = 0;
            plan.sliceShape = tensor.shape;
            if (tensor.shape[0] == static_cast<std::int64_t>(request.sampleCount)) {
                plan.sliceShape[0] = 1;
            }
        } else {
            if (!tensor.buffer || !tensor.buffer->IsValid() || tensor.buffer->SizeBytes() < totalBytes) {
                throw std::runtime_error("IPostprocessor: output tensor buffer is missing or smaller than shape");
            }
            if (tensor.shape[0] == static_cast<std::int64_t>(request.sampleCount)) {
                // Rule 2: batch-leading dim matches sampleCount -> slice evenly along dim 0.
                plan.sampleBytes = totalBytes / request.sampleCount;
                plan.sliceShape = tensor.shape;
                plan.sliceShape[0] = 1;
            } else if (request.sampleCount == 1u) {
                // Rule 3: unbatched single-sample tensor (e.g. [84, 8400], [N, 6], [numClasses]).
                plan.sampleBytes = totalBytes;
                plan.sliceShape = tensor.shape;
            } else {
                throw std::runtime_error(
                    "IPostprocessor: output tensor shape[0] does not match sampleCount "
                    "(irregular variable-length batched models must override ProcessBatchAsync)");
            }
        }
        plans.push_back(std::move(plan));
    }

    ScopedDeviceGuard deviceGuard(stream.DeviceId());
    if (!deviceGuard.IsValid()) {
        throw std::runtime_error("IPostprocessor: failed to bind GPU device " + std::to_string(stream.DeviceId()));
    }

    std::shared_ptr<DefaultPostprocessState> state(new DefaultPostprocessState());
    state->sampleCount = request.sampleCount;
    state->modelName = request.modelName;
    state->modelVersion = request.modelVersion;
    if (request.transforms.empty()) {
        state->transforms.assign(request.sampleCount, CoordTransform());
    } else {
        state->transforms = request.transforms;
    }
    state->outputPlans = std::move(plans);

    state->completionEvent = GpuEvent::Create(stream.DeviceId());
    if (!state->completionEvent) {
        throw std::runtime_error("IPostprocessor: failed to create completion event");
    }

    // Attach completionEvent to all non-null input buffers so caller release is safe.
    for (std::size_t o = 0; o < request.outputs.size(); ++o) {
        if (request.outputs[o].buffer) {
            request.outputs[o].buffer->AttachCompletionEvent(state->completionEvent);
            RetainUniqueBuffer(state->retainedBuffers, request.outputs[o].buffer);
        }
    }

    try {
        // Deduplicate non-null readyEvent waits on stream; skip nullptr silently.
        std::vector<const GpuEvent*> waitedEvents;
        for (std::size_t o = 0; o < request.outputs.size(); ++o) {
            const GpuEvent* ev = request.outputs[o].readyEvent.get();
            if (ev == nullptr) {
                continue;
            }
            if (std::find(waitedEvents.begin(), waitedEvents.end(), ev) != waitedEvents.end()) {
                continue;
            }
            if (!stream.WaitEvent(*ev)) {
                throw std::runtime_error("IPostprocessor: failed to enqueue wait for output tensor readyEvent");
            }
            waitedEvents.push_back(ev);
        }

        // Acquire pinned host buffers and enqueue async D2H copies for non-empty tensors.
        for (std::size_t o = 0; o < request.outputs.size(); ++o) {
            DefaultOutputPlan& plan = state->outputPlans[o];
            if (plan.totalBytes == 0) {
                continue;
            }
            std::shared_ptr<GpuBuffer> hostBuf;
            if (scratchPool.DeviceId() == stream.DeviceId()) {
                hostBuf = scratchPool.Acquire(plan.totalBytes, MemoryType::kPinnedHost);
            } else {
                hostBuf = GpuBuffer::Allocate(plan.totalBytes, stream.DeviceId(), MemoryType::kPinnedHost);
            }
            if (!hostBuf) {
                throw std::runtime_error("IPostprocessor: failed to acquire pinned host buffer");
            }
            hostBuf->AttachCompletionEvent(state->completionEvent);
            RetainUniqueBuffer(state->retainedBuffers, hostBuf);
            plan.hostBuffer = hostBuf;

            if (!request.outputs[o].buffer->CopyToHost(hostBuf->Data(), plan.totalBytes, &stream)) {
                throw std::runtime_error("IPostprocessor: failed to enqueue D2H copy");
            }
        }

        if (!state->completionEvent->Record(stream)) {
            throw std::runtime_error("IPostprocessor: failed to record completion event");
        }
    } catch (...) {
        // Rollback on submit error: synchronously drain the stream and detach
        // completion events so pool and input buffers are never left dangling.
        (void)stream.Synchronize();
        state->DetachCompletionEvents();
        state->retainedBuffers.clear();
        state->outputPlans.clear();
        throw;
    }

    return PostprocessAsyncHandle(state);
}

bool IPostprocessor::TryGetResult(const PostprocessAsyncHandle& handle, PostprocessBatchResult& outResult) const {
    if (!handle.IsValid()) {
        throw std::runtime_error("IPostprocessor: TryGetResult called with invalid handle");
    }
    const std::shared_ptr<PostprocessStateBase> state = handle.State();
    if (state->completed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->failed) {
            throw std::runtime_error(state->failureMessage);
        }
        outResult = state->cachedResult;
        return true;
    }
    if (!state->completionEvent) {
        throw std::runtime_error("IPostprocessor: postprocess handle has no completion event");
    }

    const GpuEventStatus status = state->completionEvent->QueryStatus();
    if (status == GpuEventStatus::kPending) {
        return false;
    }
    if (status == GpuEventStatus::kError) {
        throw std::runtime_error("IPostprocessor: completion event reported a GPU error");
    }
    if (status != GpuEventStatus::kReady) {
        throw std::runtime_error("IPostprocessor: completion event returned an unknown status");
    }

    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->completed.load(std::memory_order_acquire)) {
        if (state->failed) {
            throw std::runtime_error(state->failureMessage);
        }
        outResult = state->cachedResult;
        return true;
    }

    auto* defaultState = dynamic_cast<DefaultPostprocessState*>(state.get());
    if (defaultState == nullptr) {
        throw std::runtime_error("IPostprocessor: mismatched PostprocessStateBase type in TryGetResult");
    }

    PostprocessBatchResult decoded;
    decoded.resize(defaultState->sampleCount);
    std::vector<HostTensorSlice> sampleSlices(defaultState->outputPlans.size());

    try {
        for (std::size_t s = 0; s < defaultState->sampleCount; ++s) {
            for (std::size_t o = 0; o < defaultState->outputPlans.size(); ++o) {
                const DefaultOutputPlan& plan = defaultState->outputPlans[o];
                HostTensorSlice& slice = sampleSlices[o];
                slice.name = plan.name;
                slice.dtype = plan.dtype;
                slice.shape = plan.sliceShape;
                slice.sizeBytes = plan.sampleBytes;
                if (plan.hostBuffer && plan.sampleBytes > 0) {
                    slice.data = static_cast<const std::uint8_t*>(plan.hostBuffer->Data()) + s * plan.sampleBytes;
                } else {
                    slice.data = nullptr;
                }
            }
            std::string decodeError;
            const ErrorCode rc =
                DecodeSampleOnHost(s, sampleSlices, defaultState->transforms[s], decoded[s], &decodeError);
            if (rc != ErrorCode::SUCCESS) {
                throw std::runtime_error(decodeError.empty() ? "IPostprocessor: DecodeSampleOnHost failed"
                                                             : decodeError);
            }
            StampModelMetadata(decoded[s], defaultState->modelName, defaultState->modelVersion);
        }
    } catch (const std::exception& ex) {
        // GPU work is already complete; cache failure for idempotent retries,
        // detach completion events, and release buffers before rethrowing.
        state->failed = true;
        state->failureMessage = ex.what();
        state->completed.store(true, std::memory_order_release);
        state->DetachCompletionEvents();
        state->retainedBuffers.clear();
        defaultState->outputPlans.clear();
        throw;
    } catch (...) {
        state->failed = true;
        state->failureMessage = "IPostprocessor: unknown error during DecodeSampleOnHost";
        state->completed.store(true, std::memory_order_release);
        state->DetachCompletionEvents();
        state->retainedBuffers.clear();
        defaultState->outputPlans.clear();
        throw;
    }

    state->cachedResult = decoded;
    state->completed.store(true, std::memory_order_release);
    state->DetachCompletionEvents();
    state->retainedBuffers.clear();
    defaultState->outputPlans.clear();
    outResult = std::move(decoded);
    return true;
}

PostprocessBatchResult IPostprocessor::WaitResult(const PostprocessAsyncHandle& handle) const {
    if (!handle.IsValid()) {
        throw std::runtime_error("IPostprocessor: WaitResult called with invalid handle");
    }
    const std::shared_ptr<PostprocessStateBase> state = handle.State();
    if (!state->completed.load(std::memory_order_acquire)) {
        if (!state->completionEvent) {
            throw std::runtime_error("IPostprocessor: postprocess handle has no completion event");
        }
        if (!state->completionEvent->Synchronize()) {
            throw std::runtime_error("IPostprocessor: completion event synchronization failed");
        }
    }
    PostprocessBatchResult result;
    if (!TryGetResult(handle, result)) {
        throw std::runtime_error("IPostprocessor: completion event still pending after Synchronize");
    }
    return result;
}

}  // namespace gpu
}  // namespace nexusflow

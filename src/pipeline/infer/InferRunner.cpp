#include "pipeline/infer/InferRunner.hpp"

#include <utility>

namespace nexusflow {
namespace gpu {

InferRunner::InferRunner(std::unique_ptr<InferContext> context, std::shared_ptr<GpuEvent> preprocessEvent)
    : m_context(std::move(context)), m_preprocessEvent(std::move(preprocessEvent)), m_stage(RunnerStage::kIdle) {}

InferRunner::~InferRunner() {
    Release();
}

InferRunner::InferRunner(InferRunner&& other) noexcept
    : m_context(std::move(other.m_context)),
      m_preprocessEvent(std::move(other.m_preprocessEvent)),
      m_stage(other.m_stage),
      m_batch(std::move(other.m_batch)) {
    other.m_stage = RunnerStage::kIdle;
}

InferRunner& InferRunner::operator=(InferRunner&& other) noexcept {
    if (this != &other) {
        Release();
        m_context = std::move(other.m_context);
        m_preprocessEvent = std::move(other.m_preprocessEvent);
        m_stage = other.m_stage;
        m_batch = std::move(other.m_batch);
        other.m_stage = RunnerStage::kIdle;
    }
    return *this;
}

std::shared_ptr<GpuEvent> InferRunner::CompletionEvent() const {
    return m_context ? m_context->GetCompletionEvent() : std::shared_ptr<GpuEvent>();
}

void InferRunner::InstallBatch(std::unique_ptr<RunningBatch> batch, RunnerStage stage) {
    m_batch = std::move(batch);
    m_stage = m_batch ? stage : RunnerStage::kIdle;
}

void InferRunner::ResetBatch() {
    m_batch.reset();
    m_stage = RunnerStage::kIdle;
}

void InferRunner::Release() {
    m_batch.reset();
    m_stage = RunnerStage::kIdle;
    m_preprocessEvent.reset();
    m_context.reset();
}

}  // namespace gpu
}  // namespace nexusflow

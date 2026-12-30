#include "inference/ModelEngine.hpp"

#include "core/GpuDevice.hpp"
#include "inference/InferContext.hpp"
#include "inference/ModelBackendFactory.hpp"
#include "inference/ModelEngineImpl.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace nexusflow {
namespace gpu {

ModelEngine::ModelEngine() : m_impl(new Impl()) {}

ModelEngine::~ModelEngine() {
    if (!m_impl) {
        return;
    }
    int deviceId = 0;
    {
        std::lock_guard<std::mutex> lock(m_impl->mutex);
        deviceId = m_impl->deviceId;
    }
    // When no InferContext outlives the handle, this releases the last
    // reference to the shared backend. Bind the load device so GPU/TRT
    // resources tear down cleanly even when destroyed on another thread.
    ScopedDeviceGuard guard(deviceId);
    m_impl.reset();
}

ModelEngine::ModelEngine(ModelEngine&& other) noexcept : m_impl(std::move(other.m_impl)) {}

ModelEngine& ModelEngine::operator=(ModelEngine&& other) noexcept {
    if (this != &other) {
        if (!m_impl) {
            m_impl = std::move(other.m_impl);
            return *this;
        }
        int deviceId = 0;
        {
            std::lock_guard<std::mutex> lock(m_impl->mutex);
            deviceId = m_impl->deviceId;
        }
        ScopedDeviceGuard guard(deviceId);
        m_impl = std::move(other.m_impl);
    }
    return *this;
}

ErrorCode ModelEngine::LoadModel(const ModelEngineConfig& config) {
    if (!m_impl) {
        m_impl.reset(new Impl());
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);

    if (m_impl->loaded) {
        m_impl->lastError =
            "ModelEngine::LoadModel: engine is already loaded; construct a new ModelEngine to load another model";
        return ErrorCode::FAILURE;
    }

    const auto fail = [this](const std::string& message) -> ErrorCode {
        m_impl->loaded = false;
        m_impl->backend.reset();
        m_impl->backendName.clear();
        m_impl->deviceId = 0;
        m_impl->maxBatchSize = 0;
        m_impl->optimizationProfileCount = 0;
        m_impl->modelVersion.clear();
        m_impl->inputSpecs.clear();
        m_impl->outputSpecs.clear();
        m_impl->lastError = message;
        return ErrorCode::FAILURE;
    };

    if (config.maxBatchSize < 1) {
        return fail("ModelEngine::LoadModel: maxBatchSize must be >= 1");
    }
    if (config.deviceId < 0) {
        return fail("ModelEngine::LoadModel: deviceId must be >= 0");
    }

    std::unique_ptr<IModelBackend> backend = ModelBackendFactory::GetInstance().Create(config.backend);
    if (!backend) {
        return fail("ModelEngine::LoadModel: unsupported backend '" + config.backend + "'");
    }

    std::string backendError;
    if (backend->LoadModel(config, &backendError) != ErrorCode::SUCCESS || !backend->IsLoaded()) {
        return fail("ModelEngine::LoadModel: " +
                    (backendError.empty() ? "backend failed to load model" : backendError));
    }

    std::vector<TensorBindingSpec> inputSpecs = backend->GetInputSpecs();
    std::vector<TensorBindingSpec> outputSpecs = backend->GetOutputSpecs();
    if (inputSpecs.empty() || outputSpecs.empty()) {
        return fail("ModelEngine::LoadModel: backend must expose at least one input and one output");
    }

    m_impl->backendName = backend->BackendName().empty() ? config.backend : backend->BackendName();
    m_impl->deviceId = backend->DeviceId();
    m_impl->maxBatchSize = backend->MaxBatchSize() > 0 ? backend->MaxBatchSize() : config.maxBatchSize;
    m_impl->optimizationProfileCount = backend->OptimizationProfileCount();
    m_impl->modelVersion = config.modelVersion;
    m_impl->inputSpecs = std::move(inputSpecs);
    m_impl->outputSpecs = std::move(outputSpecs);
    m_impl->backend = std::shared_ptr<IModelBackend>(std::move(backend));
    m_impl->loaded = true;
    m_impl->lastError.clear();
    return ErrorCode::SUCCESS;
}

bool ModelEngine::IsLoaded() const {
    if (!m_impl) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->loaded;
}

std::string ModelEngine::BackendName() const {
    if (!m_impl) {
        return std::string();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->backendName;
}

std::string ModelEngine::ModelVersion() const {
    if (!m_impl) {
        return std::string();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->modelVersion;
}

int ModelEngine::MaxBatchSize() const {
    if (!m_impl) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->maxBatchSize;
}

int ModelEngine::OptimizationProfileCount() const {
    if (!m_impl) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->optimizationProfileCount;
}

std::vector<TensorBindingSpec> ModelEngine::GetInputSpecs() const {
    if (!m_impl) {
        return std::vector<TensorBindingSpec>();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->inputSpecs;
}

std::vector<TensorBindingSpec> ModelEngine::GetOutputSpecs() const {
    if (!m_impl) {
        return std::vector<TensorBindingSpec>();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->outputSpecs;
}

std::unique_ptr<InferContext> ModelEngine::CreateContext() {
    std::shared_ptr<Impl> impl = m_impl;
    if (!impl) {
        return std::unique_ptr<InferContext>();
    }
    {
        std::lock_guard<std::mutex> lock(impl->mutex);
        if (!impl->loaded || !impl->backend) {
            impl->lastError = "ModelEngine::CreateContext: engine is not loaded";
            return std::unique_ptr<InferContext>();
        }
    }

    std::unique_ptr<InferContext> context(new InferContext(impl));
    if (!context->IsInitialized()) {
        std::lock_guard<std::mutex> lock(impl->mutex);
        impl->lastError = "ModelEngine::CreateContext: " + context->GetLastError();
        return std::unique_ptr<InferContext>();
    }
    {
        std::lock_guard<std::mutex> lock(impl->mutex);
        impl->lastError.clear();
    }
    return context;
}

std::size_t ModelEngine::ContextCount() const {
    std::shared_ptr<Impl> impl = m_impl;
    if (!impl) {
        return 0;
    }
    return impl->activeContexts.load(std::memory_order_acquire);
}

std::string ModelEngine::GetLastError() const {
    if (!m_impl) {
        return std::string();
    }
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    return m_impl->lastError;
}

}  // namespace gpu
}  // namespace nexusflow

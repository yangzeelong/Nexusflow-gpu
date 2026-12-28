#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/PipelineContext.hpp>

#include <algorithm>
#include <utility>

namespace nexusflow {
namespace gpu {

GpuBatcherModule::GpuBatcherModule(std::string name, std::size_t maxBatchSize, int defaultDeviceId)
    : GpuModuleBase(std::move(name), defaultDeviceId),
      m_maxBatchSize(maxBatchSize),
      m_metricBatchesTotal(GetModuleName() + ".batchesEmittedTotal"),
      m_metricPartialBatchesTotal(GetModuleName() + ".partialBatchesTotal"),
      m_metricItemsTotal(GetModuleName() + ".batchedItemsTotal"),
      m_metricDroppedItemsTotal(GetModuleName() + ".droppedItemsTotal"),
      m_metricAbandonedOnStopTotal(GetModuleName() + ".abandonedOnStopTotal"),
      m_metricStaleRouteEpochDroppedTotal(GetModuleName() + ".staleRouteEpochDroppedTotal"),
      m_metricImplicitRouteEpochAdvanceTotal(GetModuleName() + ".implicitRouteEpochAdvanceTotal"),
      m_metricPurgedRouteItemsTotal(GetModuleName() + ".purgedRouteItemsTotal") {}

void GpuBatcherModule::ResetRouteStateFromConfig() {
    m_pendingFrames.clear();
    m_pendingTensors.clear();
    m_activeRoutes.clear();
    m_routeOrder.clear();
    m_epochTracker.Reset();
    m_roundRobinCursor = 0;
    m_activeRouteCount = 0;
    m_hasPartialWaitStart = false;
    m_singleFlushTensors = 0;
    m_singleFlushFrames = 0;
    m_multiRouteMode = (m_routeCount > 0) || m_dynamicRoutes;

    if (m_routeCount > 0) {
        m_routeOrder.reserve(m_routeCount);
        for (std::size_t r = 0; r < m_routeCount; ++r) {
            const std::uint32_t routeId = static_cast<std::uint32_t>(r);
            m_epochTracker.OnRouteAdded(routeId, 0u);
            RouteSlot slot;
            slot.activeEpoch = 0u;
            m_activeRoutes.emplace(routeId, std::move(slot));
            m_routeOrder.push_back(routeId);
        }
        m_activeRouteCount = m_routeCount;
    }
}

ErrorCode GpuBatcherModule::Configure(const Config& config) {
    ErrorCode baseCode = GpuModuleBase::Configure(config);
    if (baseCode != ErrorCode::SUCCESS) {
        return baseCode;
    }

    const int currentBatchSize = static_cast<int>(m_maxBatchSize);
    const bool hasMaxBatchSize = config.GetConfigMap().find("maxBatchSize") != config.GetConfigMap().end();
    int batchSize = hasMaxBatchSize ? config.GetValueOrDefault<int>("maxBatchSize", currentBatchSize)
                                    : config.GetValueOrDefault<int>("batchSize", currentBatchSize);
    if (batchSize <= 0) {
        LOG_ERROR("GpuBatcherModule '{}': invalid batchSize {}", GetModuleName(), batchSize);
        return ErrorCode::FAILURE;
    }
    m_maxBatchSize = static_cast<std::size_t>(batchSize);

    const int routeCount = config.GetValueOrDefault<int>("routeCount", static_cast<int>(m_routeCount));
    if (routeCount < 0) {
        LOG_ERROR("GpuBatcherModule '{}': invalid routeCount {}", GetModuleName(), routeCount);
        return ErrorCode::FAILURE;
    }
    const int maxWaitMs = config.GetValueOrDefault<int>("maxWaitMs", m_maxWaitMs);
    if (maxWaitMs < 0) {
        LOG_ERROR("GpuBatcherModule '{}': invalid maxWaitMs {}", GetModuleName(), maxWaitMs);
        return ErrorCode::FAILURE;
    }
    m_dynamicRoutes = config.GetValueOrDefault<bool>("dynamicRoutes", m_dynamicRoutes);
    m_maxWaitMs = maxWaitMs;
    m_routeCount = static_cast<std::size_t>(routeCount);
    ResetRouteStateFromConfig();
    return ErrorCode::SUCCESS;
}

ErrorCode GpuBatcherModule::OnGpuInit() {
    ResetRouteStateFromConfig();
    return ErrorCode::SUCCESS;
}

bool GpuBatcherModule::HasPendingFlushTensors() const {
    if (!m_multiRouteMode) {
        return m_singleFlushTensors > 0 && !m_pendingTensors.empty();
    }
    for (const auto& entry : m_activeRoutes) {
        if (entry.second.flushTensors > 0 && !entry.second.tensors.empty()) {
            return true;
        }
    }
    return false;
}

bool GpuBatcherModule::HasPendingFlushFrames() const {
    if (!m_multiRouteMode) {
        return m_singleFlushFrames > 0 && !m_pendingFrames.empty();
    }
    for (const auto& entry : m_activeRoutes) {
        if (entry.second.flushFrames > 0 && !entry.second.frames.empty()) {
            return true;
        }
    }
    return false;
}

bool GpuBatcherModule::HasReadyFullBatch() const {
    if (!m_multiRouteMode) {
        return m_pendingTensors.size() >= m_maxBatchSize || m_pendingFrames.size() >= m_maxBatchSize;
    }
    const std::size_t target = TargetMultiRouteBatchSize();
    if (target == 0) {
        return false;
    }
    return CountReadyTensorRoutes() >= target || CountReadyFrameRoutes() >= target;
}

bool GpuBatcherModule::GetNextIdleDeadline(std::chrono::steady_clock::time_point& outDeadline) const {
    if (HasPendingFlush() || HasReadyFullBatch()) {
        outDeadline = std::chrono::steady_clock::time_point::min();
        return true;
    }
    if (m_maxWaitMs <= 0 || !m_hasPartialWaitStart) {
        return false;
    }
    outDeadline = m_partialWaitStart + std::chrono::milliseconds(m_maxWaitMs);
    return true;
}

void GpuBatcherModule::OnIdleTimeout() {
    const bool immediate = HasPendingFlush() || HasReadyFullBatch();
    if (!immediate && m_maxWaitMs <= 0) {
        return;
    }
    if (m_multiRouteMode) {
        TryEmitMultiRouteBatch(/*forcePartial=*/!HasReadyFullBatch() || HasPendingFlush());
        return;
    }
    if (!m_pendingFrames.empty() || !m_pendingTensors.empty()) {
        EmitPendingBatch(/*countPartial=*/true);
    } else {
        m_hasPartialWaitStart = false;
        m_singleFlushTensors = 0;
        m_singleFlushFrames = 0;
    }
}

ErrorCode GpuBatcherModule::OnGpuDeInit() {
    std::size_t pendingCount = m_pendingFrames.size() + m_pendingTensors.size();
    for (const auto& entry : m_activeRoutes) {
        pendingCount += entry.second.frames.size();
        pendingCount += entry.second.tensors.size();
    }
    if (pendingCount > 0) {
        LOG_WARN("GpuBatcherModule '{}': abandoning {} buffered item(s) on stop/deinit", GetModuleName(), pendingCount);
        ReportAbandonedItems(static_cast<std::uint64_t>(pendingCount));
    }
    m_pendingFrames.clear();
    m_pendingTensors.clear();
    m_activeRoutes.clear();
    m_routeOrder.clear();
    m_epochTracker.Reset();
    m_activeRouteCount = 0;
    m_hasPartialWaitStart = false;
    m_singleFlushTensors = 0;
    m_singleFlushFrames = 0;
    m_roundRobinCursor = 0;
    return ErrorCode::SUCCESS;
}

void GpuBatcherModule::RegisterRouteSlot(std::uint32_t routeId, std::uint64_t routeEpoch) {
    auto it = m_activeRoutes.find(routeId);
    if (it == m_activeRoutes.end()) {
        RouteSlot slot;
        slot.activeEpoch = routeEpoch;
        m_activeRoutes.emplace(routeId, std::move(slot));
        m_routeOrder.push_back(routeId);
        ++m_activeRouteCount;
        return;
    }
    // Existing route updated to a newer epoch: purge stale queued items and reset EOS.
    if (routeEpoch > it->second.activeEpoch) {
        const std::size_t purged = it->second.frames.size() + it->second.tensors.size();
        it->second.frames.clear();
        it->second.tensors.clear();
        it->second.flushFrames = 0;
        it->second.flushTensors = 0;
        if (purged > 0) {
            ReportPurgedItems(static_cast<std::uint64_t>(purged));
        }
        it->second.activeEpoch = routeEpoch;
    }
    if (it->second.eos) {
        it->second.eos = false;
        ++m_activeRouteCount;
    }
}

void GpuBatcherModule::RemoveRouteSlot(std::uint32_t routeId) {
    auto it = m_activeRoutes.find(routeId);
    if (it == m_activeRoutes.end()) {
        return;
    }
    const std::size_t purged = it->second.frames.size() + it->second.tensors.size();
    it->second.frames.clear();
    it->second.tensors.clear();
    it->second.flushFrames = 0;
    it->second.flushTensors = 0;
    if (purged > 0) {
        ReportPurgedItems(static_cast<std::uint64_t>(purged));
    }
    if (!it->second.eos && m_activeRouteCount > 0) {
        --m_activeRouteCount;
    }
    m_activeRoutes.erase(it);

    for (std::size_t idx = 0; idx < m_routeOrder.size(); ++idx) {
        if (m_routeOrder[idx] == routeId) {
            m_routeOrder.erase(m_routeOrder.begin() + static_cast<std::ptrdiff_t>(idx));
            if (m_routeOrder.empty()) {
                m_roundRobinCursor = 0;
            } else if (idx < m_roundRobinCursor) {
                --m_roundRobinCursor;
            } else if (m_roundRobinCursor >= m_routeOrder.size()) {
                m_roundRobinCursor = 0;
            }
            break;
        }
    }
}

void GpuBatcherModule::HandleRouteControl(const GpuRouteControlSignal& ctrl) {
    m_multiRouteMode = true;

    if (ctrl.kind == GpuRouteControlKind::kRouteAdded) {
        if (m_epochTracker.OnRouteAdded(ctrl.routeId, ctrl.routeEpoch)) {
            RegisterRouteSlot(ctrl.routeId, ctrl.routeEpoch);
        } else {
            LOG_WARN("GpuBatcherModule '{}': ignoring stale kRouteAdded(route={}, routeEpoch={})",
                     GetModuleName(),
                     ctrl.routeId,
                     ctrl.routeEpoch);
            ReportStaleDropped(1);
        }
        Broadcast(MakeMessage(ctrl, GetModuleName()));
        return;
    }

    if (ctrl.kind == GpuRouteControlKind::kRouteRemoved) {
        // Also purge any single-route pending items if switching from single-route mode.
        std::size_t singlePurged = 0;
        if (!m_pendingFrames.empty()) {
            const auto before = m_pendingFrames.size();
            m_pendingFrames.erase(std::remove_if(m_pendingFrames.begin(),
                                                 m_pendingFrames.end(),
                                                 [&ctrl](const GpuFrame& f) {
                                                     const FrameStamp st = f.EffectiveStamp();
                                                     return st.key.sourceId == ctrl.routeId &&
                                                            st.key.routeEpoch <= ctrl.routeEpoch;
                                                 }),
                                  m_pendingFrames.end());
            singlePurged += before - m_pendingFrames.size();
        }
        if (!m_pendingTensors.empty()) {
            const auto before = m_pendingTensors.size();
            m_pendingTensors.erase(std::remove_if(m_pendingTensors.begin(),
                                                  m_pendingTensors.end(),
                                                  [&ctrl](const GpuTensor& t) {
                                                      const FrameStamp st = t.EffectiveStamp();
                                                      return st.key.sourceId == ctrl.routeId &&
                                                             st.key.routeEpoch <= ctrl.routeEpoch;
                                                  }),
                                   m_pendingTensors.end());
            singlePurged += before - m_pendingTensors.size();
        }
        if (singlePurged > 0) {
            ReportPurgedItems(static_cast<std::uint64_t>(singlePurged));
        }

        // Persist tombstone unconditionally; only purge active slot when ctrl.routeEpoch >= activeEpoch.
        if (m_epochTracker.OnRouteRemoved(ctrl.routeId, ctrl.routeEpoch)) {
            RemoveRouteSlot(ctrl.routeId);
        }
        RefreshPartialWaitTimer(std::chrono::steady_clock::now());

        // ADR-0004: emit strictly one output per Process() call (the control signal).
        // If shrinking effectiveTargetBatch made remaining routes immediately ready for
        // a full batch, GetNextIdleDeadline() returns min() so OnIdleTimeout() emits it next.
        Broadcast(MakeMessage(ctrl, GetModuleName()));
        return;
    }
}

GpuBatcherModule::RouteSlot* GpuBatcherModule::ResolveRouteForIncomingFrame(std::uint32_t routeId,
                                                                            std::uint64_t routeEpoch,
                                                                            const char* payloadTypeName) {
    if (m_epochTracker.IsClosedOrStale(routeId, routeEpoch)) {
        ReportStaleDropped(1);
        return nullptr;
    }

    auto it = m_activeRoutes.find(routeId);
    if (it == m_activeRoutes.end()) {
        // Static-route compatibility: unannounced static frames (routeEpoch == 0)
        // outside configured routes are dropped as out-of-range.
        if (routeEpoch == 0) {
            LOG_WARN("GpuBatcherModule '{}': dropping {} with streamId {} (routeCount {})",
                     GetModuleName(),
                     payloadTypeName,
                     routeId,
                     m_routeCount);
            ReportDroppedItems(1);
            return nullptr;
        }
        // Implicit epoch advance fallback (missed kRouteAdded for a live newer epoch).
        std::uint64_t prevEpoch = 0;
        const RouteEpochVerdict verdict = m_epochTracker.EvaluateFrame(routeId, routeEpoch, &prevEpoch);
        if (verdict == RouteEpochVerdict::kDropStale) {
            ReportStaleDropped(1);
            return nullptr;
        }
        LOG_WARN("GpuBatcherModule '{}': implicit routeEpoch advance for route {} ({} -> {})",
                 GetModuleName(),
                 routeId,
                 prevEpoch,
                 routeEpoch);
        ReportImplicitAdvance(1);
        RegisterRouteSlot(routeId, routeEpoch);
        it = m_activeRoutes.find(routeId);
        return it != m_activeRoutes.end() ? &it->second : nullptr;
    }

    std::uint64_t prevEpoch = 0;
    const RouteEpochVerdict verdict = m_epochTracker.EvaluateFrame(routeId, routeEpoch, &prevEpoch);
    if (verdict == RouteEpochVerdict::kDropStale) {
        ReportStaleDropped(1);
        return nullptr;
    }
    if (verdict == RouteEpochVerdict::kImplicitAdvance) {
        LOG_WARN("GpuBatcherModule '{}': implicit routeEpoch advance for route {} ({} -> {})",
                 GetModuleName(),
                 routeId,
                 prevEpoch,
                 routeEpoch);
        ReportImplicitAdvance(1);
        RegisterRouteSlot(routeId, routeEpoch);
        it = m_activeRoutes.find(routeId);
        return it != m_activeRoutes.end() ? &it->second : nullptr;
    }
    return &it->second;
}

void GpuBatcherModule::ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) {
    if (const auto* ctrl = inputMessage.BorrowPtr<GpuRouteControlSignal>()) {
        HandleRouteControl(*ctrl);
        return;
    }

    if (m_multiRouteMode) {
        ProcessMultiRoute(inputMessage);
        return;
    }

    if (inputMessage.HasType<GpuFrame>()) {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        const FrameStamp stamp = frame.EffectiveStamp();
        if (m_epochTracker.IsClosedOrStale(stamp.key.sourceId, stamp.key.routeEpoch)) {
            ReportStaleDropped(1);
            return;
        }
        RequireInputReady(frame.readyEvent);
        if (m_pendingFrames.empty() && m_pendingTensors.empty() && m_maxWaitMs > 0) {
            m_hasPartialWaitStart = true;
            m_partialWaitStart = std::chrono::steady_clock::now();
        }
        m_pendingFrames.push_back(frame);
        if (HasPendingFlush()) {
            EmitPendingBatch(/*countPartial=*/true);
        } else if (m_pendingFrames.size() >= m_maxBatchSize) {
            EmitPendingBatch(false);
        }
        return;
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        const FrameStamp stamp = tensor.EffectiveStamp();
        if (m_epochTracker.IsClosedOrStale(stamp.key.sourceId, stamp.key.routeEpoch)) {
            ReportStaleDropped(1);
            return;
        }
        RequireInputReady(tensor.readyEvent);
        if (m_pendingFrames.empty() && m_pendingTensors.empty() && m_maxWaitMs > 0) {
            m_hasPartialWaitStart = true;
            m_partialWaitStart = std::chrono::steady_clock::now();
        }
        m_pendingTensors.push_back(tensor);
        if (HasPendingFlush()) {
            EmitPendingBatch(/*countPartial=*/true);
        } else if (m_pendingTensors.size() >= m_maxBatchSize) {
            EmitPendingBatch(false);
        }
        return;
    }

    if (inputMessage.HasType<GpuFlushSignal>() || inputMessage.HasType<GpuEosSignal>()) {
        m_singleFlushFrames = m_pendingFrames.size();
        m_singleFlushTensors = m_pendingTensors.size();
        if (HasPendingFlush()) {
            EmitPendingBatch(true);
        }
        return;
    }

    LOG_WARN(
        "GpuBatcherModule '{}': ignoring unsupported message payload ({})", GetModuleName(), inputMessage.ToString());
}

void GpuBatcherModule::ProcessMultiRoute(Message& inputMessage) {
    if (inputMessage.HasType<GpuFrame>()) {
        const auto& frame = inputMessage.Borrow<GpuFrame>();
        const FrameStamp stamp = frame.EffectiveStamp();
        const std::uint32_t routeId = stamp.key.sourceId;
        RouteSlot* slot = ResolveRouteForIncomingFrame(routeId, stamp.key.routeEpoch, "GpuFrame");
        if (!slot) {
            return;
        }
        RequireInputReady(frame.readyEvent);
        if (slot->eos) {
            slot->eos = false;
            ++m_activeRouteCount;
        }
        const std::size_t cap = RouteQueueCapacity();
        if (slot->frames.size() >= cap) {
            slot->frames.pop_front();
            LOG_WARN("GpuBatcherModule '{}': route {} queue overflow (capacity {}), dropping oldest GpuFrame",
                     GetModuleName(),
                     routeId,
                     cap);
            ReportDroppedItems(1);
            if (slot->flushFrames > 0) {
                --slot->flushFrames;
            }
        }
        slot->frames.push_back(frame);
        TryEmitMultiRouteBatch(/*forcePartial=*/HasPendingFlush());
        return;
    }

    if (inputMessage.HasType<GpuTensor>()) {
        const auto& tensor = inputMessage.Borrow<GpuTensor>();
        const FrameStamp stamp = tensor.EffectiveStamp();
        const std::uint32_t routeId = stamp.key.sourceId;
        RouteSlot* slot = ResolveRouteForIncomingFrame(routeId, stamp.key.routeEpoch, "GpuTensor");
        if (!slot) {
            return;
        }
        RequireInputReady(tensor.readyEvent);
        if (slot->eos) {
            slot->eos = false;
            ++m_activeRouteCount;
        }
        const std::size_t cap = RouteQueueCapacity();
        if (slot->tensors.size() >= cap) {
            slot->tensors.pop_front();
            LOG_WARN("GpuBatcherModule '{}': route {} queue overflow (capacity {}), dropping oldest GpuTensor",
                     GetModuleName(),
                     routeId,
                     cap);
            ReportDroppedItems(1);
            if (slot->flushTensors > 0) {
                --slot->flushTensors;
            }
        }
        slot->tensors.push_back(tensor);
        TryEmitMultiRouteBatch(/*forcePartial=*/HasPendingFlush());
        return;
    }

    if (inputMessage.HasType<GpuFlushSignal>()) {
        for (auto& entry : m_activeRoutes) {
            entry.second.flushTensors = entry.second.tensors.size();
            entry.second.flushFrames = entry.second.frames.size();
        }
        if (HasPendingFlush()) {
            TryEmitMultiRouteBatch(/*forcePartial=*/true);
        }
        return;
    }

    if (inputMessage.HasType<GpuEosSignal>()) {
        const auto& eos = inputMessage.Borrow<GpuEosSignal>();
        auto it = m_activeRoutes.find(eos.streamId);
        if (it != m_activeRoutes.end() && !it->second.eos) {
            it->second.eos = true;
            if (m_activeRouteCount > 0) {
                --m_activeRouteCount;
            }
        }
        const bool allRoutesEnded = (m_activeRouteCount == 0);
        if (allRoutesEnded) {
            for (auto& entry : m_activeRoutes) {
                entry.second.flushTensors = entry.second.tensors.size();
                entry.second.flushFrames = entry.second.frames.size();
            }
        }
        TryEmitMultiRouteBatch(/*forcePartial=*/allRoutesEnded || HasPendingFlush());
        return;
    }

    LOG_WARN(
        "GpuBatcherModule '{}': ignoring unsupported message payload ({})", GetModuleName(), inputMessage.ToString());
}

std::size_t GpuBatcherModule::TargetMultiRouteBatchSize() const {
    return std::min(m_activeRouteCount, m_maxBatchSize);
}

std::size_t GpuBatcherModule::CountReadyTensorRoutes() const {
    std::size_t ready = 0;
    for (const auto& entry : m_activeRoutes) {
        if (!entry.second.tensors.empty()) {
            ++ready;
        }
    }
    return ready;
}

std::size_t GpuBatcherModule::CountReadyFrameRoutes() const {
    std::size_t ready = 0;
    for (const auto& entry : m_activeRoutes) {
        if (!entry.second.frames.empty()) {
            ++ready;
        }
    }
    return ready;
}

bool GpuBatcherModule::HasAnyPendingMultiRoute() const {
    return CountReadyTensorRoutes() > 0 || CountReadyFrameRoutes() > 0;
}

void GpuBatcherModule::RefreshPartialWaitTimer(std::chrono::steady_clock::time_point now) {
    if (HasAnyPendingMultiRoute()) {
        m_hasPartialWaitStart = true;
        m_partialWaitStart = now;
    } else {
        m_hasPartialWaitStart = false;
    }
}

void GpuBatcherModule::TryEmitMultiRouteBatch(bool forcePartial) {
    const std::size_t readyTensors = CountReadyTensorRoutes();
    const std::size_t readyFrames = CountReadyFrameRoutes();

    if (readyTensors == 0 && readyFrames == 0) {
        m_hasPartialWaitStart = false;
        return;
    }

    const std::size_t targetBatch = TargetMultiRouteBatchSize();
    const auto now = std::chrono::steady_clock::now();

    if (HasPendingFlush()) {
        if (HasPendingFlushTensors()) {
            EmitMultiRouteTensorBatch(readyTensors);
        } else if (HasPendingFlushFrames()) {
            EmitMultiRouteFrameBatch(readyFrames);
        }
        RefreshPartialWaitTimer(now);
        return;
    }

    if (targetBatch > 0 && readyTensors >= targetBatch) {
        EmitMultiRouteTensorBatch(targetBatch);
        RefreshPartialWaitTimer(now);
        return;
    }
    if (targetBatch > 0 && readyFrames >= targetBatch) {
        EmitMultiRouteFrameBatch(targetBatch);
        RefreshPartialWaitTimer(now);
        return;
    }

    if (forcePartial) {
        if (readyTensors > 0) {
            EmitMultiRouteTensorBatch(readyTensors);
        } else {
            EmitMultiRouteFrameBatch(readyFrames);
        }
        RefreshPartialWaitTimer(now);
        return;
    }

    if (m_maxWaitMs <= 0) {
        return;
    }

    if (!m_hasPartialWaitStart) {
        m_hasPartialWaitStart = true;
        m_partialWaitStart = now;
        return;
    }

    if (now - m_partialWaitStart >= std::chrono::milliseconds(m_maxWaitMs)) {
        if (readyTensors > 0) {
            EmitMultiRouteTensorBatch(readyTensors);
        } else {
            EmitMultiRouteFrameBatch(readyFrames);
        }
        RefreshPartialWaitTimer(now);
    }
}

void GpuBatcherModule::EmitMultiRouteTensorBatch(std::size_t maxItems) {
    const std::size_t totalRoutes = m_routeOrder.size();
    const std::size_t targetBatch = TargetMultiRouteBatchSize();
    const std::size_t maxCap = std::min(totalRoutes, m_maxBatchSize);
    const std::size_t limit = std::min(maxItems, maxCap);
    if (limit == 0 || totalRoutes == 0) {
        return;
    }

    GpuBatch batch;
    batch.hasRouteIds = true;
    batch.items.reserve(limit);

    std::size_t lastTakenIdx = m_roundRobinCursor % totalRoutes;
    bool tookAny = false;
    for (std::size_t offset = 0; offset < totalRoutes && batch.items.size() < limit; ++offset) {
        const std::size_t idx = (m_roundRobinCursor + offset) % totalRoutes;
        const std::uint32_t routeId = m_routeOrder[idx];
        auto it = m_activeRoutes.find(routeId);
        if (it == m_activeRoutes.end() || it->second.tensors.empty()) {
            continue;
        }
        GpuTensor tensor = std::move(it->second.tensors.front());
        it->second.tensors.pop_front();
        if (it->second.flushTensors > 0) {
            --it->second.flushTensors;
        }
        batch.items.push_back(GpuBatchItem::FromTensor(std::move(tensor), routeId));
        lastTakenIdx = idx;
        tookAny = true;
    }
    const std::size_t itemCount = batch.Size();
    if (!tookAny || itemCount == 0) {
        return;
    }
    m_roundRobinCursor = (lastTakenIdx + 1u) % totalRoutes;
    batch.batchId = ++m_nextBatchId;
    batch.readyEvent = RecordOutputReady();

    Broadcast(MakeMessage(std::move(batch), GetModuleName()));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
        if (itemCount < targetBatch) {
            ctx->GetMetrics().IncrementCounter(m_metricPartialBatchesTotal, 1);
        }
    }
}

void GpuBatcherModule::EmitMultiRouteFrameBatch(std::size_t maxItems) {
    const std::size_t totalRoutes = m_routeOrder.size();
    const std::size_t targetBatch = TargetMultiRouteBatchSize();
    const std::size_t maxCap = std::min(totalRoutes, m_maxBatchSize);
    const std::size_t limit = std::min(maxItems, maxCap);
    if (limit == 0 || totalRoutes == 0) {
        return;
    }

    GpuBatch batch;
    batch.hasRouteIds = true;
    batch.items.reserve(limit);

    std::size_t lastTakenIdx = m_roundRobinCursor % totalRoutes;
    bool tookAny = false;
    for (std::size_t offset = 0; offset < totalRoutes && batch.items.size() < limit; ++offset) {
        const std::size_t idx = (m_roundRobinCursor + offset) % totalRoutes;
        const std::uint32_t routeId = m_routeOrder[idx];
        auto it = m_activeRoutes.find(routeId);
        if (it == m_activeRoutes.end() || it->second.frames.empty()) {
            continue;
        }
        GpuFrame frame = std::move(it->second.frames.front());
        it->second.frames.pop_front();
        if (it->second.flushFrames > 0) {
            --it->second.flushFrames;
        }
        batch.items.push_back(GpuBatchItem::FromFrame(std::move(frame), routeId));
        lastTakenIdx = idx;
        tookAny = true;
    }
    const std::size_t itemCount = batch.Size();
    if (!tookAny || itemCount == 0) {
        return;
    }
    m_roundRobinCursor = (lastTakenIdx + 1u) % totalRoutes;
    batch.batchId = ++m_nextBatchId;
    batch.readyEvent = RecordOutputReady();

    Broadcast(MakeMessage(std::move(batch), GetModuleName()));

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
        if (itemCount < targetBatch) {
            ctx->GetMetrics().IncrementCounter(m_metricPartialBatchesTotal, 1);
        }
    }
}

std::size_t GpuBatcherModule::RouteQueueCapacity() const {
    return std::max<std::size_t>(m_maxBatchSize, 4);
}

void GpuBatcherModule::ReportDroppedItems(std::uint64_t count) {
    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricDroppedItemsTotal, count);
    }
}

void GpuBatcherModule::ReportAbandonedItems(std::uint64_t count) {
    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricAbandonedOnStopTotal, count);
    }
}

void GpuBatcherModule::ReportStaleDropped(std::uint64_t count) {
    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricStaleRouteEpochDroppedTotal, count);
    }
}

void GpuBatcherModule::ReportImplicitAdvance(std::uint64_t count) {
    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricImplicitRouteEpochAdvanceTotal, count);
    }
}

void GpuBatcherModule::ReportPurgedItems(std::uint64_t count) {
    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricPurgedRouteItemsTotal, count);
    }
}

void GpuBatcherModule::EmitPendingBatch(bool countPartial) {
    GpuBatch batch;
    batch.batchId = ++m_nextBatchId;
    batch.hasRouteIds = false;
    batch.items.reserve(m_pendingFrames.size() + m_pendingTensors.size());
    for (std::size_t i = 0; i < m_pendingFrames.size(); ++i) {
        const std::uint32_t route = m_pendingFrames[i].streamId;
        batch.items.push_back(GpuBatchItem::FromFrame(std::move(m_pendingFrames[i]), route));
    }
    m_pendingFrames.clear();
    for (std::size_t i = 0; i < m_pendingTensors.size(); ++i) {
        const std::uint32_t route = m_pendingTensors[i].streamId;
        batch.items.push_back(GpuBatchItem::FromTensor(std::move(m_pendingTensors[i]), route));
    }
    m_pendingTensors.clear();
    m_hasPartialWaitStart = false;
    batch.readyEvent = RecordOutputReady();

    const std::size_t itemCount = batch.Size();
    Broadcast(MakeMessage(std::move(batch), GetModuleName()));
    m_singleFlushFrames = 0;
    m_singleFlushTensors = 0;

    auto ctx = GetContext();
    if (ctx) {
        ctx->GetMetrics().IncrementCounter(m_metricBatchesTotal, 1);
        ctx->GetMetrics().IncrementCounter(m_metricItemsTotal, static_cast<std::uint64_t>(itemCount));
        if (countPartial && itemCount < m_maxBatchSize) {
            ctx->GetMetrics().IncrementCounter(m_metricPartialBatchesTotal, 1);
        }
    }
}

}  // namespace gpu
}  // namespace nexusflow

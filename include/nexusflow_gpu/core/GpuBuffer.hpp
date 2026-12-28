#ifndef NEXUSFLOW_GPU_CORE_GPU_BUFFER_HPP
#define NEXUSFLOW_GPU_CORE_GPU_BUFFER_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace nexusflow {
namespace gpu {

class GpuEvent;
class GpuStream;

enum class MemoryType {
    kDevice = 0,
    kPinnedHost,
    kManaged,
};

/// Owning handle to a GPU (or pinned/managed) memory allocation.
///
/// Designed to be held via std::shared_ptr inside NexusFlow Message payloads:
/// - Copying a Message shares the std::shared_ptr (zero device memory copy).
/// - Explicit deep copy goes through GpuBuffer::Clone() (invoked by CloneAble<T>).
/// - Custom deleters allow transparent integration with GpuMemoryPool in Phase 2.
class GpuBuffer {
public:
    using Deleter = std::function<void(void*)>;
    using CompletionDeleter = std::function<void(void*, std::vector<std::shared_ptr<GpuEvent>>&&)>;

    /// Allocates @p bytes on @p deviceId with the specified @p type.
    /// Returns nullptr on failure or if bytes == 0.
    static std::shared_ptr<GpuBuffer> Allocate(std::size_t bytes,
                                               int deviceId = 0,
                                               MemoryType type = MemoryType::kDevice);

    /// Wraps an externally owned pointer (e.g., from a memory pool or NVDEC surface).
    static std::shared_ptr<GpuBuffer> WrapExternal(void* ptr,
                                                   std::size_t bytes,
                                                   int deviceId,
                                                   MemoryType type,
                                                   Deleter deleter);

    /// Wraps an externally owned pointer with a completion-aware deleter that
    /// receives all attached GPU completion events when the last shared_ptr dies.
    static std::shared_ptr<GpuBuffer> WrapExternal(void* ptr,
                                                   std::size_t bytes,
                                                   int deviceId,
                                                   MemoryType type,
                                                   CompletionDeleter completionDeleter);

    ~GpuBuffer();

    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    /// Attaches a GPU completion event that must finish before this buffer's
    /// underlying memory can be recycled or freed. Thread-safe.
    void AttachCompletionEvent(std::shared_ptr<GpuEvent> event);

    /// Returns the number of completion events currently attached to this buffer.
    std::size_t CompletionEventCount() const;

    /// Removes an attached completion event by exact event pointer once that
    /// event has completed (QueryStatus() reports ready). Pending or errored
    /// events remain attached so buffer reuse stays blocked. Returns true iff
    /// the matching event was found and removed. Thread-safe; callers must not
    /// re-record an event after attaching it.
    bool RemoveCompletionEvent(const std::shared_ptr<GpuEvent>& event);

    /// Copies @p bytes from host memory @p src into this buffer.
    /// When @p stream is non-null, executes asynchronously on @p stream.
    bool CopyFromHost(const void* src, std::size_t bytes, const GpuStream* stream = nullptr);

    /// Copies @p bytes from this buffer into host memory @p dst.
    /// When @p stream is non-null, executes asynchronously on @p stream.
    bool CopyToHost(void* dst, std::size_t bytes, const GpuStream* stream = nullptr) const;

    /// Copies data from @p src into this buffer (must have SizeBytes() >= src.SizeBytes()).
    bool CopyFrom(const GpuBuffer& src, const GpuStream* stream = nullptr);

    /// Allocates an independent buffer of the same size/type/device and copies contents.
    std::shared_ptr<GpuBuffer> Clone(const GpuStream* stream = nullptr) const;

    void* Data() { return m_ptr; }
    const void* Data() const { return m_ptr; }
    std::size_t SizeBytes() const { return m_sizeBytes; }
    int DeviceId() const { return m_deviceId; }
    MemoryType Type() const { return m_type; }
    std::uint64_t Id() const { return m_id; }
    bool IsValid() const { return m_ptr != nullptr && m_sizeBytes > 0; }

private:
    GpuBuffer(void* ptr, std::size_t bytes, int deviceId, MemoryType type, Deleter deleter);
    GpuBuffer(void* ptr, std::size_t bytes, int deviceId, MemoryType type, CompletionDeleter completionDeleter);

    static std::uint64_t NextBufferId();

    void* m_ptr = nullptr;
    std::size_t m_sizeBytes = 0;
    int m_deviceId = 0;
    MemoryType m_type = MemoryType::kDevice;
    std::uint64_t m_id = 0;
    Deleter m_deleter;
    CompletionDeleter m_completionDeleter;
    mutable std::mutex m_eventsMutex;
    std::vector<std::shared_ptr<GpuEvent>> m_completionEvents;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_CORE_GPU_BUFFER_HPP

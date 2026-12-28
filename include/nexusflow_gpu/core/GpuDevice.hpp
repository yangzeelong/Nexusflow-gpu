#ifndef NEXUSFLOW_GPU_CORE_GPU_DEVICE_HPP
#define NEXUSFLOW_GPU_CORE_GPU_DEVICE_HPP

#include <cstddef>
#include <string>

namespace nexusflow {
namespace gpu {

/// Basic hardware or mock device properties.
struct GpuDeviceInfo {
    int deviceId = -1;
    std::string name;
    std::size_t totalMemoryBytes = 0;
    int computeMajor = 0;
    int computeMinor = 0;
    bool isMock = true;
};

/// Device management helpers. Works in both CUDA and CPU-mock builds.
class GpuDevice {
public:
    /// Number of available devices (real CUDA devices when NF_GPU_HAS_CUDA=1,
    /// or 1 virtual mock device when NF_GPU_HAS_CUDA=0).
    static int GetDeviceCount();

    /// True only when compiled with CUDA support and at least one CUDA device is present.
    static bool HasHardwareDevice();

    /// Binds the calling thread to @p deviceId.
    static bool SetCurrentDevice(int deviceId);

    /// Returns the device currently bound to the calling thread.
    static int GetCurrentDevice();

    /// Queries properties for @p deviceId.
    static GpuDeviceInfo GetDeviceInfo(int deviceId);
};

/// RAII guard that binds @p deviceId on construction and restores the previous
/// device on destruction.
class ScopedDeviceGuard {
public:
    explicit ScopedDeviceGuard(int deviceId);
    ~ScopedDeviceGuard();

    ScopedDeviceGuard(const ScopedDeviceGuard&) = delete;
    ScopedDeviceGuard& operator=(const ScopedDeviceGuard&) = delete;

    bool IsValid() const { return m_valid; }

private:
    int m_previousDeviceId = 0;
    bool m_switched = false;
    bool m_valid = false;
};

}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_CORE_GPU_DEVICE_HPP

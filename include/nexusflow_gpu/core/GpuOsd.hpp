#ifndef NEXUSFLOW_GPU_CORE_GPU_OSD_HPP
#define NEXUSFLOW_GPU_CORE_GPU_OSD_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nexusflow {
namespace gpu {

class GpuBuffer;
class GpuStream;

/// BGR + Alpha color (a = 255 is fully opaque, a = 0 is fully transparent).
struct OsdColor {
    std::uint8_t b = 0;
    std::uint8_t g = 0;
    std::uint8_t r = 0;
    std::uint8_t a = 255;
};

/// Axis-aligned rectangle OSD primitive.
/// When @ref filled is true, draws a solid or alpha-blended filled box;
/// otherwise draws a hollow border of @ref thickness pixels.
struct OsdRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    int thickness = 2;
    OsdColor color;
    bool filled = false;
};

/// Line segment OSD primitive (used for grid dividers and pose skeletons).
struct OsdLine {
    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;
    int thickness = 1;
    OsdColor color;
};

/// Location and advance of one glyph inside an @ref OsdGlyphAtlas.
struct OsdGlyphMetric {
    int atlasX = 0;
    int atlasY = 0;
    int width = 0;
    int height = 0;
    int advanceX = 0;
};

/// Single-channel 8-bit alpha glyph atlas keyed by Unicode codepoint.
///
/// Built-in factory @ref CreateBuiltinAscii() provides a zero-dependency 8x16
/// ASCII atlas (0x20..0x7E). Future Chinese/Unicode support only needs a
/// FreeType provider populating this same struct; the GPU renderer and CUDA
/// kernels require zero changes.
struct OsdGlyphAtlas {
    int width = 0;
    int height = 0;
    int lineHeight = 0;
    std::vector<std::uint8_t> pixels;
    std::unordered_map<std::uint32_t, OsdGlyphMetric> glyphs;

    bool IsValid() const {
        return width > 0 && height > 0 && lineHeight > 0 &&
               pixels.size() >= static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    }

    /// Creates a built-in 8x16 ASCII glyph atlas covering visible characters
    /// 0x20..0x7E with zero external dependencies.
    static OsdGlyphAtlas CreateBuiltinAscii();
};

/// UTF-8 text OSD primitive rendered by looking up decoded Unicode codepoints
/// in the renderer's @ref OsdGlyphAtlas.
struct OsdText {
    int x = 0;
    int y = 0;
    std::string utf8Text;
    OsdColor textColor;
    OsdColor bgColor;
    bool drawBg = false;
};

/// Cross-platform GPU OSD renderer for packed BGR24 canvases.
///
/// Uploads the glyph atlas once during @ref Init() and reuses internal device
/// command staging buffers across frames. When CUDA is enabled and the target
/// canvas resides in device memory on the initialized device, all primitives
/// execute asynchronously on @p stream in deterministic submission order;
/// otherwise a semantically identical CPU fallback is used.
///
/// @note Single-stream affinity: a @ref GpuOsdRenderer instance is designed to
/// be driven from a single @ref GpuStream on its initialized device. If a
/// subsequent @ref Render() call passes a different stream handle, the renderer
/// logs a warning and synchronizes the device before reusing staging buffers to
/// prevent cross-stream data races.
class GpuOsdRenderer {
public:
    GpuOsdRenderer() = default;
    ~GpuOsdRenderer();

    GpuOsdRenderer(const GpuOsdRenderer&) = delete;
    GpuOsdRenderer& operator=(const GpuOsdRenderer&) = delete;

    /// Initializes the renderer and uploads @p atlas to device memory on @p deviceId.
    /// Fails if @p stream is not bound to @p deviceId.
    bool Init(int deviceId, const OsdGlyphAtlas& atlas, GpuStream& stream);

    /// Draws @p rects, @p lines, and @p texts onto BGR24 @p canvas asynchronously on @p stream.
    bool Render(GpuBuffer& canvas,
                int canvasWidth,
                int canvasHeight,
                std::size_t canvasPitch,
                const std::vector<OsdRect>& rects,
                const std::vector<OsdLine>& lines,
                const std::vector<OsdText>& texts,
                GpuStream& stream);

    /// Releases all GPU resources held by this renderer. Caller must ensure the
    /// stream used by prior @ref Render() calls is idle before calling Reset().
    void Reset();

    bool IsInitialized() const { return m_initialized; }

private:
    bool EnsureStagingBuffer(std::shared_ptr<GpuBuffer>& buf,
                             std::size_t requiredBytes,
                             GpuStream& stream);

    bool m_initialized = false;
    int m_deviceId = 0;
    bool m_hasLastRenderStream = false;
    void* m_lastRenderStreamHandle = nullptr;
    OsdGlyphAtlas m_atlas;
    std::shared_ptr<GpuBuffer> m_deviceAtlas;
    std::shared_ptr<GpuBuffer> m_rectStaging;
    std::shared_ptr<GpuBuffer> m_lineStaging;
    std::shared_ptr<GpuBuffer> m_glyphStaging;
};

} // namespace gpu
} // namespace nexusflow

#endif // NEXUSFLOW_GPU_CORE_GPU_OSD_HPP

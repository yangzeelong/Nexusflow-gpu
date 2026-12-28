#include <nexusflow_gpu/core/GpuBuffer.hpp>
#include <nexusflow_gpu/core/GpuDevice.hpp>
#include <nexusflow_gpu/core/GpuOsd.hpp>
#include <nexusflow_gpu/core/GpuStream.hpp>

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if NF_GPU_HAS_CUDA
#include "../cuda/GpuKernels.hpp"

#include <cuda_runtime.h>
#endif

namespace nexusflow {
namespace gpu {

namespace {

// Classic 8x8 bitmap font for printable ASCII 0x20..0x7E (95 glyphs).
// Bit 7 (0x80) is the leftmost pixel, bit 0 (0x01) is the rightmost pixel.
// Expanded vertically 2x into crisp 8x16 cells in OsdGlyphAtlas::CreateBuiltinAscii().
const std::uint8_t kAscii8x8[95][8] = {
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},  // 0x20 ' '
    {0x18, 0x3C, 0x3C, 0x18, 0x18, 0x00, 0x18, 0x00},  // 0x21 '!'
    {0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00},  // 0x22 '"'
    {0x6C, 0x6C, 0xFE, 0x6C, 0xFE, 0x6C, 0x6C, 0x00},  // 0x23 '#'
    {0x18, 0x7E, 0xC0, 0x7C, 0x06, 0xFC, 0x18, 0x00},  // 0x24 '$'
    {0xC6, 0xCC, 0x18, 0x30, 0x60, 0xCC, 0x86, 0x00},  // 0x25 '%'
    {0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00},  // 0x26 '&'
    {0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00},  // 0x27 '\''
    {0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00},  // 0x28 '('
    {0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00},  // 0x29 ')'
    {0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00},  // 0x2A '*'
    {0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00},  // 0x2B '+'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30},  // 0x2C ','
    {0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00},  // 0x2D '-'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00},  // 0x2E '.'
    {0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00},  // 0x2F '/'
    {0x7C, 0xC6, 0xCE, 0xD6, 0xE6, 0xC6, 0x7C, 0x00},  // 0x30 '0'
    {0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00},  // 0x31 '1'
    {0x7C, 0xC6, 0x06, 0x1C, 0x30, 0x66, 0xFE, 0x00},  // 0x32 '2'
    {0x7C, 0xC6, 0x06, 0x3C, 0x06, 0xC6, 0x7C, 0x00},  // 0x33 '3'
    {0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x1E, 0x00},  // 0x34 '4'
    {0xFE, 0xC0, 0xFC, 0x06, 0x06, 0xC6, 0x7C, 0x00},  // 0x35 '5'
    {0x38, 0x60, 0xC0, 0xFC, 0xC6, 0xC6, 0x7C, 0x00},  // 0x36 '6'
    {0xFE, 0xC6, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00},  // 0x37 '7'
    {0x7C, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0x7C, 0x00},  // 0x38 '8'
    {0x7C, 0xC6, 0xC6, 0x7E, 0x06, 0x0C, 0x78, 0x00},  // 0x39 '9'
    {0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00},  // 0x3A ':'
    {0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30},  // 0x3B ';'
    {0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00},  // 0x3C '<'
    {0x00, 0x00, 0x7E, 0x00, 0x00, 0x7E, 0x00, 0x00},  // 0x3D '='
    {0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00},  // 0x3E '>'
    {0x7C, 0xC6, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x00},  // 0x3F '?'
    {0x7C, 0xC6, 0xDE, 0xDE, 0xDE, 0xC0, 0x78, 0x00},  // 0x40 '@'
    {0x38, 0x6C, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00},  // 0x41 'A'
    {0xFC, 0x66, 0x66, 0x7C, 0x66, 0x66, 0xFC, 0x00},  // 0x42 'B'
    {0x3C, 0x66, 0xC0, 0xC0, 0xC0, 0x66, 0x3C, 0x00},  // 0x43 'C'
    {0xF8, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0xF8, 0x00},  // 0x44 'D'
    {0xFE, 0x62, 0x68, 0x78, 0x68, 0x62, 0xFE, 0x00},  // 0x45 'E'
    {0xFE, 0x62, 0x68, 0x78, 0x68, 0x60, 0xF0, 0x00},  // 0x46 'F'
    {0x3C, 0x66, 0xC0, 0xC0, 0xCE, 0x66, 0x3E, 0x00},  // 0x47 'G'
    {0xC6, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00},  // 0x48 'H'
    {0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00},  // 0x49 'I'
    {0x1E, 0x0C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78, 0x00},  // 0x4A 'J'
    {0xE6, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0xE6, 0x00},  // 0x4B 'K'
    {0xF0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xFE, 0x00},  // 0x4C 'L'
    {0xC6, 0xEE, 0xFE, 0xFE, 0xD6, 0xC6, 0xC6, 0x00},  // 0x4D 'M'
    {0xC6, 0xE6, 0xF6, 0xDE, 0xCE, 0xC6, 0xC6, 0x00},  // 0x4E 'N'
    {0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00},  // 0x4F 'O'
    {0xFC, 0x66, 0x66, 0x7C, 0x60, 0x60, 0xF0, 0x00},  // 0x50 'P'
    {0x7C, 0xC6, 0xC6, 0xC6, 0xD6, 0xDE, 0x7C, 0x0E},  // 0x51 'Q'
    {0xFC, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0xE6, 0x00},  // 0x52 'R'
    {0x7C, 0xC6, 0x60, 0x38, 0x0C, 0xC6, 0x7C, 0x00},  // 0x53 'S'
    {0x7E, 0x5A, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00},  // 0x54 'T'
    {0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00},  // 0x55 'U'
    {0xC6, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00},  // 0x56 'V'
    {0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00},  // 0x57 'W'
    {0xC6, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0xC6, 0x00},  // 0x58 'X'
    {0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x00},  // 0x59 'Y'
    {0xFE, 0xC6, 0x8C, 0x18, 0x32, 0x66, 0xFE, 0x00},  // 0x5A 'Z'
    {0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00},  // 0x5B '['
    {0xC0, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x02, 0x00},  // 0x5C '\\'
    {0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00},  // 0x5D ']'
    {0x10, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00, 0x00},  // 0x5E '^'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF},  // 0x5F '_'
    {0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00},  // 0x60 '`'
    {0x00, 0x00, 0x78, 0x0C, 0x7C, 0xCC, 0x76, 0x00},  // 0x61 'a'
    {0xE0, 0x60, 0x7C, 0x66, 0x66, 0x66, 0xDC, 0x00},  // 0x62 'b'
    {0x00, 0x00, 0x7C, 0xC6, 0xC0, 0xC6, 0x7C, 0x00},  // 0x63 'c'
    {0x1C, 0x0C, 0x7C, 0xCC, 0xCC, 0xCC, 0x76, 0x00},  // 0x64 'd'
    {0x00, 0x00, 0x7C, 0xC6, 0xFE, 0xC0, 0x7C, 0x00},  // 0x65 'e'
    {0x38, 0x6C, 0x60, 0xF8, 0x60, 0x60, 0xF0, 0x00},  // 0x66 'f'
    {0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0xF8},  // 0x67 'g'
    {0xE0, 0x60, 0x6C, 0x76, 0x66, 0x66, 0xE6, 0x00},  // 0x68 'h'
    {0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00},  // 0x69 'i'
    {0x06, 0x00, 0x0E, 0x06, 0x06, 0x66, 0x66, 0x3C},  // 0x6A 'j'
    {0xE0, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0xE6, 0x00},  // 0x6B 'k'
    {0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00},  // 0x6C 'l'
    {0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xD6, 0xC6, 0x00},  // 0x6D 'm'
    {0x00, 0x00, 0xDC, 0x66, 0x66, 0x66, 0x66, 0x00},  // 0x6E 'n'
    {0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0x00},  // 0x6F 'o'
    {0x00, 0x00, 0xDC, 0x66, 0x66, 0x7C, 0x60, 0xF0},  // 0x70 'p'
    {0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x1E},  // 0x71 'q'
    {0x00, 0x00, 0xDC, 0x76, 0x60, 0x60, 0xF0, 0x00},  // 0x72 'r'
    {0x00, 0x00, 0x7C, 0xC0, 0x7C, 0x06, 0xFC, 0x00},  // 0x73 's'
    {0x30, 0x30, 0xFC, 0x30, 0x30, 0x36, 0x1C, 0x00},  // 0x74 't'
    {0x00, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0x76, 0x00},  // 0x75 'u'
    {0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x00},  // 0x76 'v'
    {0x00, 0x00, 0xC6, 0xD6, 0xD6, 0xFE, 0x6C, 0x00},  // 0x77 'w'
    {0x00, 0x00, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0x00},  // 0x78 'x'
    {0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0xFC},  // 0x79 'y'
    {0x00, 0x00, 0xFE, 0x8C, 0x18, 0x32, 0xFE, 0x00},  // 0x7A 'z'
    {0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00},  // 0x7B '{'
    {0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00},  // 0x7C '|'
    {0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00},  // 0x7D '}'
    {0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},  // 0x7E '~'
};

struct CpuRectCmd {
    int x;
    int y;
    int width;
    int height;
    int thickness;
    std::uint8_t b;
    std::uint8_t g;
    std::uint8_t r;
    std::uint8_t a;
    std::uint8_t filled;
};

struct CpuLineCmd {
    int x1;
    int y1;
    int x2;
    int y2;
    int thickness;
    std::uint8_t b;
    std::uint8_t g;
    std::uint8_t r;
    std::uint8_t a;
};

struct CpuGlyphCmd {
    int dstX;
    int dstY;
    int atlasX;
    int atlasY;
    int width;
    int height;
    std::uint8_t b;
    std::uint8_t g;
    std::uint8_t r;
    std::uint8_t a;
};

/// Decodes the next UTF-8 codepoint from @p text starting at @p pos per RFC 3629.
/// Rejects overlong encodings, UTF-16 surrogates (U+D800..U+DFFF), and values
/// above U+10FFFF. Advances @p pos by at least 1 byte; invalid sequences yield '?'.
bool DecodeNextUtf8(const std::string& text, std::size_t& pos, std::uint32_t& codepoint) {
    if (pos >= text.size()) {
        return false;
    }
    const std::uint8_t c0 = static_cast<std::uint8_t>(text[pos]);
    if (c0 < 0x80u) {
        codepoint = c0;
        pos += 1u;
        return true;
    }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1u < text.size()) {
        const std::uint8_t c1 = static_cast<std::uint8_t>(text[pos + 1u]);
        if ((c1 & 0xC0u) == 0x80u) {
            const std::uint32_t cp =
                (static_cast<std::uint32_t>(c0 & 0x1Fu) << 6) | static_cast<std::uint32_t>(c1 & 0x3Fu);
            if (cp >= 0x80u) {
                codepoint = cp;
                pos += 2u;
                return true;
            }
        }
    } else if ((c0 & 0xF0u) == 0xE0u && pos + 2u < text.size()) {
        const std::uint8_t c1 = static_cast<std::uint8_t>(text[pos + 1u]);
        const std::uint8_t c2 = static_cast<std::uint8_t>(text[pos + 2u]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            const std::uint32_t cp = (static_cast<std::uint32_t>(c0 & 0x0Fu) << 12) |
                                     (static_cast<std::uint32_t>(c1 & 0x3Fu) << 6) |
                                     static_cast<std::uint32_t>(c2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) {
                codepoint = cp;
                pos += 3u;
                return true;
            }
        }
    } else if ((c0 & 0xF8u) == 0xF0u && pos + 3u < text.size()) {
        const std::uint8_t c1 = static_cast<std::uint8_t>(text[pos + 1u]);
        const std::uint8_t c2 = static_cast<std::uint8_t>(text[pos + 2u]);
        const std::uint8_t c3 = static_cast<std::uint8_t>(text[pos + 3u]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            const std::uint32_t cp =
                (static_cast<std::uint32_t>(c0 & 0x07u) << 18) | (static_cast<std::uint32_t>(c1 & 0x3Fu) << 12) |
                (static_cast<std::uint32_t>(c2 & 0x3Fu) << 6) | static_cast<std::uint32_t>(c3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                codepoint = cp;
                pos += 4u;
                return true;
            }
        }
    }
    codepoint = static_cast<std::uint32_t>('?');
    pos += 1u;
    return true;
}

// Exact round-half-away-from-zero of (delta * s / steps), identical to CUDA kernel.
inline long long ScaleStepRoundCpu(long long delta, long long s, long long steps) {
    const bool neg = (delta < 0LL);
    const unsigned long long absDelta = static_cast<unsigned long long>(neg ? -delta : delta);
    const unsigned long long us = static_cast<unsigned long long>(s);
    const unsigned long long usteps = static_cast<unsigned long long>(steps);
    const unsigned long long q = (absDelta * us + (usteps >> 1u)) / usteps;
    return neg ? -static_cast<long long>(q) : static_cast<long long>(q);
}

inline void BlendBgr24PixelCpu(std::uint8_t* canvas,
                               int canvasWidth,
                               int canvasHeight,
                               std::size_t canvasPitchBytes,
                               int x,
                               int y,
                               std::uint8_t b,
                               std::uint8_t g,
                               std::uint8_t r,
                               std::uint8_t a) {
    if (a == 0u || x < 0 || y < 0 || x >= canvasWidth || y >= canvasHeight) {
        return;
    }
    std::uint8_t* px = canvas + static_cast<std::size_t>(y) * canvasPitchBytes + static_cast<std::size_t>(x) * 3u;
    if (a == 255u) {
        px[0] = b;
        px[1] = g;
        px[2] = r;
        return;
    }
    const unsigned int alpha = static_cast<unsigned int>(a);
    const unsigned int invAlpha = 255u - alpha;
    px[0] = static_cast<std::uint8_t>(
        (static_cast<unsigned int>(b) * alpha + static_cast<unsigned int>(px[0]) * invAlpha + 127u) / 255u);
    px[1] = static_cast<std::uint8_t>(
        (static_cast<unsigned int>(g) * alpha + static_cast<unsigned int>(px[1]) * invAlpha + 127u) / 255u);
    px[2] = static_cast<std::uint8_t>(
        (static_cast<unsigned int>(r) * alpha + static_cast<unsigned int>(px[2]) * invAlpha + 127u) / 255u);
}

inline void FillClippedStripCpu(std::uint8_t* canvas,
                                int canvasWidth,
                                int canvasHeight,
                                std::size_t canvasPitchBytes,
                                long long x0,
                                long long y0,
                                long long x1,
                                long long y1,
                                std::uint8_t b,
                                std::uint8_t g,
                                std::uint8_t r,
                                std::uint8_t a) {
    const long long cx0 = std::max(0LL, x0);
    const long long cy0 = std::max(0LL, y0);
    const long long cx1 = std::min(static_cast<long long>(canvasWidth), x1);
    const long long cy1 = std::min(static_cast<long long>(canvasHeight), y1);
    if (cx0 >= cx1 || cy0 >= cy1) {
        return;
    }
    const int ix0 = static_cast<int>(cx0);
    const int iy0 = static_cast<int>(cy0);
    const int ix1 = static_cast<int>(cx1);
    const int iy1 = static_cast<int>(cy1);
    for (int py = iy0; py < iy1; ++py) {
        for (int px = ix0; px < ix1; ++px) {
            BlendBgr24PixelCpu(canvas, canvasWidth, canvasHeight, canvasPitchBytes, px, py, b, g, r, a);
        }
    }
}

void DrawRectsCpu(std::uint8_t* canvas,
                  int canvasWidth,
                  int canvasHeight,
                  std::size_t canvasPitchBytes,
                  const std::vector<CpuRectCmd>& rects) {
    for (const CpuRectCmd& cmd : rects) {
        if (cmd.width <= 0 || cmd.height <= 0 || cmd.a == 0u) {
            continue;
        }
        const long long x0 = static_cast<long long>(cmd.x);
        const long long y0 = static_cast<long long>(cmd.y);
        const long long x1 = x0 + static_cast<long long>(cmd.width);
        const long long y1 = y0 + static_cast<long long>(cmd.height);
        const long long t = cmd.thickness > 0 ? static_cast<long long>(cmd.thickness) : 1LL;
        if (cmd.filled != 0u || 2LL * t >= static_cast<long long>(cmd.width) ||
            2LL * t >= static_cast<long long>(cmd.height)) {
            FillClippedStripCpu(
                canvas, canvasWidth, canvasHeight, canvasPitchBytes, x0, y0, x1, y1, cmd.b, cmd.g, cmd.r, cmd.a);
            continue;
        }
        FillClippedStripCpu(
            canvas, canvasWidth, canvasHeight, canvasPitchBytes, x0, y0, x1, y0 + t, cmd.b, cmd.g, cmd.r, cmd.a);
        FillClippedStripCpu(
            canvas, canvasWidth, canvasHeight, canvasPitchBytes, x0, y1 - t, x1, y1, cmd.b, cmd.g, cmd.r, cmd.a);
        FillClippedStripCpu(canvas,
                            canvasWidth,
                            canvasHeight,
                            canvasPitchBytes,
                            x0,
                            y0 + t,
                            x0 + t,
                            y1 - t,
                            cmd.b,
                            cmd.g,
                            cmd.r,
                            cmd.a);
        FillClippedStripCpu(canvas,
                            canvasWidth,
                            canvasHeight,
                            canvasPitchBytes,
                            x1 - t,
                            y0 + t,
                            x1,
                            y1 - t,
                            cmd.b,
                            cmd.g,
                            cmd.r,
                            cmd.a);
    }
}

void DrawLinesCpu(std::uint8_t* canvas,
                  int canvasWidth,
                  int canvasHeight,
                  std::size_t canvasPitchBytes,
                  const std::vector<CpuLineCmd>& lines) {
    for (const CpuLineCmd& cmd : lines) {
        if (cmd.a == 0u) {
            continue;
        }
        const long long t = cmd.thickness > 0 ? static_cast<long long>(cmd.thickness) : 1LL;
        const long long halfNeg = (t - 1LL) / 2LL;
        const long long halfPos = t - 1LL - halfNeg;
        const long long x1 = static_cast<long long>(cmd.x1);
        const long long y1 = static_cast<long long>(cmd.y1);
        const long long x2 = static_cast<long long>(cmd.x2);
        const long long y2 = static_cast<long long>(cmd.y2);
        const long long dx = x2 - x1;
        const long long dy = y2 - y1;
        const long long adx = dx < 0LL ? -dx : dx;
        const long long ady = dy < 0LL ? -dy : dy;

        if (adx == 0LL && ady == 0LL) {
            FillClippedStripCpu(canvas,
                                canvasWidth,
                                canvasHeight,
                                canvasPitchBytes,
                                x1 - halfNeg,
                                y1 - halfNeg,
                                x1 + halfPos + 1LL,
                                y1 + halfPos + 1LL,
                                cmd.b,
                                cmd.g,
                                cmd.r,
                                cmd.a);
            continue;
        }

        if (adx >= ady) {
            const long long xStart = dx >= 0LL ? x1 : x2;
            const long long yStart = dx >= 0LL ? y1 : y2;
            const long long xEnd = dx >= 0LL ? x2 : x1;
            const long long yEnd = dx >= 0LL ? y2 : y1;
            const long long steps = xEnd - xStart;
            const long long deltaY = yEnd - yStart;
            const long long sMin = std::max(0LL, -xStart);
            const long long sMax = std::min(steps, static_cast<long long>(canvasWidth - 1) - xStart);
            for (long long s = sMin; s <= sMax; ++s) {
                const int px = static_cast<int>(xStart + s);
                const long long cy = yStart + ScaleStepRoundCpu(deltaY, s, steps);
                const long long oyStart = std::max(-halfNeg, -cy);
                const long long oyEnd = std::min(halfPos, static_cast<long long>(canvasHeight - 1) - cy);
                for (long long oy = oyStart; oy <= oyEnd; ++oy) {
                    BlendBgr24PixelCpu(canvas,
                                       canvasWidth,
                                       canvasHeight,
                                       canvasPitchBytes,
                                       px,
                                       static_cast<int>(cy + oy),
                                       cmd.b,
                                       cmd.g,
                                       cmd.r,
                                       cmd.a);
                }
            }
        } else {
            const long long xStart = dy >= 0LL ? x1 : x2;
            const long long yStart = dy >= 0LL ? y1 : y2;
            const long long xEnd = dy >= 0LL ? x2 : x1;
            const long long yEnd = dy >= 0LL ? y2 : y1;
            const long long steps = yEnd - yStart;
            const long long deltaX = xEnd - xStart;
            const long long sMin = std::max(0LL, -yStart);
            const long long sMax = std::min(steps, static_cast<long long>(canvasHeight - 1) - yStart);
            for (long long s = sMin; s <= sMax; ++s) {
                const int py = static_cast<int>(yStart + s);
                const long long cx = xStart + ScaleStepRoundCpu(deltaX, s, steps);
                const long long oxStart = std::max(-halfNeg, -cx);
                const long long oxEnd = std::min(halfPos, static_cast<long long>(canvasWidth - 1) - cx);
                for (long long ox = oxStart; ox <= oxEnd; ++ox) {
                    BlendBgr24PixelCpu(canvas,
                                       canvasWidth,
                                       canvasHeight,
                                       canvasPitchBytes,
                                       static_cast<int>(cx + ox),
                                       py,
                                       cmd.b,
                                       cmd.g,
                                       cmd.r,
                                       cmd.a);
                }
            }
        }
    }
}

void DrawGlyphsCpu(std::uint8_t* canvas,
                   int canvasWidth,
                   int canvasHeight,
                   std::size_t canvasPitchBytes,
                   const std::uint8_t* atlas,
                   int atlasWidth,
                   int atlasHeight,
                   const std::vector<CpuGlyphCmd>& glyphs) {
    for (const CpuGlyphCmd& cmd : glyphs) {
        if (cmd.width <= 0 || cmd.height <= 0 || cmd.a == 0u) {
            continue;
        }
        const long long dstX0 = static_cast<long long>(cmd.dstX);
        const long long dstY0 = static_cast<long long>(cmd.dstY);
        const long long atlasX0 = static_cast<long long>(cmd.atlasX);
        const long long atlasY0 = static_cast<long long>(cmd.atlasY);
        const long long w = static_cast<long long>(cmd.width);
        const long long h = static_cast<long long>(cmd.height);

        const long long gyStart = std::max(0LL, std::max(-dstY0, -atlasY0));
        const long long gyEnd = std::min(
            h, std::min(static_cast<long long>(canvasHeight) - dstY0, static_cast<long long>(atlasHeight) - atlasY0));
        const long long gxStart = std::max(0LL, std::max(-dstX0, -atlasX0));
        const long long gxEnd = std::min(
            w, std::min(static_cast<long long>(canvasWidth) - dstX0, static_cast<long long>(atlasWidth) - atlasX0));
        if (gyStart >= gyEnd || gxStart >= gxEnd) {
            continue;
        }

        for (long long gy = gyStart; gy < gyEnd; ++gy) {
            const int py = static_cast<int>(dstY0 + gy);
            const std::size_t ay = static_cast<std::size_t>(atlasY0 + gy);
            for (long long gx = gxStart; gx < gxEnd; ++gx) {
                const int px = static_cast<int>(dstX0 + gx);
                const std::size_t ax = static_cast<std::size_t>(atlasX0 + gx);
                const std::uint8_t glyphA = atlas[ay * static_cast<std::size_t>(atlasWidth) + ax];
                if (glyphA == 0u) {
                    continue;
                }
                const std::uint8_t effA = static_cast<std::uint8_t>(
                    (static_cast<unsigned int>(glyphA) * static_cast<unsigned int>(cmd.a) + 127u) / 255u);
                BlendBgr24PixelCpu(
                    canvas, canvasWidth, canvasHeight, canvasPitchBytes, px, py, cmd.b, cmd.g, cmd.r, effA);
            }
        }
    }
}

}  // namespace

OsdGlyphAtlas OsdGlyphAtlas::CreateBuiltinAscii() {
    constexpr int kGlyphW = 8;
    constexpr int kGlyphH = 16;
    constexpr int kCols = 16;
    constexpr int kRows = 6;  // 16 * 6 = 96 slots >= 95 printable ASCII glyphs

    OsdGlyphAtlas atlas;
    atlas.width = kCols * kGlyphW;
    atlas.height = kRows * kGlyphH;
    atlas.lineHeight = kGlyphH;
    atlas.pixels.assign(static_cast<std::size_t>(atlas.width) * static_cast<std::size_t>(atlas.height), 0u);
    atlas.glyphs.reserve(95u);

    for (int idx = 0; idx < 95; ++idx) {
        const std::uint32_t codepoint = static_cast<std::uint32_t>(0x20 + idx);
        const int col = idx % kCols;
        const int row = idx / kCols;
        const int baseX = col * kGlyphW;
        const int baseY = row * kGlyphH;

        for (int r8 = 0; r8 < 8; ++r8) {
            const std::uint8_t bits = kAscii8x8[idx][r8];
            for (int c = 0; c < 8; ++c) {
                const std::uint8_t val = (bits & (0x80u >> c)) != 0u ? 255u : 0u;
                const int y0 = baseY + r8 * 2;
                const int y1 = y0 + 1;
                atlas.pixels[static_cast<std::size_t>(y0) * static_cast<std::size_t>(atlas.width) +
                             static_cast<std::size_t>(baseX + c)] = val;
                atlas.pixels[static_cast<std::size_t>(y1) * static_cast<std::size_t>(atlas.width) +
                             static_cast<std::size_t>(baseX + c)] = val;
            }
        }

        OsdGlyphMetric metric;
        metric.atlasX = baseX;
        metric.atlasY = baseY;
        metric.width = kGlyphW;
        metric.height = kGlyphH;
        metric.advanceX = kGlyphW;
        atlas.glyphs[codepoint] = metric;
    }

    return atlas;
}

GpuOsdRenderer::~GpuOsdRenderer() {
    Reset();
}

bool GpuOsdRenderer::Init(int deviceId, const OsdGlyphAtlas& atlas, GpuStream& stream) {
    Reset();
    if (!atlas.IsValid() || !stream.IsValid()) {
        LOG_ERROR("GpuOsdRenderer::Init: invalid atlas or stream");
        return false;
    }
    if (deviceId < 0) {
        LOG_ERROR("GpuOsdRenderer::Init: invalid deviceId {}", deviceId);
        return false;
    }
    if (stream.DeviceId() != deviceId) {
        LOG_ERROR("GpuOsdRenderer::Init: stream deviceId {} does not match renderer deviceId {}",
                  stream.DeviceId(),
                  deviceId);
        return false;
    }

    m_deviceId = deviceId;
    m_atlas = atlas;

    const std::size_t atlasBytes = static_cast<std::size_t>(m_atlas.width) * static_cast<std::size_t>(m_atlas.height);
#if NF_GPU_HAS_CUDA
    m_deviceAtlas = GpuBuffer::Allocate(atlasBytes, deviceId, MemoryType::kDevice);
    if (!m_deviceAtlas || !m_deviceAtlas->IsValid()) {
        LOG_ERROR("GpuOsdRenderer::Init: failed to allocate {} bytes device glyph atlas", atlasBytes);
        Reset();
        return false;
    }
    if (!m_deviceAtlas->CopyFromHost(m_atlas.pixels.data(), atlasBytes, &stream) || !stream.Synchronize()) {
        LOG_ERROR("GpuOsdRenderer::Init: failed to upload glyph atlas to GPU");
        Reset();
        return false;
    }
#else
    (void)atlasBytes;
#endif

    m_initialized = true;
    return true;
}

void GpuOsdRenderer::Reset() {
    m_deviceAtlas.reset();
    m_rectStaging.reset();
    m_lineStaging.reset();
    m_glyphStaging.reset();
    m_atlas = OsdGlyphAtlas();
    m_hasLastRenderStream = false;
    m_lastRenderStreamHandle = nullptr;
    m_initialized = false;
}

bool GpuOsdRenderer::EnsureStagingBuffer(std::shared_ptr<GpuBuffer>& buf,
                                         std::size_t requiredBytes,
                                         GpuStream& stream) {
    if (requiredBytes == 0) {
        return true;
    }
    if (buf && buf->IsValid() && buf->SizeBytes() >= requiredBytes && buf->DeviceId() == m_deviceId &&
        buf->Type() == MemoryType::kDevice) {
        return true;
    }
    // Synchronize the stream before releasing a previously used staging buffer
    // so no in-flight GPU kernel reads freed device memory.
    if (buf) {
        if (!stream.Synchronize()) {
            LOG_ERROR("GpuOsdRenderer: stream synchronize failed before staging buffer grow");
            return false;
        }
    }
    const std::size_t allocBytes = std::max(requiredBytes, buf ? buf->SizeBytes() * 2u : requiredBytes);
    auto nextBuf = GpuBuffer::Allocate(allocBytes, m_deviceId, MemoryType::kDevice);
    if (!nextBuf || !nextBuf->IsValid()) {
        LOG_ERROR("GpuOsdRenderer: failed to allocate {} bytes staging buffer", allocBytes);
        return false;
    }
    buf = std::move(nextBuf);
    return true;
}

bool GpuOsdRenderer::Render(GpuBuffer& canvas,
                            int canvasWidth,
                            int canvasHeight,
                            std::size_t canvasPitch,
                            const std::vector<OsdRect>& rects,
                            const std::vector<OsdLine>& lines,
                            const std::vector<OsdText>& texts,
                            GpuStream& stream) {
    if (!m_initialized || !canvas.IsValid() || !stream.IsValid()) {
        return false;
    }
    if (stream.DeviceId() != m_deviceId) {
        LOG_ERROR("GpuOsdRenderer::Render: stream deviceId {} does not match renderer deviceId {}",
                  stream.DeviceId(),
                  m_deviceId);
        return false;
    }
    if (canvasWidth <= 0 || canvasHeight <= 0) {
        return false;
    }
    const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    if (static_cast<std::size_t>(canvasWidth) > maxSize / 3u) {
        return false;
    }
    const std::size_t minRowBytes = static_cast<std::size_t>(canvasWidth) * 3u;
    if (canvasPitch < minRowBytes || static_cast<std::size_t>(canvasHeight) > maxSize / canvasPitch) {
        return false;
    }
    const std::size_t requiredCanvasBytes = canvasPitch * static_cast<std::size_t>(canvasHeight);
    if (canvas.SizeBytes() < requiredCanvasBytes) {
        return false;
    }
    if (rects.empty() && lines.empty() && texts.empty()) {
        return true;
    }

    // Expand OsdText into optional background rects + per-glyph draw commands.
    auto fallbackIt = m_atlas.glyphs.find(static_cast<std::uint32_t>('?'));

    std::vector<OsdRect> allRects = rects;
    struct ExpandedGlyph {
        int dstX;
        int dstY;
        int atlasX;
        int atlasY;
        int width;
        int height;
        OsdColor color;
    };
    std::vector<ExpandedGlyph> expandedGlyphs;
    expandedGlyphs.reserve(texts.size() * 16u);

    for (const OsdText& text : texts) {
        if (text.utf8Text.empty()) {
            continue;
        }
        int cursorX = text.x;
        int cursorY = text.y;
        int maxLineX = text.x;
        int maxBottomY = text.y + m_atlas.lineHeight;
        const std::size_t firstGlyphIdx = expandedGlyphs.size();

        std::size_t pos = 0;
        std::uint32_t cp = 0;
        while (DecodeNextUtf8(text.utf8Text, pos, cp)) {
            if (cp == static_cast<std::uint32_t>('\n')) {
                cursorX = text.x;
                cursorY += m_atlas.lineHeight;
                if (cursorY + m_atlas.lineHeight > maxBottomY) {
                    maxBottomY = cursorY + m_atlas.lineHeight;
                }
                continue;
            }
            auto it = m_atlas.glyphs.find(cp);
            if (it == m_atlas.glyphs.end()) {
                it = fallbackIt;
            }
            if (it == m_atlas.glyphs.end()) {
                continue;
            }
            const OsdGlyphMetric& m = it->second;
            ExpandedGlyph g;
            g.dstX = cursorX;
            g.dstY = cursorY;
            g.atlasX = m.atlasX;
            g.atlasY = m.atlasY;
            g.width = m.width;
            g.height = m.height;
            g.color = text.textColor;
            expandedGlyphs.push_back(g);

            cursorX += m.advanceX;
            if (cursorX > maxLineX) {
                maxLineX = cursorX;
            }
        }

        if (text.drawBg && expandedGlyphs.size() > firstGlyphIdx && text.bgColor.a > 0u) {
            OsdRect bg;
            bg.x = text.x - 2;
            bg.y = text.y - 1;
            bg.width = (maxLineX - text.x) + 4;
            bg.height = (maxBottomY - text.y) + 2;
            bg.thickness = 1;
            bg.color = text.bgColor;
            bg.filled = true;
            allRects.push_back(bg);
        }
    }

#if NF_GPU_HAS_CUDA
    if (canvas.Type() == MemoryType::kDevice && canvas.DeviceId() == m_deviceId && stream.DeviceId() == m_deviceId &&
        m_deviceAtlas && m_deviceAtlas->IsValid()) {
        ScopedDeviceGuard guard(m_deviceId);
        if (!guard.IsValid()) {
            return false;
        }
        void* currentStreamHandle = stream.NativeHandle();
        if (m_hasLastRenderStream && currentStreamHandle != m_lastRenderStreamHandle) {
            LOG_WARN(
                "GpuOsdRenderer::Render: stream handle changed ({} -> {}); "
                "synchronizing device {} to protect shared staging buffers",
                m_lastRenderStreamHandle,
                currentStreamHandle,
                m_deviceId);
            const cudaError_t syncErr = cudaDeviceSynchronize();
            if (syncErr != cudaSuccess) {
                LOG_ERROR("GpuOsdRenderer::Render: cudaDeviceSynchronize failed on stream switch: {}",
                          cudaGetErrorString(syncErr));
                return false;
            }
        }
        m_lastRenderStreamHandle = currentStreamHandle;
        m_hasLastRenderStream = true;

        cudaStream_t cudaStream = static_cast<cudaStream_t>(currentStreamHandle);
        std::uint8_t* canvasPtr = static_cast<std::uint8_t*>(canvas.Data());

        if (!allRects.empty()) {
            std::vector<cuda::OsdRectCmd> hostRects;
            hostRects.reserve(allRects.size());
            for (const OsdRect& r : allRects) {
                cuda::OsdRectCmd cmd = {};
                cmd.x = r.x;
                cmd.y = r.y;
                cmd.width = r.width;
                cmd.height = r.height;
                cmd.thickness = r.thickness;
                cmd.b = r.color.b;
                cmd.g = r.color.g;
                cmd.r = r.color.r;
                cmd.a = r.color.a;
                cmd.filled = r.filled ? 1u : 0u;
                hostRects.push_back(cmd);
            }
            const std::size_t bytes = hostRects.size() * sizeof(cuda::OsdRectCmd);
            if (!EnsureStagingBuffer(m_rectStaging, bytes, stream) ||
                !m_rectStaging->CopyFromHost(hostRects.data(), bytes, &stream)) {
                return false;
            }
            const cudaError_t err =
                cuda::LaunchDrawOsdRects(canvasPtr,
                                         canvasWidth,
                                         canvasHeight,
                                         canvasPitch,
                                         static_cast<const cuda::OsdRectCmd*>(m_rectStaging->Data()),
                                         hostRects.size(),
                                         cudaStream);
            if (err != cudaSuccess) {
                LOG_ERROR("GpuOsdRenderer: LaunchDrawOsdRects failed: {}", cudaGetErrorString(err));
                return false;
            }
        }

        if (!lines.empty()) {
            std::vector<cuda::OsdLineCmd> hostLines;
            hostLines.reserve(lines.size());
            for (const OsdLine& l : lines) {
                cuda::OsdLineCmd cmd = {};
                cmd.x1 = l.x1;
                cmd.y1 = l.y1;
                cmd.x2 = l.x2;
                cmd.y2 = l.y2;
                cmd.thickness = l.thickness;
                cmd.b = l.color.b;
                cmd.g = l.color.g;
                cmd.r = l.color.r;
                cmd.a = l.color.a;
                hostLines.push_back(cmd);
            }
            const std::size_t bytes = hostLines.size() * sizeof(cuda::OsdLineCmd);
            if (!EnsureStagingBuffer(m_lineStaging, bytes, stream) ||
                !m_lineStaging->CopyFromHost(hostLines.data(), bytes, &stream)) {
                return false;
            }
            const cudaError_t err =
                cuda::LaunchDrawOsdLines(canvasPtr,
                                         canvasWidth,
                                         canvasHeight,
                                         canvasPitch,
                                         static_cast<const cuda::OsdLineCmd*>(m_lineStaging->Data()),
                                         hostLines.size(),
                                         cudaStream);
            if (err != cudaSuccess) {
                LOG_ERROR("GpuOsdRenderer: LaunchDrawOsdLines failed: {}", cudaGetErrorString(err));
                return false;
            }
        }

        if (!expandedGlyphs.empty()) {
            std::vector<cuda::OsdGlyphCmd> hostGlyphs;
            hostGlyphs.reserve(expandedGlyphs.size());
            for (const ExpandedGlyph& g : expandedGlyphs) {
                cuda::OsdGlyphCmd cmd = {};
                cmd.dstX = g.dstX;
                cmd.dstY = g.dstY;
                cmd.atlasX = g.atlasX;
                cmd.atlasY = g.atlasY;
                cmd.width = g.width;
                cmd.height = g.height;
                cmd.b = g.color.b;
                cmd.g = g.color.g;
                cmd.r = g.color.r;
                cmd.a = g.color.a;
                hostGlyphs.push_back(cmd);
            }
            const std::size_t bytes = hostGlyphs.size() * sizeof(cuda::OsdGlyphCmd);
            if (!EnsureStagingBuffer(m_glyphStaging, bytes, stream) ||
                !m_glyphStaging->CopyFromHost(hostGlyphs.data(), bytes, &stream)) {
                return false;
            }
            const cudaError_t err =
                cuda::LaunchDrawOsdGlyphs(canvasPtr,
                                          canvasWidth,
                                          canvasHeight,
                                          canvasPitch,
                                          static_cast<const std::uint8_t*>(m_deviceAtlas->Data()),
                                          m_atlas.width,
                                          m_atlas.height,
                                          static_cast<const cuda::OsdGlyphCmd*>(m_glyphStaging->Data()),
                                          hostGlyphs.size(),
                                          cudaStream);
            if (err != cudaSuccess) {
                LOG_ERROR("GpuOsdRenderer: LaunchDrawOsdGlyphs failed: {}", cudaGetErrorString(err));
                return false;
            }
        }

        return true;
    }
#endif

    // CPU fallback (used when NF_GPU_HAS_CUDA=0 or when canvas is non-device memory).
    std::vector<std::uint8_t> hostCanvas(requiredCanvasBytes, 0u);
    if (!canvas.CopyToHost(hostCanvas.data(), requiredCanvasBytes, &stream) || !stream.Synchronize()) {
        LOG_ERROR("GpuOsdRenderer CPU fallback failed to download canvas");
        return false;
    }

    if (!allRects.empty()) {
        std::vector<CpuRectCmd> cpuRects;
        cpuRects.reserve(allRects.size());
        for (const OsdRect& r : allRects) {
            CpuRectCmd cmd = {};
            cmd.x = r.x;
            cmd.y = r.y;
            cmd.width = r.width;
            cmd.height = r.height;
            cmd.thickness = r.thickness;
            cmd.b = r.color.b;
            cmd.g = r.color.g;
            cmd.r = r.color.r;
            cmd.a = r.color.a;
            cmd.filled = r.filled ? 1u : 0u;
            cpuRects.push_back(cmd);
        }
        DrawRectsCpu(hostCanvas.data(), canvasWidth, canvasHeight, canvasPitch, cpuRects);
    }

    if (!lines.empty()) {
        std::vector<CpuLineCmd> cpuLines;
        cpuLines.reserve(lines.size());
        for (const OsdLine& l : lines) {
            CpuLineCmd cmd = {};
            cmd.x1 = l.x1;
            cmd.y1 = l.y1;
            cmd.x2 = l.x2;
            cmd.y2 = l.y2;
            cmd.thickness = l.thickness;
            cmd.b = l.color.b;
            cmd.g = l.color.g;
            cmd.r = l.color.r;
            cmd.a = l.color.a;
            cpuLines.push_back(cmd);
        }
        DrawLinesCpu(hostCanvas.data(), canvasWidth, canvasHeight, canvasPitch, cpuLines);
    }

    if (!expandedGlyphs.empty()) {
        std::vector<CpuGlyphCmd> cpuGlyphs;
        cpuGlyphs.reserve(expandedGlyphs.size());
        for (const ExpandedGlyph& g : expandedGlyphs) {
            CpuGlyphCmd cmd = {};
            cmd.dstX = g.dstX;
            cmd.dstY = g.dstY;
            cmd.atlasX = g.atlasX;
            cmd.atlasY = g.atlasY;
            cmd.width = g.width;
            cmd.height = g.height;
            cmd.b = g.color.b;
            cmd.g = g.color.g;
            cmd.r = g.color.r;
            cmd.a = g.color.a;
            cpuGlyphs.push_back(cmd);
        }
        DrawGlyphsCpu(hostCanvas.data(),
                      canvasWidth,
                      canvasHeight,
                      canvasPitch,
                      m_atlas.pixels.data(),
                      m_atlas.width,
                      m_atlas.height,
                      cpuGlyphs);
    }

    if (!canvas.CopyFromHost(hostCanvas.data(), requiredCanvasBytes, &stream) || !stream.Synchronize()) {
        LOG_ERROR("GpuOsdRenderer CPU fallback failed to upload canvas");
        return false;
    }
    return true;
}

}  // namespace gpu
}  // namespace nexusflow

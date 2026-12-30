#include "core/GpuBuffer.hpp"
#include "core/GpuDevice.hpp"
#include "core/GpuImageOps.hpp"
#include "core/GpuOsd.hpp"
#include "core/GpuStream.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using namespace nexusflow::gpu;

TEST(GpuImageOsdTest, GpuImageOpsResizeBlitBgr24TilesIntoCanvas) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    const int tileW = 8;
    const int tileH = 6;
    const int canvasW = tileW * 2;
    const int canvasH = tileH * 2;
    const std::size_t canvasPitch = static_cast<std::size_t>(canvasW) * 3u;
    const std::size_t canvasBytes = canvasPitch * static_cast<std::size_t>(canvasH);

    auto runTilingCheck = [&](MemoryType memType) {
        auto canvas = GpuBuffer::Allocate(canvasBytes, 0, memType);
        ASSERT_NE(nullptr, canvas);
        ASSERT_TRUE(ClearBufferZero(*canvas, *stream));

        struct TileSpec {
            int srcW;
            int srcH;
            std::size_t srcPitch;
            int dstX;
            int dstY;
            std::uint8_t b;
            std::uint8_t g;
            std::uint8_t r;
        };
        const TileSpec specs[4] = {
            {4, 4, 4u * 3u, 0, 0, 10, 20, 230},           // upscale
            {16, 12, 16u * 3u, tileW, 0, 20, 210, 30},    // downscale
            {10, 6, 36u, 0, tileH, 220, 40, 50},          // padded pitch (> 10*3)
            {8, 6, 8u * 3u, tileW, tileH, 180, 170, 60},  // 1:1
        };

        std::vector<std::shared_ptr<GpuBuffer>> srcBuffers;
        srcBuffers.reserve(4);
        for (int i = 0; i < 4; ++i) {
            const TileSpec& s = specs[i];
            const std::size_t srcBytes = s.srcPitch * static_cast<std::size_t>(s.srcH);
            std::vector<std::uint8_t> hostSrc(srcBytes, 0xFF);
            for (int y = 0; y < s.srcH; ++y) {
                for (int x = 0; x < s.srcW; ++x) {
                    const std::size_t off = static_cast<std::size_t>(y) * s.srcPitch + static_cast<std::size_t>(x) * 3u;
                    hostSrc[off + 0] = s.b;
                    hostSrc[off + 1] = s.g;
                    hostSrc[off + 2] = s.r;
                }
            }
            auto srcBuf = GpuBuffer::Allocate(srcBytes, 0, memType);
            ASSERT_NE(nullptr, srcBuf);
            ASSERT_TRUE(srcBuf->CopyFromHost(hostSrc.data(), srcBytes, stream.get()));
            ASSERT_TRUE(ResizeBlitBgr24(*srcBuf,
                                        s.srcW,
                                        s.srcH,
                                        s.srcPitch,
                                        *canvas,
                                        canvasW,
                                        canvasH,
                                        canvasPitch,
                                        s.dstX,
                                        s.dstY,
                                        tileW,
                                        tileH,
                                        *stream));
            srcBuffers.push_back(std::move(srcBuf));
        }

        std::vector<std::uint8_t> hostCanvas(canvasBytes, 0);
        ASSERT_TRUE(canvas->CopyToHost(hostCanvas.data(), canvasBytes, stream.get()));
        ASSERT_TRUE(stream->Synchronize());

        for (int i = 0; i < 4; ++i) {
            const TileSpec& s = specs[i];
            for (int ty = 0; ty < tileH; ++ty) {
                for (int tx = 0; tx < tileW; ++tx) {
                    const std::size_t off = static_cast<std::size_t>(s.dstY + ty) * canvasPitch +
                                            static_cast<std::size_t>(s.dstX + tx) * 3u;
                    EXPECT_EQ(s.b, hostCanvas[off + 0]) << "tile " << i << " (" << tx << "," << ty << ") B";
                    EXPECT_EQ(s.g, hostCanvas[off + 1]) << "tile " << i << " (" << tx << "," << ty << ") G";
                    EXPECT_EQ(s.r, hostCanvas[off + 2]) << "tile " << i << " (" << tx << "," << ty << ") R";
                }
            }
        }

        // Verify invalid parameter rejections.
        const auto& src0 = *srcBuffers[0];
        EXPECT_FALSE(
            ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch, canvasW - 4, 0, 8, 6, *stream));
        EXPECT_FALSE(
            ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch, 0, canvasH - 2, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch, -1, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch, 0, -1, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 11u, *canvas, canvasW, canvasH, canvasPitch, 0, 0, 8, 6, *stream));
        EXPECT_FALSE(
            ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch - 1u, 0, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 8, 8, 24u, *canvas, canvasW, canvasH, canvasPitch, 0, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 0, 4, 12u, *canvas, canvasW, canvasH, canvasPitch, 0, 0, 8, 6, *stream));
        EXPECT_FALSE(ResizeBlitBgr24(src0, 4, 4, 12u, *canvas, canvasW, canvasH, canvasPitch, 0, 0, 0, 6, *stream));
    };

    runTilingCheck(MemoryType::kDevice);
    runTilingCheck(MemoryType::kPinnedHost);

    // Non-uniform 2x2 -> 4x4 bilinear interpolation exact value check + Device vs CPU parity.
    {
        const std::vector<std::uint8_t> src2x2 = {
            0,
            40,
            200,
            160,
            40,
            40,
            0,
            200,
            40,
            160,
            200,
            200,
        };
        const int dstW = 4;
        const int dstH = 4;
        const std::size_t dstPitch = static_cast<std::size_t>(dstW) * 3u;
        const std::size_t dstBytes = dstPitch * static_cast<std::size_t>(dstH);

        auto runBilinear2x2To4x4 = [&](MemoryType memType) {
            auto srcBuf = GpuBuffer::Allocate(src2x2.size(), 0, memType);
            auto dstBuf = GpuBuffer::Allocate(dstBytes, 0, memType);
            EXPECT_NE(nullptr, srcBuf);
            EXPECT_NE(nullptr, dstBuf);
            EXPECT_TRUE(ClearBufferZero(*dstBuf, *stream));
            EXPECT_TRUE(srcBuf->CopyFromHost(src2x2.data(), src2x2.size(), stream.get()));
            EXPECT_TRUE(
                ResizeBlitBgr24(*srcBuf, 2, 2, 2u * 3u, *dstBuf, dstW, dstH, dstPitch, 0, 0, dstW, dstH, *stream));
            std::vector<std::uint8_t> out(dstBytes, 0);
            EXPECT_TRUE(dstBuf->CopyToHost(out.data(), dstBytes, stream.get()));
            EXPECT_TRUE(stream->Synchronize());
            return out;
        };

        const std::vector<std::uint8_t> devOut = runBilinear2x2To4x4(MemoryType::kDevice);
        const std::vector<std::uint8_t> cpuOut = runBilinear2x2To4x4(MemoryType::kPinnedHost);
        ASSERT_EQ(dstBytes, devOut.size());
        ASSERT_EQ(dstBytes, cpuOut.size());

        const std::uint8_t expectedB[4] = {0, 40, 120, 160};
        const std::uint8_t expectedG[4] = {40, 80, 160, 200};
        const std::uint8_t expectedR[4][4] = {
            {200, 160, 80, 40},
            {160, 140, 100, 80},
            {80, 100, 140, 160},
            {40, 80, 160, 200},
        };
        for (int ty = 0; ty < dstH; ++ty) {
            for (int tx = 0; tx < dstW; ++tx) {
                const std::size_t off = static_cast<std::size_t>(ty) * dstPitch + static_cast<std::size_t>(tx) * 3u;
                EXPECT_NEAR(expectedB[tx], devOut[off + 0], 1) << "dev (" << tx << "," << ty << ") B";
                EXPECT_NEAR(expectedG[ty], devOut[off + 1], 1) << "dev (" << tx << "," << ty << ") G";
                EXPECT_NEAR(expectedR[ty][tx], devOut[off + 2], 1) << "dev (" << tx << "," << ty << ") R";

                EXPECT_NEAR(expectedB[tx], cpuOut[off + 0], 1) << "cpu (" << tx << "," << ty << ") B";
                EXPECT_NEAR(expectedG[ty], cpuOut[off + 1], 1) << "cpu (" << tx << "," << ty << ") G";
                EXPECT_NEAR(expectedR[ty][tx], cpuOut[off + 2], 1) << "cpu (" << tx << "," << ty << ") R";

                for (int c = 0; c < 3; ++c) {
                    const int diff = std::abs(static_cast<int>(devOut[off + c]) - static_cast<int>(cpuOut[off + c]));
                    EXPECT_LE(diff, 1) << "dev vs cpu (" << tx << "," << ty << ") ch=" << c;
                }
            }
        }
    }

    // Boundary cases: 1x1 -> 4x4 (pixel replication) and 4x4 -> 1x1 (center 2x2 average).
    {
        auto runBoundary = [&](MemoryType memType) {
            const std::uint8_t px1[3] = {33, 144, 255};
            auto src1 = GpuBuffer::Allocate(3u, 0, memType);
            auto dst4 = GpuBuffer::Allocate(4u * 4u * 3u, 0, memType);
            ASSERT_NE(nullptr, src1);
            ASSERT_NE(nullptr, dst4);
            ASSERT_TRUE(ClearBufferZero(*dst4, *stream));
            ASSERT_TRUE(src1->CopyFromHost(px1, 3u, stream.get()));
            ASSERT_TRUE(ResizeBlitBgr24(*src1, 1, 1, 3u, *dst4, 4, 4, 4u * 3u, 0, 0, 4, 4, *stream));
            std::vector<std::uint8_t> out4(4u * 4u * 3u, 0);
            ASSERT_TRUE(dst4->CopyToHost(out4.data(), out4.size(), stream.get()));
            ASSERT_TRUE(stream->Synchronize());
            for (int i = 0; i < 16; ++i) {
                EXPECT_EQ(33u, out4[static_cast<std::size_t>(i) * 3u + 0u]);
                EXPECT_EQ(144u, out4[static_cast<std::size_t>(i) * 3u + 1u]);
                EXPECT_EQ(255u, out4[static_cast<std::size_t>(i) * 3u + 2u]);
            }

            std::vector<std::uint8_t> src4Data(4u * 4u * 3u, 0);
            auto setPx = [&](int x, int y, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
                const std::size_t off = (static_cast<std::size_t>(y) * 4u + static_cast<std::size_t>(x)) * 3u;
                src4Data[off + 0] = b;
                src4Data[off + 1] = g;
                src4Data[off + 2] = r;
            };
            setPx(1, 1, 20, 40, 60);
            setPx(2, 1, 60, 80, 100);
            setPx(1, 2, 100, 120, 140);
            setPx(2, 2, 140, 160, 180);

            auto src4 = GpuBuffer::Allocate(src4Data.size(), 0, memType);
            auto dst1 = GpuBuffer::Allocate(3u, 0, memType);
            ASSERT_NE(nullptr, src4);
            ASSERT_NE(nullptr, dst1);
            ASSERT_TRUE(ClearBufferZero(*dst1, *stream));
            ASSERT_TRUE(src4->CopyFromHost(src4Data.data(), src4Data.size(), stream.get()));
            ASSERT_TRUE(ResizeBlitBgr24(*src4, 4, 4, 4u * 3u, *dst1, 1, 1, 3u, 0, 0, 1, 1, *stream));
            std::uint8_t out1[3] = {0, 0, 0};
            ASSERT_TRUE(dst1->CopyToHost(out1, 3u, stream.get()));
            ASSERT_TRUE(stream->Synchronize());
            EXPECT_NEAR(80, out1[0], 1);
            EXPECT_NEAR(100, out1[1], 1);
            EXPECT_NEAR(120, out1[2], 1);
        };

        runBoundary(MemoryType::kDevice);
        runBoundary(MemoryType::kPinnedHost);
    }
}

TEST(GpuImageOsdTest, GpuOsdRendererDrawsRectsLinesAndAsciiGlyphs) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);

    const OsdGlyphAtlas atlas = OsdGlyphAtlas::CreateBuiltinAscii();
    ASSERT_TRUE(atlas.IsValid());
    EXPECT_EQ(16, atlas.lineHeight);
    EXPECT_NE(atlas.glyphs.end(), atlas.glyphs.find(static_cast<std::uint32_t>('A')));
    EXPECT_NE(atlas.glyphs.end(), atlas.glyphs.find(static_cast<std::uint32_t>('0')));
    EXPECT_NE(atlas.glyphs.end(), atlas.glyphs.find(static_cast<std::uint32_t>(' ')));
    EXPECT_NE(atlas.glyphs.end(), atlas.glyphs.find(static_cast<std::uint32_t>('~')));

    const int canvasW = 96;
    const int canvasH = 64;
    const std::size_t canvasPitch = static_cast<std::size_t>(canvasW) * 3u + 12u;
    const std::size_t canvasBytes = canvasPitch * static_cast<std::size_t>(canvasH);

    const std::uint8_t bgB = 20;
    const std::uint8_t bgG = 40;
    const std::uint8_t bgR = 60;

    std::vector<std::uint8_t> initCanvas(canvasBytes, 0xEE);
    for (int y = 0; y < canvasH; ++y) {
        for (int x = 0; x < canvasW; ++x) {
            const std::size_t off = static_cast<std::size_t>(y) * canvasPitch + static_cast<std::size_t>(x) * 3u;
            initCanvas[off + 0] = bgB;
            initCanvas[off + 1] = bgG;
            initCanvas[off + 2] = bgR;
        }
    }

    std::vector<OsdRect> rects;
    {
        OsdRect hollow;
        hollow.x = 4;
        hollow.y = 4;
        hollow.width = 20;
        hollow.height = 14;
        hollow.thickness = 2;
        hollow.color = OsdColor{10, 220, 30, 255};
        hollow.filled = false;
        rects.push_back(hollow);

        OsdRect semi;
        semi.x = 30;
        semi.y = 4;
        semi.width = 16;
        semi.height = 12;
        semi.thickness = 1;
        semi.color = OsdColor{200, 100, 20, 128};
        semi.filled = true;
        rects.push_back(semi);

        OsdRect clipped;
        clipped.x = -4;
        clipped.y = -4;
        clipped.width = 8;
        clipped.height = 8;
        clipped.thickness = 1;
        clipped.color = OsdColor{255, 0, 255, 255};
        clipped.filled = true;
        rects.push_back(clipped);
    }

    std::vector<OsdLine> lines;
    {
        OsdLine horiz;
        horiz.x1 = 4;
        horiz.y1 = 24;
        horiz.x2 = 44;
        horiz.y2 = 24;
        horiz.thickness = 2;
        horiz.color = OsdColor{250, 200, 10, 255};
        lines.push_back(horiz);

        OsdLine diag;
        diag.x1 = 54;
        diag.y1 = 6;
        diag.x2 = 74;
        diag.y2 = 26;
        diag.thickness = 1;
        diag.color = OsdColor{50, 80, 240, 255};
        lines.push_back(diag);
    }

    std::vector<OsdText> texts;
    {
        OsdText label;
        label.x = 6;
        label.y = 34;
        label.utf8Text = "AB#1";
        label.textColor = OsdColor{255, 255, 255, 255};
        label.bgColor = OsdColor{0, 0, 200, 160};
        label.drawBg = true;
        texts.push_back(label);

        OsdText clippedText;
        clippedText.x = canvasW - 10;
        clippedText.y = canvasH - 8;
        clippedText.utf8Text = "CLIP!";
        clippedText.textColor = OsdColor{0, 255, 255, 255};
        clippedText.bgColor = OsdColor{100, 100, 100, 180};
        clippedText.drawBg = true;
        texts.push_back(clippedText);
    }

    auto blendExpected = [](std::uint8_t src, std::uint8_t dst, std::uint8_t alpha) -> std::uint8_t {
        const unsigned int a = static_cast<unsigned int>(alpha);
        const unsigned int invA = 255u - a;
        return static_cast<std::uint8_t>(
            (static_cast<unsigned int>(src) * a + static_cast<unsigned int>(dst) * invA + 127u) / 255u);
    };

    GpuOsdRenderer renderer;
    ASSERT_FALSE(renderer.IsInitialized());
    {
        auto dummy = GpuBuffer::Allocate(canvasBytes, 0, MemoryType::kPinnedHost);
        ASSERT_NE(nullptr, dummy);
        EXPECT_FALSE(renderer.Render(*dummy, canvasW, canvasH, canvasPitch, rects, lines, texts, *stream));
    }

    ASSERT_TRUE(renderer.Init(0, atlas, *stream));
    ASSERT_TRUE(renderer.IsInitialized());

    auto renderOn = [&](MemoryType memType) {
        auto canvas = GpuBuffer::Allocate(canvasBytes, 0, memType);
        EXPECT_NE(nullptr, canvas);
        EXPECT_TRUE(canvas->CopyFromHost(initCanvas.data(), canvasBytes, stream.get()));
        EXPECT_TRUE(renderer.Render(*canvas, canvasW, canvasH, canvasPitch, rects, lines, texts, *stream));
        std::vector<std::uint8_t> out(canvasBytes, 0u);
        EXPECT_TRUE(canvas->CopyToHost(out.data(), canvasBytes, stream.get()));
        EXPECT_TRUE(stream->Synchronize());
        return out;
    };

    const std::vector<std::uint8_t> devOut = renderOn(MemoryType::kDevice);
    const std::vector<std::uint8_t> cpuOut = renderOn(MemoryType::kPinnedHost);
    ASSERT_EQ(canvasBytes, devOut.size());
    ASSERT_EQ(canvasBytes, cpuOut.size());

    auto verifyCanvas = [&](const std::vector<std::uint8_t>& img, const char* tag) {
        auto expectPx = [&](int x, int y, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
            const std::size_t off = static_cast<std::size_t>(y) * canvasPitch + static_cast<std::size_t>(x) * 3u;
            EXPECT_EQ(b, img[off + 0]) << tag << " (" << x << "," << y << ") B";
            EXPECT_EQ(g, img[off + 1]) << tag << " (" << x << "," << y << ") G";
            EXPECT_EQ(r, img[off + 2]) << tag << " (" << x << "," << y << ") R";
        };

        expectPx(0, 0, 255, 0, 255);
        expectPx(3, 3, 255, 0, 255);
        expectPx(4, 0, bgB, bgG, bgR);

        expectPx(4, 4, 10, 220, 30);
        expectPx(5, 5, 10, 220, 30);
        expectPx(23, 17, 10, 220, 30);
        expectPx(12, 10, bgB, bgG, bgR);

        expectPx(35, 8, blendExpected(200, bgB, 128), blendExpected(100, bgG, 128), blendExpected(20, bgR, 128));
        expectPx(29, 8, bgB, bgG, bgR);

        expectPx(4, 24, 250, 200, 10);
        expectPx(24, 25, 250, 200, 10);
        expectPx(44, 24, 250, 200, 10);
        expectPx(24, 23, bgB, bgG, bgR);
        expectPx(24, 26, bgB, bgG, bgR);

        for (int k = 0; k <= 20; k += 5) {
            expectPx(54 + k, 6 + k, 50, 80, 240);
        }
        expectPx(54, 16, bgB, bgG, bgR);

        const std::uint8_t textBgB = blendExpected(0, bgB, 160);
        const std::uint8_t textBgG = blendExpected(0, bgG, 160);
        const std::uint8_t textBgR = blendExpected(200, bgR, 160);
        expectPx(4, 33, textBgB, textBgG, textBgR);

        int litGlyphPixels = 0;
        int bgGlyphPixels = 0;
        for (int gy = 0; gy < 16; ++gy) {
            for (int gx = 0; gx < 8; ++gx) {
                const std::size_t off =
                    static_cast<std::size_t>(34 + gy) * canvasPitch + static_cast<std::size_t>(6 + gx) * 3u;
                if (img[off + 0] == 255u && img[off + 1] == 255u && img[off + 2] == 255u) {
                    ++litGlyphPixels;
                } else if (img[off + 0] == textBgB && img[off + 1] == textBgG && img[off + 2] == textBgR) {
                    ++bgGlyphPixels;
                }
            }
        }
        EXPECT_GT(litGlyphPixels, 20) << tag << " glyph 'A' foreground pixel count";
        EXPECT_GT(bgGlyphPixels, 20) << tag << " glyph 'A' background pixel count";

        expectPx(canvasW - 12,
                 canvasH - 9,
                 blendExpected(100, bgB, 180),
                 blendExpected(100, bgG, 180),
                 blendExpected(100, bgR, 180));
        expectPx(canvasW - 1, canvasH - 1, 0, 255, 255);
        expectPx(80, 40, bgB, bgG, bgR);
    };

    verifyCanvas(devOut, "device");
    verifyCanvas(cpuOut, "cpu");

    for (int y = 0; y < canvasH; ++y) {
        const std::size_t rowOff = static_cast<std::size_t>(y) * canvasPitch;
        for (int x = 0; x < canvasW; ++x) {
            const std::size_t off = rowOff + static_cast<std::size_t>(x) * 3u;
            EXPECT_EQ(cpuOut[off + 0], devOut[off + 0]) << "parity (" << x << "," << y << ") B";
            EXPECT_EQ(cpuOut[off + 1], devOut[off + 1]) << "parity (" << x << "," << y << ") G";
            EXPECT_EQ(cpuOut[off + 2], devOut[off + 2]) << "parity (" << x << "," << y << ") R";
        }
        for (std::size_t pad = static_cast<std::size_t>(canvasW) * 3u; pad < canvasPitch; ++pad) {
            EXPECT_EQ(0xEEu, devOut[rowOff + pad]) << "device padding row " << y << " byte " << pad;
            EXPECT_EQ(0xEEu, cpuOut[rowOff + pad]) << "cpu padding row " << y << " byte " << pad;
        }
    }

    auto checkCanvas = GpuBuffer::Allocate(canvasBytes, 0, MemoryType::kDevice);
    ASSERT_NE(nullptr, checkCanvas);
    EXPECT_FALSE(renderer.Render(*checkCanvas, 0, canvasH, canvasPitch, rects, lines, texts, *stream));
    EXPECT_FALSE(renderer.Render(*checkCanvas, canvasW, 0, canvasPitch, rects, lines, texts, *stream));
    EXPECT_FALSE(renderer.Render(
        *checkCanvas, canvasW, canvasH, static_cast<std::size_t>(canvasW) * 3u - 1u, rects, lines, texts, *stream));

    renderer.Reset();
    EXPECT_FALSE(renderer.IsInitialized());
}

TEST(GpuImageOsdTest, GpuOsdRendererEdgeCasesOverlapAndDeterminism) {
    if (GpuDevice::GetDeviceCount() == 0) {
        GTEST_SKIP() << "No GPU device available on this host";
    }

    auto stream = GpuStream::Create(0);
    ASSERT_NE(nullptr, stream);
    const OsdGlyphAtlas atlas = OsdGlyphAtlas::CreateBuiltinAscii();
    ASSERT_TRUE(atlas.IsValid());

    {
        GpuOsdRenderer badRenderer;
        EXPECT_FALSE(badRenderer.Init(-1, atlas, *stream));
        EXPECT_FALSE(badRenderer.Init(1, atlas, *stream));
        EXPECT_FALSE(badRenderer.IsInitialized());
    }

    GpuOsdRenderer renderer;
    ASSERT_TRUE(renderer.Init(0, atlas, *stream));

    const int canvasW = 112;
    const int canvasH = 80;
    const std::size_t canvasPitch = static_cast<std::size_t>(canvasW) * 3u + 16u;
    const std::size_t canvasBytes = canvasPitch * static_cast<std::size_t>(canvasH);

    std::vector<std::uint8_t> initCanvas(canvasBytes, 0xEE);
    for (int y = 0; y < canvasH; ++y) {
        for (int x = 0; x < canvasW; ++x) {
            const std::size_t off = static_cast<std::size_t>(y) * canvasPitch + static_cast<std::size_t>(x) * 3u;
            initCanvas[off + 0] = 30;
            initCanvas[off + 1] = 50;
            initCanvas[off + 2] = 70;
        }
    }

    auto renderPairAndVerifyParity = [&](const std::vector<OsdRect>& rects,
                                         const std::vector<OsdLine>& lines,
                                         const std::vector<OsdText>& texts,
                                         const char* caseTag,
                                         std::vector<std::uint8_t>& outDev) {
        auto runOn = [&](MemoryType memType) {
            auto canvas = GpuBuffer::Allocate(canvasBytes, 0, memType);
            EXPECT_NE(nullptr, canvas);
            EXPECT_TRUE(canvas->CopyFromHost(initCanvas.data(), canvasBytes, stream.get()));
            EXPECT_TRUE(renderer.Render(*canvas, canvasW, canvasH, canvasPitch, rects, lines, texts, *stream));
            std::vector<std::uint8_t> out(canvasBytes, 0u);
            EXPECT_TRUE(canvas->CopyToHost(out.data(), canvasBytes, stream.get()));
            EXPECT_TRUE(stream->Synchronize());
            return out;
        };

        outDev = runOn(MemoryType::kDevice);
        const std::vector<std::uint8_t> outCpu = runOn(MemoryType::kPinnedHost);
        ASSERT_EQ(canvasBytes, outDev.size());
        ASSERT_EQ(canvasBytes, outCpu.size());

        for (int y = 0; y < canvasH; ++y) {
            const std::size_t rowOff = static_cast<std::size_t>(y) * canvasPitch;
            for (int x = 0; x < canvasW; ++x) {
                const std::size_t off = rowOff + static_cast<std::size_t>(x) * 3u;
                ASSERT_EQ(outCpu[off + 0], outDev[off + 0]) << caseTag << " parity (" << x << "," << y << ") B";
                ASSERT_EQ(outCpu[off + 1], outDev[off + 1]) << caseTag << " parity (" << x << "," << y << ") G";
                ASSERT_EQ(outCpu[off + 2], outDev[off + 2]) << caseTag << " parity (" << x << "," << y << ") R";
            }
            for (std::size_t pad = static_cast<std::size_t>(canvasW) * 3u; pad < canvasPitch; ++pad) {
                ASSERT_EQ(0xEEu, outDev[rowOff + pad]) << caseTag << " dev padding row " << y << " byte " << pad;
                ASSERT_EQ(0xEEu, outCpu[rowOff + pad]) << caseTag << " cpu padding row " << y << " byte " << pad;
            }
        }
    };

    {
        std::vector<OsdRect> rects;
        rects.push_back(OsdRect{8, 8, 40, 32, 1, OsdColor{240, 20, 20, 140}, true});
        rects.push_back(OsdRect{20, 14, 40, 32, 1, OsdColor{20, 240, 20, 160}, true});
        rects.push_back(OsdRect{14, 18, 36, 28, 3, OsdColor{20, 20, 240, 180}, false});
        rects.push_back(OsdRect{64, 8, 6, 10, 4, OsdColor{200, 180, 40, 150}, false});
        rects.push_back(OsdRect{74, 8, 12, 10, 0, OsdColor{10, 200, 220, 200}, false});
        rects.push_back(OsdRect{74, 22, 12, 10, -3, OsdColor{220, 10, 200, 200}, false});
        rects.push_back(OsdRect{10, 10, 0, 10, 2, OsdColor{255, 255, 255, 255}, true});
        rects.push_back(OsdRect{10, 10, 10, -5, 2, OsdColor{255, 255, 255, 255}, true});
        rects.push_back(OsdRect{10, 10, 20, 20, 2, OsdColor{255, 255, 255, 0}, true});
        rects.push_back(
            OsdRect{std::numeric_limits<int>::max() - 10, 0, 1000, 1000, 2, OsdColor{255, 0, 0, 255}, false});
        rects.push_back(OsdRect{-100000000, -100000000, 100000010, 100000010, 2, OsdColor{10, 10, 255, 120}, true});

        std::vector<OsdLine> lines;
        lines.push_back(OsdLine{4, 10, 80, 42, 3, OsdColor{255, 80, 40, 150}});
        lines.push_back(OsdLine{80, 10, 4, 42, 2, OsdColor{40, 255, 80, 170}});
        lines.push_back(OsdLine{30, 70, 40, 4, 2, OsdColor{80, 40, 255, 190}});
        lines.push_back(OsdLine{50, 4, 44, 70, 0, OsdColor{255, 255, 0, 180}});
        lines.push_back(OsdLine{90, 50, 90, 50, 3, OsdColor{0, 255, 255, 200}});
        lines.push_back(OsdLine{10, 60, 40, 60, 2, OsdColor{255, 255, 255, 0}});
        lines.push_back(OsdLine{-100000000, -100000000, 100000000, 100000000, 2, OsdColor{255, 128, 0, 160}});
        lines.push_back(OsdLine{std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::max(),
                                std::numeric_limits<int>::max(),
                                1,
                                OsdColor{128, 255, 64, 140}});

        std::vector<OsdText> texts;
        OsdText t1;
        t1.x = 12;
        t1.y = 12;
        t1.utf8Text = "A\nB";
        t1.textColor = OsdColor{255, 255, 255, 180};
        t1.bgColor = OsdColor{10, 20, 200, 140};
        t1.drawBg = true;
        texts.push_back(t1);

        OsdText t2;
        t2.x = 16;
        t2.y = 16;
        t2.utf8Text = "XY";
        t2.textColor = OsdColor{0, 255, 255, 180};
        t2.bgColor = OsdColor{200, 20, 10, 140};
        t2.drawBg = true;
        texts.push_back(t2);

        std::vector<std::uint8_t> devOut;
        renderPairAndVerifyParity(rects, lines, texts, "overlap_and_extreme", devOut);
    }

    {
        std::vector<OsdRect> noRects;
        std::vector<OsdLine> noLines;
        std::vector<OsdText> utf8Texts;

        OsdText overlong;
        overlong.x = 4;
        overlong.y = 4;
        overlong.utf8Text = std::string("X") + "\xC0\x8A" + "Y" + "\xE4\xB8\xAD" + "\xF0\x9F\x98\x80" + "\xED\xA0\x80" +
                            "\xF4\x90\x80\x80" + "\xE4\xB8";
        overlong.textColor = OsdColor{255, 255, 255, 255};
        overlong.bgColor = OsdColor{0, 180, 0, 255};
        overlong.drawBg = true;
        utf8Texts.push_back(overlong);

        OsdText multiline;
        multiline.x = 4;
        multiline.y = 40;
        multiline.utf8Text = "H\nI";
        multiline.textColor = OsdColor{255, 255, 0, 255};
        multiline.bgColor = OsdColor{0, 0, 0, 0};
        multiline.drawBg = false;
        utf8Texts.push_back(multiline);

        std::vector<std::uint8_t> devOut;
        renderPairAndVerifyParity(noRects, noLines, utf8Texts, "utf8_rfc3629", devOut);

        const std::size_t offBelowSingleLine = 24u * canvasPitch + 6u * 3u;
        EXPECT_EQ(30u, devOut[offBelowSingleLine + 0]);
        EXPECT_EQ(50u, devOut[offBelowSingleLine + 1]);
        EXPECT_EQ(70u, devOut[offBelowSingleLine + 2]);

        int secondLineLit = 0;
        for (int y = 56; y < 72; ++y) {
            for (int x = 4; x < 12; ++x) {
                const std::size_t off = static_cast<std::size_t>(y) * canvasPitch + static_cast<std::size_t>(x) * 3u;
                if (devOut[off + 0] == 255u && devOut[off + 1] == 255u && devOut[off + 2] == 0u) {
                    ++secondLineLit;
                }
            }
        }
        EXPECT_GT(secondLineLit, 10);
    }

    {
        const std::size_t counts[3] = {4u, 32u, 300u};
        for (std::size_t count : counts) {
            std::vector<OsdRect> rects;
            std::vector<OsdLine> lines;
            std::vector<OsdText> texts;
            rects.reserve(count);
            lines.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                OsdRect r;
                r.x = static_cast<int>((i * 7u) % 90u);
                r.y = static_cast<int>((i * 5u) % 60u);
                r.width = 16;
                r.height = 12;
                r.thickness = 1;
                r.color = OsdColor{static_cast<std::uint8_t>((i * 37u) & 0xFFu),
                                   static_cast<std::uint8_t>((i * 73u) & 0xFFu),
                                   static_cast<std::uint8_t>((i * 19u) & 0xFFu),
                                   128u};
                r.filled = ((i & 1u) == 0u);
                rects.push_back(r);

                OsdLine l;
                l.x1 = static_cast<int>((i * 11u) % 100u);
                l.y1 = static_cast<int>((i * 3u) % 70u);
                l.x2 = static_cast<int>(((i * 13u) + 15u) % 100u);
                l.y2 = static_cast<int>(((i * 9u) + 11u) % 70u);
                l.thickness = 1;
                l.color = OsdColor{200, 120, 60, 110};
                lines.push_back(l);
            }
            std::vector<std::uint8_t> devOut;
            renderPairAndVerifyParity(rects, lines, texts, "staging_grow", devOut);
        }
    }

    renderer.Reset();
    EXPECT_FALSE(renderer.IsInitialized());
}

}  // namespace

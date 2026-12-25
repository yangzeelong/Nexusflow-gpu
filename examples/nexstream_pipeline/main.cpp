#include <windows.h>

#include "DisplaySink.hpp"
#include "FrameSlot.hpp"
#include "MultiDisplaySink.hpp"
#include "NexStreamSourceModule.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Metrics.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow/PipelineContext.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>

#if NF_GPU_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace nexusflow;
using namespace nexusflow::gpu;
using namespace nexusflow::gpu::demo;

namespace {

/// Batch limit of the exported engine profile (tools/export_yolov8_trt.py is run
/// with --max-batch 16 for this demo). Asking for more routes than this fails on
/// every inference, so the demo refuses it up front.
const int kMaxEngineBatch = 16;

/// Largest composite GPU canvas size used for multi-route tiling.
const int kMaxCanvasWidth = 1920;
const int kMaxCanvasHeight = 1080;

/// Largest tile a multi-route grid uses before it is shrunk to fit the canvas/screen.
const int kMaxTileWidth = 960;
const int kMaxTileHeight = 540;

/// Grid shape of the tiled view: `cols = ceil(sqrt(routes))`,
/// `rows = ceil(routes / cols)`. The last row may be partially filled.
struct GridLayout {
    int cols = 1;
    int rows = 1;
};

GridLayout ComputeGrid(int routes) {
    GridLayout layout;
    layout.cols = 1;
    while (layout.cols * layout.cols < routes) {
        ++layout.cols;
    }
    layout.rows = (routes + layout.cols - 1) / layout.cols;
    return layout;
}

/// Per-route display state (used in single-route mode).
struct RouteState {
    std::shared_ptr<FrameSlot> slot;
    DisplayFrame current;
    bool hasFrame = false;
    std::uint64_t framesShown = 0;
};

/// Single-route display state list.
std::vector<RouteState> g_routes;

/// Multi-route GPU Tiling composite state.
bool g_compositeMode = false;
int g_routeCount = 1;
GridLayout g_compositeGrid;
std::shared_ptr<FrameSlot> g_compositeSlot;
std::shared_ptr<MultiDisplaySink> g_multiDisplaySink;
DisplayFrame g_compositeFrame;
bool g_hasCompositeFrame = false;

/// The single demo window shared by every route.
HWND g_hwnd = nullptr;

// Double-buffer state for WM_PAINT. Drawing straight to the window DC shows a
// black flash between FillRect and StretchDIBits at 30-60 fps, which reads as
// heavy flicker; the whole frame is composed off-screen and blitted once.
HDC g_memDC = nullptr;
HBITMAP g_memBmp = nullptr;
HGDIOBJ g_memOldBmp = nullptr;
int g_memW = 0;
int g_memH = 0;

/// Total frames shown across all routes, used for the aggregate FPS readout.
std::uint64_t g_framesShown = 0;
std::uint64_t g_lastFpsFrames = 0;
std::chrono::steady_clock::time_point g_lastFpsTime;

/// Set by console Ctrl+C/Ctrl+Break handler for graceful headless/GUI shutdown.
std::atomic<bool> g_stopRequested{false};

BOOL WINAPI ConsoleCtrlHandler(DWORD ctrlType) {
    switch (ctrlType) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
            g_stopRequested.store(true, std::memory_order_release);
            return TRUE;
        default:
            return FALSE;
    }
}

constexpr std::size_t kTrackPaletteSize = 8;
const COLORREF kTrackPalette[kTrackPaletteSize] = {
    RGB(255, 64, 64),   RGB(64, 255, 64),   RGB(64, 128, 255), RGB(255, 200, 0),
    RGB(255, 64, 255),  RGB(0, 220, 220),   RGB(180, 120, 255), RGB(255, 140, 0),
};
const COLORREF kUntrackedColor = RGB(160, 160, 160);

HPEN g_trackPens[kTrackPaletteSize] = {};
HPEN g_untrackedPen = nullptr;
HPEN g_gridPen = nullptr;
HBRUSH g_trackBrushes[kTrackPaletteSize] = {};
HBRUSH g_untrackedBrush = nullptr;

void InitGdiPalette() {
    for (std::size_t i = 0; i < kTrackPaletteSize; ++i) {
        if (g_trackPens[i] == nullptr) {
            g_trackPens[i] = CreatePen(PS_SOLID, 2, kTrackPalette[i]);
        }
        if (g_trackBrushes[i] == nullptr) {
            g_trackBrushes[i] = CreateSolidBrush(kTrackPalette[i]);
        }
    }
    if (g_untrackedPen == nullptr) {
        g_untrackedPen = CreatePen(PS_SOLID, 2, kUntrackedColor);
    }
    if (g_gridPen == nullptr) {
        g_gridPen = CreatePen(PS_SOLID, 1, RGB(64, 64, 64));
    }
    if (g_untrackedBrush == nullptr) {
        g_untrackedBrush = CreateSolidBrush(kUntrackedColor);
    }
}

void DestroyGdiPalette() {
    for (std::size_t i = 0; i < kTrackPaletteSize; ++i) {
        if (g_trackPens[i] != nullptr) {
            DeleteObject(g_trackPens[i]);
            g_trackPens[i] = nullptr;
        }
        if (g_trackBrushes[i] != nullptr) {
            DeleteObject(g_trackBrushes[i]);
            g_trackBrushes[i] = nullptr;
        }
    }
    if (g_untrackedPen != nullptr) {
        DeleteObject(g_untrackedPen);
        g_untrackedPen = nullptr;
    }
    if (g_gridPen != nullptr) {
        DeleteObject(g_gridPen);
        g_gridPen = nullptr;
    }
    if (g_untrackedBrush != nullptr) {
        DeleteObject(g_untrackedBrush);
        g_untrackedBrush = nullptr;
    }
}

HPEN GetTrackPen(int trackId) {
    if (trackId < 0) {
        if (g_untrackedPen == nullptr) {
            g_untrackedPen = CreatePen(PS_SOLID, 2, kUntrackedColor);
        }
        return g_untrackedPen;
    }
    const std::size_t idx = static_cast<std::size_t>(trackId) % kTrackPaletteSize;
    if (g_trackPens[idx] == nullptr) {
        g_trackPens[idx] = CreatePen(PS_SOLID, 2, kTrackPalette[idx]);
    }
    return g_trackPens[idx];
}

HBRUSH GetTrackBrush(int trackId) {
    if (trackId < 0) {
        if (g_untrackedBrush == nullptr) {
            g_untrackedBrush = CreateSolidBrush(kUntrackedColor);
        }
        return g_untrackedBrush;
    }
    const std::size_t idx = static_cast<std::size_t>(trackId) % kTrackPaletteSize;
    if (g_trackBrushes[idx] == nullptr) {
        g_trackBrushes[idx] = CreateSolidBrush(kTrackPalette[idx]);
    }
    return g_trackBrushes[idx];
}

/// Pixel rectangle of tile @p index inside @p client. Boundaries are computed
/// from the client size so leftover pixels are spread over the last row/column
/// instead of being clipped.
RECT TileRect(const RECT& client, const GridLayout& grid, int index) {
    const int col = index % grid.cols;
    const int row = index / grid.cols;
    const int clientW = client.right - client.left;
    const int clientH = client.bottom - client.top;
    RECT tile;
    tile.left = client.left + clientW * col / grid.cols;
    tile.right = client.left + clientW * (col + 1) / grid.cols;
    tile.top = client.top + clientH * row / grid.rows;
    tile.bottom = client.top + clientH * (row + 1) / grid.rows;
    return tile;
}

const char* CocoClassName(int classId) {
    static const char* const kNames[80] = {
        "person",        "bicycle",      "car",           "motorcycle",    "airplane",      "bus",
        "train",         "truck",        "boat",          "traffic light", "fire hydrant",  "stop sign",
        "parking meter", "bench",        "bird",          "cat",           "dog",           "horse",
        "sheep",         "cow",          "elephant",      "bear",          "zebra",         "giraffe",
        "backpack",      "umbrella",     "handbag",       "tie",           "suitcase",      "frisbee",
        "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat",  "baseball glove",
        "skateboard",    "surfboard",    "tennis racket", "bottle",        "wine glass",    "cup",
        "fork",          "knife",        "spoon",         "bowl",          "banana",        "apple",
        "sandwich",      "orange",       "broccoli",      "carrot",        "hot dog",       "pizza",
        "donut",         "cake",         "chair",         "couch",         "potted plant",  "bed",
        "dining table",  "toilet",       "tv",            "laptop",        "mouse",         "remote",
        "keyboard",      "cell phone",   "microwave",     "oven",          "toaster",       "sink",
        "refrigerator",  "book",         "clock",         "vase",          "scissors",      "teddy bear",
        "hair drier",    "toothbrush",
    };
    if (classId >= 0 && classId < 80) {
        return kNames[classId];
    }
    return "unknown";
}

COLORREF TrackColor(int trackId) {
    if (trackId < 0) {
        return kUntrackedColor;
    }
    return kTrackPalette[static_cast<std::size_t>(trackId) % kTrackPaletteSize];
}

/// COCO body keypoint connections of the 17-point YOLOv8-pose layout, drawn as
/// the skeleton of every pose.
const int kPoseSkeleton[][2] = {
    {0, 1},   {0, 2},   {1, 3},   {2, 4},   {5, 6},   {5, 7},   {7, 9},   {6, 8},
    {8, 10},  {5, 11},  {6, 12},  {11, 12}, {11, 13}, {13, 15}, {12, 14}, {14, 16},
};

/// Keypoints below this score are not drawn: the model reports low confidence
/// for occluded joints, which would otherwise show up as noise.
const float kPoseKeypointMinScore = 0.3f;

/// Radius in pixels of the dot drawn at every visible keypoint.
const int kPoseKeypointRadius = 3;

/// Draws the pose boxes and skeletons of @p frame. Coordinates are mapped with
/// the same @p offsetX/@p offsetY/@p scale the detection boxes use.
void DrawPoseOverlay(HDC hdc, int offsetX, int offsetY, double scale, const DisplayFrame& frame) {
    for (std::size_t i = 0; i < frame.poses.size(); ++i) {
        const PoseDetection& pose = frame.poses[i];
        const int trackId = i < frame.poseTrackIds.size() ? frame.poseTrackIds[i] : -1;
        const COLORREF color = TrackColor(trackId);

        const int x1 = offsetX + static_cast<int>(pose.box.x1 * scale);
        const int y1 = offsetY + static_cast<int>(pose.box.y1 * scale);
        const int x2 = offsetX + static_cast<int>(pose.box.x2 * scale);
        const int y2 = offsetY + static_cast<int>(pose.box.y2 * scale);

        HPEN pen = GetTrackPen(trackId);
        HGDIOBJ oldPen = SelectObject(hdc, pen);
        HGDIOBJ oldBrush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
        Rectangle(hdc, x1, y1, x2, y2);

        // A bone is drawn only when both of its keypoints are confident enough.
        const std::size_t keypointCount = pose.keypoints.size();
        for (const auto& bone : kPoseSkeleton) {
            const std::size_t from = static_cast<std::size_t>(bone[0]);
            const std::size_t to = static_cast<std::size_t>(bone[1]);
            if (from >= keypointCount || to >= keypointCount) {
                continue;
            }
            const Keypoint& a = pose.keypoints[from];
            const Keypoint& b = pose.keypoints[to];
            if (a.score < kPoseKeypointMinScore || b.score < kPoseKeypointMinScore) {
                continue;
            }
            MoveToEx(hdc, offsetX + static_cast<int>(a.x * scale),
                     offsetY + static_cast<int>(a.y * scale), nullptr);
            LineTo(hdc, offsetX + static_cast<int>(b.x * scale),
                   offsetY + static_cast<int>(b.y * scale));
        }
        SelectObject(hdc, oldBrush);
        SelectObject(hdc, oldPen);

        HBRUSH brush = GetTrackBrush(trackId);
        HGDIOBJ oldDotBrush = SelectObject(hdc, brush);
        HGDIOBJ oldDotPen = SelectObject(hdc, GetStockObject(NULL_PEN));
        for (std::size_t k = 0; k < keypointCount; ++k) {
            const Keypoint& keypoint = pose.keypoints[k];
            if (keypoint.score < kPoseKeypointMinScore) {
                continue;
            }
            const int cx = offsetX + static_cast<int>(keypoint.x * scale);
            const int cy = offsetY + static_cast<int>(keypoint.y * scale);
            Ellipse(hdc, cx - kPoseKeypointRadius, cy - kPoseKeypointRadius,
                    cx + kPoseKeypointRadius, cy + kPoseKeypointRadius);
        }
        SelectObject(hdc, oldDotPen);
        SelectObject(hdc, oldDotBrush);

        char label[64];
        std::snprintf(label, sizeof(label), "#%d pose %.2f", trackId, pose.score);
        SetTextColor(hdc, color);
        TextOutA(hdc, x1, y1 > 16 ? y1 - 16 : y1, label, static_cast<int>(std::strlen(label)));
    }
}

/// Draws the detection boxes of @p frame into the area the frame was stretched
/// to: @p offsetX/@p offsetY is the top-left of the drawn picture and @p scale
/// maps frame pixels to screen pixels.
void DrawOverlay(HDC hdc, int offsetX, int offsetY, double scale, const DisplayFrame& frame) {
    if (frame.width <= 0 || frame.height <= 0) {
        return;
    }
    SetBkMode(hdc, TRANSPARENT);
    // The pose branch fills `poses`, the detection branch fills `detections`.
    if (!frame.poses.empty()) {
        DrawPoseOverlay(hdc, offsetX, offsetY, scale, frame);
        return;
    }
    for (std::size_t i = 0; i < frame.detections.size(); ++i) {
        const Detection& detection = frame.detections[i];
        const int trackId = i < frame.trackIds.size() ? frame.trackIds[i] : -1;
        const int x1 = offsetX + static_cast<int>(detection.box.x1 * scale);
        const int y1 = offsetY + static_cast<int>(detection.box.y1 * scale);
        const int x2 = offsetX + static_cast<int>(detection.box.x2 * scale);
        const int y2 = offsetY + static_cast<int>(detection.box.y2 * scale);
        const COLORREF color = TrackColor(trackId);

        HPEN pen = GetTrackPen(trackId);
        HGDIOBJ oldPen = SelectObject(hdc, pen);
        HGDIOBJ oldBrush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
        Rectangle(hdc, x1, y1, x2, y2);
        SelectObject(hdc, oldBrush);
        SelectObject(hdc, oldPen);

        char label[64];
        std::snprintf(label, sizeof(label), "#%d %s %.2f", trackId,
                      CocoClassName(detection.classId), detection.score);
        SetTextColor(hdc, color);
        TextOutA(hdc, x1, y1 > 16 ? y1 - 16 : y1, label, static_cast<int>(std::strlen(label)));
    }
}

/// Validates that @p frame carries enough bytes for a 4-byte-aligned 24bpp BI_RGB DIB.
bool HasValidDib24Buffer(const DisplayFrame& frame) {
    if (frame.width <= 0 || frame.height <= 0 || frame.rgb.empty()) {
        return false;
    }
    const std::size_t width = static_cast<std::size_t>(frame.width);
    const std::size_t height = static_cast<std::size_t>(frame.height);
    if (width > (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
        return false;
    }
    const std::size_t dibStride = ((width * 3u) + 3u) & ~static_cast<std::size_t>(3u);
    if (height > std::numeric_limits<std::size_t>::max() / dibStride) {
        return false;
    }
    return frame.rgb.size() >= dibStride * height;
}

/// Strictly parses a base-10 signed 32-bit integer, rejecting empty strings,
/// trailing characters (e.g. "640px"), and out-of-range values.
bool ParseStrictInt(const char* text, int& out) {
    if (text == nullptr || *text == '\0') {
        return false;
    }
    errno = 0;
    char* endPtr = nullptr;
    const long parsed = std::strtol(text, &endPtr, 10);
    if (errno == ERANGE || endPtr == text || *endPtr != '\0') {
        return false;
    }
    if (parsed < static_cast<long>(std::numeric_limits<int>::min()) ||
        parsed > static_cast<long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

/// Draws one route's frame into @p tile, preserving the frame aspect ratio and
/// centring it; the surrounding letterbox stays black (the caller has already
/// filled the client area black).
void DrawTile(HDC hdc, const RECT& tile, const DisplayFrame& frame) {
    if (!HasValidDib24Buffer(frame)) {
        return;
    }
    const int tileW = tile.right - tile.left;
    const int tileH = tile.bottom - tile.top;
    if (tileW <= 0 || tileH <= 0) {
        return;
    }
    // Fit the frame inside the tile without distortion, then centre it.
    const double scale = std::min(static_cast<double>(tileW) / frame.width,
                                  static_cast<double>(tileH) / frame.height);
    const int drawW = static_cast<int>(frame.width * scale);
    const int drawH = static_cast<int>(frame.height * scale);
    const int offsetX = tile.left + (tileW - drawW) / 2;
    const int offsetY = tile.top + (tileH - drawH) / 2;

    BITMAPINFO bmi = {};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = frame.width;
    bmi.bmiHeader.biHeight = -frame.height; // top-down rows
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 24;
    bmi.bmiHeader.biCompression = BI_RGB;
    if (drawW == frame.width && drawH == frame.height) {
        SetDIBitsToDevice(hdc, offsetX, offsetY, static_cast<DWORD>(drawW), static_cast<DWORD>(drawH),
                          0, 0, 0, static_cast<UINT>(frame.height),
                          frame.rgb.data(), &bmi, DIB_RGB_COLORS);
    } else {
        SetStretchBltMode(hdc, COLORONCOLOR);
        StretchDIBits(hdc, offsetX, offsetY, drawW, drawH, 0, 0, frame.width, frame.height,
                      frame.rgb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
    }
    DrawOverlay(hdc, offsetX, offsetY, scale, frame);
}

/// Draws subtle grid separator lines and per-cell route labels over @p canvasRect.
void DrawGridChrome(HDC hdc, const RECT& canvasRect, const GridLayout& grid, int routeCount) {
    const int canvasW = canvasRect.right - canvasRect.left;
    const int canvasH = canvasRect.bottom - canvasRect.top;
    if (canvasW <= 0 || canvasH <= 0 || grid.cols <= 0 || grid.rows <= 0) {
        return;
    }

    if (g_gridPen == nullptr) {
        g_gridPen = CreatePen(PS_SOLID, 1, RGB(64, 64, 64));
    }
    HGDIOBJ oldPen = SelectObject(hdc, g_gridPen);
    for (int c = 1; c < grid.cols; ++c) {
        const int x = canvasRect.left + canvasW * c / grid.cols;
        MoveToEx(hdc, x, canvasRect.top, nullptr);
        LineTo(hdc, x, canvasRect.bottom);
    }
    for (int r = 1; r < grid.rows; ++r) {
        const int y = canvasRect.top + canvasH * r / grid.rows;
        MoveToEx(hdc, canvasRect.left, y, nullptr);
        LineTo(hdc, canvasRect.right, y);
    }
    SelectObject(hdc, oldPen);

    for (int route = 0; route < routeCount; ++route) {
        const RECT cell = TileRect(canvasRect, grid, route);
        char label[32];
        std::snprintf(label, sizeof(label), "route %d", route);
        SetBkMode(hdc, OPAQUE);
        SetBkColor(hdc, RGB(0, 0, 0));
        SetTextColor(hdc, RGB(255, 255, 255));
        TextOutA(hdc, cell.left + 4, cell.top + 4, label, static_cast<int>(std::strlen(label)));
    }
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc;
            GetClientRect(hwnd, &rc);
            if (rc.right <= 0 || rc.bottom <= 0) {
                EndPaint(hwnd, &ps);
                return 0;
            }
            if (g_memDC == nullptr) {
                g_memDC = CreateCompatibleDC(hdc);
            }
            if (g_memDC == nullptr) {
                EndPaint(hwnd, &ps);
                return 0;
            }
            if (g_memW != rc.right || g_memH != rc.bottom) {
                if (g_memBmp != nullptr) {
                    SelectObject(g_memDC, g_memOldBmp);
                    DeleteObject(g_memBmp);
                    g_memBmp = nullptr;
                }
                g_memBmp = CreateCompatibleBitmap(hdc, rc.right, rc.bottom);
                if (g_memBmp == nullptr) {
                    // Out of GDI resources: leave the size markers at 0 so the
                    // next WM_PAINT retries instead of blitting a stale bitmap.
                    g_memW = 0;
                    g_memH = 0;
                    EndPaint(hwnd, &ps);
                    return 0;
                }
                g_memOldBmp = SelectObject(g_memDC, g_memBmp);
                g_memW = rc.right;
                g_memH = rc.bottom;
            }
            // Compose the whole frame off-screen, then blit once: no visible
            // black flash between the background fill and the frame blit.
            FillRect(g_memDC, &rc, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
            if (g_compositeMode) {
                if (g_hasCompositeFrame && HasValidDib24Buffer(g_compositeFrame)) {
                    const int clientW = rc.right - rc.left;
                    const int clientH = rc.bottom - rc.top;
                    const double scale =
                        std::min(static_cast<double>(clientW) / g_compositeFrame.width,
                                 static_cast<double>(clientH) / g_compositeFrame.height);
                    const int drawW = static_cast<int>(g_compositeFrame.width * scale);
                    const int drawH = static_cast<int>(g_compositeFrame.height * scale);
                    const int offsetX = rc.left + (clientW - drawW) / 2;
                    const int offsetY = rc.top + (clientH - drawH) / 2;

                    BITMAPINFO bmi = {};
                    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                    bmi.bmiHeader.biWidth = g_compositeFrame.width;
                    bmi.bmiHeader.biHeight = -g_compositeFrame.height;
                    bmi.bmiHeader.biPlanes = 1;
                    bmi.bmiHeader.biBitCount = 24;
                    bmi.bmiHeader.biCompression = BI_RGB;
                    if (drawW == g_compositeFrame.width && drawH == g_compositeFrame.height) {
                        SetDIBitsToDevice(g_memDC,
                                          offsetX,
                                          offsetY,
                                          static_cast<DWORD>(drawW),
                                          static_cast<DWORD>(drawH),
                                          0,
                                          0,
                                          0,
                                          static_cast<UINT>(g_compositeFrame.height),
                                          g_compositeFrame.rgb.data(),
                                          &bmi,
                                          DIB_RGB_COLORS);
                    } else {
                        SetStretchBltMode(g_memDC, COLORONCOLOR);
                        StretchDIBits(g_memDC,
                                      offsetX,
                                      offsetY,
                                      drawW,
                                      drawH,
                                      0,
                                      0,
                                      g_compositeFrame.width,
                                      g_compositeFrame.height,
                                      g_compositeFrame.rgb.data(),
                                      &bmi,
                                      DIB_RGB_COLORS,
                                      SRCCOPY);
                    }
                    DrawOverlay(g_memDC, offsetX, offsetY, scale, g_compositeFrame);
                    const RECT canvasRect = {offsetX, offsetY, offsetX + drawW, offsetY + drawH};
                    DrawGridChrome(g_memDC, canvasRect, g_compositeGrid, g_routeCount);
                } else {
                    DrawGridChrome(g_memDC, rc, g_compositeGrid, g_routeCount);
                }
            } else {
                for (int route = 0; route < static_cast<int>(g_routes.size()); ++route) {
                    const RouteState& state = g_routes[static_cast<std::size_t>(route)];
                    if (state.hasFrame) {
                        DrawTile(g_memDC, rc, state.current);
                    }
                }
            }
            BitBlt(hdc, 0, 0, rc.right, rc.bottom, g_memDC, 0, 0, SRCCOPY);
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_ERASEBKGND:
            // The double buffer paints every pixel; erasing here only flickers.
            return 1;
        case WM_KEYDOWN:
            if (wParam == VK_ESCAPE) {
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        case WM_DESTROY:
            if (g_memBmp != nullptr) {
                SelectObject(g_memDC, g_memOldBmp);
                DeleteObject(g_memBmp);
                g_memBmp = nullptr;
            }
            if (g_memDC != nullptr) {
                DeleteDC(g_memDC);
                g_memDC = nullptr;
            }
            DestroyGdiPalette();
            // Closing the window ends the demo: all routes share one pipeline.
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProc(hwnd, msg, wParam, lParam);
}

/// Chooses the per-tile pixel size used for both the GPU tiling canvas and the
/// demo window. Single route keeps the full reference size; multi-route caps
/// the total canvas at 1920x1080 (and the desktop work area in GUI mode) and
/// aligns `tileWidth` to a multiple of 4 so BGR24 DIB scanlines are always
/// 4-byte aligned.
void ComputeTileSize(int routes, int width, int height, bool headless, int& tileWidth, int& tileHeight) {
    tileWidth = width;
    tileHeight = height;
    if (routes <= 1) {
        return;
    }
    const GridLayout grid = ComputeGrid(routes);
    int maxCanvasW = kMaxCanvasWidth;
    int maxCanvasH = kMaxCanvasHeight;
    if (!headless) {
        RECT workArea = {0, 0, kMaxCanvasWidth, kMaxCanvasHeight};
        if (SystemParametersInfoA(SPI_GETWORKAREA, 0, &workArea, 0)) {
            const int availW = workArea.right - workArea.left;
            const int availH = workArea.bottom - workArea.top;
            if (availW > 0) {
                maxCanvasW = std::min(maxCanvasW, availW);
            }
            if (availH > 0) {
                maxCanvasH = std::min(maxCanvasH, availH);
            }
        }
    }

    double scale = 1.0;
    scale = std::min(scale, static_cast<double>(kMaxTileWidth) / width);
    scale = std::min(scale, static_cast<double>(kMaxTileHeight) / height);
    scale = std::min(scale, static_cast<double>(maxCanvasW) /
                                (static_cast<double>(grid.cols) * width));
    scale = std::min(scale, static_cast<double>(maxCanvasH) /
                                (static_cast<double>(grid.rows) * height));

    const int rawW = std::max(4, static_cast<int>(width * scale));
    const int rawH = std::max(2, static_cast<int>(height * scale));
    tileWidth = std::max(4, (rawW / 4) * 4);
    tileHeight = std::max(2, (rawH / 2) * 2);
}

/// Creates the single demo window sized to hold the route grid.
bool CreateDemoWindow(HINSTANCE hInstance, int routes, int tileWidth, int tileHeight) {
    WNDCLASSA wc = {};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.lpszClassName = "NexusflowGpuNexStreamDemo";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if (RegisterClassA(&wc) == 0) {
        LOG_ERROR("Failed to register the window class");
        return false;
    }

    const GridLayout grid = ComputeGrid(routes);
    RECT windowRect = {0, 0, grid.cols * tileWidth, grid.rows * tileHeight};
    AdjustWindowRect(&windowRect, WS_OVERLAPPEDWINDOW, FALSE);
    const int windowWidth = windowRect.right - windowRect.left;
    const int windowHeight = windowRect.bottom - windowRect.top;

    char title[160];
    if (routes == 1) {
        std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo");
    } else {
        std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo  |  %d routes", routes);
    }
    g_hwnd = CreateWindowExA(0, wc.lpszClassName, title, WS_OVERLAPPEDWINDOW,
                             CW_USEDEFAULT, CW_USEDEFAULT, windowWidth, windowHeight,
                             nullptr, nullptr, hInstance, nullptr);
    if (!g_hwnd) {
        LOG_ERROR("Failed to create the demo window");
        return false;
    }
    InitGdiPalette();
    ShowWindow(g_hwnd, SW_SHOW);
    return true;
}

/// Scales the multi-route source decode size proportionally so the long side is
/// at most 640 px and both dimensions are positive even integers (without
/// upscaling smaller inputs), preserving aspect ratio (e.g. 1920x1080 -> 640x360).
void ComputeMultiRouteSourceSize(int srcWidth, int srcHeight, int& outWidth, int& outHeight) {
    constexpr int kMaxSide = 640;
    const int maxDim = std::max(srcWidth, srcHeight);
    double scale = 1.0;
    if (maxDim > kMaxSide) {
        scale = static_cast<double>(kMaxSide) / static_cast<double>(maxDim);
    }
    auto toPositiveEven = [](int value) {
        const int even = (value / 2) * 2;
        return even >= 2 ? even : 2;
    };
    outWidth = toPositiveEven(static_cast<int>(std::lround(srcWidth * scale)));
    outHeight = toPositiveEven(static_cast<int>(std::lround(srcHeight * scale)));
}

void PrintUsage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "Options:\n"
        "  --uri <path_or_url>      Video file or RTSP/RTMP URI (repeatable for multi-route)\n"
        "  --engine <path>          TensorRT detection engine path\n"
        "  --pose                   Run single-route pose estimation topology\n"
        "  --pose-engine <path>     TensorRT pose engine path\n"
        "  --width <px>             Source/display reference width (must be > 0)\n"
        "  --height <px>            Source/display reference height (must be > 0)\n"
        "  --routes <N>             Number of routes in [1, %d] (default 1)\n"
        "  --stagger-ms <ms>        Delay route i by i * ms after Init (default 0)\n"
        "  --headless               Run without creating a Win32 window (log FPS to console)\n"
        "  --duration <seconds>     Stop gracefully after N seconds and print summary (> 0)\n"
        "  --help, -h               Show this help message and exit\n",
        argv0 ? argv0 : "nexusflow_gpu_nexstream_demo",
        kMaxEngineBatch);
}

void PrintRunSummary(const std::shared_ptr<PipelineContext>& ctx, double elapsedSec) {
    std::size_t routeCount = 0;
    std::uint64_t totalDisplayed = 0;
    std::uint64_t minRouteFrames = 0;
    std::uint64_t maxRouteFrames = 0;

    if (g_compositeMode && g_multiDisplaySink) {
        const std::vector<std::uint64_t> counts = g_multiDisplaySink->GetRouteFrameCounts();
        routeCount = counts.size();
        totalDisplayed = g_multiDisplaySink->GetTotalDisplayedFrames();
        if (!counts.empty()) {
            minRouteFrames = std::numeric_limits<std::uint64_t>::max();
            for (std::uint64_t c : counts) {
                minRouteFrames = std::min(minRouteFrames, c);
                maxRouteFrames = std::max(maxRouteFrames, c);
            }
        }
    } else {
        routeCount = g_routes.size();
        totalDisplayed = g_framesShown;
        if (!g_routes.empty()) {
            minRouteFrames = std::numeric_limits<std::uint64_t>::max();
            for (const RouteState& state : g_routes) {
                minRouteFrames = std::min(minRouteFrames, state.framesShown);
                maxRouteFrames = std::max(maxRouteFrames, state.framesShown);
            }
        }
    }

    const double avgAggregateFps =
        elapsedSec > 0.0 ? static_cast<double>(totalDisplayed) / elapsedSec : 0.0;
    LOG_INFO("Summary: elapsed={:.2f}s routes={} totalDisplayedFrames={} avgAggregateFps={:.2f} "
             "routeFramesMin={} routeFramesMax={}",
             elapsedSec, routeCount, totalDisplayed, avgAggregateFps, minRouteFrames, maxRouteFrames);

    if (!ctx) {
        std::fflush(stdout);
        return;
    }
    const Metrics& metrics = ctx->GetMetrics();
    const auto counters = metrics.GetAllCounters();
    for (const auto& counter : counters) {
        if (counter.name.find("Display.") == 0 ||
            counter.name.find("Batcher.") == 0 ||
            counter.name.find("Infer.") == 0 ||
            counter.name.find("Postprocess.") == 0) {
            LOG_INFO("Metric counter {} = {}", counter.name, counter.total);
        }
    }
    const auto summaries = metrics.GetAllSummaries();
    for (const auto& summary : summaries) {
        if (summary.name.find("Display.") == 0 ||
            summary.name.find("Batcher.") == 0 ||
            summary.name.find("Infer.") == 0 ||
            summary.name.find("Postprocess.") == 0 ||
            summary.name == "Preprocess.preprocessMs" ||
            summary.name == "Preprocess0.preprocessMs") {
            LOG_INFO("Metric summary {} items={} avg={:.3f}ms p95={:.3f}ms p99={:.3f}ms max={:.3f}ms",
                     summary.name, summary.itemsTotal, summary.average, summary.p95, summary.p99, summary.max);
        }
    }
    std::fflush(stdout);
}

/// Single-route topology: source -> preprocess -> infer -> postprocess ->
/// DisplaySink -> the shared window (one full-window tile).
///
/// With @p poseMode the postprocess stage is GpuPosePostprocessModule (yolov8-pose
/// output -> FramePoses) instead of GpuPostprocessModule (-> FrameDetections);
/// every other stage is identical.
std::unique_ptr<Pipeline> BuildSingleRoutePipeline(const std::string& uri,
                                                   const std::string& enginePath,
                                                   int width,
                                                   int height,
                                                   bool poseMode) {
    auto slot = std::make_shared<FrameSlot>();
    auto frameCache = std::make_shared<FrameCache>(8);

    auto source = std::make_shared<NexStreamSourceModule>("Source", uri, frameCache);
    auto preprocess = std::make_shared<GpuPreprocessModule>("Preprocess");
    auto infer = std::make_shared<GpuInferModule>("Infer");
    std::shared_ptr<Module> postprocess;
    if (poseMode) {
        postprocess = std::make_shared<GpuPosePostprocessModule>("Postprocess");
    } else {
        postprocess = std::make_shared<GpuPostprocessModule>("Postprocess");
    }
    auto display = std::make_shared<DisplaySink>("Display", slot, frameCache);

    Config sourceCfg;
    sourceCfg.Add("outputWidth", width);
    sourceCfg.Add("outputHeight", height);
    sourceCfg.Add("liveDropOldFrames", false);
    sourceCfg.Add("loopFile", true);
    if (source->Configure(sourceCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Source");
        return nullptr;
    }

    Config preprocessCfg;
    preprocessCfg.Add("targetWidth", 640);
    preprocessCfg.Add("targetHeight", 640);
    preprocessCfg.Add("swapRB", false);
    preprocessCfg.Add("scale", 0.0039215686f);
    if (preprocess->Configure(preprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Preprocess");
        return nullptr;
    }

    Config inferCfg;
    inferCfg.Add("backend", std::string("tensorrt"));
    inferCfg.Add("modelPath", enginePath);
    inferCfg.Add("batchSize", 1);
    if (infer->Configure(inferCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Infer");
        return nullptr;
    }

    Config postprocessCfg;
    // GpuPosePostprocessModule decodes the yolov8-pose layout unconditionally, so
    // only the detection decoder takes a `format` key.
    if (!poseMode) {
        postprocessCfg.Add("format", std::string("yolov8"));
    }
    postprocessCfg.Add("scoreThreshold", 0.25f);
    postprocessCfg.Add("nmsIouThreshold", 0.45f);
    postprocessCfg.Add("maxDetections", 100);
    if (postprocess->Configure(postprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Postprocess");
        return nullptr;
    }

    Config displayCfg;
    displayCfg.Add("modelWidth", 640);
    displayCfg.Add("modelHeight", 640);
    if (display->Configure(displayCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Display");
        return nullptr;
    }

    PipelineBuilder builder;
    builder.AddModules(source, preprocess, infer, postprocess, display)
        .Connect(source, preprocess)
        .Connect(preprocess, infer)
        .Connect(infer, postprocess)
        .Connect(postprocess, display);
    auto pipeline = builder.Build(8);
    if (!pipeline) {
        LOG_ERROR("Failed to build pipeline");
        return nullptr;
    }

    RouteState state;
    state.slot = slot;
    g_routes.push_back(std::move(state));
    return pipeline;
}

/// Multi-route topology (converged): N sources -> 1 shared Preprocess ->
/// 1 Batcher (with partial-batch timeout) -> 1 Infer -> 1 Postprocess ->
/// MultiDisplaySink (GPU Tiling single canvas) -> one window.
///
/// @p staggerMs delays route i's source by `i * staggerMs` milliseconds from
/// the first `ProcessGpu()` call so routes ramp up smoothly.
std::unique_ptr<Pipeline> BuildMultiRoutePipeline(const std::vector<std::string>& uris,
                                                  int routes,
                                                  const std::string& enginePath,
                                                  int width,
                                                  int height,
                                                  int tileWidth,
                                                  int tileHeight,
                                                  int staggerMs) {
    const std::size_t routeCount = static_cast<std::size_t>(routes);
    const GridLayout grid = ComputeGrid(routes);

    auto preprocess = std::make_shared<GpuPreprocessModule>("Preprocess");
    auto batcher = std::make_shared<GpuBatcherModule>("Batcher", routeCount);
    auto infer = std::make_shared<GpuInferModule>("Infer");
    auto postprocess = std::make_shared<GpuPostprocessModule>("Postprocess");

    Config preprocessCfg;
    preprocessCfg.Add("targetWidth", 640);
    preprocessCfg.Add("targetHeight", 640);
    preprocessCfg.Add("swapRB", false);
    preprocessCfg.Add("scale", 0.0039215686f);
    preprocessCfg.Add<bool>("syncInputs", false);
    if (preprocess->Configure(preprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Preprocess");
        return nullptr;
    }

    // Dynamic batching across routes: emit full N-route batches immediately
    // when all routes are ready, or emit the ready subset after 20 ms so a
    // single slow route cannot stall or overflow the other routes.
    Config batcherCfg;
    batcherCfg.Add("routeCount", routes);
    // "batchSize" is the alias GpuBatcherModule accepts; the framework rejects
    // the legacy "maxBatchSize" key at Start() (NexusFlow 2.0 removed module
    // level batching).
    batcherCfg.Add("batchSize", routes);
    batcherCfg.Add("maxWaitMs", 20);
    batcherCfg.Add<bool>("syncInputs", false);
    if (batcher->Configure(batcherCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Batcher");
        return nullptr;
    }

    Config inferCfg;
    inferCfg.Add("backend", std::string("tensorrt"));
    inferCfg.Add("modelPath", enginePath);
    inferCfg.Add("batchSize", routes);
    if (infer->Configure(inferCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Infer");
        return nullptr;
    }

    Config postprocessCfg;
    postprocessCfg.Add("format", std::string("yolov8"));
    postprocessCfg.Add("nmsBackend", std::string("gpu"));
    postprocessCfg.Add("scoreThreshold", 0.25f);
    postprocessCfg.Add("nmsIouThreshold", 0.45f);
    postprocessCfg.Add("maxDetections", 100);
    if (postprocess->Configure(postprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Postprocess");
        return nullptr;
    }

    int srcOutWidth = 640;
    int srcOutHeight = 360;
    ComputeMultiRouteSourceSize(width, height, srcOutWidth, srcOutHeight);
    LOG_INFO("Multi-route source decode size: {}x{} (from reference {}x{})",
             srcOutWidth, srcOutHeight, width, height);

    PipelineBuilder builder;
    builder.AddModules(preprocess, batcher, infer, postprocess);

    std::vector<std::shared_ptr<FrameCache>> caches;
    caches.reserve(routeCount);

    for (std::size_t route = 0; route < routeCount; ++route) {
        const std::string suffix = std::to_string(route);
        // Repeated --uri gives each route its own source; a single --uri is
        // shared by every route.
        const std::string& routeUri = uris[route < uris.size() ? route : 0];

        // Every source numbers its frames from 1, so each route needs its own
        // cache deep enough to cover in-flight frames without silent eviction.
        auto cache = std::make_shared<FrameCache>(48);
        auto source = std::make_shared<NexStreamSourceModule>("Source" + suffix, routeUri, cache);

        Config sourceCfg;
        sourceCfg.Add("streamId", static_cast<int>(route));
        sourceCfg.Add("outputWidth", srcOutWidth);
        sourceCfg.Add("outputHeight", srcOutHeight);
        sourceCfg.Add("liveDropOldFrames", false);
        sourceCfg.Add("loopFile", true);
        sourceCfg.Add("fallbackPlaceholderOnFailure", true);
        sourceCfg.Add("startDelayMs", static_cast<int>(route) * staggerMs);
        if (source->Configure(sourceCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure Source{}", route);
            return nullptr;
        }

        builder.AddModule(source)
            .Connect(source, preprocess);

        caches.push_back(cache);
    }

    auto compositeSlot = std::make_shared<FrameSlot>();
    auto display = std::make_shared<MultiDisplaySink>(
        "Display", compositeSlot, caches, grid.cols, grid.rows, tileWidth, tileHeight);
    Config displayCfg;
    displayCfg.Add("modelWidth", 640);
    displayCfg.Add("modelHeight", 640);
    displayCfg.Add("gridCols", grid.cols);
    displayCfg.Add("gridRows", grid.rows);
    displayCfg.Add("tileWidth", tileWidth);
    displayCfg.Add("tileHeight", tileHeight);
    if (display->Configure(displayCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Display");
        return nullptr;
    }

    builder.AddModule(display)
        .Connect(preprocess, batcher)
        .Connect(batcher, infer)
        .Connect(infer, postprocess)
        .Connect(postprocess, display);
    // The worker reads `syncInputs` from the module config, not from Configure().
    builder.SetModuleConfig("Preprocess", preprocessCfg);
    builder.SetModuleConfig("Batcher", batcherCfg);

    auto pipeline = builder.Build(16);
    if (!pipeline) {
        LOG_ERROR("Failed to build pipeline");
        return nullptr;
    }

    g_compositeMode = true;
    g_routeCount = routes;
    g_compositeGrid = grid;
    g_compositeSlot = compositeSlot;
    g_multiDisplaySink = display;
    return pipeline;
}

} // namespace

int main(int argc, char** argv) {
    std::string uri = "third_party/test_clip_1080p.mp4";
    std::string enginePath = "third_party/yolov8n.engine";
    std::string poseEnginePath = "third_party/yolov8n-pose.engine";
    int width = 1920;
    int height = 1080;
    int routes = 1;
    int staggerMs = 0;
    bool pose = false;
    bool headless = false;
    double durationSec = 0.0;
    std::vector<std::string> uris;

    // Fall back to the bundled clip when the local 1080p capture is absent.
    {
        std::ifstream probe(uri);
        if (!probe.good()) {
            uri = "examples/nexstream_pipeline/assets/bus_loop_720p.mp4";
            width = 1280;
            height = 720;
        }
    }

    const char* argv0 = argc > 0 ? argv[0] : nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv0);
            return 0;
        } else if (arg == "--uri") {
            if (i + 1 >= argc) {
                LOG_ERROR("--uri requires a path or URL");
                return 1;
            }
            uri = argv[++i];
            uris.push_back(uri);
        } else if (arg == "--engine") {
            if (i + 1 >= argc) {
                LOG_ERROR("--engine requires a path");
                return 1;
            }
            enginePath = argv[++i];
        } else if (arg == "--pose") {
            pose = true;
        } else if (arg == "--pose-engine") {
            if (i + 1 >= argc) {
                LOG_ERROR("--pose-engine requires a path");
                return 1;
            }
            poseEnginePath = argv[++i];
        } else if (arg == "--width") {
            if (i + 1 >= argc) {
                LOG_ERROR("--width requires an integer value (> 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, width) || width <= 0) {
                LOG_ERROR("--width must be an integer > 0, got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--height") {
            if (i + 1 >= argc) {
                LOG_ERROR("--height requires an integer value (> 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, height) || height <= 0) {
                LOG_ERROR("--height must be an integer > 0, got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--routes") {
            if (i + 1 >= argc) {
                LOG_ERROR("--routes requires a value in [1, {}]", kMaxEngineBatch);
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, routes) || routes < 1 || routes > kMaxEngineBatch) {
                LOG_ERROR("--routes must be an integer in [1, {}], got '{}'", kMaxEngineBatch, valStr);
                return 1;
            }
        } else if (arg == "--stagger-ms") {
            if (i + 1 >= argc) {
                LOG_ERROR("--stagger-ms requires an integer value (>= 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            if (!ParseStrictInt(valStr, staggerMs)) {
                LOG_ERROR("--stagger-ms must be a valid integer, got '{}'", valStr);
                return 1;
            }
        } else if (arg == "--headless") {
            headless = true;
        } else if (arg == "--duration") {
            if (i + 1 >= argc) {
                LOG_ERROR("--duration requires a numeric value (> 0)");
                return 1;
            }
            const char* valStr = argv[++i];
            errno = 0;
            char* endPtr = nullptr;
            durationSec = std::strtod(valStr, &endPtr);
            if (errno == ERANGE || endPtr == valStr || *endPtr != '\0' ||
                !std::isfinite(durationSec) || durationSec <= 0.0) {
                LOG_ERROR("--duration must be a finite number > 0, got '{}'", valStr);
                return 1;
            }
        } else {
            LOG_ERROR("Unknown argument '{}'", arg);
            PrintUsage(argv0);
            return 1;
        }
    }
    if (uris.empty()) {
        uris.push_back(uri);
    }
    if (width <= 0 || height <= 0) {
        LOG_ERROR("--width and --height must be > 0, got {}x{}", width, height);
        return 1;
    }
    if (routes < 1 || routes > kMaxEngineBatch) {
        LOG_ERROR("--routes must be in [1, {}], got {}", kMaxEngineBatch, routes);
        return 1;
    }
    // The pose branch has no batched postprocess stage yet, so it only runs on
    // the single-route topology.
    if (pose && routes > 1) {
        LOG_ERROR("--pose currently supports a single route; drop --routes or run without --pose");
        return 1;
    }
    if (staggerMs < 0) {
        LOG_WARN("--stagger-ms must be >= 0, clamping {} to 0", staggerMs);
        staggerMs = 0;
    }
    if (routes > 1 && staggerMs > 0 &&
        staggerMs > std::numeric_limits<int>::max() / (routes - 1)) {
        LOG_ERROR("--stagger-ms {} overflows int when multiplied by routes - 1 ({})",
                  staggerMs, routes - 1);
        return 1;
    }

#if NF_GPU_HAS_CUDA
    {
        const cudaError_t flagErr = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        if (flagErr != cudaSuccess) {
            LOG_WARN("cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) failed: {}",
                     cudaGetErrorString(flagErr));
        }
    }
#endif

    int tileWidth = width;
    int tileHeight = height;
    ComputeTileSize(routes, width, height, headless, tileWidth, tileHeight);

    RegisterBuiltinGpuModules();

    g_compositeMode = false;
    g_routeCount = routes;
    g_hasCompositeFrame = false;

    std::unique_ptr<Pipeline> pipeline;
    if (routes == 1) {
        // A single route ignores --stagger-ms. --pose swaps the engine and the
        // postprocess stage; the rest of the topology is unchanged.
        const std::string& singleEnginePath = pose ? poseEnginePath : enginePath;
        pipeline = BuildSingleRoutePipeline(uri, singleEnginePath, width, height, pose);
    } else {
        pipeline = BuildMultiRoutePipeline(
            uris, routes, enginePath, width, height, tileWidth, tileHeight, staggerMs);
    }
    if (!pipeline) {
        return 1;
    }
    if (pipeline->Init() != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to init pipeline");
        return 1;
    }
    if (pipeline->Start() != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to start pipeline");
        pipeline->DeInit();
        return 1;
    }

    SetConsoleCtrlHandler(ConsoleCtrlHandler, TRUE);

    if (!headless) {
        HINSTANCE hInstance = GetModuleHandle(nullptr);
        if (!CreateDemoWindow(hInstance, routes, tileWidth, tileHeight)) {
            pipeline->Stop();
            pipeline->DeInit();
            g_multiDisplaySink.reset();
            g_compositeSlot.reset();
            g_routes.clear();
            return 1;
        }
    }

    const auto runStart = std::chrono::steady_clock::now();
    g_lastFpsTime = runStart;

    bool running = true;
    MSG msg;
    while (running) {
        if (!headless) {
            while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
                if (msg.message == WM_QUIT) {
                    running = false;
                    break;
                }
                TranslateMessage(&msg);
                DispatchMessageA(&msg);
            }
            if (!running) {
                break;
            }
        }

        if (g_stopRequested.load(std::memory_order_acquire)) {
            if (!headless && g_hwnd != nullptr) {
                DestroyWindow(g_hwnd);
            }
            break;
        }

        bool anyNewFrame = false;
        if (g_compositeMode) {
            DisplayFrame frame;
            if (g_compositeSlot && g_compositeSlot->TryTake(frame)) {
                g_compositeFrame = std::move(frame);
                g_hasCompositeFrame = true;
                anyNewFrame = true;
            }
            if (g_multiDisplaySink) {
                g_framesShown = g_multiDisplaySink->GetTotalDisplayedFrames();
            }
        } else {
            for (RouteState& state : g_routes) {
                DisplayFrame frame;
                if (state.slot && state.slot->TryTake(frame)) {
                    state.current = std::move(frame);
                    state.hasFrame = true;
                    ++state.framesShown;
                    ++g_framesShown;
                    anyNewFrame = true;
                }
            }
        }
        if (!headless && anyNewFrame) {
            InvalidateRect(g_hwnd, nullptr, FALSE);
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - g_lastFpsTime).count();
        if (elapsed >= 1.0) {
            // Aggregate FPS: frames from every route over the elapsed time.
            const double fps = static_cast<double>(g_framesShown - g_lastFpsFrames) / elapsed;
            std::size_t detections = 0;
            std::size_t poses = 0;
            if (g_compositeMode) {
                if (g_hasCompositeFrame) {
                    detections = g_compositeFrame.detections.size();
                }
            } else {
                for (const RouteState& state : g_routes) {
                    if (state.hasFrame) {
                        detections += state.current.detections.size();
                        poses += state.current.poses.size();
                    }
                }
            }
            if (headless) {
                LOG_INFO("Headless: routes={} frames={} fps={:.1f} detections={} poses={}",
                         g_routeCount, g_framesShown, fps, detections, poses);
            } else {
                char title[160];
                if (g_routeCount == 1) {
                    if (pose) {
                        std::snprintf(title, sizeof(title),
                                      "Nexusflow-gpu + NexStream demo  |  %.1f FPS  |  %zu poses",
                                      fps, poses);
                    } else {
                        std::snprintf(title, sizeof(title),
                                      "Nexusflow-gpu + NexStream demo  |  %.1f FPS  |  %zu detections",
                                      fps, detections);
                    }
                } else {
                    std::snprintf(title, sizeof(title),
                                  "Nexusflow-gpu + NexStream demo  |  %d routes  |  %.1f FPS  |  %zu detections",
                                  g_routeCount, fps, detections);
                }
                SetWindowTextA(g_hwnd, title);
            }
            g_lastFpsFrames = g_framesShown;
            g_lastFpsTime = now;
        }

        if (durationSec > 0.0 &&
            std::chrono::duration<double>(now - runStart).count() >= durationSec) {
            if (!headless && g_hwnd != nullptr) {
                DestroyWindow(g_hwnd);
            }
            break;
        }

        Sleep(1);
    }

    const double totalElapsedSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - runStart).count();
    auto ctx = pipeline->GetContext();
    pipeline->Stop();
    PrintRunSummary(ctx, totalElapsedSec);
    pipeline->DeInit();
    g_multiDisplaySink.reset();
    g_compositeSlot.reset();
    g_routes.clear();
    return 0;
}

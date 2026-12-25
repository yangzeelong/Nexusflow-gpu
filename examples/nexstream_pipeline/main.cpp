#include <windows.h>

#include "DisplaySink.hpp"
#include "FrameSlot.hpp"
#include "MultiDisplaySink.hpp"
#include "NexStreamSourceModule.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/modules/GpuBatcherModule.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPosePostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace nexusflow;
using namespace nexusflow::gpu;
using namespace nexusflow::gpu::demo;

namespace {

/// Upper bound on the number of routes: the tiles are laid out in one window and
/// the engine batch dimension grows with the route count.
const int kMaxRoutes = 32;
/// Batch limit of the exported engine profile (tools/export_yolov8_trt.py is run
/// with --max-batch 16 for this demo). Asking for more routes than this fails on
/// every inference, so the demo refuses it up front.
const int kMaxEngineBatch = 16;

/// Largest tile a multi-route grid uses before it is shrunk to fit the screen.
/// A 1920x1080 tile would make a 2x2 grid larger than most displays, so tiles are
/// capped here and then scaled down further to the screen work area.
const int kMaxTileWidth = 960;
const int kMaxTileHeight = 540;

/// Per-route display state. Every route shares one window; the grid layout is
/// derived from the route count, so no per-window handle is stored here.
struct RouteState {
    std::shared_ptr<FrameSlot> slot;
    DisplayFrame current;
    bool hasFrame = false;
    std::uint64_t framesShown = 0;
};

/// Route states indexed by route. Filled before the window is created and never
/// resized afterwards, so the window procedure can index it safely.
std::vector<RouteState> g_routes;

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
    static const COLORREF kPalette[] = {
        RGB(255, 64, 64),   RGB(64, 255, 64),   RGB(64, 128, 255), RGB(255, 200, 0),
        RGB(255, 64, 255),  RGB(0, 220, 220),   RGB(180, 120, 255), RGB(255, 140, 0),
    };
    if (trackId < 0) {
        return RGB(160, 160, 160);
    }
    const std::size_t count = sizeof(kPalette) / sizeof(kPalette[0]);
    return kPalette[static_cast<std::size_t>(trackId) % count];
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

        HPEN pen = CreatePen(PS_SOLID, 2, color);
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
        DeleteObject(pen);

        HBRUSH brush = CreateSolidBrush(color);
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
        DeleteObject(brush);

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

        HPEN pen = CreatePen(PS_SOLID, 2, color);
        HGDIOBJ oldPen = SelectObject(hdc, pen);
        HGDIOBJ oldBrush = SelectObject(hdc, GetStockObject(NULL_BRUSH));
        Rectangle(hdc, x1, y1, x2, y2);
        SelectObject(hdc, oldBrush);
        SelectObject(hdc, oldPen);
        DeleteObject(pen);

        char label[64];
        std::snprintf(label, sizeof(label), "#%d %s %.2f", trackId,
                      CocoClassName(detection.classId), detection.score);
        SetTextColor(hdc, color);
        TextOutA(hdc, x1, y1 > 16 ? y1 - 16 : y1, label, static_cast<int>(std::strlen(label)));
    }
}

/// Draws one route's frame into @p tile, preserving the frame aspect ratio and
/// centring it; the surrounding letterbox stays black (the caller has already
/// filled the client area black).
void DrawTile(HDC hdc, const RECT& tile, const DisplayFrame& frame) {
    if (frame.width <= 0 || frame.height <= 0 || frame.rgb.empty()) {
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
    StretchDIBits(hdc, offsetX, offsetY, drawW, drawH, 0, 0, frame.width, frame.height,
                  frame.rgb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
    DrawOverlay(hdc, offsetX, offsetY, scale, frame);
}

/// Small "route i" tag in the tile's top-left corner so the tiles are easy to
/// tell apart. Skipped for a single route, which keeps the original look.
void DrawRouteLabel(HDC hdc, const RECT& tile, int route) {
    char label[32];
    std::snprintf(label, sizeof(label), "route %d", route);
    SetBkMode(hdc, OPAQUE);
    SetBkColor(hdc, RGB(0, 0, 0));
    SetTextColor(hdc, RGB(255, 255, 255));
    TextOutA(hdc, tile.left + 4, tile.top + 4, label, static_cast<int>(std::strlen(label)));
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
            const GridLayout grid = ComputeGrid(static_cast<int>(g_routes.size()));
            SetStretchBltMode(g_memDC, HALFTONE);
            for (int route = 0; route < static_cast<int>(g_routes.size()); ++route) {
                const RECT tile = TileRect(rc, grid, route);
                const RouteState& state = g_routes[static_cast<std::size_t>(route)];
                if (state.hasFrame) {
                    DrawTile(g_memDC, tile, state.current);
                }
                if (g_routes.size() > 1) {
                    DrawRouteLabel(g_memDC, tile, route);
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
                PostQuitMessage(0);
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
            // Closing the window ends the demo: all routes share one pipeline.
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProc(hwnd, msg, wParam, lParam);
}

/// Stamps the route index on every GpuFrame it forwards.
///
/// NexStreamSourceModule leaves `GpuFrame::streamId` at 0, and the multi-route
/// GpuBatcherModule routes items by `streamId`, so each route needs a tag
/// between its source and its preprocess stage. The frame buffer is shared, not
/// copied: only the GpuFrame header is rewritten.
class RouteTagModule : public GpuModuleBase {
public:
    RouteTagModule(std::string name, std::uint32_t routeIndex, int defaultDeviceId = 0)
        : GpuModuleBase(std::move(name), defaultDeviceId), m_routeIndex(routeIndex) {}

protected:
    void ProcessGpu(Message& inputMessage, GpuStream& /*stream*/) override {
        const auto* frame = inputMessage.BorrowPtr<GpuFrame>();
        if (frame == nullptr) {
            LOG_WARN("RouteTagModule '{}': expected GpuFrame, got {}",
                     GetModuleName(), inputMessage.ToString());
            return;
        }
        GpuFrame tagged = *frame;
        tagged.streamId = m_routeIndex;
        Broadcast(MakeMessage(std::move(tagged), GetModuleName()));
    }

private:
    std::uint32_t m_routeIndex = 0;
};

/// Chooses the per-tile pixel size used to size the window. A single route keeps
/// the original full-size window; a grid is capped at 960x540 per tile and then
/// shrunk to fit the screen work area so the whole grid stays visible.
void ComputeTileSize(int routes, int width, int height, int& tileWidth, int& tileHeight) {
    tileWidth = width;
    tileHeight = height;
    if (routes <= 1) {
        return;
    }
    const GridLayout grid = ComputeGrid(routes);
    RECT workArea = {0, 0, 1920, 1080};
    SystemParametersInfoA(SPI_GETWORKAREA, 0, &workArea, 0);
    const int availW = workArea.right - workArea.left;
    const int availH = workArea.bottom - workArea.top;

    double scale = 1.0;
    scale = std::min(scale, static_cast<double>(kMaxTileWidth) / width);
    scale = std::min(scale, static_cast<double>(kMaxTileHeight) / height);
    if (availW > 0) {
        scale = std::min(scale, static_cast<double>(availW) /
                                    (static_cast<double>(grid.cols) * width));
    }
    if (availH > 0) {
        scale = std::min(scale, static_cast<double>(availH) /
                                    (static_cast<double>(grid.rows) * height));
    }
    tileWidth = std::max(1, static_cast<int>(width * scale));
    tileHeight = std::max(1, static_cast<int>(height * scale));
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
    ShowWindow(g_hwnd, SW_SHOW);
    return true;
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

/// Multi-route topology: N sources -> N route tags -> N preprocess stages ->
/// one batcher -> one infer -> one postprocess -> MultiDisplaySink -> one window
/// tiled into N cells.
///
/// @p staggerMs delays route i's source by `i * staggerMs` milliseconds so the
/// routes start pulling their streams one after another instead of all at once.
std::unique_ptr<Pipeline> BuildMultiRoutePipeline(const std::vector<std::string>& uris,
                                                  int routes,
                                                  const std::string& enginePath,
                                                  int width,
                                                  int height,
                                                  int staggerMs) {
    const std::size_t routeCount = static_cast<std::size_t>(routes);

    auto batcher = std::make_shared<GpuBatcherModule>("Batcher", routeCount);
    auto infer = std::make_shared<GpuInferModule>("Infer");
    auto postprocess = std::make_shared<GpuPostprocessModule>("Postprocess");

    // One item per route per batch, so the batch dimension equals the route
    // count and the engine sees a fixed N-wide batch.
    Config batcherCfg;
    batcherCfg.Add("routeCount", routes);
    // "batchSize" is the alias GpuBatcherModule accepts; the framework rejects
    // the legacy "maxBatchSize" key at Start() (NexusFlow 2.0 removed module
    // level batching).
    batcherCfg.Add("batchSize", routes);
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
    postprocessCfg.Add("scoreThreshold", 0.25f);
    postprocessCfg.Add("nmsIouThreshold", 0.45f);
    postprocessCfg.Add("maxDetections", 100);
    if (postprocess->Configure(postprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Postprocess");
        return nullptr;
    }

    PipelineBuilder builder;
    builder.AddModules(batcher, infer, postprocess);

    std::vector<std::shared_ptr<FrameSlot>> slots;
    std::vector<std::shared_ptr<FrameCache>> caches;
    slots.reserve(routeCount);
    caches.reserve(routeCount);

    for (std::size_t route = 0; route < routeCount; ++route) {
        const std::string suffix = std::to_string(route);
        // Repeated --uri gives each route its own source; a single --uri is
        // shared by every route.
        const std::string& routeUri = uris[route < uris.size() ? route : 0];

        // Every source numbers its frames from 1, so each route needs its own
        // cache: a shared one would let one route overwrite another's frame.
        // The cache is deeper than the single-route case because a 16-route
        // display drains slower than the sources produce.
        auto cache = std::make_shared<FrameCache>(32);
        auto slot = std::make_shared<FrameSlot>();
        auto source = std::make_shared<NexStreamSourceModule>("Source" + suffix, routeUri, cache);
        auto tagger = std::make_shared<RouteTagModule>("RouteTag" + suffix, static_cast<std::uint32_t>(route));
        auto preprocess = std::make_shared<GpuPreprocessModule>("Preprocess" + suffix);

        // Multi-route tiles are small, so decoding at the model size instead of
        // full resolution cuts the per-frame D2H volume by ~5x (16 routes at
        // 1920x1080 would copy ~100 MB per frame and starve the display).
        Config sourceCfg;
        sourceCfg.Add("outputWidth", 640);
        sourceCfg.Add("outputHeight", 640);
        sourceCfg.Add("liveDropOldFrames", false);
        sourceCfg.Add("loopFile", true);
        // Stagger the stream pull: route i starts `i * staggerMs` ms later. The
        // source emits placeholder black frames during the delay so the batcher
        // still sees every route ready.
        sourceCfg.Add("startDelayMs", static_cast<int>(route) * staggerMs);
        if (source->Configure(sourceCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure Source{}", route);
            return nullptr;
        }

        Config preprocessCfg;
        preprocessCfg.Add("targetWidth", 640);
        preprocessCfg.Add("targetHeight", 640);
        preprocessCfg.Add("swapRB", false);
        preprocessCfg.Add("scale", 0.0039215686f);
        if (preprocess->Configure(preprocessCfg) != ErrorCode::SUCCESS) {
            LOG_ERROR("Failed to configure Preprocess{}", route);
            return nullptr;
        }

        builder.AddModules(source, tagger, preprocess)
            .Connect(source, tagger)
            .Connect(tagger, preprocess)
            .Connect(preprocess, batcher);

        slots.push_back(slot);
        caches.push_back(cache);

        RouteState state;
        state.slot = slot;
        g_routes.push_back(std::move(state));
    }

    auto display = std::make_shared<MultiDisplaySink>("Display", slots, caches);
    Config displayCfg;
    displayCfg.Add("modelWidth", 640);
    displayCfg.Add("modelHeight", 640);
    if (display->Configure(displayCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Display");
        return nullptr;
    }

    builder.AddModule(display)
        .Connect(batcher, infer)
        .Connect(infer, postprocess)
        .Connect(postprocess, display);
    // The worker reads `syncInputs` from the module config, not from Configure().
    builder.SetModuleConfig("Batcher", batcherCfg);

    auto pipeline = builder.Build(8);
    if (!pipeline) {
        LOG_ERROR("Failed to build pipeline");
        return nullptr;
    }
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

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--uri" && i + 1 < argc) {
            uri = argv[++i];
            uris.push_back(uri);
        } else if (arg == "--engine" && i + 1 < argc) {
            enginePath = argv[++i];
        } else if (arg == "--pose") {
            pose = true;
        } else if (arg == "--pose-engine" && i + 1 < argc) {
            poseEnginePath = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            height = std::atoi(argv[++i]);
        } else if (arg == "--routes" && i + 1 < argc) {
            routes = std::atoi(argv[++i]);
        } else if (arg == "--stagger-ms" && i + 1 < argc) {
            staggerMs = std::atoi(argv[++i]);
        }
    }
    if (uris.empty()) {
        uris.push_back(uri);
    }
    if (routes < 1 || routes > kMaxRoutes) {
        LOG_ERROR("--routes must be in [1, {}], got {}", kMaxRoutes, routes);
        return 1;
    }
    // The batched engine has a fixed profile range; asking for more routes than
    // it accepts would fail on every inference with a black window and a log
    // flood, so refuse up front.
    if (routes > kMaxEngineBatch) {
        LOG_ERROR("--routes {} exceeds the engine batch limit {}; re-export the engine with a larger "
                  "--max-batch or lower --routes",
                  routes, kMaxEngineBatch);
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

    RegisterBuiltinGpuModules();

    std::unique_ptr<Pipeline> pipeline;
    if (routes == 1) {
        // A single route ignores --stagger-ms. --pose swaps the engine and the
        // postprocess stage; the rest of the topology is unchanged.
        const std::string& singleEnginePath = pose ? poseEnginePath : enginePath;
        pipeline = BuildSingleRoutePipeline(uri, singleEnginePath, width, height, pose);
    } else {
        pipeline = BuildMultiRoutePipeline(uris, routes, enginePath, width, height, staggerMs);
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

    int tileWidth = width;
    int tileHeight = height;
    ComputeTileSize(routes, width, height, tileWidth, tileHeight);

    HINSTANCE hInstance = GetModuleHandle(nullptr);
    if (!CreateDemoWindow(hInstance, routes, tileWidth, tileHeight)) {
        pipeline->Stop();
        pipeline->DeInit();
        return 1;
    }

    g_lastFpsTime = std::chrono::steady_clock::now();

    bool running = true;
    MSG msg;
    while (running) {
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

        bool anyNewFrame = false;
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
        if (anyNewFrame) {
            InvalidateRect(g_hwnd, nullptr, FALSE);
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - g_lastFpsTime).count();
        if (elapsed >= 1.0) {
            // Aggregate FPS: frames from every route over the elapsed time.
            const double fps = static_cast<double>(g_framesShown - g_lastFpsFrames) / elapsed;
            std::size_t detections = 0;
            std::size_t poses = 0;
            for (const RouteState& state : g_routes) {
                if (state.hasFrame) {
                    detections += state.current.detections.size();
                    poses += state.current.poses.size();
                }
            }
            char title[160];
            if (g_routes.size() == 1) {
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
                              "Nexusflow-gpu + NexStream demo  |  %zu routes  |  %.1f FPS  |  %zu detections",
                              g_routes.size(), fps, detections);
            }
            SetWindowTextA(g_hwnd, title);
            g_lastFpsFrames = g_framesShown;
            g_lastFpsTime = now;
        }
        Sleep(1);
    }

    pipeline->Stop();
    pipeline->DeInit();
    return 0;
}

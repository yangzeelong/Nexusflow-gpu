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
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>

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

/// Upper bound on the number of routes: the windows are tiled on screen and the
/// engine batch dimension grows with the route count.
const int kMaxRoutes = 8;

/// Per-window state. One entry per route; the window procedure finds its entry
/// through GWLP_USERDATA, which holds the route index.
struct WindowState {
    HWND hwnd = nullptr;
    std::shared_ptr<FrameSlot> slot;
    DisplayFrame current;
    bool hasFrame = false;
    std::uint64_t framesShown = 0;
    std::uint64_t lastFpsFrames = 0;
    std::chrono::steady_clock::time_point lastFpsTime;
};

/// Window states indexed by route. Filled before any window is created and
/// never resized afterwards, so the window procedure can index it safely.
std::vector<WindowState> g_windows;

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

void DrawOverlay(HDC hdc, const RECT& rc, const DisplayFrame& frame) {
    if (frame.width <= 0 || frame.height <= 0) {
        return;
    }
    const double sx = static_cast<double>(rc.right) / static_cast<double>(frame.width);
    const double sy = static_cast<double>(rc.bottom) / static_cast<double>(frame.height);

    SetBkMode(hdc, TRANSPARENT);
    for (std::size_t i = 0; i < frame.detections.size(); ++i) {
        const Detection& detection = frame.detections[i];
        const int trackId = i < frame.trackIds.size() ? frame.trackIds[i] : -1;
        const int x1 = static_cast<int>(detection.box.x1 * sx);
        const int y1 = static_cast<int>(detection.box.y1 * sy);
        const int x2 = static_cast<int>(detection.box.x2 * sx);
        const int y2 = static_cast<int>(detection.box.y2 * sy);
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

/// Resolves the state of @p hwnd through the route index bound to it.
WindowState* StateOf(HWND hwnd) {
    const std::size_t routeIndex = static_cast<std::size_t>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    if (routeIndex >= g_windows.size()) {
        return nullptr;
    }
    return &g_windows[routeIndex];
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc;
            GetClientRect(hwnd, &rc);
            const WindowState* state = StateOf(hwnd);
            if (state != nullptr && state->hasFrame && !state->current.rgb.empty()) {
                const DisplayFrame& frame = state->current;
                BITMAPINFO bmi = {};
                bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                bmi.bmiHeader.biWidth = frame.width;
                bmi.bmiHeader.biHeight = -frame.height; // top-down rows
                bmi.bmiHeader.biPlanes = 1;
                bmi.bmiHeader.biBitCount = 24;
                bmi.bmiHeader.biCompression = BI_RGB;
                SetStretchBltMode(hdc, HALFTONE);
                StretchDIBits(hdc, 0, 0, rc.right, rc.bottom, 0, 0, frame.width, frame.height,
                              frame.rgb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
                DrawOverlay(hdc, rc, frame);
            } else {
                FillRect(hdc, &rc, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
            }
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_KEYDOWN:
            if (wParam == VK_ESCAPE) {
                PostQuitMessage(0);
                return 0;
            }
            break;
        case WM_DESTROY:
            // Closing any window ends the demo: all routes share one pipeline.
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

/// Creates one window per route and binds the route index to it.
bool CreateWindows(HINSTANCE hInstance, int width, int height) {
    WNDCLASSA wc = {};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.lpszClassName = "NexusflowGpuNexStreamDemo";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if (RegisterClassA(&wc) == 0) {
        LOG_ERROR("Failed to register the window class");
        return false;
    }

    const int routes = static_cast<int>(g_windows.size());
    // Tile the windows: a single route keeps the original default placement,
    // several routes are laid out in a grid scaled to the frame size.
    int columns = 1;
    while (columns * columns < routes) {
        ++columns;
    }
    const int rows = (routes + columns - 1) / columns;
    const int windowWidth = width / columns + 16;
    const int windowHeight = height / rows + 39;

    for (int route = 0; route < routes; ++route) {
        const int x = routes == 1 ? CW_USEDEFAULT : (route % columns) * windowWidth;
        const int y = routes == 1 ? CW_USEDEFAULT : (route / columns) * windowHeight;
        char title[160];
        if (routes == 1) {
            std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo");
        } else {
            std::snprintf(title, sizeof(title), "Nexusflow-gpu + NexStream demo  |  route %d/%d",
                          route, routes);
        }
        HWND hwnd = CreateWindowExA(0, wc.lpszClassName, title, WS_OVERLAPPEDWINDOW,
                                    x, y, windowWidth, windowHeight, nullptr, nullptr, hInstance, nullptr);
        if (!hwnd) {
            LOG_ERROR("Failed to create the window for route {}", route);
            return false;
        }
        // The window procedure resolves its state through this index.
        SetWindowLongPtrA(hwnd, GWLP_USERDATA, static_cast<LONG_PTR>(route));
        g_windows[static_cast<std::size_t>(route)].hwnd = hwnd;
        ShowWindow(hwnd, SW_SHOW);
    }
    return true;
}

/// Single-route topology, unchanged: source -> preprocess -> infer -> postprocess
/// -> DisplaySink -> one window.
std::unique_ptr<Pipeline> BuildSingleRoutePipeline(const std::string& uri,
                                                   const std::string& enginePath,
                                                   int width,
                                                   int height) {
    auto slot = std::make_shared<FrameSlot>();
    auto frameCache = std::make_shared<FrameCache>(8);

    auto source = std::make_shared<NexStreamSourceModule>("Source", uri, frameCache);
    auto preprocess = std::make_shared<GpuPreprocessModule>("Preprocess");
    auto infer = std::make_shared<GpuInferModule>("Infer");
    auto postprocess = std::make_shared<GpuPostprocessModule>("Postprocess");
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
    postprocessCfg.Add("format", std::string("yolov8"));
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

    WindowState state;
    state.slot = slot;
    g_windows.push_back(std::move(state));
    return pipeline;
}

/// Multi-route topology: N sources -> N route tags -> N preprocess stages ->
/// one batcher -> one infer -> one postprocess -> MultiDisplaySink -> N windows.
std::unique_ptr<Pipeline> BuildMultiRoutePipeline(const std::vector<std::string>& uris,
                                                  int routes,
                                                  const std::string& enginePath,
                                                  int width,
                                                  int height) {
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
        auto cache = std::make_shared<FrameCache>(8);
        auto slot = std::make_shared<FrameSlot>();
        auto source = std::make_shared<NexStreamSourceModule>("Source" + suffix, routeUri, cache);
        auto tagger = std::make_shared<RouteTagModule>("RouteTag" + suffix, static_cast<std::uint32_t>(route));
        auto preprocess = std::make_shared<GpuPreprocessModule>("Preprocess" + suffix);

        Config sourceCfg;
        sourceCfg.Add("outputWidth", width);
        sourceCfg.Add("outputHeight", height);
        sourceCfg.Add("liveDropOldFrames", false);
        sourceCfg.Add("loopFile", true);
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

        WindowState state;
        state.slot = slot;
        g_windows.push_back(std::move(state));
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
    int width = 1920;
    int height = 1080;
    int routes = 1;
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
        } else if (arg == "--width" && i + 1 < argc) {
            width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            height = std::atoi(argv[++i]);
        } else if (arg == "--routes" && i + 1 < argc) {
            routes = std::atoi(argv[++i]);
        }
    }
    if (uris.empty()) {
        uris.push_back(uri);
    }
    if (routes < 1 || routes > kMaxRoutes) {
        LOG_ERROR("--routes must be in [1, {}], got {}", kMaxRoutes, routes);
        return 1;
    }

    RegisterBuiltinGpuModules();

    std::unique_ptr<Pipeline> pipeline;
    if (routes == 1) {
        pipeline = BuildSingleRoutePipeline(uri, enginePath, width, height);
    } else {
        pipeline = BuildMultiRoutePipeline(uris, routes, enginePath, width, height);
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

    HINSTANCE hInstance = GetModuleHandle(nullptr);
    if (!CreateWindows(hInstance, width, height)) {
        pipeline->Stop();
        pipeline->DeInit();
        return 1;
    }

    const auto startTime = std::chrono::steady_clock::now();
    for (WindowState& state : g_windows) {
        state.lastFpsTime = startTime;
    }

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

        for (std::size_t route = 0; route < g_windows.size(); ++route) {
            WindowState& state = g_windows[route];
            DisplayFrame frame;
            if (state.slot && state.slot->TryTake(frame)) {
                state.current = std::move(frame);
                state.hasFrame = true;
                ++state.framesShown;
                InvalidateRect(state.hwnd, nullptr, FALSE);
            }
        }

        const auto now = std::chrono::steady_clock::now();
        for (std::size_t route = 0; route < g_windows.size(); ++route) {
            WindowState& state = g_windows[route];
            const double elapsed = std::chrono::duration<double>(now - state.lastFpsTime).count();
            if (elapsed < 1.0) {
                continue;
            }
            const double fps = static_cast<double>(state.framesShown - state.lastFpsFrames) / elapsed;
            char title[160];
            if (g_windows.size() == 1) {
                std::snprintf(title, sizeof(title),
                              "Nexusflow-gpu + NexStream demo  |  %.1f FPS  |  %zu detections",
                              fps, state.current.detections.size());
            } else {
                std::snprintf(title, sizeof(title),
                              "Nexusflow-gpu + NexStream demo  |  route %zu/%zu  |  %.1f FPS  |  %zu detections",
                              route, g_windows.size(), fps, state.current.detections.size());
            }
            SetWindowTextA(state.hwnd, title);
            state.lastFpsFrames = state.framesShown;
            state.lastFpsTime = now;
        }
        Sleep(1);
    }

    pipeline->Stop();
    pipeline->DeInit();
    return 0;
}

#include <windows.h>

#include "DisplaySink.hpp"
#include "FrameSlot.hpp"
#include "NexStreamSourceModule.hpp"

#include <nexusflow/Logging.hpp>
#include <nexusflow/Pipeline.hpp>
#include <nexusflow/PipelineBuilder.hpp>
#include <nexusflow_gpu/GpuExtension.hpp>
#include <nexusflow_gpu/modules/GpuInferModule.hpp>
#include <nexusflow_gpu/modules/GpuPostprocessModule.hpp>
#include <nexusflow_gpu/modules/GpuPreprocessModule.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

using namespace nexusflow;
using namespace nexusflow::gpu;
using namespace nexusflow::gpu::demo;

namespace {

std::shared_ptr<FrameSlot> g_slot;
DisplayFrame g_current;
bool g_hasFrame = false;
std::uint64_t g_framesShown = 0;
std::uint64_t g_lastFpsFrames = 0;
std::chrono::steady_clock::time_point g_lastFpsTime;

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

void DrawOverlay(HDC hdc, const RECT& rc) {
    if (!g_hasFrame || g_current.width <= 0 || g_current.height <= 0) {
        return;
    }
    const double sx = static_cast<double>(rc.right) / static_cast<double>(g_current.width);
    const double sy = static_cast<double>(rc.bottom) / static_cast<double>(g_current.height);

    SetBkMode(hdc, TRANSPARENT);
    for (std::size_t i = 0; i < g_current.detections.size(); ++i) {
        const Detection& detection = g_current.detections[i];
        const int trackId = i < g_current.trackIds.size() ? g_current.trackIds[i] : -1;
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

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc;
            GetClientRect(hwnd, &rc);
            if (g_hasFrame && !g_current.rgb.empty()) {
                BITMAPINFO bmi = {};
                bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                bmi.bmiHeader.biWidth = g_current.width;
                bmi.bmiHeader.biHeight = -g_current.height; // top-down rows
                bmi.bmiHeader.biPlanes = 1;
                bmi.bmiHeader.biBitCount = 24;
                bmi.bmiHeader.biCompression = BI_RGB;
                SetStretchBltMode(hdc, HALFTONE);
                StretchDIBits(hdc, 0, 0, rc.right, rc.bottom, 0, 0, g_current.width, g_current.height,
                              g_current.rgb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
                DrawOverlay(hdc, rc);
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
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProc(hwnd, msg, wParam, lParam);
}

} // namespace

int main(int argc, char** argv) {
    std::string uri = "third_party/test_clip_1080p.mp4";
    std::string enginePath = "third_party/yolov8n.engine";
    int width = 1920;
    int height = 1080;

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
        } else if (arg == "--engine" && i + 1 < argc) {
            enginePath = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            height = std::atoi(argv[++i]);
        }
    }

    RegisterBuiltinGpuModules();

    g_slot = std::make_shared<FrameSlot>();
    auto frameCache = std::make_shared<FrameCache>(8);

    auto source = std::make_shared<NexStreamSourceModule>("Source", uri, frameCache);
    auto preprocess = std::make_shared<GpuPreprocessModule>("Preprocess");
    auto infer = std::make_shared<GpuInferModule>("Infer");
    auto postprocess = std::make_shared<GpuPostprocessModule>("Postprocess");
    auto display = std::make_shared<DisplaySink>("Display", g_slot, frameCache);

    Config sourceCfg;
    sourceCfg.Add("outputWidth", width);
    sourceCfg.Add("outputHeight", height);
    sourceCfg.Add("liveDropOldFrames", false);
    sourceCfg.Add("loopFile", true);
    if (source->Configure(sourceCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Source");
        return 1;
    }

    Config preprocessCfg;
    preprocessCfg.Add("targetWidth", 640);
    preprocessCfg.Add("targetHeight", 640);
    preprocessCfg.Add("swapRB", false);
    preprocessCfg.Add("scale", 0.0039215686f);
    if (preprocess->Configure(preprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Preprocess");
        return 1;
    }

    Config inferCfg;
    inferCfg.Add("backend", std::string("tensorrt"));
    inferCfg.Add("modelPath", enginePath);
    inferCfg.Add("batchSize", 1);
    if (infer->Configure(inferCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Infer");
        return 1;
    }

    Config postprocessCfg;
    postprocessCfg.Add("format", std::string("yolov8"));
    postprocessCfg.Add("scoreThreshold", 0.25f);
    postprocessCfg.Add("nmsIouThreshold", 0.45f);
    postprocessCfg.Add("maxDetections", 100);
    if (postprocess->Configure(postprocessCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Postprocess");
        return 1;
    }

    Config displayCfg;
    displayCfg.Add("modelWidth", 640);
    displayCfg.Add("modelHeight", 640);
    if (display->Configure(displayCfg) != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to configure Display");
        return 1;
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
        return 1;
    }
    if (pipeline->Init() != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to init pipeline");
        return 1;
    }
    if (pipeline->Start() != ErrorCode::SUCCESS) {
        LOG_ERROR("Failed to start pipeline");
        return 1;
    }

    HINSTANCE hInstance = GetModuleHandle(nullptr);
    WNDCLASSA wc = {};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.lpszClassName = "NexusflowGpuNexStreamDemo";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassA(&wc);

    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "Nexusflow-gpu + NexStream demo",
                                WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                width + 16, height + 39, nullptr, nullptr, hInstance, nullptr);
    if (!hwnd) {
        LOG_ERROR("Failed to create window");
        pipeline->Stop();
        pipeline->DeInit();
        return 1;
    }
    ShowWindow(hwnd, SW_SHOW);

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

        DisplayFrame frame;
        if (g_slot->TryTake(frame)) {
            g_current = std::move(frame);
            g_hasFrame = true;
            ++g_framesShown;
            InvalidateRect(hwnd, nullptr, FALSE);
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - g_lastFpsTime).count();
        if (elapsed >= 1.0) {
            const double fps = static_cast<double>(g_framesShown - g_lastFpsFrames) / elapsed;
            char title[160];
            std::snprintf(title, sizeof(title),
                          "Nexusflow-gpu + NexStream demo  |  %.1f FPS  |  %zu detections",
                          fps, g_current.detections.size());
            SetWindowTextA(hwnd, title);
            g_lastFpsFrames = g_framesShown;
            g_lastFpsTime = now;
        }
        Sleep(1);
    }

    pipeline->Stop();
    pipeline->DeInit();
    return 0;
}

#ifndef NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_SDL_DISPLAY_WINDOW_HPP
#define NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_SDL_DISPLAY_WINDOW_HPP

#include "FrameSlot.hpp"

#include <string>

struct SDL_Window;
struct SDL_Renderer;
struct SDL_Texture;

namespace nexusflow {
namespace gpu {
namespace demo {

/// User input actions polled from @ref SdlDisplayWindow.
/// Includes pagination and mouse click fields for Phase 2 multi-page interaction.
struct WindowAction {
    bool quit = false;
    int pageDelta = 0;
    bool leftClick = false;
    bool rightClick = false;
    int clickX = 0;
    int clickY = 0;
    int windowWidth = 0;
    int windowHeight = 0;
};

/// Cross-platform thin display window powered by SDL3.
///
/// Renders pre-composited BGR24 frames (with GPU OSD already baked in) using a
/// single streaming `SDL_PIXELFORMAT_BGR24` texture. Compiles cleanly as a
/// no-op stub when `NF_GPU_HAS_SDL3=0`.
class SdlDisplayWindow {
public:
    SdlDisplayWindow() = default;
    ~SdlDisplayWindow();

    SdlDisplayWindow(const SdlDisplayWindow&) = delete;
    SdlDisplayWindow& operator=(const SdlDisplayWindow&) = delete;

    static bool IsSupported();

    bool Open(const std::string& title, int width, int height);
    bool Present(const DisplayFrame& frame);
    void PollEvents(WindowAction& out);
    void SetTitle(const std::string& title);
    void Close();

    bool IsOpen() const { return m_window != nullptr; }

private:
    SDL_Window* m_window = nullptr;
    SDL_Renderer* m_renderer = nullptr;
    SDL_Texture* m_texture = nullptr;
    int m_texWidth = 0;
    int m_texHeight = 0;
    bool m_sdlInitialized = false;
};

}  // namespace demo
}  // namespace gpu
}  // namespace nexusflow

#endif  // NEXUSFLOW_GPU_EXAMPLES_NEXSTREAM_PIPELINE_SDL_DISPLAY_WINDOW_HPP

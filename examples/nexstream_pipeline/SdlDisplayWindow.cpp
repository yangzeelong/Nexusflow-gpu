#include "SdlDisplayWindow.hpp"

#include <nexusflow/Logging.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>

#if NF_GPU_HAS_SDL3
#include <SDL3/SDL.h>
#endif

namespace nexusflow {
namespace gpu {
namespace demo {

SdlDisplayWindow::~SdlDisplayWindow() {
    Close();
}

bool SdlDisplayWindow::IsSupported() {
#if NF_GPU_HAS_SDL3
    return true;
#else
    return false;
#endif
}

bool SdlDisplayWindow::Open(const std::string& title, int width, int height) {
#if NF_GPU_HAS_SDL3
    Close();
    if (width <= 0 || height <= 0) {
        LOG_ERROR("SdlDisplayWindow::Open: invalid dimensions {}x{}", width, height);
        return false;
    }
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        LOG_ERROR("SdlDisplayWindow::Open: SDL_Init(SDL_INIT_VIDEO) failed: {}", SDL_GetError());
        return false;
    }
    m_sdlInitialized = true;

    m_window = SDL_CreateWindow(title.c_str(), width, height, SDL_WINDOW_RESIZABLE);
    if (m_window == nullptr) {
        LOG_ERROR("SdlDisplayWindow::Open: SDL_CreateWindow failed: {}", SDL_GetError());
        Close();
        return false;
    }

    m_renderer = SDL_CreateRenderer(m_window, nullptr);
    if (m_renderer == nullptr) {
        LOG_ERROR("SdlDisplayWindow::Open: SDL_CreateRenderer failed: {}", SDL_GetError());
        Close();
        return false;
    }

    m_texture = SDL_CreateTexture(
        m_renderer, SDL_PIXELFORMAT_BGR24, SDL_TEXTUREACCESS_STREAMING, width, height);
    if (m_texture == nullptr) {
        LOG_ERROR("SdlDisplayWindow::Open: SDL_CreateTexture failed: {}", SDL_GetError());
        Close();
        return false;
    }
    m_texWidth = width;
    m_texHeight = height;

    SDL_SetRenderDrawColor(m_renderer, 0, 0, 0, 255);
    SDL_RenderClear(m_renderer);
    SDL_RenderPresent(m_renderer);
    return true;
#else
    (void)title;
    (void)width;
    (void)height;
    LOG_ERROR("SdlDisplayWindow::Open: built without SDL3 support (NF_GPU_HAS_SDL3=0). "
              "Rebuild with -DSDL3_DIR=<path> or run with --headless.");
    return false;
#endif
}

bool SdlDisplayWindow::Present(const DisplayFrame& frame) {
#if NF_GPU_HAS_SDL3
    if (m_renderer == nullptr || frame.width <= 0 || frame.height <= 0 || frame.rgb.empty()) {
        return false;
    }
    const std::size_t width = static_cast<std::size_t>(frame.width);
    const std::size_t height = static_cast<std::size_t>(frame.height);
    if (width > (std::numeric_limits<std::size_t>::max() - 3u) / 3u) {
        return false;
    }
    const std::size_t dibPitch = ((width * 3u) + 3u) & ~static_cast<std::size_t>(3u);
    if (height > std::numeric_limits<std::size_t>::max() / dibPitch ||
        frame.rgb.size() < dibPitch * height) {
        return false;
    }

    if (m_texture == nullptr || m_texWidth != frame.width || m_texHeight != frame.height) {
        if (m_texture != nullptr) {
            SDL_DestroyTexture(m_texture);
            m_texture = nullptr;
        }
        m_texture = SDL_CreateTexture(m_renderer,
                                      SDL_PIXELFORMAT_BGR24,
                                      SDL_TEXTUREACCESS_STREAMING,
                                      frame.width,
                                      frame.height);
        if (m_texture == nullptr) {
            LOG_ERROR("SdlDisplayWindow::Present: SDL_CreateTexture({}x{}) failed: {}",
                      frame.width, frame.height, SDL_GetError());
            m_texWidth = 0;
            m_texHeight = 0;
            return false;
        }
        m_texWidth = frame.width;
        m_texHeight = frame.height;
    }

    if (!SDL_UpdateTexture(m_texture, nullptr, frame.rgb.data(), static_cast<int>(dibPitch))) {
        LOG_ERROR("SdlDisplayWindow::Present: SDL_UpdateTexture failed: {}", SDL_GetError());
        return false;
    }

    int outW = m_texWidth;
    int outH = m_texHeight;
    SDL_GetCurrentRenderOutputSize(m_renderer, &outW, &outH);

    SDL_FRect dstRect = {0.0f, 0.0f, static_cast<float>(outW), static_cast<float>(outH)};
    if (outW > 0 && outH > 0) {
        const float scale = std::min(static_cast<float>(outW) / static_cast<float>(m_texWidth),
                                     static_cast<float>(outH) / static_cast<float>(m_texHeight));
        const float drawW = static_cast<float>(m_texWidth) * scale;
        const float drawH = static_cast<float>(m_texHeight) * scale;
        dstRect.x = (static_cast<float>(outW) - drawW) * 0.5f;
        dstRect.y = (static_cast<float>(outH) - drawH) * 0.5f;
        dstRect.w = drawW;
        dstRect.h = drawH;
    }

    SDL_SetRenderDrawColor(m_renderer, 0, 0, 0, 255);
    SDL_RenderClear(m_renderer);
    SDL_RenderTexture(m_renderer, m_texture, nullptr, &dstRect);
    SDL_RenderPresent(m_renderer);
    return true;
#else
    (void)frame;
    return false;
#endif
}

void SdlDisplayWindow::PollEvents(WindowAction& out) {
    out = WindowAction();
#if NF_GPU_HAS_SDL3
    if (m_window != nullptr) {
        SDL_GetWindowSize(m_window, &out.windowWidth, &out.windowHeight);
    }
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
        switch (ev.type) {
            case SDL_EVENT_QUIT:
                out.quit = true;
                break;
            case SDL_EVENT_KEY_DOWN:
                if (ev.key.key == SDLK_ESCAPE) {
                    out.quit = true;
                } else if (ev.key.key == SDLK_LEFT || ev.key.key == SDLK_PAGEUP) {
                    out.pageDelta -= 1;
                } else if (ev.key.key == SDLK_RIGHT || ev.key.key == SDLK_PAGEDOWN) {
                    out.pageDelta += 1;
                }
                break;
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    out.leftClick = true;
                    out.clickX = static_cast<int>(ev.button.x);
                    out.clickY = static_cast<int>(ev.button.y);
                } else if (ev.button.button == SDL_BUTTON_RIGHT) {
                    out.rightClick = true;
                    out.clickX = static_cast<int>(ev.button.x);
                    out.clickY = static_cast<int>(ev.button.y);
                }
                break;
            default:
                break;
        }
    }
#endif
}

void SdlDisplayWindow::SetTitle(const std::string& title) {
#if NF_GPU_HAS_SDL3
    if (m_window != nullptr) {
        SDL_SetWindowTitle(m_window, title.c_str());
    }
#else
    (void)title;
#endif
}

void SdlDisplayWindow::Close() {
#if NF_GPU_HAS_SDL3
    if (m_texture != nullptr) {
        SDL_DestroyTexture(m_texture);
        m_texture = nullptr;
    }
    if (m_renderer != nullptr) {
        SDL_DestroyRenderer(m_renderer);
        m_renderer = nullptr;
    }
    if (m_window != nullptr) {
        SDL_DestroyWindow(m_window);
        m_window = nullptr;
    }
    m_texWidth = 0;
    m_texHeight = 0;
    if (m_sdlInitialized) {
        SDL_Quit();
        m_sdlInitialized = false;
    }
#endif
}

} // namespace demo
} // namespace gpu
} // namespace nexusflow

//
// Modified by Opus 5.5 on 2026-11-23
//

#pragma once

#include <cstdint>

#include "../constants/RenderConstants.hpp"
#include "../settings/Settings.h"

namespace merutilm::rff2 {
    // Startup settings of the GUI, shared with RFF-headless (--describe without a settings file).
    struct DefaultSettings {
        DefaultSettings() = delete;

        static constexpr uint32_t WINDOW_WIDTH = Constants::Render::INIT_WINDOW_WIDTH;
        static constexpr uint32_t WINDOW_HEIGHT = Constants::Render::INIT_WINDOW_HEIGHT;

        [[nodiscard]] static Settings generate();
    };
} // namespace merutilm::rff2

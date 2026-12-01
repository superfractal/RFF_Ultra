//
// Modified by Opus 5.5 on 2026-11-23
//

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../settings/Settings.h"

namespace merutilm::rff2 {
    // The calculation, render and resolution presets of the GUI Preset menu, for RFF-headless.
    struct PresetCatalog {
        PresetCatalog() = delete;

        struct Group {
            std::string name;
            std::vector<std::string> presets;
        };

        // Same groups, names and order as the GUI (FnPreset).
        [[nodiscard]] static std::vector<Group> groups();

        // Changes the settings the way RFF2::applyPreset does; returns false for an unknown group or preset.
        static bool apply(std::string_view group, std::string_view preset, Settings &settings, uint32_t &windowWidth,
                          uint32_t &windowHeight);
    };
} // namespace merutilm::rff2

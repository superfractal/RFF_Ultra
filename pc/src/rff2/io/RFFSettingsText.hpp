//
// Modified by Opus 5.5 on 2026-11-22, 2026-11-23
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-26, 2026-11-28, 2026-11-30, 2026-12-01, 2026-12-04
// Modified by GPT-6 on 2026-12-24
//

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../settings/Settings.h"

namespace merutilm::rff2 {

    // Calculation settings text file (.rfc): RFF_Ultra-specific, the upstream RFF 2.0 desktop app does not read it.
    // Location (.rfl) and shader (.rfs) data are not included; they keep their own upstream-compatible files.
    struct RFFSettingsText {

        static constexpr auto FORMAT = "RFF_Ultra settings";
        static constexpr auto LEGACY_FORMAT = "RFF_Colab settings";
        static constexpr uint32_t VERSION = 10;

        Settings settings;
        // GUI window (swapchain) size; the iteration buffer is this times the clarity multiplier.
        uint32_t windowWidth = 0;
        uint32_t windowHeight = 0;

        static bool exportFile(const Settings &settings, uint32_t windowWidth, uint32_t windowHeight,
                               const std::filesystem::path &path);

        // Every covered key with its value as written to the file, in file order.
        [[nodiscard]] static std::vector<std::pair<std::string, std::string>>
        toPairs(const Settings &settings, uint32_t windowWidth, uint32_t windowHeight);

        // Sets one key as a file line would; returns false with error for an unknown key or invalid value.
        static bool setValue(Settings &settings, uint32_t &windowWidth, uint32_t &windowHeight, std::string_view key,
                             std::string_view value, std::string &error);

        // Every key must appear exactly once; fields the file does not cover are kept from base.
        [[nodiscard]] static std::optional<RFFSettingsText> importFile(const std::filesystem::path &path,
                                                                       const Settings &base, std::string &error);
    };
} // namespace merutilm::rff2

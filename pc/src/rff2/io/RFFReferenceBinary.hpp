//
// Modified by Opus 5.5 on 2026-11-22
// Modified by Gemini 4 Neon on 2026-11-26, 2026-11-27, 2026-11-28, 2026-12-01, 2026-12-04
//

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

#include "../mb/MB2Reference.h"

namespace merutilm::rff2 {

    // Reference orbit file (.rfr): RFF_Ultra-specific, the upstream RFF 2.0 desktop app does not read it.
    struct RFFReferenceBinary {

        static constexpr std::array<char, 8> MAGIC = {'R', 'F', 'F', 'R', 'E', 'F', '\r', '\n'};
        static constexpr uint32_t VERSION = 5;

        enum class NumType : uint8_t { FLOAT = 0, DOUBLE = 1, FEX = 2, DEX = 3 };

        NumType numType = NumType::DOUBLE;
        bool computeShaderUsed = false;
        std::unique_ptr<MB2ReferenceBase> reference = nullptr;

        static bool exportFile(const MB2ReferenceBase &reference, bool computeShaderUsed,
                               const std::filesystem::path &path);

        [[nodiscard]] static std::optional<RFFReferenceBinary> importFile(const std::filesystem::path &path);
    };
} // namespace merutilm::rff2

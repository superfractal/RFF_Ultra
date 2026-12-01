//
// Created by Merutilm on 8/4/26.
// Modified by Gemini 4 Neon on 2026-11-27
//

#pragma once
#include <cstdint>
#include "../calc/iteration_types.hpp"
namespace merutilm::rff2 {
    struct MPAIndexMapper {
        size_t mapped;
        size_t generatedLevels;
    };

    // Uncompressed pulled table index paired with generated level count (128-bit ref safe).
    struct PulledIndexMapper {
        itt::ref mapped;
        size_t generatedLevels;
    };
}
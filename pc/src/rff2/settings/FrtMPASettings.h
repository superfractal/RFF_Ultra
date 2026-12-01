//
// Created by Merutilm on 2025-05-04.
// Modified by Gemini 4 Neon on 2026-11-24
//

#pragma once
#include <cstdint>


namespace merutilm::rff2 {
    struct FrtMPASettings final {
        uint16_t minSkipReference;
        uint8_t maxMultiplierBetweenLevel;
        float epsilonPower;
        bool useAt = false;
    };
}
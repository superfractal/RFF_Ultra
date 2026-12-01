//
// Created by Merutilm on 2026-06-01.
// Modified by Gemini 4 Neon on 2026-11-25
//

#pragma once
#include <cstdint>
namespace merutilm::rff2 {
    struct FrtSASettings {
        bool use;
        uint16_t appliedTermsCount;
        uint16_t validatedTermsCount;
        float epsilonPower;
        bool useTileSa = false;
        uint8_t tileSaDegree = 8;
        float tileSaEpsilonPower = -5.0f;
    };
}

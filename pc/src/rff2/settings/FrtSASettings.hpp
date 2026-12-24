//
// Created by Merutilm on 2026-06-01.
// Modified by Gemini 4 Neon on 2026-11-25
// Modified by GPT-6 on 2026-12-24
//

#pragma once
#include <cstdint>
namespace merutilm::rff2 {
    struct FrtSASettings {
        bool use;
        uint16_t appliedTermsCount;
        uint16_t validatedTermsCount;
        float epsilonPower;
    };
}

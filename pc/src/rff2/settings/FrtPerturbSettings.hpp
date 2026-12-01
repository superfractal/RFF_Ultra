//
// Created by Merutilm on 2026-05-13.
// Modified by Gemini 4 Neon on 2026-11-28
//

#pragma once
#include <cstdint>
#include "../calc/iteration_types.hpp"
#include "FrtDecimalizeIterationMethod.h"

namespace merutilm::rff2 {
    struct FrtPerturbSettings {
        itt::ptb maxIteration;
        FrtDecimalizeIterationMethod decimalizeIterationMethod;
        bool autoMaxIteration;
        uint8_t interiorDetectRadiusPower;
        uint16_t autoIterationMultiplier;
        bool absoluteIterationMode;
        bool autoExtendMaxIteration = false;
        float autoExtendEscapePercent = 0.05f;
        uint16_t autoExtendMaxSteps = 12;

    };
}
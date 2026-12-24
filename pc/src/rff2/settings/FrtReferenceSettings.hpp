//
// Created by Merutilm on 2026-05-13.
// Modified by Gemini 4 Neon on 2026-11-26, 2026-11-27, 2026-11-28
// Modified by GPT-6 on 2026-12-23
//

#pragma once
#include <memory>
#include "../calc/fixed_point_complex.hpp"
#include "FrtReferenceCompSettings.h"
#include "FrtReferenceSyncSettings.hpp"

namespace merutilm::rff2 {
    struct FrtReferenceSettings {
        static constexpr uint8_t MIN_RETURN_MAP_DEGREE = 2;
        static constexpr uint8_t MAX_RETURN_MAP_DEGREE = 96;

        fixed_point_complex center;
        bool useParallelRefCalculation{};
        FrtReferenceSyncSettings sync{};
        FrtReferenceCompSettings compression{};
        bool reuse{};
        bool useFixedPrecision{};
        uint32_t partitionSize;
        int64_t fixedPrecisionNeg{};
        bool useReturnMapSkip = false;
        uint8_t returnMapMaxDegree = 10;
        std::shared_ptr<class JuliaReferencePlan> juliaPlan{};
    };
}

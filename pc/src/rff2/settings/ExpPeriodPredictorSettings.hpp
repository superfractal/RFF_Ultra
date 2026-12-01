//
// Created by Gemini 4 Neon on 2026-11-26.
//

#pragma once
#include <cstdint>

namespace merutilm::rff2 {
    struct ExpPeriodPredictorSettings {
        bool autoPredictOnReuseZoom = true;
        bool useMpaAcceleration = true;
        bool autoUpdateMaxIteration = false;
        bool refineWithNewton = true;
        bool rightClickPredict = true;
        float searchRadiusScale = 1.0f;
        uint64_t maxSearchPeriod = 0; // 0 = Auto (scales with reference period and maxIteration)
        uint32_t autoPredictTimeLimitMs = 200; // 0 = unlimited; applies only to auto-predict on Reuse-Ref zoom
    };
} // namespace merutilm::rff2

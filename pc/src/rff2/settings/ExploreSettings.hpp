//
// Created by Merutilm on 8/13/26.
// Modified by Gemini 4 Neon on 2026-11-26
// Modified by GPT-6 on 2026-12-19
//

#pragma once
#include "ExpLocatorSettings.hpp"
#include "ExpPeriodPredictorSettings.hpp"
namespace merutilm::rff2 {
    struct ExploreSettings {
        bool autoMoveCursorToCenter;
        ExpLocatorSettings locator;
        ExpPeriodPredictorSettings periodPredictor;
        bool useLocateZoomFactor = false;
        double locateZoomFactor = 1.5;
    };
}

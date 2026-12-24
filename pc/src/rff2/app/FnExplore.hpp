//
// Created by Merutilm on 2025-05-16.
// Modified by Gemini 4 Neon on 2026-11-26
// Modified by GPT-6 on 2026-12-21, 2026-12-24
//

#pragma once
#include "RFF2.hpp"


namespace merutilm::rff2 {

    struct FnExplore {
        static void recompute(RFF2 &app);
        static void regenerateApprox(RFF2 &app);
        static void reset(RFF2 &app);
        static void cancelRender(RFF2 &app);
        static void moveCursorToCenter(RFF2 &app);
        static void moveToCenter(RFF2 &app);
        static void reuseReference(RFF2 &app);
        static void goToOriginalReference(RFF2 &app);
        static void locateCenteredReference(RFF2 &app);
        static void locateMinibrot(RFF2 &app);
        static void advancedPrecision(RFF2 &app);
        static void discardMovedJuliaView(RFF2 &app);
        static void juliaNavigator(RFF2 &app);
        static void periodPredictor(RFF2 &app);
    };
} // namespace merutilm::rff2

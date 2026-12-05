//
// Created by Merutilm on 2025-05-04.
// Modified by Gemini 4 Neon on 2026-12-04
//

#pragma once
#include <algorithm>
#include <cmath>
#include <numbers>

#include "../constants/FractalConstants.hpp"

namespace merutilm::rff2::FrtDecimalizeIterationMethodUtil {

    // Smooth fractional iteration offset for bailout >= threshold using precomputed ln(|z|) to avoid |z|^2 overflow.
    inline double getExteriorSmoothOffsetFromLogNorm(const double lnCurrDistance) {
        if (!(lnCurrDistance > std::numbers::ln2)) {
            return 0.0;
        }
        return 1.0 - std::log(lnCurrDistance / std::numbers::ln2) / std::numbers::ln2;
    }

    inline double getExteriorDoubleValueIterationRatio(const double prevIterDistance, const double currIterDistance,
                                                       const double bailout) {
        // prevIterDistance = p
        // currIterDistance = c
        // bailout = b
        //
        // a = b - p (p < b)
        // b = c - b (c > b)
        // 0 dec 1 decimal value
        // a : b ratio
        // ratio = a / (a + b) = (b - p) / (c - p)

        if (bailout >= Constants::Fractal::BAILOUT_THRESHOLD_ITERATION_SMOOTHING_METHOD) {
            return getExteriorSmoothOffsetFromLogNorm(std::log(currIterDistance));
        }
        if (prevIterDistance == currIterDistance) {
            return 0.0;
        }
        const double ratio = std::clamp((bailout - prevIterDistance) / (currIterDistance - prevIterDistance), 0.0, 1.0);
        return std::log1p(bailout * ratio) / std::log1p(bailout);
    }
} // namespace merutilm::rff2::FrtDecimalizeIterationMethodUtil

//
// Created by Merutilm on 11/8/26.
// Modified by Gemini 4 Neon on 2026-11-27, 2026-11-28
//

#pragma once
#include <array>
#include <vector>
#include "../calc/dd_dex.hpp"
#include "../calc/templates.hpp"
#include "../mrthy/SRPCData.hpp"
#include "ReferenceCheckpoint.hpp"
namespace merutilm::rff2 {

    // Monotonic FPG threshold sample mapping a zoomed-out dcMax threshold (log10(|Z_n|^2 / |B_{n+1}|)) to its period.
    struct FpgPeriodEntry {
        itt::ref period = 0;
        double log10Tau = 0.0;
    };

    // 106-bit return-map derivative jet used by MPATable to evaluate exact PA coefficients across SRPC jumps.
    struct ReturnMapDerivInfo {
        itt::ref period = 0;
        int64_t shiftLimbs = 0;
        std::vector<complex_dd_dex> gPrimeCoeffsDD{};
        std::array<complex_dd_dex, 3> bRemCoeffsDD{};
    };

    template <Number Num>
    struct MB2ReferenceGenerationResult {
        fixed_point_complex center;
        std::vector<itt::ref> generatedPeriods;
        complex<dex> fpgBn;
        std::vector<ReferenceCheckpoint> checkpoints;
        SRPCData<itt::ref, complex<Num>> srpcData;
        // Optional 53-bit low-word residuals parallel to srpcData.compressedArray (host-only, FP64 MPA construction).
        std::vector<complex<double>> compressedArrayLo;
        // Optional 106-bit return-map derivative jets for exact SRPC-compressed MPA generation.
        std::vector<ReturnMapDerivInfo> returnMapDerivs;
        // Strictly decreasing log10Tau frontier recording exact FPG periods for zoomed-out Reuse Reference views.
        std::vector<FpgPeriodEntry> fpgFrontier;

    };
}

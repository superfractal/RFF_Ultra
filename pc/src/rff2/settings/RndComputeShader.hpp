//
// Created by Merutilm on 8/27/26.
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-30
//

#pragma once
#include <cstdint>
namespace merutilm::rff2 {

    struct RndComputeShader {
        bool use;
        bool useFp64;
        float preferredBatchDuration;
        uint32_t allowedGlitchPixelCount;
        bool completelyIgnoreMpa;
        uint32_t automaticAcceptMpaBatches;
    };
}
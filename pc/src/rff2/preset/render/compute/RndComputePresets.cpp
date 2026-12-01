//
// Created by Merutilm on 9/4/26.
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-30
//

#include "RndComputePresets.hpp"

namespace merutilm::rff2::RndComputePresets {

    std::string None::getName() const {
        return "None";
    }
    RndComputeShader None::genComputeShader() const {
        return {
            .use = false,
            .useFp64 = false,
            .preferredBatchDuration = 0.1f,
            .allowedGlitchPixelCount = 0,
            .completelyIgnoreMpa = false,
            .automaticAcceptMpaBatches = 0
        };
    }
    std::string General::getName() const {
        return "General";
    }
    RndComputeShader General::genComputeShader() const {
        return {
            .use = true,
            .useFp64 = false,
            .preferredBatchDuration = 0.1f,
            .allowedGlitchPixelCount = 0,
            .completelyIgnoreMpa = false,
            .automaticAcceptMpaBatches = 0
        };
    }
    std::string LightZoomSpirals::getName() const {
        return "Light Zoom Spirals";
    }
    RndComputeShader LightZoomSpirals::genComputeShader() const {
        return {
            .use = true,
            .useFp64 = false,
            .preferredBatchDuration = 0.1f,
            .allowedGlitchPixelCount = 0,
            .completelyIgnoreMpa = false,
            .automaticAcceptMpaBatches = 16
        };
    }
    std::string DeepZoomSpirals::getName() const {
        return "Deep Zoom Spirals";
    }
    RndComputeShader DeepZoomSpirals::genComputeShader() const {
        return {
            .use = true,
            .useFp64 = false,
            .preferredBatchDuration = 0.1f,
            .allowedGlitchPixelCount = 0,
            .completelyIgnoreMpa = false,
            .automaticAcceptMpaBatches = 0
        };
    }
} // namespace merutilm::rff2::RndComputePresets

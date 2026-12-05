//
// Created by Merutilm on 2026-05-13.
// Modified by Gemini 4 Neon on 2026-12-04
//

#pragma once
#include <cstdint>
namespace merutilm::rff2 {
    struct FrtGeneralSettings {
        double bailout;
        double logZoom;
        uint32_t threads;
    };
}
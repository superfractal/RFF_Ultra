//
// Created by Merutilm on 2025-05-08.
// Modified by Gemini 4 Neon on 2026-11-30
//

#pragma once
#include <filesystem>
#include <vector>

#include "../calc/iteration_types.hpp"
#include "RFFBinary.hpp"
#include "RFFMapBinary.hpp"

namespace merutilm::rff2 {
    struct RFFDynamicMapBinary final : RFFMapBinary{

        // Version 6 stores 128-bit double-double (IterDD) per pixel to avoid double truncation above 2^53.
        static constexpr uint32_t FILE_VERSION = 6;

        itt::ptb period;
        itt::ptb maxIteration;
        std::vector<itt::IterDD> iterations;
        uint16_t width;
        uint16_t height;
        static const RFFDynamicMapBinary DEFAULT;

        RFFDynamicMapBinary(double logZoom, itt::ptb period, itt::ptb maxIteration, std::vector<itt::IterDD> iterations,
                            uint16_t width, uint16_t height);

        [[nodiscard]] static RFFDynamicMapBinary read(std::ifstream &in);

        [[nodiscard]] static RFFDynamicMapBinary readByID(const std::filesystem::path &dir, uint32_t id);

        void exportAsKeyframe(const std::filesystem::path &dir) const;

        void write(std::ofstream &out) const;
    };

}

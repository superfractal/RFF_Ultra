//
// Created by Merutilm on 2025-06-08.
// Modified by Opus 5.5 on 2026-11-22
//

// Split from IOUtilities.cpp so the headless CLI can use these without the NFD file-dialog library.
#include "IOUtilities.h"

#include <filesystem>
#include <format>
#include <string>

namespace merutilm::rff2 {
    std::string IOUtilities::fileNameFormat(const unsigned int n, const std::string_view extension) {
        return std::format("{:04d}.{}", n, extension);
    }


    std::filesystem::path IOUtilities::generateFilename(const std::filesystem::path &dir, const std::string_view extension, uint32_t *cnt = nullptr) {
        unsigned int n = 0;
        std::filesystem::path p = dir;
        do {
            ++n;
            p = dir / fileNameFormat(n, extension);
        } while (std::filesystem::exists(p));
        if (cnt) *cnt = n;
        return p;
    }
}

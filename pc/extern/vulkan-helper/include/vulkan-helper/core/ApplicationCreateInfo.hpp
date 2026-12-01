//
// Created by Merutilm on 10/8/26.
// Modified by Opus 5.5 on 2026-11-23
//

#pragma once
#include <cstdint>
#include <vector>
namespace merutilm::vkh {
    struct ApplicationCreateInfo {
        uint32_t version;
        std::vector<const char *> instanceExtensions;
        std::vector<const char *> deviceExtensions;
        // No window, surface or swapchain: GLFW is not used and the device needs no presentation support.
        bool headless = false;
    };
}
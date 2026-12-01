//
// Created by Merutilm on 2026-02-03.
// Modified by Opus 5.5 on 2026-11-23
// Modified by Gemini 4 Neon on 2026-11-23
//

#include <vulkan-helper/util/PhysicalDeviceUtils.hpp>

namespace merutilm::vkh {
    bool PhysicalDeviceUtils::isDeviceSuitable(const VkPhysicalDevice physicalDevice, const std::vector<const char *> &extensions, const VkSurfaceKHR surface) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(physicalDevice, &properties);

        VkPhysicalDeviceFeatures features;
        vkGetPhysicalDeviceFeatures(physicalDevice, &features);

        const auto indices = findQueueFamilies(physicalDevice, surface);
        if (surface == VK_NULL_HANDLE) {
            // Headless compute does not require graphics-only features like geometryShader.
            return properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                   indices.graphicsAndComputeFamily.has_value() &&
                   checkDeviceExtensionSupport(physicalDevice, extensions);
        }
        return properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
               features.geometryShader && features.shaderFloat64 &&
               indices.isComplete() &&
               checkDeviceExtensionSupport(physicalDevice, extensions);
    }

    QueueFamilyIndices PhysicalDeviceUtils::findQueueFamilies(const VkPhysicalDevice physicalDevice,
        const VkSurfaceKHR surface) {
        QueueFamilyIndices indices;
        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());
        std::optional<uint32_t> computeOnlyFamily;
        for (uint32_t i = 0; i < queueFamilyCount; i++) {
            const auto &queueFamily = queueFamilies[i];
            if ((queueFamily.queueFlags & VK_QUEUE_GRAPHICS_BIT) && (queueFamily.queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                indices.graphicsAndComputeFamily = i;
            } else if (!computeOnlyFamily.has_value() && (queueFamily.queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                computeOnlyFamily = i;
            }

            // Headless (null surface): presentation is not needed, so the first graphics and compute family is used.
            if (surface == VK_NULL_HANDLE) {
                if (indices.graphicsAndComputeFamily.has_value()) {
                    break;
                }
                continue;
            }

            VkBool32 presentSupport = false;
            vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, i, surface, &presentSupport);
            if (presentSupport) {
                indices.presentFamily = i;
            }

            if (indices.isComplete()) {
                break;
            }
        }
        // Fall back to a compute-only queue family on headless datacenter GPUs without graphics queues.
        if (surface == VK_NULL_HANDLE && !indices.graphicsAndComputeFamily.has_value() && computeOnlyFamily.has_value()) {
            indices.graphicsAndComputeFamily = computeOnlyFamily;
        }
        return indices;
    }

    bool PhysicalDeviceUtils::checkDeviceExtensionSupport(const VkPhysicalDevice physicalDevice, const std::vector<const char *> &extensions) {
        uint32_t extensionCount;
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> availableExtensions(extensionCount);
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, availableExtensions.data());
        auto required = std::unordered_set<std::string, StringHasher, std::equal_to<>>(
                extensions.begin(), extensions.end());
        for (const auto &[extensionName, specVersion]: availableExtensions) {
            required.erase(extensionName);
        }
        return required.empty();
    }
} // namespace merutilm::vkh

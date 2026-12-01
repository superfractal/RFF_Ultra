//
// Created by Merutilm on 9/6/26.
// Modified by Opus 5.5 on 2026-11-22
// Modified by Gemini 4 Neon on 2026-11-23
//

#pragma once
#include <algorithm>
#include <functional>
#include <type_traits>
#include <vulkan-helper/core/Core.hpp>
#include <vulkan-helper/engine/cmd/CommandPool.hpp>
#include <vulkan-helper/engine/context/BufferContext.hpp>
#include <vulkan-helper/engine/executor/ScopedNewCommandBufferExecutor.hpp>
#include "../util/Utilities.h"

namespace merutilm::rff2 {

    enum class MemoryAllocationMode { NONE, NATIVE, VK_BUFFER };

    struct allocation_failed : std::runtime_error {
        explicit allocation_failed() : std::runtime_error("allocation failed") {}
    };
    struct allocation_cancelled : std::runtime_error {
        explicit allocation_cancelled() : std::runtime_error("allocation cancelled") {}
    };


    struct CachedPodVector {

        // Asks whether an allocation above the current limit may proceed; the headless CLI replaces the GUI dialog.
        static inline std::function<bool(size_t)> confirmLargeAllocation = [](const size_t allocationSize) {
            return vkh::logger::messagebox_yn(
                    "Warning", "The application has requested more than {} of memory. Do you want to continue?",
                    Utilities::formatByte(allocationSize));
        };

        // Null when no Vulkan device exists (headless CPU); GPU-readable allocations then fail.
        vkh::Core *core;
        vkh::BufferContext ctx{};
        vkh::BufferContext deviceCtx{};

        MemoryAllocationMode mode = MemoryAllocationMode::NONE;

        static constexpr uint64_t INITIAL_MAXIMUM_MEMORY = 17179869184;
        uint64_t allowedMaximumSize = INITIAL_MAXIMUM_MEMORY;
        std::byte *raw = nullptr;
        size_t sizeUsed = 0;
        size_t usedBytes = 0;
        size_t allocated = 0;
        size_t deviceAllocated = 0;

        explicit CachedPodVector(vkh::Core &core) : core(&core) {}

        explicit CachedPodVector(std::nullptr_t) : core(nullptr) {}

        ~CachedPodVector() {
            releaseDeviceBuffer();
            if (mode == MemoryAllocationMode::NATIVE) {
                free(raw);
            }
            if (mode == MemoryAllocationMode::VK_BUFFER) {
                vkh::BufferContext::unmapMemory(*core, ctx);
                vkh::BufferContext::destroyContext(*core, ctx);
            }
        }
        CachedPodVector(const CachedPodVector &) = delete;
        CachedPodVector operator=(const CachedPodVector &) = delete;
        CachedPodVector(CachedPodVector &&) = delete;
        CachedPodVector operator=(const CachedPodVector &&) = delete;

        void releaseDeviceBuffer() {
            if (deviceCtx.buffer != VK_NULL_HANDLE && core != nullptr) {
                vkh::BufferContext::destroyContext(*core, deviceCtx);
            }
            deviceCtx = {};
            deviceAllocated = 0;
        }

        // Copies the populated GPU-readable host buffer into DEVICE_LOCAL VRAM when it fits comfortably in VRAM.
        bool localizeToDevice(vkh::CommandPool &commandPool) {
            if (mode != MemoryAllocationMode::VK_BUFFER || usedBytes == 0 || core == nullptr) {
                releaseDeviceBuffer();
                return false;
            }
            const auto &memProps = core->getPhysicalDeviceLoader().getPhysicalDeviceMemoryProperties();
            VkDeviceSize deviceHeap = 0;
            for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i) {
                if ((memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                    deviceHeap = std::max(deviceHeap, memProps.memoryHeaps[i].size);
                }
            }
            if (deviceHeap == 0 || usedBytes > deviceHeap * 3 / 4) {
                releaseDeviceBuffer();
                return false;
            }
            if (usedBytes > deviceAllocated || usedBytes < deviceAllocated / 4 + 1) {
                releaseDeviceBuffer();
                try {
                    deviceCtx = vkh::BufferContext::createContext(
                            *core, {.size = usedBytes,
                                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    .properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
                    deviceAllocated = usedBytes;
                } catch (...) {
                    releaseDeviceBuffer();
                    return false;
                }
            }
            const vkh::ScopedNewCommandBufferExecutor executor(*core, commandPool);
            const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = usedBytes};
            vkCmdCopyBuffer(executor.getCommandBuffer().getCommandBufferHandle(), ctx.buffer, deviceCtx.buffer, 1,
                            &region);
            return true;
        }

        [[nodiscard]] const vkh::BufferContext &getGpuContext() const {
            return deviceCtx.buffer != VK_NULL_HANDLE ? deviceCtx : ctx;
        }

        template<typename Pod>
            requires std::is_trivially_copyable_v<Pod>
        void resizeWithWarning(const size_t newSize, const bool makeGpuReadable) {

            const size_t allocationSize = newSize * sizeof(Pod);
            if (!makeGpuReadable || newSize == 0) {
                releaseDeviceBuffer();
            }
            if (allocationSize > allocated || allocationSize < allocated / 4 + 1 ||
                makeGpuReadable != (mode == MemoryAllocationMode::VK_BUFFER)) {

                if (allowedMaximumSize < allocationSize && !confirmLargeAllocation(allocationSize)) {
                    throw allocation_cancelled();
                }

                allowedMaximumSize = std::max(allowedMaximumSize, allocationSize);
                releaseDeviceBuffer();
                if (mode == MemoryAllocationMode::NATIVE) {
                    free(raw);
                }
                if (mode == MemoryAllocationMode::VK_BUFFER) {
                    vkh::BufferContext::unmapMemory(*core, ctx);
                    vkh::BufferContext::destroyContext(*core, ctx);
                }

                ctx = {};
                raw = nullptr;
                allocated = 0;
                sizeUsed = 0;
                usedBytes = 0;
                mode = MemoryAllocationMode::NONE;

                if (newSize == 0) {
                    return;
                }

                if (makeGpuReadable) {
                    if (core == nullptr) {
                        vkh::logger::log("GPU memory requested without a Vulkan device!!");
                        throw allocation_failed();
                    }
                    ctx = vkh::BufferContext::createContext(*core, {.size = allocationSize,
                                                                   .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                                   .properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT});
                    if (ctx.buffer == VK_NULL_HANDLE) {
                        vkh::logger::log("Memory allocation failed!!");
                        throw allocation_failed();
                    }

                    vkh::BufferContext::mapMemory(*core, ctx);

                    if (ctx.mappedMemory == nullptr) {
                        vkh::logger::log("Memory mapping failed!!");
                        vkh::BufferContext::destroyContext(*core, ctx);
                        ctx = {};
                        throw allocation_failed();
                    }

                    raw = ctx.mappedMemory;
                    mode = MemoryAllocationMode::VK_BUFFER;
                } else {

                    raw = static_cast<std::byte *>(malloc(allocationSize));

                    if (!raw) {
                        vkh::logger::log("Memory allocation failed!!");
                        throw allocation_failed();
                    }

                    mode = MemoryAllocationMode::NATIVE;
                }


                allocated = allocationSize;
            }
#ifndef NDEBUG
            if (raw != nullptr)
                std::ranges::fill_n(raw, allocationSize, static_cast<std::byte>(0));
#endif
            sizeUsed = newSize;
            usedBytes = allocationSize;
        }


        template<typename Pod>
            requires std::is_trivially_copyable_v<Pod>
        Pod *interpret() {
            return reinterpret_cast<Pod *>(raw);
        }
    };
} // namespace merutilm::rff2

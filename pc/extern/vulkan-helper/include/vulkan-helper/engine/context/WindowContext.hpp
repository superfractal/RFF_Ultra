//
// Created by Merutilm on 2025-07-18.
// Modified by Opus 5.5 on 2026-11-23
//

#pragma once

#include <vulkan-helper/base/pch.hpp>
#include <vulkan-helper/engine/cmd/CommandBufferGroup.hpp>
#include <vulkan-helper/engine/repo/Repositories.hpp>
#include <vulkan-helper/engine/sync/SyncObjectGroup.hpp>
#include <vulkan-helper/engine/window/Surface.hpp>
#include <vulkan-helper/engine/window/Swapchain.hpp>
#include "RenderContext.hpp"
#include "SharedImageContext.hpp"

namespace merutilm::vkh {

    class WindowContext final : public CoreHandler {
        const uint32_t attachmentIndex;
        std::unique_ptr<PlatformWindow> window;
        std::optional<Surface> surface;
        std::optional<Swapchain> swapchain;
        std::optional<Repositories> windowLocalRepositories;
        std::optional<CommandPool> commandPool;
        std::optional<CommandBufferGroup> commandBuffers;
        std::optional<SyncObjectGroup> syncObject;
        std::optional<SharedImageContext> sharedImageContext;
        std::vector<std::unique_ptr<RenderContext>> renderContexts = {};
        VkExtent2D headlessExtent = {0, 0};

    public:
        explicit WindowContext(Core &core, uint32_t index, std::unique_ptr<PlatformWindow> &&window);

        // Headless context: no window, surface or swapchain; renders offscreen at the given extent.
        explicit WindowContext(Core &core, uint32_t index, VkExtent2D extent);

        ~WindowContext() override;

        WindowContext(const WindowContext &) = delete;

        WindowContext operator=(const WindowContext &) = delete;

        WindowContext(WindowContext &&) = delete;

        WindowContext operator=(WindowContext &&) = delete;


        [[nodiscard]] uint32_t getAttachmentIndex() const { return attachmentIndex; }

        [[nodiscard]] bool isHeadless() const { return window == nullptr; }

        // Swapchain extent for a window, the offscreen extent for a headless context.
        [[nodiscard]] VkExtent2D getExtent() const {
            return isHeadless() ? headlessExtent : swapchain->getSwapchainExtent();
        }

        void setHeadlessExtent(const VkExtent2D extent) { headlessExtent = extent; }

        [[nodiscard]] PlatformWindow *getWindow() const { return window.get(); }

        [[nodiscard]] Surface &getSurface() { return *surface; }

        [[nodiscard]] Swapchain &getSwapchain() { return *swapchain; }

        [[nodiscard]] Repositories &getWindowLocalRepositories() { return *windowLocalRepositories; }

        [[nodiscard]] CommandPool &getCommandPool() { return *commandPool; }

        [[nodiscard]] CommandBufferGroup &getCommandBufferGroup() { return *commandBuffers; }

        [[nodiscard]] SyncObjectGroup &getSyncObject() { return *syncObject; }

        [[nodiscard]] SharedImageContext &getSharedImageContext() { return *sharedImageContext; }
        [[nodiscard]] std::vector<std::unique_ptr<RenderContext>> &getRenderContexts() { return renderContexts; }

        [[nodiscard]] std::span<const std::unique_ptr<RenderContext>> getRenderContexts() const { return renderContexts; }

        [[nodiscard]] RenderContext &getRenderContext(const uint32_t renderContextIndex) const {
            return *renderContexts[renderContextIndex];
        }


    protected:
        void init() override;

        void cleanup() override;

    private:

        void configureRepositories();
    };

} // namespace merutilm::vkh

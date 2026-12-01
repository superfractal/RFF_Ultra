//
// Created by Merutilm on 2025-07-19.
// Modified by Opus 5.5 on 2026-11-23
//

#include <vulkan-helper/engine/Engine.hpp>

#include <vulkan-helper/engine/repo/GlobalDescriptorSetLayoutRepo.hpp>
#include <vulkan-helper/engine/repo/GlobalPipelineLayoutRepo.hpp>
#include <vulkan-helper/engine/repo/GlobalSamplerRepo.hpp>


namespace merutilm::vkh {
    Engine::Engine(const ApplicationCreateInfo &info) : core(info) {
        Engine::init();
    }

    Engine::~Engine() {
        Engine::cleanup();
    }

    bool Engine::isValidWindowContext(const uint32_t windowAttachmentIndex) const {
        return windowContexts.size() > windowAttachmentIndex && windowContexts[windowAttachmentIndex] != nullptr;
    }

    WindowContext & Engine::attachWindowContext(WindowInitializerSettings wic, uint32_t windowAttachmentIndexExpected) {

        if (windowAttachmentIndexExpected >= windowContexts.size()) {
            windowContexts.resize(windowAttachmentIndexExpected + 1);
        }
        if (windowContexts[windowAttachmentIndexExpected] != nullptr) {
            throw exception_invalid_args(std::format("given window context {} is already using", windowAttachmentIndexExpected));
        }

        auto window = std::make_unique<PlatformWindow>(std::move(wic));

        windowContexts[windowAttachmentIndexExpected] = std::make_unique<WindowContext>(core, windowAttachmentIndexExpected, std::move(window));
        return *windowContexts[windowAttachmentIndexExpected];
    }

    WindowContext & Engine::attachHeadlessWindowContext(const VkExtent2D extent, const uint32_t windowAttachmentIndexExpected) {
        if (windowAttachmentIndexExpected >= windowContexts.size()) {
            windowContexts.resize(windowAttachmentIndexExpected + 1);
        }
        if (windowContexts[windowAttachmentIndexExpected] != nullptr) {
            throw exception_invalid_args(std::format("given window context {} is already using", windowAttachmentIndexExpected));
        }
        windowContexts[windowAttachmentIndexExpected] = std::make_unique<WindowContext>(core, windowAttachmentIndexExpected, extent);
        return *windowContexts[windowAttachmentIndexExpected];
    }

    std::unique_ptr<WindowContext> Engine::detachWindowContext(const uint32_t windowAttachmentIndex) {
        if (windowAttachmentIndex >= windowContexts.size()) {
            throw exception_invalid_args(std::format("window attachment index out of range : {}, size = {}", windowAttachmentIndex, windowContexts.size()));
        }
        if (windowContexts[windowAttachmentIndex] == nullptr) {
            throw exception_invalid_args(std::format("deleted non-existing context {}", windowAttachmentIndex));
        }
        auto detached = std::move(windowContexts[windowAttachmentIndex]);
        windowContexts[windowAttachmentIndex] = nullptr;
        return std::move(detached);
    }


    void Engine::init() {
        sharedResource = std::make_unique<SharedResource>(core);
        configureRepositories();
    }

    void Engine::configureRepositories() {
        globalRepositories.addRepository<GlobalDescriptorSetLayoutRepo>(core);
        globalRepositories.addRepository<GlobalPipelineLayoutRepo>(core);
        globalRepositories.addRepository<GlobalShaderModuleRepo>(core);
        globalRepositories.addRepository<GlobalSamplerRepo>(core);
    }


    void Engine::cleanup() {
        windowContexts.clear();
        globalRepositories.clear();
        sharedResource.reset();
    }
}

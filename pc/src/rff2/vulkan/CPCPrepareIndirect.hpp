//
// Modified by Gemini 4 Neon on 2026-11-24
//

#pragma once
#include "desc/SharedDescriptorTemplate.hpp"
#include "vulkan-helper/engine/configurator/ComputePipelineConfigurator.hpp"

namespace merutilm::rff2 {

    // GPU-side transition shader that flips ping-pong active queues and populates vkCmdDispatchIndirect args.
    struct CPCPrepareIndirect final : vkh::ComputePipelineConfigurator {
        static constexpr uint32_t SET_BATCH_RESULT = 0;

        explicit CPCPrepareIndirect(vkh::Engine &engine, vkh::WindowContext &wc) :
            ComputePipelineConfigurator(engine, wc, "vk_prepare_indirect.comp") {}

        void updateQueue(vkh::DescriptorUpdateQueue &queue, uint32_t frameIndex) override {}
        void pipelineInitialized() override {}
        void renderContextRefreshed() override {}

    protected:
        void configurePushConstant(vkh::PipelineLayoutManager &pipelineLayoutManager) override {}

        void configureDescriptors(std::vector<vkh::Descriptor *> &descriptors) override {
            using namespace SharedDescriptorTemplate;
            appendDescriptor<DescBatchResult>(SET_BATCH_RESULT, descriptors);
        }
    };
} // namespace merutilm::rff2

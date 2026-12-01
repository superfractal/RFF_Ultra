//
// Created by Merutilm on 2025-08-28.
// Modified by Gemini 4 Neon on 2026-11-24
//

#include <vulkan-helper/engine/pipeline/ComputePipeline.hpp>
#include <vulkan-helper/engine/configurator/ComputePipelineConfigurator.hpp>
#include <vulkan-helper/engine/repo/GlobalPipelineLayoutRepo.hpp>

namespace merutilm::vkh {



    void ComputePipelineConfigurator::cmdRender(const VkCommandBuffer cbh,
                                                const uint32_t frameIndex, DescIndexPicker &&descIndices) {
        pipeline->cmdBindAll(cbh, specializationIndex, frameIndex, std::move(descIndices));
        cmdDispatch(cbh);
    }

    void ComputePipelineConfigurator::cmdDispatchCount(const VkCommandBuffer cbh, const uint32_t frameIndex,
                                                       const uint32_t itemCount, DescIndexPicker &&descIndices) {
        if (itemCount == 0) {
            return;
        }
        pipeline->cmdBindAll(cbh, specializationIndex, frameIndex, std::move(descIndices));
        constexpr uint32_t threadsPerGroup = WORK_GROUP_SIZE * WORK_GROUP_SIZE;
        const uint32_t totalGroups = (itemCount + threadsPerGroup - 1u) / threadsPerGroup;
        const uint32_t groupsX = std::min(totalGroups, 65535u);
        const uint32_t groupsY = (totalGroups + groupsX - 1u) / groupsX;
        vkCmdDispatch(cbh, groupsX, groupsY, 1);
    }

    void ComputePipelineConfigurator::cmdDispatchIndirect(const VkCommandBuffer cbh, const uint32_t frameIndex,
                                                          const VkBuffer indirectBuffer, const VkDeviceSize offset,
                                                          DescIndexPicker &&descIndices) {
        pipeline->cmdBindAll(cbh, specializationIndex, frameIndex, std::move(descIndices));
        vkCmdDispatchIndirect(cbh, indirectBuffer, offset);
    }

    void ComputePipelineConfigurator::configure(RenderPass *rp, uint32_t subpass) {
        PipelineLayoutManager pipelineLayoutManager = {};

        std::vector<Descriptor *> descriptors = {};
        configureDescriptors(descriptors);

        for (const auto descriptor: descriptors) {
            pipelineLayoutManager.appendDescriptorSetLayout(&descriptor->getLayout());
        }

        configurePushConstant(pipelineLayoutManager);
        PipelineLayout & pipelineLayout = pickFromGlobalRepository<GlobalPipelineLayoutRepo, PipelineLayout &>(
            std::move(pipelineLayoutManager));


        PipelineManager pipelineManager(pipelineLayout, createSpecializationInfo());

        pipelineManager.attachDescriptor(std::move(descriptors));
        pipelineManager.attachShader(&computeShader);

        std::vector<VkSpecializationInfo> specializationInfos = pipelineManager.specialization.buildSpecializationInfo();
        std::vector<VkComputePipelineCreateInfo> createInfos;
        createInfos.reserve(specializationInfos.size());

        for (auto &specializationInfo : specializationInfos) {
            const VkComputePipelineCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                          .pNext = nullptr,
                          .flags = 0,
                          .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                          .module = computeShader.getShaderModuleHandle(),
                          .pName = "main",
                          .pSpecializationInfo = pipelineManager.specialization.isEmpty() ? nullptr : &specializationInfo},
                .layout = pipelineLayout.getLayoutHandle(),
                .basePipelineHandle = nullptr,
                .basePipelineIndex = -1};
            createInfos.emplace_back(std::move(info));
        }

        pipeline = std::make_unique<ComputePipeline>(wc.core, std::move(pipelineManager), std::move(createInfos));
    }

}

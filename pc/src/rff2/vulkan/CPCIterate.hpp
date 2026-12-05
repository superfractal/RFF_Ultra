//
// Created by Merutilm on 8/24/26.
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-28, 2026-12-04
//

#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>
#include <vulkan-helper/engine/executor/ScopedNewCommandBufferExecutor.hpp>
#include "../calc/rff_math.hpp"
#include "../constants/FractalConstants.hpp"
#include "../mrthy/ATInfo.hpp"
#include "../mrthy/MPAIndexMapper.hpp"
#include "../mrthy/MPAInfo.hpp"
#include "../mrthy/PA.h"
#include "../mrthy/SRPCUnit.hpp"
#include "../settings/FractalSettings.h"
#include "../settings/RenderSettings.h"
#include "desc/SharedDescriptorTemplate.hpp"
#include "vulkan-helper/engine/configurator/ComputePipelineConfigurator.hpp"
#include "vulkan-helper/util/BufferImageContextUtils.hpp"

namespace merutilm::rff2 {

    static_assert(sizeof(PA<float>) == 40);
    static_assert(sizeof(PA<double>) == 56);
    static_assert(sizeof(PA<fex>) == 56);
    static_assert(sizeof(PA<dex>) == 96);

    template<Number Num>
    struct InteriorHistoryData {
        complex<Num> pdz[8] = {};
        uint32_t count = 0;
        uint32_t pad = 0;
    };

    static_assert(sizeof(InteriorHistoryData<float>) == 72);
    static_assert(sizeof(InteriorHistoryData<fex>) == 136);
    static_assert(sizeof(InteriorHistoryData<double>) == 136);
    static_assert(sizeof(InteriorHistoryData<dex>) == 264);

    // Header layout matching TileSAHeader in binding 9 of desc_render_meta*.glsl.
    struct GpuTileSAHeader {
        uint32_t enabled = 0;
        uint32_t degree = 8;
        uint32_t tilesX = 0;
        uint32_t tilesY = 0;
        float eps = 1e-5f;
        uint32_t maxSteps = 0;
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
    };
    static_assert(sizeof(GpuTileSAHeader) == 32);

    template<Number Num>
    struct GpuTileSAEntry;

    template<>
    struct GpuTileSAEntry<float> {
        uint64_t skipIter = 0;
        uint64_t skipRefIter = 0;
        complex<float> dzMid = {};
        fex scaleS = {};
        complex<float> tb[12] = {};
    };
    static_assert(sizeof(GpuTileSAEntry<float>) == 128);

    template<>
    struct GpuTileSAEntry<fex> {
        uint64_t skipIter = 0;
        uint64_t skipRefIter = 0;
        complex<fex> dzMid = {};
        fex scaleS = {};
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
        complex<float> tb[12] = {};
    };
    static_assert(sizeof(GpuTileSAEntry<fex>) == 144);

    template<>
    struct GpuTileSAEntry<double> {
        uint64_t skipIter = 0;
        uint64_t skipRefIter = 0;
        complex<double> dzMid = {};
        dex scaleS = {};
        complex<double> tb[12] = {};
    };
    static_assert(sizeof(GpuTileSAEntry<double>) == 240);

    template<>
    struct GpuTileSAEntry<dex> {
        uint64_t skipIter = 0;
        uint64_t skipRefIter = 0;
        complex<dex> dzMid = {};
        dex scaleS = {};
        complex<double> tb[12] = {};
    };
    static_assert(sizeof(GpuTileSAEntry<dex>) == 256);

    // Header layout matching SrpcMeta binding 7 in desc_render_meta*.glsl.
    struct GpuSrpcHeader {
        uint32_t refCompCount = 0;
        uint32_t mpaCompCount = 0;
        uint32_t mpaLevelCount = 0;
        uint32_t refCompOffset = 0;
        uint32_t mpaCompOffset = 0;
        uint32_t mpaPeriodOffset = 0;
        uint32_t mpaSicOffset = 0;
        uint32_t pad = 0;
    };
    static_assert(sizeof(GpuSrpcHeader) == 32);

    // Exact square root of a positive arbitrary-exponent dex value for interior-detection thresholds.
    inline dex sqrtDex(dex v) {
        v.normalize();
        if (v.mantissa <= 0.0) {
            return dex::ZERO;
        }
        if ((v.exp2 & 1) != 0) {
            v.mantissa *= 2.0;
            v.exp2 -= 1;
        }
        dex res{v.exp2 / 2, std::sqrt(v.mantissa)};
        res.normalize();
        return res;
    }

    template<Number Num>
    struct CPCIterate final : public vkh::ComputePipelineConfigurator {

        static constexpr bool IS_FP64 = std::is_same_v<Num, double> || std::is_same_v<Num, dex>;
        static constexpr bool IS_FEX = std::is_same_v<Num, fex>;

        static constexpr uint32_t SET_ITERATION = 0;

        static constexpr uint32_t SET_RENDER_META = 1;
        static constexpr uint32_t BINDING_RM_SSBO = 0;
        static constexpr uint32_t TARGET_RM_MAX_ITERATION = 0;
        static constexpr uint32_t TARGET_RM_MAX_REF_ITERATION = 1;
        static constexpr uint32_t TARGET_RM_LOG_ZOOM = 2;
        static constexpr uint32_t TARGET_RM_BAILOUT = 3;
        static constexpr uint32_t TARGET_RM_CLARITY_MULTIPLIER = 4;
        static constexpr uint32_t TARGET_RM_SMOOTH_ITERATION = 5;
        static constexpr uint32_t TARGET_RM_INTERIOR_DETECT_ENABLED = 6;
        static constexpr uint32_t TARGET_RM_DIVISOR = 7;
        static constexpr uint32_t TARGET_RM_BAILOUT_FEX = 8;
        static constexpr uint32_t TARGET_RM_INTERIOR_RADIUS_ACTIVE = IS_FEX ? 9 : 8;
        static constexpr uint32_t TARGET_RM_OFFSET_ACTIVE = IS_FEX ? 10 : 9;
        static constexpr uint32_t TARGET_RM_ORBIT_ACTIVE = IS_FEX ? 11 : 10;

        static constexpr uint32_t BINDING_RM_TABLE_INFO_UBO = 1;
        static constexpr uint32_t TARGET_RM_TABLE_LEN = 0;

        static constexpr uint32_t BINDING_RM_TABLE_DATA_SSBO = 2;
        static constexpr uint32_t TARGET_RM_TABLE_DATA = 0;

        static constexpr uint32_t BINDING_RM_MAPPER_SSBO = 3;
        static constexpr uint32_t TARGET_RM_MAPPER_LEN = 0;
        static constexpr uint32_t TARGET_RM_MAPPER_DATA = 1;

        static constexpr uint32_t BINDING_RM_BATCH_INFO_UBO = 4;
        static constexpr uint32_t TARGET_RM_BATCH_SIZE = 0;

        static constexpr uint32_t BINDING_RM_BATCH_SSBO = 5;
        static constexpr uint32_t TARGET_RM_BATCH_STAGING_DATA = 0;

        static constexpr uint32_t BINDING_RM_INTERIOR_HISTORY_SSBO = 6;
        static constexpr uint32_t BINDING_RM_SRPC_META_SSBO = 7;
        static constexpr uint32_t BINDING_RM_AT_META_SSBO = 8;
        static constexpr uint32_t BINDING_RM_TILE_SA_SSBO = 9;


        static constexpr uint32_t SET_BATCH_RESULT = 2;


        static constexpr uint32_t SPECIALIZATION_MPA_MODE = 0;
        static constexpr uint32_t SPECIALIZATION_SRPC_MODE = 1;
        static constexpr uint32_t SPECIALIZATION_AT_MODE = 2;


        static const char *shaderName() {
            if constexpr (std::is_same_v<Num, float>) {
                return "vk_iterate.comp";
            } else if constexpr (std::is_same_v<Num, fex>) {
                return "vk_iterate_fex.comp";
            } else if constexpr (std::is_same_v<Num, double>) {
                return "vk_iterate_double.comp";
            } else {
                static_assert(std::is_same_v<Num, dex>);
                return "vk_iterate_dex.comp";
            }
        }

        static const char *tileSaShaderName() {
            if constexpr (std::is_same_v<Num, float>) {
                return "vk_tile_sa.comp";
            } else if constexpr (std::is_same_v<Num, fex>) {
                return "vk_tile_sa_fex.comp";
            } else if constexpr (std::is_same_v<Num, double>) {
                return "vk_tile_sa_double.comp";
            } else {
                static_assert(std::is_same_v<Num, dex>);
                return "vk_tile_sa_dex.comp";
            }
        }

        vkh::BufferContext interiorHistoryCtx{};
        vkh::BufferContext srpcMetaCtx{};
        vkh::BufferContext atMetaCtx{};
        vkh::BufferContext tileSaCtx{};
        VkPipeline tileSaPipelines[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        uint32_t interiorHistoryPixels = 0;
        uint32_t writeBufferPixels = 0;
        uint32_t writeBufferWidth = 0;
        uint32_t writeBufferHeight = 0;
        uint32_t tileSaTilesX = 0;
        uint32_t tileSaTilesY = 0;
        uint32_t tileSaAllocTiles = 0;
        bool mpaIgnored = false;
        bool srpcEnabled = false;
        bool atEnabled = false;
        bool tileSaEnabled = false;

        void updateSpecializationIndex() {
            specializationIndex = (mpaIgnored ? 1u : 0u) | (srpcEnabled ? 2u : 0u) | (atEnabled ? 4u : 0u);
        }

        explicit CPCIterate(vkh::Engine &engine, vkh::WindowContext &wc) :
            ComputePipelineConfigurator(engine, wc, shaderName()) {}

        ~CPCIterate() override {
            releaseInteriorHistoryBuffer();
            releaseSrpcMetaBuffer();
            releaseAtMetaBuffer();
            releaseTileSaBuffer();
            releaseTileSaPipelines();
        }

        void releaseInteriorHistoryBuffer() {
            if (interiorHistoryCtx.buffer != VK_NULL_HANDLE) {
                vkh::BufferContext::destroyContext(wc.core, interiorHistoryCtx);
            }
            interiorHistoryCtx = {};
            interiorHistoryPixels = 0;
        }

        void releaseSrpcMetaBuffer() {
            if (srpcMetaCtx.buffer != VK_NULL_HANDLE) {
                vkh::BufferContext::destroyContext(wc.core, srpcMetaCtx);
            }
            srpcMetaCtx = {};
        }

        void releaseAtMetaBuffer() {
            if (atMetaCtx.buffer != VK_NULL_HANDLE) {
                vkh::BufferContext::destroyContext(wc.core, atMetaCtx);
            }
            atMetaCtx = {};
        }

        void releaseTileSaBuffer() {
            if (tileSaCtx.buffer != VK_NULL_HANDLE) {
                vkh::BufferContext::destroyContext(wc.core, tileSaCtx);
            }
            tileSaCtx = {};
            tileSaAllocTiles = 0;
            tileSaTilesX = 0;
            tileSaTilesY = 0;
        }

        void releaseTileSaPipelines() {
            const VkDevice device = wc.core.getLogicalDevice().getLogicalDeviceHandle();
            for (VkPipeline &p: tileSaPipelines) {
                if (p != VK_NULL_HANDLE) {
                    vkDestroyPipeline(device, p, nullptr);
                    p = VK_NULL_HANDLE;
                }
            }
        }

        bool ensureTileSaPipelines() {
            if (tileSaPipelines[0] != VK_NULL_HANDLE && tileSaPipelines[1] != VK_NULL_HANDLE) {
                return true;
            }
            try {
                auto &shader = pickFromGlobalRepository<vkh::GlobalShaderModuleRepo, vkh::ShaderModule &>(
                        tileSaShaderName());
                const VkPipelineLayout layout = pipeline->getLayout().getLayoutHandle();
                const VkDevice device = wc.core.getLogicalDevice().getLogicalDeviceHandle();
                const uint32_t srpcVals[2] = {0u, 1u};
                VkSpecializationMapEntry mapEntry{.constantID = SPECIALIZATION_SRPC_MODE, .offset = 0, .size = sizeof(uint32_t)};
                VkSpecializationInfo specInfos[2];
                VkComputePipelineCreateInfo createInfos[2];
                for (int i = 0; i < 2; ++i) {
                    specInfos[i] = {.mapEntryCount = 1,
                                    .pMapEntries = &mapEntry,
                                    .dataSize = sizeof(uint32_t),
                                    .pData = &srpcVals[i]};
                    createInfos[i] = {
                            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                            .pNext = nullptr,
                            .flags = 0,
                            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                      .pNext = nullptr,
                                      .flags = 0,
                                      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                                      .module = shader.getShaderModuleHandle(),
                                      .pName = "main",
                                      .pSpecializationInfo = &specInfos[i]},
                            .layout = layout,
                            .basePipelineHandle = VK_NULL_HANDLE,
                            .basePipelineIndex = -1,
                    };
                }
                if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 2, createInfos, nullptr, tileSaPipelines) !=
                    VK_SUCCESS) {
                    releaseTileSaPipelines();
                    return false;
                }
                return true;
            } catch (...) {
                releaseTileSaPipelines();
                return false;
            }
        }

        [[nodiscard]] bool isTileSaEnabled() const { return tileSaEnabled; }

        void cmdDispatchTileSA(const VkCommandBuffer cbh, const uint32_t frameIndex) const {
            if (!tileSaEnabled || tileSaTilesX == 0 || tileSaTilesY == 0 || tileSaCtx.buffer == VK_NULL_HANDLE) {
                return;
            }
            const VkPipeline pipe = tileSaPipelines[srpcEnabled ? 1 : 0];
            if (pipe == VK_NULL_HANDLE) {
                return;
            }
            vkCmdBindPipeline(cbh, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            const std::vector<VkDescriptorSet> sets = pipeline->enumerateDescriptorSets(frameIndex);
            vkCmdBindDescriptorSets(cbh, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->getLayout().getLayoutHandle(), 0,
                                    static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);
            const uint32_t tileCount = tileSaTilesX * tileSaTilesY;
            if constexpr (IS_FP64) {
                vkCmdDispatch(cbh, (tileCount + 63u) / 64u, 1u, 1u);
            } else {
                vkCmdDispatch(cbh, tileCount, 1u, 1u);
            }
            const VkBufferMemoryBarrier barrier{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = tileSaCtx.buffer,
                    .offset = 0,
                    .size = tileSaCtx.bufferSize,
            };
            vkCmdPipelineBarrier(cbh, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 1, &barrier, 0, nullptr);
        }

        void updateQueue(vkh::DescriptorUpdateQueue &queue, uint32_t frameIndex) override;
        void pipelineInitialized() override;
        void renderContextRefreshed() override;

        vkh::PipelineSpecialization createSpecializationInfo() override;
        void clearMeta(vkh::CommandPool &commandPool);

        void resizeWriteBuffer(vkh::CommandPool &commandPool, uint32_t width, uint32_t height);

        void setMeta(const FractalSettings &frt, const RenderSettings &render,
                     const std::vector<complex<Num>> &reference, const ReferenceCompressor &refCompressor,
                     itt::ref longestPeriod, complex<Num> offset, itt::ptb maxIteration, dex dcMax,
                     const MPAInfo *mpaInfo, const ATInfo<Num> *atInfo, CachedPodVector &mpTableData,
                     CachedPodVector &mapperData, vkh::CommandPool &commandPool, bool zoomedOutMpaGuard = false);

        void cmdUpdateMaxIteration(VkCommandBuffer cbh, itt::ptb maxIteration) const;

        void clearWriteBuffer(vkh::CommandPool &commandPool) const;

        void setBatchSize(uint32_t batchSize) const;

        void setMPAIgnore(bool ignore);

    protected:
        void configurePushConstant(vkh::PipelineLayoutManager &pipelineLayoutManager) override;
        void configureDescriptors(std::vector<vkh::Descriptor *> &descriptors) override;
    };

    template<Number Num>
    void CPCIterate<Num>::updateQueue(vkh::DescriptorUpdateQueue &queue, uint32_t frameIndex) {}

    template<Number Num>
    void CPCIterate<Num>::pipelineInitialized() {
        auto &desc = getDescriptor(SET_RENDER_META);
        writeDescriptorMF([&desc](vkh::DescriptorUpdateQueue &queue, const uint32_t frameIndex) {
            desc.queue(queue, frameIndex, {},
                       {BINDING_RM_BATCH_INFO_UBO, BINDING_RM_TABLE_INFO_UBO, BINDING_RM_INTERIOR_HISTORY_SSBO,
                        BINDING_RM_SRPC_META_SSBO, BINDING_RM_AT_META_SSBO, BINDING_RM_TILE_SA_SSBO});
        });
    }

    template<Number Num>
    void CPCIterate<Num>::renderContextRefreshed() {
        // noop
    }
    template<Number Num>
    vkh::PipelineSpecialization CPCIterate<Num>::createSpecializationInfo() {
        vkh::PipelineSpecialization specialization(8);
        specialization.appendEntry(SPECIALIZATION_MPA_MODE, std::vector{0u, 1u, 0u, 1u, 0u, 1u, 0u, 1u});
        specialization.appendEntry(SPECIALIZATION_SRPC_MODE, std::vector{0u, 0u, 1u, 1u, 0u, 0u, 1u, 1u});
        specialization.appendEntry(SPECIALIZATION_AT_MODE, std::vector{0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u});
        return specialization;
    }
    template<Number Num>
    void CPCIterate<Num>::clearMeta(vkh::CommandPool &commandPool) {
        using namespace SharedDescriptorTemplate;
        auto &desc = getDescriptor(SET_RENDER_META);
        auto &rmSSBO = desc.template get<vkh::ShaderStorage>(0, BINDING_RM_SSBO);
        auto &rmInteriorExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_INTERIOR_HISTORY_SSBO);
        auto &rmSrpcExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_SRPC_META_SSBO);
        auto &rmAtExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_AT_META_SSBO);
        auto &rmTileSaExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_TILE_SA_SSBO);
        auto &rmSSBOHost = rmSSBO.getHostObject();
        rmSSBOHost.template resizeArray<complex<Num>>(TARGET_RM_ORBIT_ACTIVE, 0);
        rmSSBO.reloadBuffer();
        rmSSBO.update();
        rmSSBO.localize(commandPool);

        releaseInteriorHistoryBuffer();
        releaseSrpcMetaBuffer();
        releaseAtMetaBuffer();
        releaseTileSaBuffer();
        tileSaEnabled = false;
        rmInteriorExtSSBO.context = engine.getSharedResource().dummyBuffer;
        rmSrpcExtSSBO.context = engine.getSharedResource().dummyBuffer;
        rmAtExtSSBO.context = engine.getSharedResource().dummyBuffer;
        rmTileSaExtSSBO.context = engine.getSharedResource().dummyBuffer;

        writeDescriptorMF([&desc](vkh::DescriptorUpdateQueue &queue, const uint32_t frameIndex) {
            desc.queue(queue, frameIndex, {},
                       {BINDING_RM_SSBO, BINDING_RM_INTERIOR_HISTORY_SSBO, BINDING_RM_SRPC_META_SSBO,
                        BINDING_RM_AT_META_SSBO, BINDING_RM_TILE_SA_SSBO});
        });
    }


    template<Number Num>
    void CPCIterate<Num>::setMeta(const FractalSettings &frt, const RenderSettings &render,
                                  const std::vector<complex<Num>> &reference, const ReferenceCompressor &refCompressor,
                                  const itt::ref longestPeriod, const complex<Num> offset, const itt::ptb maxIteration,
                                  const dex dcMax, const MPAInfo *mpaInfo, const ATInfo<Num> *atInfo,
                                  CachedPodVector &mpTableData, CachedPodVector &mapperData,
                                  vkh::CommandPool &commandPool, const bool zoomedOutMpaGuard) {

        using namespace SharedDescriptorTemplate;
        auto &desc = getDescriptor(SET_RENDER_META);
        auto &rmSSBO = desc.template get<vkh::ShaderStorage>(0, BINDING_RM_SSBO);
        auto &rmTableUBO = desc.template get<vkh::Uniform>(0, BINDING_RM_TABLE_INFO_UBO);
        auto &rmTableExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_TABLE_DATA_SSBO);
        auto &rmMapperExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_MAPPER_SSBO);
        auto &rmInteriorExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_INTERIOR_HISTORY_SSBO);
        auto &rmSrpcExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_SRPC_META_SSBO);
        auto &rmAtExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_AT_META_SSBO);
        auto &rmTileSaExtSSBO = desc.template get<vkh::ExternShaderStorage>(0, BINDING_RM_TILE_SA_SSBO);

        auto &rmSSBOHost = rmSSBO.getHostObject();
        auto &rmTableUBOHost = rmTableUBO.getHostObject();

        // Allocate and zero the GPU-only periodic-point history buffer only when interior detection is enabled.
        uint32_t interiorEnabled = 0;
        Num interiorRadius = Num(0);
        if (frt.perturb.interiorDetectRadiusPower != 0 && writeBufferPixels > 0) {
            const dex radiusDex =
                    sqrtDex(dcMax * rff_math::exp10(-static_cast<double>(frt.perturb.interiorDetectRadiusPower)));
            const Num candidateRadius = static_cast<Num>(radiusDex);
            const VkDeviceSize requiredBytes =
                    static_cast<VkDeviceSize>(writeBufferPixels) * sizeof(InteriorHistoryData<Num>);
            const auto &memProps = wc.core.getPhysicalDeviceLoader().getPhysicalDeviceMemoryProperties();
            VkDeviceSize deviceHeap = 0;
            for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i) {
                if ((memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                    deviceHeap = std::max(deviceHeap, memProps.memoryHeaps[i].size);
                }
            }
            if (!rff_math::is_zero(candidateRadius) && deviceHeap > 0 && requiredBytes <= deviceHeap * 3 / 4) {
                if (interiorHistoryPixels != writeBufferPixels || interiorHistoryCtx.buffer == VK_NULL_HANDLE) {
                    releaseInteriorHistoryBuffer();
                    try {
                        interiorHistoryCtx = vkh::BufferContext::createContext(
                                wc.core, {.size = requiredBytes,
                                          .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          .properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
                        interiorHistoryPixels = writeBufferPixels;
                    } catch (...) {
                        releaseInteriorHistoryBuffer();
                    }
                }
                if (interiorHistoryCtx.buffer != VK_NULL_HANDLE) {
                    const vkh::ScopedNewCommandBufferExecutor executor(wc.core, commandPool);
                    vkCmdFillBuffer(executor.getCommandBuffer().getCommandBufferHandle(), interiorHistoryCtx.buffer, 0,
                                    interiorHistoryCtx.bufferSize, 0);
                    interiorEnabled = 1;
                    interiorRadius = candidateRadius;
                }
            } else {
                releaseInteriorHistoryBuffer();
            }
        } else {
            releaseInteriorHistoryBuffer();
        }
        rmInteriorExtSSBO.context = (interiorEnabled & 3u) != 0u ? interiorHistoryCtx : engine.getSharedResource().dummyBuffer;

        // Allocate and configure the per-16x16-tile Series Approximation SSBO when GPU Tile-Local SA is enabled.
        tileSaEnabled = false;
        const bool wantTileSa = frt.sa.useTileSa && writeBufferWidth > 0 && writeBufferHeight > 0 && maxIteration >= 32;
        if (wantTileSa && ensureTileSaPipelines()) {
            const uint32_t tilesX = (writeBufferWidth + 15u) >> 4u;
            const uint32_t tilesY = (writeBufferHeight + 15u) >> 4u;
            const uint32_t tileCount = tilesX * tilesY;
            const VkDeviceSize requiredBytes =
                    sizeof(GpuTileSAHeader) + static_cast<VkDeviceSize>(tileCount) * sizeof(GpuTileSAEntry<Num>);
            const auto &memProps = wc.core.getPhysicalDeviceLoader().getPhysicalDeviceMemoryProperties();
            VkDeviceSize deviceHeap = 0;
            for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i) {
                if ((memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                    deviceHeap = std::max(deviceHeap, memProps.memoryHeaps[i].size);
                }
            }
            if (deviceHeap > 0 && requiredBytes <= deviceHeap * 3 / 4) {
                if (tileSaAllocTiles != tileCount || tileSaCtx.buffer == VK_NULL_HANDLE) {
                    releaseTileSaBuffer();
                    try {
                        tileSaCtx = vkh::BufferContext::createContext(
                                wc.core, {.size = requiredBytes,
                                          .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          .properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
                        tileSaAllocTiles = tileCount;
                    } catch (...) {
                        releaseTileSaBuffer();
                    }
                }
                if (tileSaCtx.buffer != VK_NULL_HANDLE) {
                    tileSaTilesX = tilesX;
                    tileSaTilesY = tilesY;
                    const uint32_t degree = std::clamp<uint32_t>(frt.sa.tileSaDegree, 4u, 12u);
                    const float eps = std::pow(10.0f, std::clamp(frt.sa.tileSaEpsilonPower, -12.0f, -2.0f));
                    const GpuTileSAHeader header{
                            .enabled = 1u,
                            .degree = degree,
                            .tilesX = tilesX,
                            .tilesY = tilesY,
                            .eps = eps,
                            .maxSteps = static_cast<uint32_t>(
                                    std::min<itt::ptb>(maxIteration, IS_FP64 ? 32768ull : 65536ull)),
                            .pad0 = 0u,
                            .pad1 = 0u,
                    };
                    const vkh::ScopedNewCommandBufferExecutor executor(wc.core, commandPool);
                    vkCmdUpdateBuffer(executor.getCommandBuffer().getCommandBufferHandle(), tileSaCtx.buffer, 0,
                                      sizeof(GpuTileSAHeader), &header);
                    tileSaEnabled = true;
                    interiorEnabled |= 4u;
                }
            } else {
                releaseTileSaBuffer();
            }
        } else {
            releaseTileSaBuffer();
        }
        rmTileSaExtSSBO.context = tileSaEnabled ? tileSaCtx : engine.getSharedResource().dummyBuffer;

        // Pack reference and pulled-MPA SRPC metadata into a compact DEVICE_LOCAL SSBO.
        const bool hasMpaTable = mpaInfo != nullptr && mpTableData.sizeUsed != 0 && mapperData.sizeUsed != 0;
        const uint32_t refCompCount = static_cast<uint32_t>(refCompressor.size());
        const uint32_t mpaCompCount =
                hasMpaTable ? static_cast<uint32_t>(mpaInfo->pulledMPACompressor.size()) : 0u;
        const uint32_t mpaLevelCount =
                (hasMpaTable && mpaCompCount > 0u) ? static_cast<uint32_t>(mpaInfo->tablePeriods.size()) : 0u;
        const GpuSrpcHeader srpcHeader{
                .refCompCount = refCompCount,
                .mpaCompCount = mpaCompCount,
                .mpaLevelCount = mpaLevelCount,
                .refCompOffset = 0u,
                .mpaCompOffset = refCompCount * 3u,
                .mpaPeriodOffset = refCompCount * 3u + mpaCompCount * 3u,
                .mpaSicOffset = refCompCount * 3u + mpaCompCount * 3u + mpaLevelCount,
                .pad = 0u,
        };
        const size_t payloadU128Count =
                std::max<size_t>(1, static_cast<size_t>(srpcHeader.mpaSicOffset) + mpaLevelCount);
        std::vector<itt::GpuUInt128> srpcPayload(payloadU128Count);
        {
            size_t pos = srpcHeader.refCompOffset;
            itt::ref prefix = 0;
            for (const auto &u: refCompressor) {
                prefix += u.range();
                srpcPayload[pos++] = itt::GpuUInt128::from(u.start);
                srpcPayload[pos++] = itt::GpuUInt128::from(u.end);
                srpcPayload[pos++] = itt::GpuUInt128::from(prefix);
            }
            if (mpaCompCount > 0u) {
                pos = srpcHeader.mpaCompOffset;
                prefix = 0;
                for (const auto &u: mpaInfo->pulledMPACompressor) {
                    prefix += u.range();
                    srpcPayload[pos++] = itt::GpuUInt128::from(u.start);
                    srpcPayload[pos++] = itt::GpuUInt128::from(u.end);
                    srpcPayload[pos++] = itt::GpuUInt128::from(prefix);
                }
                for (uint32_t lv = 0; lv < mpaLevelCount; ++lv) {
                    srpcPayload[srpcHeader.mpaPeriodOffset + lv] = itt::GpuUInt128::from(mpaInfo->tablePeriods[lv]);
                    srpcPayload[srpcHeader.mpaSicOffset + lv] =
                            itt::GpuUInt128::from(mpaInfo->skippableIterationCounts[lv]);
                }
            }
        }
        const VkDeviceSize srpcBytes = sizeof(GpuSrpcHeader) + srpcPayload.size() * sizeof(itt::GpuUInt128);
        if (srpcMetaCtx.buffer == VK_NULL_HANDLE || srpcMetaCtx.bufferSize != srpcBytes) {
            releaseSrpcMetaBuffer();
            srpcMetaCtx = vkh::BufferContext::createContext(
                    wc.core, {.size = srpcBytes,
                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              .properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
        }
        {
            vkh::BufferContext staging = vkh::BufferContext::createContext(
                    wc.core, {.size = srpcBytes,
                              .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              .properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT});
            vkh::BufferContext::mapMemory(wc.core, staging);
            std::memcpy(staging.mappedMemory, &srpcHeader, sizeof(GpuSrpcHeader));
            std::memcpy(staging.mappedMemory + sizeof(GpuSrpcHeader), srpcPayload.data(),
                        srpcPayload.size() * sizeof(itt::GpuUInt128));
            vkh::BufferContext::unmapMemory(wc.core, staging);
            {
                const vkh::ScopedNewCommandBufferExecutor executor(wc.core, commandPool);
                vkh::BufferImageContextUtils::cmdCopyBuffer(executor.getCommandBuffer(), staging, srpcMetaCtx);
            }
            vkh::BufferContext::destroyContext(wc.core, staging);
        }
        rmSrpcExtSSBO.context = srpcMetaCtx;
        srpcEnabled = (refCompCount > 0u || mpaCompCount > 0u);

        // Upload Approximation Transform (AT) metadata when enabled in UI/settings and usable for this view.
        const bool wantAt = frt.mpa.useAt && hasMpaTable && !mpaIgnored && atInfo != nullptr && atInfo->enabled;
        atEnabled = wantAt;
        if (wantAt) {
            using GpuAT = std::conditional_t<IS_FP64, GpuATDataDex, GpuATDataFex>;
            GpuAT gpuAt{};
            if constexpr (IS_FP64) {
                gpuAt = atInfo->toGpuDex();
            } else {
                gpuAt = atInfo->toGpuFex();
            }
            const VkDeviceSize atBytes = sizeof(GpuAT);
            if (atMetaCtx.buffer == VK_NULL_HANDLE || atMetaCtx.bufferSize != atBytes) {
                releaseAtMetaBuffer();
                atMetaCtx = vkh::BufferContext::createContext(
                        wc.core, {.size = atBytes,
                                  .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  .properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
            }
            vkh::BufferContext staging = vkh::BufferContext::createContext(
                    wc.core, {.size = atBytes,
                              .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              .properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT});
            vkh::BufferContext::mapMemory(wc.core, staging);
            std::memcpy(staging.mappedMemory, &gpuAt, sizeof(GpuAT));
            vkh::BufferContext::unmapMemory(wc.core, staging);
            {
                const vkh::ScopedNewCommandBufferExecutor executor(wc.core, commandPool);
                vkh::BufferImageContextUtils::cmdCopyBuffer(executor.getCommandBuffer(), staging, atMetaCtx);
            }
            vkh::BufferContext::destroyContext(wc.core, staging);
            rmAtExtSSBO.context = atMetaCtx;
        } else {
            rmAtExtSSBO.context = engine.getSharedResource().dummyBuffer;
        }
        updateSpecializationIndex();

        if (zoomedOutMpaGuard) {
            interiorEnabled |= 16u;
        }
        rmSSBOHost.template set<itt::GpuUInt128>(TARGET_RM_MAX_ITERATION, itt::GpuUInt128::from(maxIteration));
        rmSSBOHost.template set<itt::GpuUInt128>(TARGET_RM_MAX_REF_ITERATION, itt::GpuUInt128::from(longestPeriod));
        if constexpr (IS_FP64) {
            const double gpuBailout = std::is_same_v<Num, double>
                                              ? std::min(frt.general.bailout, Constants::Fractal::BAILOUT_DOUBLE_SAFE_MAX)
                                              : frt.general.bailout;
            rmSSBOHost.template set<double>(TARGET_RM_LOG_ZOOM, frt.general.logZoom);
            rmSSBOHost.template set<double>(TARGET_RM_BAILOUT, gpuBailout);
            rmSSBOHost.template set<double>(TARGET_RM_CLARITY_MULTIPLIER,
                                            static_cast<double>(render.display.clarityMultiplier));
            rmSSBOHost.template set<uint32_t>(TARGET_RM_SMOOTH_ITERATION,
                                              static_cast<uint32_t>(frt.perturb.smoothIteration));
            rmSSBOHost.template set<uint32_t>(TARGET_RM_INTERIOR_DETECT_ENABLED, interiorEnabled);
            rmSSBOHost.template set<dex>(TARGET_RM_DIVISOR, rff_math::exp10(frt.general.logZoom));
        } else {
            const float gpuBailoutFloat =
                    static_cast<float>(std::min(frt.general.bailout, Constants::Fractal::BAILOUT_FLOAT_SAFE_MAX));
            rmSSBOHost.template set<float>(TARGET_RM_LOG_ZOOM, frt.general.logZoom);
            rmSSBOHost.template set<float>(TARGET_RM_BAILOUT, gpuBailoutFloat);
            rmSSBOHost.template set<float>(TARGET_RM_CLARITY_MULTIPLIER, render.display.clarityMultiplier);
            rmSSBOHost.template set<uint32_t>(TARGET_RM_SMOOTH_ITERATION,
                                              static_cast<uint32_t>(frt.perturb.smoothIteration));
            rmSSBOHost.template set<uint32_t>(TARGET_RM_INTERIOR_DETECT_ENABLED, interiorEnabled);
            // Upload host-computed exp10(logZoom) divisor so FP32 does not quantize logZoom in shader.
            dex divDex = rff_math::exp10(frt.general.logZoom);
            divDex.normalize();
            rmSSBOHost.template set<fex>(
                    TARGET_RM_DIVISOR,
                    fex{static_cast<int32_t>(divDex.exp2), static_cast<float>(divDex.mantissa)});
            if constexpr (IS_FEX) {
                dex bailDex(frt.general.bailout);
                bailDex.normalize();
                rmSSBOHost.template set<fex>(TARGET_RM_BAILOUT_FEX, static_cast<fex>(bailDex));
            }
        }
        rmSSBOHost.template set<Num>(TARGET_RM_INTERIOR_RADIUS_ACTIVE, interiorRadius);
        rmSSBOHost.template set<complex<Num>>(TARGET_RM_OFFSET_ACTIVE, static_cast<complex<Num>>(offset));
        rmSSBOHost.template resizeArray<complex<Num>>(TARGET_RM_ORBIT_ACTIVE, reference.size());
        rmSSBOHost.template set<complex<Num>>(TARGET_RM_ORBIT_ACTIVE, reference.data());

        rmTableUBOHost.template set<uint64_t>(TARGET_RM_TABLE_LEN, hasMpaTable ? mpTableData.sizeUsed : 0u);
        if (hasMpaTable && !render.computeShader.completelyIgnoreMpa) {
            mpTableData.localizeToDevice(commandPool);
            mapperData.localizeToDevice(commandPool);
        }
        rmTableExtSSBO.context = hasMpaTable ? mpTableData.getGpuContext() : engine.getSharedResource().dummyBuffer;
        rmMapperExtSSBO.context = hasMpaTable ? mapperData.getGpuContext() : engine.getSharedResource().dummyBuffer;

        rmSSBO.reloadBuffer();
        rmSSBO.update();
        rmSSBO.localize(commandPool);

        rmTableUBO.update();


        writeDescriptorMF([&desc](vkh::DescriptorUpdateQueue &queue, const uint32_t frameIndex) {
            desc.queue(queue, frameIndex, {},
                       {BINDING_RM_SSBO, BINDING_RM_TABLE_DATA_SSBO, BINDING_RM_MAPPER_SSBO,
                        BINDING_RM_INTERIOR_HISTORY_SSBO, BINDING_RM_SRPC_META_SSBO, BINDING_RM_AT_META_SSBO,
                        BINDING_RM_TILE_SA_SSBO});
        });
    }
    // Updates render_meta.max_iteration in-place on GPU for Auto-Extend without re-uploading orbit buffers.
    template<Number Num>
    void CPCIterate<Num>::cmdUpdateMaxIteration(const VkCommandBuffer cbh, const itt::ptb maxIteration) const {
        auto &desc = getDescriptor(SET_RENDER_META);
        const auto &rmSSBO = desc.template get<vkh::ShaderStorage>(0, BINDING_RM_SSBO);
        const vkh::BufferContext &buf = rmSSBO.getBufferContext();
        const itt::GpuUInt128 gpuMax = itt::GpuUInt128::from(maxIteration);
        vkCmdUpdateBuffer(cbh, buf.buffer, 0, sizeof(gpuMax), &gpuMax);
        const VkBufferMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = buf.buffer,
                .offset = 0,
                .size = sizeof(gpuMax),
        };
        vkCmdPipelineBarrier(cbh, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1,
                             &barrier, 0, nullptr);
    }

    template<Number Num>
    void CPCIterate<Num>::resizeWriteBuffer(vkh::CommandPool &commandPool, const uint32_t width,
                                            const uint32_t height) {
        using namespace SharedDescriptorTemplate;

        writeBufferWidth = width;
        writeBufferHeight = height;
        writeBufferPixels = width * height;
        auto &desc = getDescriptor(SET_RENDER_META);
        auto &rmBatchSSBO = desc.template get<vkh::ShaderStorage>(0, BINDING_RM_BATCH_SSBO);
        auto &rmBatchSSBOHost = rmBatchSSBO.getHostObject();

        if (rmBatchSSBOHost.getElementCount(TARGET_RM_BATCH_STAGING_DATA) == width * height) return;
        rmBatchSSBOHost.template resizeAndClear<ComputeShaderBatchStagingData<Num>>(TARGET_RM_BATCH_STAGING_DATA,
                                                                                    width * height);

        rmBatchSSBO.reloadBuffer();
        rmBatchSSBO.update();
        rmBatchSSBO.localize(commandPool);

        writeDescriptorMF([&desc](vkh::DescriptorUpdateQueue &queue, const uint32_t frameIndex) {
            desc.queue(queue, frameIndex, {}, {BINDING_RM_BATCH_SSBO});
        });
    }


    template<Number Num>
    void CPCIterate<Num>::clearWriteBuffer(vkh::CommandPool &commandPool) const {
        using namespace SharedDescriptorTemplate;
        auto &desc = getDescriptor(SET_RENDER_META);
        auto &rmBatchSSBO = desc.template get<vkh::ShaderStorage>(0, BINDING_RM_BATCH_SSBO);
        auto &rmBatchSSBOHost = rmBatchSSBO.getHostObject();

        rmBatchSSBOHost.reset(TARGET_RM_BATCH_STAGING_DATA);
        rmBatchSSBO.reloadBuffer();
        rmBatchSSBO.update();
        rmBatchSSBO.localize(commandPool);
        writeDescriptorMF([&desc](vkh::DescriptorUpdateQueue &queue, const uint32_t frameIndex) {
            desc.queue(queue, frameIndex, {}, {BINDING_RM_BATCH_SSBO});
        });
    }
    template<Number Num>
    void CPCIterate<Num>::setBatchSize(const uint32_t batchSize) const {
        using namespace SharedDescriptorTemplate;
        auto &desc = getDescriptor(SET_RENDER_META);
        auto &rmBatchInfoUBO = desc.template get<vkh::Uniform>(0, BINDING_RM_BATCH_INFO_UBO);
        auto &rmBatchInfoUBOHost = rmBatchInfoUBO.getHostObject();
        rmBatchInfoUBOHost.template set<uint32_t>(TARGET_RM_BATCH_SIZE, batchSize);
        rmBatchInfoUBO.update();
    }
    template<Number Num>
    void CPCIterate<Num>::setMPAIgnore(const bool ignore) {
        mpaIgnored = ignore;
        updateSpecializationIndex();
    }

    template<Number Num>
    void CPCIterate<Num>::configurePushConstant(vkh::PipelineLayoutManager &pipelineLayoutManager) {
        // noop
    }
    template<Number Num>
    void CPCIterate<Num>::configureDescriptors(std::vector<vkh::Descriptor *> &descriptors) {
        using namespace SharedDescriptorTemplate;

        appendDescriptor<DescRenderMetaIterationVariant>(SET_ITERATION, descriptors);
        vkh::HostDataObjectManager homRm;
        homRm.template reserve<itt::GpuUInt128>(TARGET_RM_MAX_ITERATION);
        homRm.template reserve<itt::GpuUInt128>(TARGET_RM_MAX_REF_ITERATION);
        if constexpr (IS_FP64) {
            homRm.template reserve<double>(TARGET_RM_LOG_ZOOM);
            homRm.template reserve<double>(TARGET_RM_BAILOUT);
            homRm.template reserve<double>(TARGET_RM_CLARITY_MULTIPLIER);
            homRm.template reserve<uint32_t>(TARGET_RM_SMOOTH_ITERATION);
            homRm.template reserve<uint32_t>(TARGET_RM_INTERIOR_DETECT_ENABLED);
            homRm.template reserve<dex>(TARGET_RM_DIVISOR);
        } else {
            homRm.template reserve<float>(TARGET_RM_LOG_ZOOM);
            homRm.template reserve<float>(TARGET_RM_BAILOUT);
            homRm.template reserve<float>(TARGET_RM_CLARITY_MULTIPLIER);
            homRm.template reserve<uint32_t>(TARGET_RM_SMOOTH_ITERATION);
            homRm.template reserve<uint32_t>(TARGET_RM_INTERIOR_DETECT_ENABLED);
            homRm.template reserve<fex>(TARGET_RM_DIVISOR);
            if constexpr (IS_FEX) {
                homRm.template reserve<fex>(TARGET_RM_BAILOUT_FEX);
            }
        }
        homRm.template reserve<Num>(TARGET_RM_INTERIOR_RADIUS_ACTIVE);
        homRm.template reserve<complex<Num>>(TARGET_RM_OFFSET_ACTIVE);
        homRm.template reserveArray<complex<Num>>(TARGET_RM_ORBIT_ACTIVE, 0);

        vkh::HostDataObjectManager homRmTableInfo;
        homRmTableInfo.template reserve<uint64_t>(TARGET_RM_TABLE_LEN);

        vkh::HostDataObjectManager homRmBatchInfo;
        homRmBatchInfo.template reserve<uint32_t>(TARGET_RM_BATCH_SIZE);

        vkh::HostDataObjectManager homRmBatch;
        homRmBatch.template reserveArray<ComputeShaderBatchStagingData<Num>>(TARGET_RM_BATCH_STAGING_DATA, 1);


        auto rmSSBO = std::make_unique<vkh::ShaderStorage>(wc.core, std::move(homRm),
                                                           vkh::BufferLocalization::UNIDIRECTIONAL, false);
        auto rmTableUBO = std::make_unique<vkh::Uniform>(wc.core, std::move(homRmTableInfo),
                                                         vkh::BufferLocalization::UNIDIRECTIONAL, false);
        auto rmTableExtSSBO = std::make_unique<vkh::ExternShaderStorage>(engine.getSharedResource().dummyBuffer);
        auto rmMapperExtSSBO = std::make_unique<vkh::ExternShaderStorage>(engine.getSharedResource().dummyBuffer);

        auto rmBatchInfoUBO = std::make_unique<vkh::Uniform>(wc.core, std::move(homRmBatchInfo),
                                                             vkh::BufferLocalization::UNIDIRECTIONAL, false);
        auto rmBatchSSBO = std::make_unique<vkh::ShaderStorage>(wc.core, std::move(homRmBatch),
                                                                vkh::BufferLocalization::UNIDIRECTIONAL, false);
        auto rmInteriorExtSSBO = std::make_unique<vkh::ExternShaderStorage>(engine.getSharedResource().dummyBuffer);
        auto rmSrpcExtSSBO = std::make_unique<vkh::ExternShaderStorage>(engine.getSharedResource().dummyBuffer);
        auto rmAtExtSSBO = std::make_unique<vkh::ExternShaderStorage>(engine.getSharedResource().dummyBuffer);
        auto rmTileSaExtSSBO = std::make_unique<vkh::ExternShaderStorage>(engine.getSharedResource().dummyBuffer);


        vkh::DescriptorManager descManagerRenderMeta;
        descManagerRenderMeta.appendSSBO(BINDING_RM_SSBO, VK_SHADER_STAGE_COMPUTE_BIT, std::move(rmSSBO));
        descManagerRenderMeta.appendUBO(BINDING_RM_TABLE_INFO_UBO, VK_SHADER_STAGE_COMPUTE_BIT, std::move(rmTableUBO));
        descManagerRenderMeta.appendExternSSBO(BINDING_RM_TABLE_DATA_SSBO, VK_SHADER_STAGE_COMPUTE_BIT,
                                               std::move(rmTableExtSSBO));
        descManagerRenderMeta.appendExternSSBO(BINDING_RM_MAPPER_SSBO, VK_SHADER_STAGE_COMPUTE_BIT, std::move(rmMapperExtSSBO));
        descManagerRenderMeta.appendUBO(BINDING_RM_BATCH_INFO_UBO, VK_SHADER_STAGE_COMPUTE_BIT,
                                        std::move(rmBatchInfoUBO));
        descManagerRenderMeta.appendSSBO(BINDING_RM_BATCH_SSBO, VK_SHADER_STAGE_COMPUTE_BIT, std::move(rmBatchSSBO));
        descManagerRenderMeta.appendExternSSBO(BINDING_RM_INTERIOR_HISTORY_SSBO, VK_SHADER_STAGE_COMPUTE_BIT,
                                               std::move(rmInteriorExtSSBO));
        descManagerRenderMeta.appendExternSSBO(BINDING_RM_SRPC_META_SSBO, VK_SHADER_STAGE_COMPUTE_BIT,
                                               std::move(rmSrpcExtSSBO));
        descManagerRenderMeta.appendExternSSBO(BINDING_RM_AT_META_SSBO, VK_SHADER_STAGE_COMPUTE_BIT,
                                               std::move(rmAtExtSSBO));
        descManagerRenderMeta.appendExternSSBO(BINDING_RM_TILE_SA_SSBO, VK_SHADER_STAGE_COMPUTE_BIT,
                                               std::move(rmTileSaExtSSBO));

        appendUniqueDescriptor(SET_RENDER_META, descriptors, std::move(descManagerRenderMeta));
        appendDescriptor<DescBatchResult>(SET_BATCH_RESULT, descriptors);
    }

} // namespace merutilm::rff2

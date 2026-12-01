//
// Created by Merutilm on 2025-08-08.
// Modified by Opus 5.5 on 2026-11-22
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-26, 2026-11-27, 2026-11-28, 2026-11-30
//

#pragma once
#include <atomic>
#include <mutex>

#include "../io/RFFDynamicMapBinary.hpp"
#include "../mb/MB2PeriodPredictor.hpp"
#include "../mb/MB2Perturbator.h"
#include "../mb/MB2RenderData.hpp"
#include "../parallel/BackgroundThreads.h"
#include "../preset/Presets.hpp"
#include "../settings/Settings.h"
#include "../vulkan/desc/SharedDescriptorStorage.hpp"
#include "ComputeShaderRenderManager.hpp"
#include "CursorManager.hpp"
#include "MultithreadedRenderManager.hpp"
#include "RFF2Renderer.hpp"
#include "StatusBarInfo.hpp"
#include "UpdateRequests.hpp"
#include "VideoKeyframeProgressInfo.hpp"
#include "VideoProgressInfo.hpp"
#include "ZoomAnimationInfo.hpp"
#include "vulkan-helper/Application.hpp"
#include "vulkan-helper/engine/executor/ScopedCommandBufferExecutor.hpp"

namespace merutilm::rff2 {
    class RFF2 final : public vkh::Application {

        ParallelRenderState state = {};

        Settings settings = genDefaultSettings();
        UpdateRequests requests = {};
        RFF2Renderer *renderer = nullptr;

        bool showControl = true;

        std::atomic<bool> recomputeFirstRefresh = false;
        std::atomic<bool> updateFractalFrame = false;

        std::array<StatusBarInfo, Constants::Status::LENGTH> statusInfos = {};
        std::unique_ptr<MB2RenderDataBase> renderData = nullptr;
        std::unique_ptr<ApproxTableBuffer> approxTableCache = nullptr;
        std::unique_ptr<CursorManager> cursorManager = nullptr;
        std::unique_ptr<MultithreadedRenderManager> multithreadedManager = nullptr;
        std::unique_ptr<ComputeShaderRenderManager> computeShaderManager = nullptr;

        ZoomAnimationInfo zoomAnimationInfo;
        VideoKeyframeProgressInfo videoKeyframeProgressInfo = {};
        VideoProgressInfo videoProgressInfo = {};
        BackgroundThreads backgroundThreads = BackgroundThreads();
        mutable std::mutex periodPredictionMutex;
        MB2PeriodPredictionResult periodPrediction = {};

    public:
        explicit RFF2(vkh::ApplicationCreateInfo info, vkh::WindowInitializerSettings wic) :
            Application(std::move(info), std::move(wic)) {}

        ~RFF2() override = default;

        RFF2(const RFF2 &) = delete;

        RFF2 &operator=(const RFF2 &) = delete;

        RFF2(RFF2 &&) = delete;

        RFF2 &operator=(RFF2 &&) = delete;

        void updateMouseInteraction();

        void update();


        static Settings genDefaultSettings();

        [[nodiscard]] complex<dex> offsetConversion(double logZoom, float clarityMultiplier, int px, int py) const;

        [[nodiscard]] std::array<int, 2> iterationBufferConversion(double logZoom, float clarityMultiplier,
                                                                   const complex<dex> &offset) const;

        [[nodiscard]] dex calcDcMax(const double logZoom, const float clarityMultiplier) const {
            return offsetConversion(logZoom, clarityMultiplier, 0, 0).norm();
        }

        void moveCursor(int px, int py) const;

        [[nodiscard]] static dex getDivisor(double logZoom);

        [[nodiscard]] uint16_t calcIterationBufferWidth(const Settings &s) const;

        [[nodiscard]] uint16_t calcIterationBufferHeight(const Settings &s) const;
        [[nodiscard]] uint16_t getIterationBufferWidth() const;
        [[nodiscard]] uint16_t getIterationBufferHeight() const;

        void addListeners() override;

        void zoom(int16_t px, int16_t py, double logIncrement);

        void applyDefaultSettings();

        void applyCreateImage();

        void invokeUpdaters();

        void applyShaderSettings(const Settings &s) const;

        void refreshResizeParams(VkExtent2D swapchainExtent) const;

        void registerRenderers() override;

        void refreshSharedImgContexts(VkExtent2D extent) override;

        void overwriteMatrixFromMap(const RFFDynamicMapBinary &map) const;

        [[nodiscard]] static std::filesystem::path getBackupPath(const char *ext);

        void saveBackup() const;

        void saveCurrentLocation(const std::filesystem::path &path) const;

        void saveCurrentShader(const std::filesystem::path &path) const;

        bool saveCurrentSettings(const std::filesystem::path &path) const;

        void loadShader(const std::filesystem::path &path);

        void loadLocation(const std::filesystem::path &path);

        [[nodiscard]] bool isComputing() const;

        void saveCurrentReference(const std::filesystem::path &path);

        void loadReference(const std::filesystem::path &path);

        [[nodiscard]] int16_t getMouseXOnIterationBuffer(int mx) const;

        [[nodiscard]] int16_t getMouseYOnIterationBuffer(int my) const;
        void checkBackupLoad();

        void recomputeThreaded(RecomputeMode recomputeMode);

        void moveCursorToCenter() const;

        [[nodiscard]] MB2PeriodPredictionResult getPeriodPrediction() const;
        void setPeriodPrediction(const MB2PeriodPredictionResult &res);
        void clearPeriodPrediction();
        void updatePeriodStatusMessage(const MB2ReferenceBase &reference, const MB2PeriodPredictionResult &pred);
        void predictPeriodAsync(const complex<dex> &dcTarget, const dex &searchRadius);
        void predictPeriodAtViewCenterAsync();
        void predictPeriodAtPixelAsync(int16_t px, int16_t py);
        void applyPredictedMinibrot(bool alsoZoom);

        void beforeIterationFill(const Settings &s) const;

        static void matchSettingsBeforeCreatingRenderData(Settings &s);

        void loadSettingsFromRenderData(Settings &s) const;

        RFFResult prepareRenderData(double startTime, const Settings &s);
        void loadSnapshot() const;


        template<Number Num>
        void fillIterationComputeShader(double startTime, const Settings &s);

        void fillIterationMultithreaded(double startTime, const Settings &s);

        bool fillIteration(double startTime, const Settings &s);

        void afterComputeFinally(bool success);


        void setStatusMessage(const int index, std::string &&message) {
            statusInfos[index].status = std::string("  ").append(std::move(message));
        }

        void setTooltipMessage(const int index, const std::string &&tooltip) {
            statusInfos[index].tooltip = std::move(tooltip);
        }


        [[nodiscard]] Settings &getSettings() { return settings; }

        [[nodiscard]] ParallelRenderState &getState() { return state; }

        [[nodiscard]] MB2RenderDataBase *getCurrentRenderData() const { return renderData.get(); }

        [[nodiscard]] ApproxTableBuffer &getApproxTableCache() const { return *approxTableCache; }

        [[nodiscard]] UpdateRequests &getRequests() { return requests; }


        void setCurrentPerturbator(std::unique_ptr<MB2RenderDataBase> data) { renderData = std::move(data); }

        [[nodiscard]] BackgroundThreads &getBackgroundThreads() { return backgroundThreads; }

        [[nodiscard]] RFFDynamicMapBinary generateMap() const {
            const auto &ddData = renderer->visibleIterationBufferData->getData();
            const itt::ptb mapPeriod = renderData->effectivePeriod > 0
                                               ? renderData->effectivePeriod
                                               : renderData->getReference()->longestPeriod();
            return {renderData->fractalSettings.general.logZoom,
                    mapPeriod,
                    renderData->fractalSettings.perturb.maxIteration,
                    ddData,
                    renderer->visibleIterationBufferData->getWidth(),
                    renderer->visibleIterationBufferData->getHeight()};
        }


        [[nodiscard]] vkh::WindowContext &getWindowContext() const { return *rootWindowContext; }


        template<typename P>
            requires std::is_base_of_v<Preset, P>
        void applyPreset(P &preset);

        void onStart();

        void initialize();

        void onResize(VkExtent2D newExtent);

        void onQuit();
        void resolveRequests();

        [[nodiscard]] RFFResult
        createAppropriateRenderData(bool computeShader, bool computeShaderFp64, double logZoomTest, double startTime,
                                    const FractalSettings &frt, dex dcMax, int64_t exp10, uint64_t refInitialCapacity);

        [[nodiscard]] VideoKeyframeProgressInfo &getKeyframeProgressInfo() { return videoKeyframeProgressInfo; }

        [[nodiscard]] VideoProgressInfo &getVideoProgressInfo() { return videoProgressInfo; }


        auto getFnFindingMBCenter(double startTime);
        auto getFnSeriesApprox(double startTime);
        auto getFnCreatingTable(double startTime);
        auto getFnRefCalc(double startTime);

    protected:
        void renderImGui() override;


    private:
        static void initImGui();
        void renderControlImGui();
        void renderStatusImGui();
    };


    template<Number Num>
    void RFF2::fillIterationComputeShader(const double startTime, const Settings &s) {
        setStatusMessage(Constants::Status::RENDER_STATUS, "Preparing Render Meta...");

        const uint32_t width = getIterationBufferWidth();
        const uint32_t height = getIterationBufferHeight();
        const VkExtent2D extent{.width = width, .height = height};

        vkh::CommandPool &commandPool = *computeShaderManager->commandPool;
        CPCIterate<Num> *target = nullptr;
        if constexpr (std::is_same_v<Num, float>) {
            target = renderer->computeIterateFloat;
            renderer->computeIterateFex->clearMeta(commandPool);
            renderer->computeIterateDouble->clearMeta(commandPool);
            renderer->computeIterateDex->clearMeta(commandPool);
        } else if constexpr (std::is_same_v<Num, fex>) {
            target = renderer->computeIterateFex;
            renderer->computeIterateFloat->clearMeta(commandPool);
            renderer->computeIterateDouble->clearMeta(commandPool);
            renderer->computeIterateDex->clearMeta(commandPool);
        } else if constexpr (std::is_same_v<Num, double>) {
            target = renderer->computeIterateDouble;
            renderer->computeIterateFloat->clearMeta(commandPool);
            renderer->computeIterateFex->clearMeta(commandPool);
            renderer->computeIterateDex->clearMeta(commandPool);
        } else {
            static_assert(std::is_same_v<Num, dex>);
            target = renderer->computeIterateDex;
            renderer->computeIterateFloat->clearMeta(commandPool);
            renderer->computeIterateFex->clearMeta(commandPool);
            renderer->computeIterateDouble->clearMeta(commandPool);
        }

        renderer->descriptorStorage->renderMetaIteration->resetIterationBuffer(commandPool, width, height);
        renderer->descriptorStorage->batchResult->resizeBatchResultBuffer(commandPool, width, height);
        target->resizeWriteBuffer(commandPool, width, height);
        auto &tableData = approxTableCache->mpaTable;
        auto &mapperData = approxTableCache->flattenIndexMapper;

        const auto *typedRenderData = dynamic_cast<const MB2RenderData<Num> *>(renderData.get());
        const auto *typedRef = typedRenderData->reference.get();
        const MPAInfo *mpaInfo = (typedRenderData->table && typedRenderData->table->data.buffer)
                                         ? &typedRenderData->table->data.info
                                         : nullptr;
        const ATInfo<Num> *atInfo = (typedRenderData->table && typedRenderData->table->data.buffer)
                                            ? &typedRenderData->table->atInfo
                                            : nullptr;

        const bool bypassMpa = renderData->getPerturbator() && renderData->getPerturbator()->bypassMpa;
        const bool baseIgnoreMpa = s.render.computeShader.completelyIgnoreMpa || bypassMpa;
        target->setMPAIgnore(baseIgnoreMpa);
        target->setBatchSize(Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE);
        target->clearWriteBuffer(commandPool);
        target->setMeta(s.fractal, s.render, typedRef->getCompressedArray(), typedRef->getCompressor(),
                        typedRef->longestPeriod(), static_cast<complex<Num>>(renderData->getPerturbator()->off),
                        s.fractal.perturb.maxIteration, renderData->getPerturbator()->dcMax,
                        mpaInfo, atInfo, tableData, mapperData, commandPool,
                        renderData->getPerturbator()->zoomedOutMpaGuard);

        // preparing render meta scope


        if (state.interruptRequested()) {
            return;
        }

        const vkh::BufferContext &iterResultCtx =
                renderer->descriptorStorage->renderMetaIteration->getResultIterationBuffer();
        const vkh::BufferContext &batchResultCtx = renderer->descriptorStorage->batchResult->getBatchResultBuffer();
        const vkh::BufferContext &activeCtrlCtx = renderer->descriptorStorage->batchResult->getActiveCtrlBuffer();
        const vkh::BufferContext &activeQueueACtx = renderer->descriptorStorage->batchResult->getActiveQueueABuffer();
        const vkh::BufferContext &activeQueueBCtx = renderer->descriptorStorage->batchResult->getActiveQueueBBuffer();
        const vkh::BufferContext &indirectDispatchCtx =
                renderer->descriptorStorage->batchResult->getIndirectDispatchBuffer();
        computeShaderManager->tryCreateOrResizeTransferDstBuffer(iterResultCtx, extent);

        const vkh::BufferContext &dstCtrlBuffer = computeShaderManager->dstCtrlBuffer;
        const vkh::BufferContext &dstIterBuffer = computeShaderManager->dstIterBuffer;

        struct ActiveQueueCtrl {
            uint32_t mode;
            uint32_t parity;
            uint32_t inCount;
            uint32_t outCount;
            uint32_t reserved0;
            uint32_t workCursor;
            uint32_t batchSize;
            uint32_t done;
            uint32_t totalBatchItersLo;
            uint32_t totalBatchItersHi;
            uint32_t subbatchesRun;
            uint32_t allowedGlitch;
            uint32_t maxBatchSize;
            uint32_t persistentGroups;
            uint32_t doubleOnChain;
            uint32_t autoExtendHold;
            uint32_t escapedCount;
            uint32_t escapedLateCount;
            uint32_t interiorCount;
            uint32_t hitMaxCount;
        };
        static_assert(sizeof(ActiveQueueCtrl) == 80);

        constexpr uint32_t PERSISTENT_GROUPS = 512u;
        constexpr uint32_t MAX_BATCH_SIZE = Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE * (1u << 26);

        const uint32_t tilesX = (width + 15u) >> 4u;
        const uint32_t tilesY = (height + 15u) >> 4u;
        const uint32_t pixelCount = width * height;
        const uint32_t maxChainCount = pixelCount > 2000000u ? 2u : 4u;
        uint32_t glitches = pixelCount;
        uint32_t mode = 0;
        uint32_t parity = 0;
        uint32_t inCount = 0;
        uint32_t batchSize = Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE;
        uint32_t chainCount = maxChainCount;
        bool doubleOnChain = true;
        uint32_t totalBatchesRun = 0;
        itt::ptb currentBatchIteration = 0;
        bool prevIgnoreMpa = baseIgnoreMpa;
        bool ranAnyBatch = false;
        bool iterCopiedUpToDate = false;
        auto lastPreviewCopy = std::chrono::high_resolution_clock::now();

        const bool autoExtendEnabled =
                s.fractal.perturb.autoExtendMaxIteration && !s.fractal.perturb.absoluteIterationMode;
        const uint16_t maxExtensions = std::clamp<uint16_t>(s.fractal.perturb.autoExtendMaxSteps, 1u, 30u);
        const double escapeThresholdPct =
                std::clamp<double>(s.fractal.perturb.autoExtendEscapePercent, 0.0001, 50.0);
        itt::ptb currentMaxIter = s.fractal.perturb.maxIteration;
        uint16_t extensionsDone = 0;
        bool autoExtendHold = autoExtendEnabled;
        bool needMaxIterUpload = false;
        uint64_t totalEscaped = 0;
        uint64_t roundEscapedLate = 0;
        uint64_t pausedAtMax = 0;

        for (uint32_t sub = 0; glitches > s.render.computeShader.allowedGlitchPixelCount; ++sub) {

            if (state.interruptRequested()) {
                break;
            }


            computeShaderManager->fence->waitAndReset();

            const auto actualTime = std::chrono::high_resolution_clock::now();
            // Skip per-batch full-screen iteration readbacks when preview is paused (fps <= 0) or within throttle interval.
            const float currentFps = settings.render.display.fps;
            bool copyIterNow = false;
            if (currentFps > 0.0f) {
                const double previewInterval = std::max(0.05, 1.0 / static_cast<double>(currentFps));
                const double sinceLast = std::chrono::duration<double>(actualTime - lastPreviewCopy).count();
                copyIterNow = (sub == 0) || (sinceLast >= previewInterval);
            }

            uint32_t subChainCount = chainCount;
            const uint32_t autoMpa = settings.render.computeShader.automaticAcceptMpaBatches;
            if (!prevIgnoreMpa && autoMpa != 0u) {
                const uint32_t untilSwitch = totalBatchesRun <= autoMpa ? (autoMpa - totalBatchesRun + 1u) : 1u;
                subChainCount = std::min(subChainCount, untilSwitch);
            }

            const ActiveQueueCtrl ctrlInit{
                    .mode = mode,
                    .parity = parity,
                    .inCount = inCount,
                    .outCount = 0u,
                    .reserved0 = 0u,
                    .workCursor = 0u,
                    .batchSize = batchSize,
                    .done = 0u,
                    .totalBatchItersLo = 0u,
                    .totalBatchItersHi = 0u,
                    .subbatchesRun = 0u,
                    .allowedGlitch = s.render.computeShader.allowedGlitchPixelCount,
                    .maxBatchSize = MAX_BATCH_SIZE,
                    .persistentGroups = PERSISTENT_GROUPS,
                    .doubleOnChain = doubleOnChain ? 1u : 0u,
                    .autoExtendHold = autoExtendHold ? 1u : 0u,
                    .escapedCount = 0u,
                    .escapedLateCount = 0u,
                    .interiorCount = 0u,
                    .hitMaxCount = 0u,
            };

            {
                const vkh::CommandBuffer &commandBuffer = *computeShaderManager->commandBuffer;
                const vkh::Fence &fence = *computeShaderManager->fence;
                const VkCommandBuffer cbh = commandBuffer.getCommandBufferHandle();

                const vkh::ScopedCommandBufferExecutor executor(*rootWindowContext, commandBuffer, fence,
                                                                VK_NULL_HANDLE, VK_NULL_HANDLE);

                if (needMaxIterUpload) {
                    target->cmdUpdateMaxIteration(cbh, currentMaxIter);
                    needMaxIterUpload = false;
                }

                vkCmdUpdateBuffer(cbh, activeCtrlCtx.buffer, 0, sizeof(ctrlInit), &ctrlInit);
                {
                    vkh::ScopedPipelineBarrierRecorder spr(cbh);
                    spr.cmdBufferMemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                               activeCtrlCtx.buffer, 0, activeCtrlCtx.bufferSize,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                }

                if (mode == 0u && target->isTileSaEnabled()) {
                    target->cmdDispatchTileSA(cbh, 0);
                }

                // Launch bounded persistent workers that dynamically refill per subgroup (Aila & Laine, HPG 2009; Tzeng et al., HPG 2010).
                const uint32_t workGroups = mode == 1u ? ((inCount + 255u) / 256u) : (tilesX * tilesY);
                const uint32_t dispatchGroups = std::min(PERSISTENT_GROUPS, workGroups);
                target->cmdDispatchCount(cbh, 0, dispatchGroups * 256u, {});

                // Chain subsequent sub-batches on the GPU via vkCmdDispatchIndirect to avoid per-batch CPU sync.
                for (uint32_t k = 1u; k < subChainCount; ++k) {
                    {
                        vkh::ScopedPipelineBarrierRecorder spr(cbh);
                        spr.cmdBufferMemoryBarrier(
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, iterResultCtx.buffer, 0,
                                iterResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        spr.cmdBufferMemoryBarrier(
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, batchResultCtx.buffer, 0,
                                batchResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        spr.cmdBufferMemoryBarrier(
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, activeCtrlCtx.buffer, 0,
                                activeCtrlCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        spr.cmdBufferMemoryBarrier(
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, activeQueueACtx.buffer, 0,
                                activeQueueACtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        spr.cmdBufferMemoryBarrier(
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, activeQueueBCtx.buffer, 0,
                                activeQueueBCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        spr.cmdBufferMemoryBarrier(
                                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_WRITE_BIT, indirectDispatchCtx.buffer, 0,
                                indirectDispatchCtx.bufferSize,
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }
                    renderer->computePrepareIndirect->cmdDispatchCount(cbh, 0, 1u, {});
                    {
                        vkh::ScopedPipelineBarrierRecorder spr(cbh);
                        spr.cmdBufferMemoryBarrier(
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                activeCtrlCtx.buffer, 0, activeCtrlCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                                                   indirectDispatchCtx.buffer, 0, indirectDispatchCtx.bufferSize,
                                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                   VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
                    }
                    target->cmdDispatchIndirect(cbh, 0, indirectDispatchCtx.buffer, 0, {});
                }

                {
                    vkh::ScopedPipelineBarrierRecorder spr(cbh);
                    spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                               VK_ACCESS_TRANSFER_READ_BIT, activeCtrlCtx.buffer, 0,
                                               activeCtrlCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT);
                    if (copyIterNow) {
                        spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                   VK_ACCESS_TRANSFER_READ_BIT, iterResultCtx.buffer, 0,
                                                   iterResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                    }
                }
                vkh::BufferImageContextUtils::cmdCopyBuffer(commandBuffer, activeCtrlCtx, dstCtrlBuffer);
                if (copyIterNow) {
                    vkh::BufferImageContextUtils::cmdCopyBuffer(commandBuffer, iterResultCtx, dstIterBuffer);
                }
            }

            computeShaderManager->fence->wait();
            ranAnyBatch = true;
            const auto afterWait = std::chrono::high_resolution_clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::duration<float>>(afterWait - actualTime);

            ActiveQueueCtrl ctrlOut{};
            memcpy(&ctrlOut, dstCtrlBuffer.mappedMemory, sizeof(ctrlOut));

            uint64_t gpuIters = (static_cast<uint64_t>(ctrlOut.totalBatchItersHi) << 32) |
                                static_cast<uint64_t>(ctrlOut.totalBatchItersLo);
            uint32_t gpuBatches = ctrlOut.subbatchesRun;
            if (ctrlOut.done == 0u) {
                gpuIters += ctrlOut.batchSize;
                gpuBatches += 1u;
            }
            currentBatchIteration += gpuIters;
            totalBatchesRun += gpuBatches;

            totalEscaped += ctrlOut.escapedCount;
            roundEscapedLate += ctrlOut.escapedLateCount;
            pausedAtMax += ctrlOut.hitMaxCount;

            const uint32_t outCount = ctrlOut.outCount;
            glitches = outCount;
            mode = 1u;
            parity = 1u - ctrlOut.parity;
            inCount = outCount;
            batchSize = ctrlOut.batchSize;

            const double time = rootWindowContext->getWindow()->getTime();
            setStatusMessage(Constants::Status::TIME_STATUS,
                             std::format("Time : {}", Utilities::formatTime(time - startTime)));
            setStatusMessage(Constants::Status::RENDER_STATUS,
                             std::format("Batching... ({:L}, {:L}, {:L}ms)", currentBatchIteration, glitches,
                                         static_cast<uint32_t>(elapsed.count() * 1000)));

            const float prefDur = settings.render.computeShader.preferredBatchDuration;
            if (elapsed.count() < prefDur * 0.5f) {
                batchSize =
                        std::min(batchSize <= MAX_BATCH_SIZE / 2u ? batchSize * 2u : MAX_BATCH_SIZE, MAX_BATCH_SIZE);
                chainCount = maxChainCount;
                doubleOnChain = true;
            } else if (elapsed.count() < prefDur) {
                batchSize =
                        std::min(batchSize <= MAX_BATCH_SIZE / 2u ? batchSize * 2u : MAX_BATCH_SIZE, MAX_BATCH_SIZE);
                chainCount = 1u;
                doubleOnChain = false;
            } else if (elapsed.count() > prefDur * 2.0f) {
                batchSize = std::max(Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE, batchSize / 2u);
                chainCount = 1u;
                doubleOnChain = false;
            } else {
                chainCount = 1u;
                doubleOnChain = false;
            }

            bool currIgnoreMpa = baseIgnoreMpa || (autoMpa != 0u && totalBatchesRun > autoMpa);
            if (prevIgnoreMpa != currIgnoreMpa) {
                batchSize = Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE;
                chainCount = 1u;
                doubleOnChain = false;
                target->setMPAIgnore(currIgnoreMpa);
                prevIgnoreMpa = currIgnoreMpa;
            }

            if (copyIterNow) {
                memcpy(renderer->visibleIterationBufferData->getData().data(), dstIterBuffer.mappedMemory,
                       dstIterBuffer.bufferSize);
                renderer->visibleIterationBufferData->markUpdate();
                updateFractalFrame = true;
                lastPreviewCopy = afterWait;
                iterCopiedUpToDate = true;
            } else {
                iterCopiedUpToDate = false;
            }

            // Extend max_iteration in-place when pixels are still actively escaping near the current cap.
            if (glitches <= s.render.computeShader.allowedGlitchPixelCount && autoExtendHold &&
                pausedAtMax > s.render.computeShader.allowedGlitchPixelCount && extensionsDone < maxExtensions &&
                currentMaxIter < (~itt::ptb(0))) {
                const double latePct =
                        static_cast<double>(roundEscapedLate) / static_cast<double>(std::max(1u, pixelCount)) * 100.0;
                const uint16_t blindCap = std::min<uint16_t>(
                        maxExtensions, s.fractal.perturb.interiorDetectRadiusPower > 0 ? 6u : 3u);
                const bool blindUnderIter = (totalEscaped * 100ull < static_cast<uint64_t>(pixelCount)) &&
                                            (pausedAtMax * 10ull > static_cast<uint64_t>(pixelCount)) &&
                                            (extensionsDone < blindCap);
                if (latePct >= escapeThresholdPct || blindUnderIter) {
                    constexpr itt::ptb MAX_U128 = ~itt::ptb(0);
                    const itt::ptb baseStep = currentMaxIter > 0 ? currentMaxIter : itt::ptb(300);
                    currentMaxIter = (baseStep > MAX_U128 / 2) ? MAX_U128 : (baseStep * 2);
                    ++extensionsDone;
                    autoExtendHold = (extensionsDone < maxExtensions) && (currentMaxIter < MAX_U128);
                    needMaxIterUpload = true;
                    renderData->fractalSettings.perturb.maxIteration = currentMaxIter;
                    renderer->descriptorStorage->iteration->setMaxIteration(currentMaxIter);
                    mode = 2u;
                    parity = 0u;
                    inCount = 0u;
                    glitches = pixelCount;
                    roundEscapedLate = 0;
                    pausedAtMax = 0;
                    batchSize = std::min(batchSize, Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE * 512u);
                    chainCount = 1u;
                    doubleOnChain = false;
                    iterCopiedUpToDate = false;
                    setStatusMessage(Constants::Status::RENDER_STATUS,
                                     std::format("Auto-Extending Max Iter : {}",
                                                 Utilities::formatCompact(currentMaxIter)));
                }
            }
        } // batching and checking scope

        // Finalize paused/interior pixels (mode 3) and perform final iteration readback when needed (even if interrupted at fps <= 0).
        const bool needFinalize = autoExtendEnabled && !state.interruptRequested();
        if (ranAnyBatch && (needFinalize || !iterCopiedUpToDate)) {
            computeShaderManager->fence->waitAndReset();
            {
                const vkh::CommandBuffer &commandBuffer = *computeShaderManager->commandBuffer;
                const vkh::Fence &fence = *computeShaderManager->fence;
                const VkCommandBuffer cbh = commandBuffer.getCommandBufferHandle();
                const vkh::ScopedCommandBufferExecutor executor(*rootWindowContext, commandBuffer, fence,
                                                                VK_NULL_HANDLE, VK_NULL_HANDLE);
                if (needFinalize) {
                    if (needMaxIterUpload) {
                        target->cmdUpdateMaxIteration(cbh, currentMaxIter);
                        needMaxIterUpload = false;
                    }
                    const ActiveQueueCtrl ctrlFinal{.mode = 3u};
                    vkCmdUpdateBuffer(cbh, activeCtrlCtx.buffer, 0, sizeof(ctrlFinal), &ctrlFinal);
                    {
                        vkh::ScopedPipelineBarrierRecorder spr(cbh);
                        spr.cmdBufferMemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                   activeCtrlCtx.buffer, 0, activeCtrlCtx.bufferSize,
                                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }
                    const uint32_t dispatchGroups = std::min(PERSISTENT_GROUPS, tilesX * tilesY);
                    target->cmdDispatchCount(cbh, 0, dispatchGroups * 256u, {});
                }
                {
                    vkh::ScopedPipelineBarrierRecorder spr(cbh);
                    spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                               VK_ACCESS_TRANSFER_READ_BIT, iterResultCtx.buffer, 0,
                                               iterResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT);
                }
                vkh::BufferImageContextUtils::cmdCopyBuffer(commandBuffer, iterResultCtx, dstIterBuffer);
            }
            computeShaderManager->fence->wait();
            memcpy(renderer->visibleIterationBufferData->getData().data(), dstIterBuffer.mappedMemory,
                   dstIterBuffer.bufferSize);
            renderer->visibleIterationBufferData->markUpdate();
            updateFractalFrame = true;
        }
    }


    template<typename P>
        requires std::is_base_of_v<Preset, P>
    void RFF2::applyPreset(P &preset) {
        if constexpr (std::is_base_of_v<Presets::CalculationPreset, P>) {
            if constexpr (std::is_base_of_v<Presets::CalculationPresets::ApproxPreset, P>) {
                settings.fractal.mpa = preset.genMPA();
                requests.requestRecompute();
            }
            if constexpr (std::is_base_of_v<Presets::CalculationPresets::CompressPreset, P>) {
                settings.fractal.reference.compression = preset.genRefComp();
                requests.requestRecompute();
            }
            if constexpr (std::is_base_of_v<Presets::CalculationPresets::ReferenceSyncPreset, P>) {
                settings.fractal.reference.sync = preset.genRefSync();
                requests.requestRecompute();
            }
        }
        if constexpr (std::is_base_of_v<Presets::RenderPreset, P>) {
            if constexpr (std::is_base_of_v<Presets::RenderPresets::DisplayPreset, P>) {
                settings.render.display = preset.genDisplay();
                requests.requestResize(rootWindowContext->getSwapchain().getSwapchainExtent());
                requests.requestRecompute();
            }
            if constexpr (std::is_base_of_v<Presets::RenderPresets::ComputeShaderPreset, P>) {
                settings.render.computeShader = preset.genComputeShader();
            }
        }
        if constexpr (std::is_base_of_v<Presets::ResolutionPreset, P>) {
            auto r = preset.genResolution();
            rootWindowContext->getWindow()->setResolution(r[0], r[1]);
        }
        if constexpr (std::is_base_of_v<Presets::ShaderPreset, P>) {
            if constexpr (std::is_base_of_v<Presets::ShaderPresets::PalettePreset, P>) {
                settings.shader.palette = preset.genPalette();
            }
            if constexpr (std::is_base_of_v<Presets::ShaderPresets::StripePreset, P>) {
                settings.shader.stripe = preset.genStripe();
            }
            if constexpr (std::is_base_of_v<Presets::ShaderPresets::SurfacePreset, P>) {
                settings.shader.surface = preset.genSurface();
            }
            if constexpr (std::is_base_of_v<Presets::ShaderPresets::ColorPreset, P>) {
                settings.shader.color = preset.genColor();
            }
            if constexpr (std::is_base_of_v<Presets::ShaderPresets::FogPreset, P>) {
                settings.shader.fog = preset.genFog();
            }
            if constexpr (std::is_base_of_v<Presets::ShaderPresets::BloomPreset, P>) {
                settings.shader.bloom = preset.genBloom();
            }
            requests.requestShader();
        }
    }
    inline auto RFF2::getFnFindingMBCenter(double startTime) {
        return [this, startTime](int64_t exp10, const uint32_t partition, const uint32_t partitionCount) {
            static double time = rootWindowContext->getWindow()->getTime();
            const double elapsed = rootWindowContext->getWindow()->getTime() - time;
            if (elapsed > Constants::Status::UI_REFRESH_INTERVAL) {
                time = rootWindowContext->getWindow()->getTime();
                setStatusMessage(Constants::Status::RENDER_STATUS,
                                 std::format("Locating : e{} [{}/{}]", exp10, partition, partitionCount));
                setStatusMessage(Constants::Status::TIME_STATUS,
                                 std::format("Time : {}", Utilities::formatTime(time - startTime)));
            }
        };
    }
    inline auto RFF2::getFnSeriesApprox(double startTime) {
        return [this, startTime](const float i) {
            static double time = rootWindowContext->getWindow()->getTime();
            const double elapsed = rootWindowContext->getWindow()->getTime() - time;
            if (elapsed > Constants::Status::UI_REFRESH_INTERVAL) {
                time = rootWindowContext->getWindow()->getTime();
                setStatusMessage(Constants::Status::RENDER_STATUS,
                                 std::format("Series-Approximation : {:.3f}%", i * 100));
                setStatusMessage(Constants::Status::TIME_STATUS,
                                 std::format("Time : {}", Utilities::formatTime(time - startTime)));
            }
        };
    }
    inline auto RFF2::getFnCreatingTable(double startTime) {
        return [this, startTime](const float i) {
            static double time = rootWindowContext->getWindow()->getTime();
            const double elapsed = rootWindowContext->getWindow()->getTime() - time;
            if (elapsed > Constants::Status::UI_REFRESH_INTERVAL) {
                time = rootWindowContext->getWindow()->getTime();
                setStatusMessage(Constants::Status::RENDER_STATUS, std::format("MP-Approximation : {:.3f}%", i * 100));

                setStatusMessage(Constants::Status::TIME_STATUS,
                                 std::format("Time : {}", Utilities::formatTime(time - startTime)));
            }
        };
    }
    inline auto RFF2::getFnRefCalc(double startTime) {
        return [this, startTime](const itt::ref p) {
            static double time = rootWindowContext->getWindow()->getTime();
            const double elapsed = rootWindowContext->getWindow()->getTime() - time;
            if (elapsed > Constants::Status::UI_REFRESH_INTERVAL) {
                time = rootWindowContext->getWindow()->getTime();
                setStatusMessage(Constants::Status::RENDER_STATUS,
                                 std::format("Period : {}", Utilities::formatCompact(p)));
                setStatusMessage(Constants::Status::TIME_STATUS,
                                 std::format("Time : {}", Utilities::formatTime(time - startTime)));
            }
        };
    }
} // namespace merutilm::rff2

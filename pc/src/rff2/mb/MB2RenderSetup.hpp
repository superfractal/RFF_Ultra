//
// Modified by Opus 5.5 on 2026-11-22, 2026-11-23
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-27, 2026-12-04
//

#pragma once

#include <memory>

#include "../calc/rff_math.hpp"
#include "../constants/FractalConstants.hpp"
#include "../data/ApproxTableBuffer.h"
#include "../parallel/ParallelRenderState.h"
#include "../settings/Settings.h"
#include "MB2RenderData.hpp"
#include "RFFResult.hpp"

// View and render-data setup shared by the GUI (RFF2) and the headless CLI so both produce the same result.
namespace merutilm::rff2::MB2RenderSetup {

    inline void matchSettingsBeforeCreatingRenderData(Settings &s) {
        if (s.render.computeShader.use) {
            s.fractal.reference.sync.referenceSynchronizationInterval = 1;
        }
    }

    inline dex getDivisor(const double logZoom) { return rff_math::exp10(logZoom); }

    // Iteration buffer length for one window side, as the GUI sizes its buffer from the swapchain extent.
    inline uint16_t iterationBufferLength(const uint32_t windowLength, const float clarityMultiplier) {
        return static_cast<uint16_t>(static_cast<float>(windowLength) * clarityMultiplier);
    }

    inline complex<dex> offsetConversion(const uint16_t bufferWidth, const uint16_t bufferHeight,
                                         const double logZoom, const float clarityMultiplier, const int px,
                                         const int py) {
        const double bufOffX = static_cast<double>(px) - static_cast<double>(bufferWidth) / 2.0;
        const double bufOffY = static_cast<double>(py) - static_cast<double>(bufferHeight) / 2.0;
        return complex{.re = dex(bufOffX), .im = dex(bufOffY)} / getDivisor(logZoom) / dex(clarityMultiplier);
    }

    inline dex calcDcMax(const uint16_t bufferWidth, const uint16_t bufferHeight, const double logZoom,
                         const float clarityMultiplier) {
        return offsetConversion(bufferWidth, bufferHeight, logZoom, clarityMultiplier, 0, 0).norm();
    }

    template<FnListeners::FnRefCalc FnRefCalc, FnListeners::FnSeriesApprox FnSeriesApprox,
             FnListeners::FnCreatingTable FnCreatingTable>
    RFFResult createAppropriateRenderData(ParallelRenderState &state, const bool computeShader,
                                          const double logZoomTest, const FractalSettings &frt,
                                          ApproxTableBuffer &buffer, const dex dcMax, const int64_t exp10,
                                          const size_t refInitialCapacity, FnRefCalc &&fnRefCalc,
                                          FnSeriesApprox &&fnSeriesApprox, FnCreatingTable &&fnCreatingTable,
                                          std::unique_ptr<MB2RenderDataBase> &result,
                                          const bool computeShaderFp64 = false) {
        if (computeShader) {
            if (computeShaderFp64) {
                if (logZoomTest > Constants::Fractal::MULTITHREAD_ZOOM_THRESHOLD ||
                    frt.general.bailout > Constants::Fractal::BAILOUT_DOUBLE_SAFE_MAX) {
                    return DexMB2RenderData::createRenderData(state, frt, computeShader, buffer, dcMax, exp10,
                                                              refInitialCapacity, std::forward<FnRefCalc>(fnRefCalc),
                                                              std::forward<FnSeriesApprox>(fnSeriesApprox),
                                                              std::forward<FnCreatingTable>(fnCreatingTable), result);
                }
                return DoubleMB2RenderData::createRenderData(state, frt, computeShader, buffer, dcMax, exp10,
                                                             refInitialCapacity, std::forward<FnRefCalc>(fnRefCalc),
                                                             std::forward<FnSeriesApprox>(fnSeriesApprox),
                                                             std::forward<FnCreatingTable>(fnCreatingTable), result);
            }
            if (logZoomTest > Constants::Fractal::COMPUTESHADER_ZOOM_THRESHOLD ||
                frt.general.bailout > Constants::Fractal::BAILOUT_FLOAT_SAFE_MAX) {
                return FexMB2RenderData::createRenderData(state, frt, computeShader, buffer, dcMax, exp10,
                                                          refInitialCapacity, std::forward<FnRefCalc>(fnRefCalc),
                                                          std::forward<FnSeriesApprox>(fnSeriesApprox),
                                                          std::forward<FnCreatingTable>(fnCreatingTable), result);
            }
            return FloatMB2RenderData::createRenderData(state, frt, computeShader, buffer, dcMax, exp10,
                                                        refInitialCapacity, std::forward<FnRefCalc>(fnRefCalc),
                                                        std::forward<FnSeriesApprox>(fnSeriesApprox),
                                                        std::forward<FnCreatingTable>(fnCreatingTable), result);
        }
        if (logZoomTest > Constants::Fractal::MULTITHREAD_ZOOM_THRESHOLD ||
            frt.general.bailout > Constants::Fractal::BAILOUT_DOUBLE_SAFE_MAX) {
            return DexMB2RenderData::createRenderData(state, frt, computeShader, buffer, dcMax, exp10,
                                                      refInitialCapacity, std::forward<FnRefCalc>(fnRefCalc),
                                                      std::forward<FnSeriesApprox>(fnSeriesApprox),
                                                      std::forward<FnCreatingTable>(fnCreatingTable), result);
        }
        return DoubleMB2RenderData::createRenderData(state, frt, computeShader, buffer, dcMax, exp10,
                                                     refInitialCapacity, std::forward<FnRefCalc>(fnRefCalc),
                                                     std::forward<FnSeriesApprox>(fnSeriesApprox),
                                                     std::forward<FnCreatingTable>(fnCreatingTable), result);
    }

    template<Number Num>
    bool tryRestoreRenderData(ParallelRenderState &state, const FractalSettings &frt, const bool computeShaderUsed,
                              ApproxTableBuffer &buffer, std::unique_ptr<MB2ReferenceBase> &reference,
                              FnListeners::FnSeriesApproxW &&fnSeriesApprox,
                              FnListeners::FnCreatingTableW &&fnCreatingTable,
                              std::unique_ptr<MB2RenderDataBase> &result, RFFResult &r) {
        const auto typed = dynamic_cast<MB2Reference<Num> *>(reference.get());
        if (!typed)
            return false;
        reference.release();
        r = MB2RenderData<Num>::createRenderDataFromReference(
                state, frt, computeShaderUsed, buffer, std::unique_ptr<MB2Reference<Num>>(typed),
                std::move(fnSeriesApprox), std::move(fnCreatingTable), result);
        return true;
    }

    // Builds render data from a loaded reference; returns false when the reference number type is unknown.
    inline bool restoreRenderData(ParallelRenderState &state, const FractalSettings &frt,
                                  const bool computeShaderUsed, ApproxTableBuffer &buffer,
                                  std::unique_ptr<MB2ReferenceBase> &reference,
                                  const FnListeners::FnSeriesApproxW &fnSeriesApprox,
                                  const FnListeners::FnCreatingTableW &fnCreatingTable,
                                  std::unique_ptr<MB2RenderDataBase> &result, RFFResult &r) {
        using SA = FnListeners::FnSeriesApproxW;
        using CT = FnListeners::FnCreatingTableW;
        return tryRestoreRenderData<float>(state, frt, computeShaderUsed, buffer, reference, SA(fnSeriesApprox),
                                           CT(fnCreatingTable), result, r) ||
               tryRestoreRenderData<double>(state, frt, computeShaderUsed, buffer, reference, SA(fnSeriesApprox),
                                            CT(fnCreatingTable), result, r) ||
               tryRestoreRenderData<fex>(state, frt, computeShaderUsed, buffer, reference, SA(fnSeriesApprox),
                                         CT(fnCreatingTable), result, r) ||
               tryRestoreRenderData<dex>(state, frt, computeShaderUsed, buffer, reference, SA(fnSeriesApprox),
                                         CT(fnCreatingTable), result, r);
    }

    // Computes one chunk of pixels on the CPU and stores each result through the chunk's value pointers.
    inline void iterateChunkCPU(const MB2RenderDataBase &renderData, SIMDChunk<itt::IterDD> &chunk,
                                const uint16_t bufferWidth, const uint16_t bufferHeight, const double logZoom,
                                const float clarityMultiplier, const bool simd) {
        std::array<complex<dex>, RFF_SIMD_CHUNK_SIZE> dcs;
        for (uint32_t i = 0; i < chunk.validLen; ++i) {
            const uint32_t x = chunk.data[i].x;
            const uint32_t y = chunk.data[i].y;
            dcs[i] = offsetConversion(bufferWidth, bufferHeight, logZoom, clarityMultiplier, x, y);
        }
        if (simd) {
            renderData.getPerturbator()->iterateBatch(chunk, dcs);
        } else {
            for (uint32_t i = 0; i < chunk.validLen; ++i) {
                *chunk.data[i].value = renderData.getPerturbator()->iterate(dcs[i]);
            }
        }
    }
} // namespace merutilm::rff2::MB2RenderSetup

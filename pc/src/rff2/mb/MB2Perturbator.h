//
// Created by Merutilm on 2025-05-18.
// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-27, 2026-11-28, 2026-12-02, 2026-12-04
// Modified by GPT-6 on 2026-12-23
//

#pragma once

#include "../mrthy/MPATable.hpp"
#include "../parallel/ParallelRenderState.h"
#include "../settings/FrtDecimalizeIterationMethodUtil.h"
#include "../settings/FrtGeneralSettings.hpp"
#include "../settings/FrtMPASettings.h"
#include "../settings/FrtPerturbSettings.hpp"
#include "../settings/FrtSASettings.hpp"
#include "Perturbator.h"
#include "SeriesApproximationData.hpp"

#include "../parallel/SIMDChunk.hpp"
#include "../parallel/SIMDChunkData.hpp"

namespace merutilm::rff2 {


    struct MB2PerturbatorBase : Perturbator {

        ParallelRenderState &state;
        dex dcMax;
        complex<dex> off = complex<dex>::ZERO;
        bool zoomedOutMpaGuard = false;
        bool bypassMpa = false;
        bool boundedTipRow = false;

    protected:
        const FrtGeneralSettings &generalSettings;
        const FrtSASettings &saSettings;
        const FrtMPASettings &mpaSettings;
        const FrtPerturbSettings &ptbSettings;
        const SeriesApproximationData &seriesApproximationData;

    public:
        MB2PerturbatorBase(ParallelRenderState &state, const dex dcMax, const FrtGeneralSettings &generalSettings,
                           const FrtSASettings &saSettings, const FrtMPASettings &mpaSettings,
                           const FrtPerturbSettings &ptbSettings,
                           const SeriesApproximationData &seriesApproximationData) :
            state(state), dcMax(dcMax), generalSettings(generalSettings), saSettings(saSettings),
            mpaSettings(mpaSettings), ptbSettings(ptbSettings), seriesApproximationData(seriesApproximationData) {}

        ~MB2PerturbatorBase() override = default;

        void updateTipRow(const fixed_point_complex &viewCenter, const dex viewRadius) {
            // For a view centered exactly at -2 with radius <= 2, its right half on the real axis lies in [-2, 0].
            boundedTipRow = ptbSettings.interiorDetectRadiusPower > 0 && !ptbSettings.absoluteIterationMode &&
                            generalSettings.bailout >= 2.0 && viewRadius <= dex(2.0) &&
                            viewCenter.imag.size == 0 && viewCenter.real.compare(-2) == 0;
        }

        [[nodiscard]] virtual itt::IterDD iterate(const complex<dex> &dc) const noexcept = 0;

        virtual void iterateBatch(SIMDChunk<itt::IterDD> &chunk,
                                  std::array<complex<dex>, RFF_SIMD_CHUNK_SIZE> &dcs) const noexcept = 0;
    };

    template<Number Num>
    struct MB2Perturbator final : MB2PerturbatorBase {

        static constexpr uint32_t PERIODIC_POINT_HISTORY_LENGTH = 8;
        const MB2Reference<Num> &reference;
        const MPATable<Num> &table;

        explicit MB2Perturbator(ParallelRenderState &state, const dex dcMax, const FrtGeneralSettings &generalSettings,
                                const FrtSASettings &saSettings, const FrtMPASettings &mpaSettings,
                                const FrtPerturbSettings &ptbSettings,
                                const SeriesApproximationData &seriesApproximationData,
                                const MB2Reference<Num> &reference, const MPATable<Num> &table) :
            MB2PerturbatorBase(state, dcMax, generalSettings, saSettings, mpaSettings, ptbSettings,
                               seriesApproximationData),
            reference(reference), table(table) {
            updateTipRow(reference.refSettings.center, dcMax);
        }

        ~MB2Perturbator() override = default;


        [[nodiscard]] bool checkInteriorBasic(const complex<Num> &c) const {
            if (rff_math::is_zero(c.im) && c.re < Num(0.25) && c.re >= Num(-2))
                return true;

            const auto cr = static_cast<double>(c.re);
            const auto ci = static_cast<double>(c.im);
            const double ci2 = ci * ci;

            // Cancellation-free main cardioid check: q*(a*(a+1) + y^2) < 0.25*y^2 near (-0.75, 0).
            const double crm025 = cr - 0.25;
            const double crp075 = cr + 0.75;
            const double q = crm025 * crm025 + ci2;
            if (q * (crm025 * crp075 + ci2) < 0.25 * ci2)
                return true;

            // Cancellation-free period-2 bulb check: (x+0.75)*(x+1.25) + y^2 < 0.
            if (crp075 * (cr + 1.25) + ci2 < 0.0)
                return true;

            return false;
        }

        static Num calcInteriorLinearRadius(const dex &dcMaxDex, const uint16_t interiorDetectRadiusPower) {
            if (interiorDetectRadiusPower == 0) {
                return Num(0);
            }
            // Match GPU sqrtDex(dcMax * 10^-power) so deep zooms never underflow rad^2.
            const dex prod = dcMaxDex * rff_math::exp10(-static_cast<double>(interiorDetectRadiusPower));
            dex lin = dex::sqrt(prod);
            lin.normalize();
            return static_cast<Num>(lin);
        }

        bool checkInteriorAndApply(const complex<Num> &dz, const Num interiorRadius,
                                   std::array<complex<Num>, PERIODIC_POINT_HISTORY_LENGTH> &pdz,
                                   uint32_t &pdzCount) const {
            if (rff_math::is_zero(interiorRadius))
                return false;

            const uint32_t filled = std::min(pdzCount, PERIODIC_POINT_HISTORY_LENGTH);
            for (uint32_t k = 0; k < filled; ++k) {
                const Num rad = (pdz[k] - dz).max();
                if (rad < interiorRadius) {
                    return true;
                }
            }

            pdz[pdzCount & (PERIODIC_POINT_HISTORY_LENGTH - 1u)] = dz;
            pdzCount = pdzCount < PERIODIC_POINT_HISTORY_LENGTH
                               ? (pdzCount + 1u)
                               : (PERIODIC_POINT_HISTORY_LENGTH | ((pdzCount + 1u) & (PERIODIC_POINT_HISTORY_LENGTH - 1u)));

            return false;
        }
        using Dist2 = std::conditional_t<rff_math::is_exponent<Num>, Num, double>;

        static Dist2 calcDistance2(const complex<Num> &z) {
            if constexpr (rff_math::is_exponent<Num>) {
                complex<Num> zn = z;
                zn.re.normalize();
                zn.im.normalize();
                Num d2 = zn.norm_sqr();
                d2.normalize();
                return d2;
            } else {
                return static_cast<complex<double>>(z).norm_sqr();
            }
        }

        void applyMPApproximation(ReferenceView<Num> &referenceView, MPAView<Num> &mpaView, complex<Num> &dz,
                                  const complex<Num> &dc, itt::ptb &iteration, itt::ref &refIteration,
                                  Dist2 &currDistance2) const {
            if (const PA<Num> *paPtr = mpaView.lookup(referenceView, refIteration, dz, zoomedOutMpaGuard ? &dc : nullptr);
                paPtr != nullptr) {
                const PA<Num> &pa = *paPtr;

                dz = pa.apply(dz, dc).try_normalized_value();
                iteration += pa.skip;
                refIteration += pa.skip;
                // Refresh currDistance2 to the post-jump state so smooth coloring never uses stale pre-jump distance.
                currDistance2 = calcDistance2(referenceView.get() + dz);
            }
        }

        void applySeriesApproximation(ReferenceView<Num> &referenceView, complex<Num> &dz, const complex<Num> &dc,
                                      itt::ptb &iteration, itt::ref &refIteration, Dist2 &currDistance2) const {
            const complex dcSa = {dex{dc.re}, dex{dc.im}};
            complex dcSaM = dcSa;
            complex dzSa = complex<dex>::ZERO;

            for (const auto term: seriesApproximationData.terms) {
                dzSa = (dzSa + term * dcSaM).try_normalized_value();
                dcSaM = (dcSaM * dcSa).try_normalized_value();
            }

            iteration = seriesApproximationData.skippedIterations;
            refIteration = seriesApproximationData.skippedIterations;
            // Sync ReferenceView to the SA skip index so subsequent perturbation steps read matching Z_n.
            referenceView.setIndex(refIteration);
            dz = {Num(dzSa.re), Num(dzSa.im)};
            currDistance2 = calcDistance2(referenceView.get() + dz);
        }

        static void updateDistance(const complex<Num> &z, Dist2 &prevDistance2, Dist2 &currDistance2) {
            prevDistance2 = currDistance2;
            currDistance2 = calcDistance2(z);
        }

        static bool tryRebase(ReferenceView<Num> &view, const complex<Num> &z, complex<Num> &dz, itt::ref &refIteration,
                              const itt::ref maxRefIteration) {
            if (refIteration == maxRefIteration || z.max() < dz.max()) {
                view.reset();
                refIteration = 0;
                dz = z;
                return true;
            }
            return false;
        }

        void perturbationStep(ReferenceView<Num> &view, complex<Num> &dz, const complex<Num> &dc,
                              itt::ptb &iteration, itt::ref &refIteration) const {
#ifndef NDEBUG
            assert(view.currentOriginalIndex() == refIteration);
            auto compRef = SRPCUtils::compress(reference.getCompressor(), refIteration);
            assert(compRef == view.currentRefIndex());
#endif
            dz = (view.get() * 2 + dz) * dz + dc;
            view.next();

            ++iteration;
            ++refIteration;
        }

        void calcInitialIteration(ReferenceView<Num> &referenceView, complex<Num> &dz, const complex<dex> &dcPix,
                                  const complex<Num> &dc, itt::ptb &iteration, itt::ref &refIteration,
                                  const itt::ptb maxIteration, Dist2 &currDistance2) const {
            if (saSettings.use) {
                applySeriesApproximation(referenceView, dz, dc, iteration, refIteration, currDistance2);
            } else {
                dz = complex<Num>::ZERO;
                iteration = 0;
                refIteration = 0;
                currDistance2 = Dist2(0);
                if (!bypassMpa && mpaSettings.useAt && !ptbSettings.absoluteIterationMode && table.atInfo.enabled) {
                    table.atInfo.initializePixel(dcPix, dc, maxIteration, dz, iteration);
                    currDistance2 = calcDistance2(dz);
                }
            }
        }
        [[nodiscard]] itt::IterDD iterate(const complex<dex> &dc) const noexcept override {
            if (state.interruptRequested())
                return itt::IterDD{};

            // Test the view-relative offset before adding the reference offset or narrowing the exponent.
            if (boundedTipRow && dc.im.is_zero() && dc.re.mantissa >= 0.0)
                return itt::IterDD::fromU128(ptbSettings.maxIteration);

            // field reference
            const auto dc0 = static_cast<complex<Num>>(dc + off);
            const bool isAbs = ptbSettings.absoluteIterationMode;
            const itt::ptb maxIteration = ptbSettings.maxIteration;
            const itt::ref maxRefIteration = reference.longestPeriod();
            const Num interiorRadius = calcInteriorLinearRadius(dcMax, ptbSettings.interiorDetectRadiusPower);
            const double effectiveBailout = [&]() {
                if constexpr (std::is_same_v<Num, float>) {
                    return std::min(generalSettings.bailout, Constants::Fractal::BAILOUT_FLOAT_SAFE_MAX);
                } else if constexpr (std::is_same_v<Num, double>) {
                    return std::min(generalSettings.bailout, Constants::Fractal::BAILOUT_DOUBLE_SAFE_MAX);
                } else {
                    return generalSettings.bailout;
                }
            }();
            const Dist2 bailout2 = [&]() {
                if constexpr (rff_math::is_exponent<Num>) {
                    dex bDex(effectiveBailout);
                    bDex.normalize();
                    dex b2Dex = bDex * bDex;
                    b2Dex.normalize();
                    return static_cast<Num>(b2Dex);
                } else {
                    return effectiveBailout * effectiveBailout;
                }
            }();
            const double basicInteriorMaxZoom = (std::is_same_v<Num, float> || std::is_same_v<Num, fex>) ? 6.0 : 14.0;

            // basic interior detection (gated identically to GPU to avoid deep-zoom double rounding)
            ReferenceView<Num> referenceView = reference.makeReferenceView();
            std::optional<MPAView<Num>> mpaView = std::nullopt;
            if (!bypassMpa && table.data.buffer) mpaView.emplace(table.makeMPAView());
            if (ptbSettings.interiorDetectRadiusPower > 0 && generalSettings.logZoom < basicInteriorMaxZoom) {
                referenceView.next();
                if (checkInteriorBasic(referenceView.get() + dc0)) {
                    return isAbs ? itt::IterDD::fromDouble(1.0) : itt::IterDD::fromU128(maxIteration);
                }
                referenceView.reset();
            }

            // generate initial iteration and dz
            complex<Num> dz;
            itt::ptb iteration;
            itt::ref refIteration;
            Dist2 currDistance2 = Dist2(0);
            calcInitialIteration(referenceView, dz, dc, dc0, iteration, refIteration, maxIteration, currDistance2);
            if (refIteration > 0) {
                const complex<Num> zInit = referenceView.get() + dz;
                if (tryRebase(referenceView, zInit, dz, refIteration, maxRefIteration)) {
                    dz = dz.try_normalized_value();
                }
            }

            // init local variables
            std::array<complex<Num>, PERIODIC_POINT_HISTORY_LENGTH> pdz = {};
            uint32_t pdzCount = 0;
            Dist2 prevDistance2 = Dist2(0);

            // predefined variables (uninitialized)
            itt::ptb absIteration;

            // Match GPU loop order: MPA jump -> guarded perturbation step -> rebase/interior -> bailout check.
            for (absIteration = 0; currDistance2 <= bailout2 && iteration < maxIteration; ++absIteration) {

                if (mpaView) {
                    applyMPApproximation(referenceView, *mpaView, dz, dc0, iteration, refIteration, currDistance2);
                    if (iteration >= maxIteration) {
                        break;
                    }
                }

                if (refIteration != maxRefIteration) {
                    perturbationStep(referenceView, dz, dc0, iteration, refIteration);
                }

                const complex<Num> z = referenceView.get() + dz;
                updateDistance(z, prevDistance2, currDistance2);
                const bool rebased = tryRebase(referenceView, z, dz, refIteration, maxRefIteration);

                dz = dz.try_normalized_value();

                if (rebased && currDistance2 <= bailout2 &&
                    checkInteriorAndApply(dz, interiorRadius, pdz, pdzCount)) {
                    return itt::IterDD::fromU128(isAbs ? absIteration : maxIteration);
                }

                if (!(currDistance2 <= bailout2) || iteration >= maxIteration) {
                    break;
                }

                if ((absIteration - 1) % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0 &&
                    state.interruptRequested())
                    return itt::IterDD{};
            }

            // refine the result
            if (isAbs)
                return itt::IterDD::fromU128(absIteration);

            if (iteration >= maxIteration)
                return itt::IterDD::fromU128(maxIteration);

            double inc = 0.0;
            if (ptbSettings.smoothIteration) {
                if (effectiveBailout >= Constants::Fractal::BAILOUT_THRESHOLD_ITERATION_SMOOTHING_METHOD) {
                    double lnCurr = 0.0;
                    if constexpr (rff_math::is_exponent<Num>) {
                        if (!currDistance2.is_zero()) {
                            lnCurr = 0.5 * rff_math::log(currDistance2);
                        }
                    } else if (currDistance2 > 0.0) {
                        lnCurr = 0.5 * std::log(currDistance2);
                    }
                    inc = FrtDecimalizeIterationMethodUtil::getExteriorSmoothOffsetFromLogNorm(lnCurr);
                } else {
                    const double prevDistance = std::sqrt(static_cast<double>(prevDistance2));
                    const double currDistance = std::sqrt(static_cast<double>(currDistance2));
                    inc = FrtDecimalizeIterationMethodUtil::getExteriorDoubleValueIterationRatio(
                            prevDistance, currDistance, effectiveBailout);
                }
            }

            return itt::IterDD::fromU128Frac(iteration, inc);
        }

        void checkInteriorAndApplyBatch(
                const SIMDChunk<itt::IterDD> &chunk, std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> &dz,
                const float interiorDetectRadius, const bool isAbs, const itt::ptb maxIteration,
                std::array<uint8_t, RFF_SIMD_CHUNK_SIZE> &finished, const Num &dcMax0,
                const std::array<itt::ptb, RFF_SIMD_CHUNK_SIZE> &absIteration,
                std::array<std::array<complex<Num>, PERIODIC_POINT_HISTORY_LENGTH>, RFF_SIMD_CHUNK_SIZE> &pdz,
                std::array<uint8_t, RFF_SIMD_CHUNK_SIZE> &pdzIndex, uint32_t i) const noexcept {
            if (finished[i])
                return;

            if (interiorDetectRadius != 0) {
                for (const complex<Num> &pdz0: pdz[i]) {
                    if ((pdz0 - dz[i]).norm_sqr() < dcMax0 * interiorDetectRadius) {
                        *chunk.data[i].value = itt::IterDD::fromU128(isAbs ? absIteration[i] : maxIteration);
                        finished[i] = true;
                    }
                }

                pdz[i][pdzIndex[i]++] = dz[i];
                if (pdzIndex[i] == pdz[i].size())
                    pdzIndex[i] = 0;
            }
        }

        void iterateBatch(SIMDChunk<itt::IterDD> &chunk,
                          std::array<complex<dex>, RFF_SIMD_CHUNK_SIZE> &dcs) const noexcept override {
            if (state.interruptRequested())
                return;
            // TODO Change to AVX512 instructions
            // std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> dcs0;
            // for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //     dcs0[i] = static_cast<complex<Num>>(dcs[i] + off);
            // }
            //
            // std::array<itt::ptb, RFF_SIMD_CHUNK_SIZE> iteration;
            // std::array<itt::ref, RFF_SIMD_CHUNK_SIZE> refIteration;
            // std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> dz;
            // SRPCCursor<itt::ref, complex<Num>> cursor = reference.makeReferenceView();
            //
            // if (saSettings.use) {
            //     std::array<complex<dex>, RFF_SIMD_CHUNK_SIZE> dcSa;
            //     std::array<complex<dex>, RFF_SIMD_CHUNK_SIZE> dcSaM;
            //     std::array<complex<dex>, RFF_SIMD_CHUNK_SIZE> dzSa;
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         dcSa[i] = {.re = dex{dcs0[i].re}, .im = dex{dcs0[i].im}};
            //         dcSaM[i] = dcSa[i];
            //         dzSa[i] = complex<dex>::ZERO;
            //     }
            //
            //     for (const auto term: seriesApproximationData.terms) {
            //         for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //             dzSa[i] = (dzSa[i] + term * dcSaM[i]).try_normalized_value();
            //             dcSaM[i] = (dcSaM[i] * dcSa[i]).try_normalized_value();
            //         }
            //     }
            //
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         iteration[i] = seriesApproximationData.skippedIterations;
            //         refIteration[i] = seriesApproximationData.skippedIterations;
            //         dz[i] = {Num(dzSa[i].re), Num(dzSa[i].im)};
            //     }
            // } else {
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         iteration[i] = 0;
            //         refIteration[i] = 0;
            //         dz[i] = complex<Num>::ZERO;
            //     }
            // }
            // const itt::ref maxRefIteration = reference.longestPeriod();
            // const float interiorDetectRadius =
            //         ptbSettings.interiorDetectRadiusPower == 0 ? 0 : pow(10, -ptbSettings.interiorDetectRadiusPower);
            // const bool isAbs = ptbSettings.absoluteIterationMode;
            // const itt::ptb maxIteration = ptbSettings.maxIteration;
            // const double bailout2 = generalSettings.bailout * generalSettings.bailout;
            //
            // auto dcMax0 = Num(dcMax);
            //
            // std::array<uint8_t, RFF_SIMD_CHUNK_SIZE> finished;
            // std::array<itt::ptb, RFF_SIMD_CHUNK_SIZE> absIteration;
            // std::array<double, RFF_SIMD_CHUNK_SIZE> currDistance2;
            // std::array<double, RFF_SIMD_CHUNK_SIZE> prevDistance2;
            // std::array<std::array<complex<Num>, PERIODIC_POINT_HISTORY_LENGTH>, RFF_SIMD_CHUNK_SIZE> pdz;
            // std::array<uint8_t, RFF_SIMD_CHUNK_SIZE> pdzIndex;
            // std::array<PA<Num>, RFF_SIMD_CHUNK_SIZE> pas;
            // std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> oldZ2;
            // std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> oldPtbZ;
            // std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> z;
            // std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> c;
            // std::array<double, RFF_SIMD_CHUNK_SIZE> resultCurrDistance2;
            // std::array<double, RFF_SIMD_CHUNK_SIZE> resultPrevDistance2;
            //
            // for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //     finished[i] = 0;
            //     absIteration[i] = 0;
            //     currDistance2[i] = 0;
            //     prevDistance2[i] = 0;
            //     pdz[i] = {};
            //     pdzIndex[i] = 0;
            //     pas[i] = PA<Num>::IDENTITY;
            //     oldZ2[i] = complex<Num>::ZERO;
            //     oldPtbZ[i] = complex<Num>::ZERO;
            //     z[i] = complex<Num>::ZERO;
            //     c[i] = cursor.get(1) + dcs0[i];
            //     resultCurrDistance2[i] = 0;
            //     resultPrevDistance2[i] = 0;
            // }
            //
            // for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //     if (checkInteriorBasic(c[i])) {
            //         *chunk.data[i].value = isAbs ? 1 : static_cast<double>(maxIteration);
            //         finished[i] = true;
            //     }
            // }
            //
            //
            // while (std::ranges::any_of(finished, [](const uint8_t a) { return !a; })) {
            //
            //     table.lookupBatch(pas, refIteration, dz, finished);
            //
            //
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         const PA<Num> &pa = pas[i];
            //         dz[i] = pa.apply(dz[i], dcs0[i]);
            //         iteration[i] += pa.skip;
            //         refIteration[i] += pa.skip;
            //         ++absIteration[i];
            //     }
            //
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         if (iteration[i] >= maxIteration) {
            //             *chunk.data[i].value = isAbs ? absIteration[i] : maxIteration;
            //             finished[i] = true;
            //         }
            //     }
            //
            //
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         assert(refIteration[i] != maxRefIteration);
            //         oldZ2[i] = cursor.get(refIteration[i]) * 2;
            //         oldPtbZ[i] = oldZ2[i] + dz[i];
            //         dz[i] = (oldPtbZ[i] * dz[i] + dcs0[i]) * (1 - finished[i]);
            //
            //         ++refIteration[i];
            //         ++iteration[i];
            //         ++absIteration[i];
            //
            //         z[i] = cursor.get(refIteration[i]) + dz[i];
            //         prevDistance2[i] = currDistance2[i];
            //         currDistance2[i] = static_cast<complex<double>>(z[i]).norm_sqr();
            //     }
            //
            //
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         if (refIteration[i] == maxRefIteration || z[i].max() < dz[i].max()) {
            //             refIteration[i] = 0;
            //             dz[i] = z[i];
            //             checkInteriorAndApplyBatch(chunk, dz, interiorDetectRadius, isAbs, maxIteration, finished,
            //                                        dcMax0, absIteration, pdz, pdzIndex, i);
            //         }
            //         dz[i] = dz[i].try_normalized_value();
            //     }
            //
            //
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         if (finished[i])
            //             continue;
            //         if (iteration[i] >= maxIteration) {
            //             *chunk.data[i].value = isAbs ? absIteration[i] : static_cast<double>(maxIteration);
            //             finished[i] = true;
            //         } else if (currDistance2[i] > bailout2) {
            //             *chunk.data[i].value = isAbs ? absIteration[i] : static_cast<double>(iteration[i]);
            //             resultCurrDistance2[i] = currDistance2[i];
            //             resultPrevDistance2[i] = prevDistance2[i];
            //             finished[i] = true;
            //         }
            //     }
            //
            //     for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //         if (absIteration[i] % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0 &&
            //             state.interruptRequested())
            //             return;
            //     }
            // }
            //
            // std::array<double, RFF_SIMD_CHUNK_SIZE> prevDistance;
            // std::array<double, RFF_SIMD_CHUNK_SIZE> currDistance;
            //
            // for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
            //     prevDistance[i] = std::sqrt(resultPrevDistance2[i]);
            //     currDistance[i] = std::sqrt(resultCurrDistance2[i]);
            //
            //
            //     *chunk.data[i].value += FrtDecimalizeIterationMethodUtil::getExteriorDoubleValueIterationRatio(
            //             prevDistance[i], currDistance[i], ptbSettings.decimalizeIterationMethod,
            //             generalSettings.bailout);
            //
            //     finished[i] = true;
            // }
        }
    };
} // namespace merutilm::rff2

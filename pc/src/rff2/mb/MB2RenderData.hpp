//
// Created by Merutilm on 2026-05-13.
// Modified by Opus 5.5 on 2026-11-22
// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-27, 2026-11-28, 2026-12-02, 2026-12-04
// Modified by GPT-6 on 2026-12-23
//

#pragma once
#include <algorithm>
#include <cmath>
#include <utility>
#include "../app/FnListeners.hpp"
#include "../calc/dd_dex.hpp"
#include "../settings/FractalSettings.h"
#include "MB2Perturbator.h"
#include "MB2Reference.h"
#include "RFFResult.hpp"
#include "SeriesApproximationData.hpp"
namespace merutilm::rff2 {

    struct MB2RenderDataBase {

        ParallelRenderState &state;
        FractalSettings fractalSettings;
        bool computeShaderUsed;
        ApproxTableBuffer &buffer;
        itt::ptb effectivePeriod = 0;
        itt::ptb baseMaxIteration = 0;
        bool zoomedOutBeyondRef = false;
        bool usedFpgFrontierPeriod = false;

        explicit MB2RenderDataBase(ParallelRenderState &state, FractalSettings frt, bool computeShaderUsed,
                                   ApproxTableBuffer &buffer) :
            state(state), fractalSettings(std::move(frt)), computeShaderUsed(computeShaderUsed), buffer(buffer) {}

        virtual ~MB2RenderDataBase() = default;

        [[nodiscard]] virtual MB2ReferenceBase *getReference() const = 0;
        [[nodiscard]] virtual MB2PerturbatorBase *getPerturbator() const = 0;

        virtual RFFResult regenerateApprox(FnListeners::FnSeriesApproxW &&fnSeriesApprox,
                                           FnListeners::FnCreatingTableW &&fnCreatingTable) = 0;

        virtual RFFResult translate(double logZoom, dex dcMax, const FrtPerturbSettings &ptbSettings,
                               const fixed_point_complex &newCenter, FnListeners::FnSeriesApproxW &&fnSeriesApprox) = 0;

        virtual void applyAutoMaxIterationForPeriod(itt::ptb targetPeriod) = 0;
    };

    template<Number Num>
    struct MB2RenderData final : MB2RenderDataBase {


        std::unique_ptr<MB2Reference<Num>> reference;
        std::unique_ptr<MPATable<Num>> table;
        std::unique_ptr<SeriesApproximationData> seriesApproxData;
        std::unique_ptr<MB2Perturbator<Num>> perturbator;

        using MB2RenderDataBase::MB2RenderDataBase;

        template<FnListeners::FnRefCalc FnRefCalc, FnListeners::FnSeriesApprox FnSeriesApprox,
             FnListeners::FnCreatingTable FnCreatingTable>
        static RFFResult createRenderData(ParallelRenderState &state, const FractalSettings &frt, bool computeShaderUsed,
                               ApproxTableBuffer &buffer, dex dcMax, int64_t exp10, uint64_t refInitialCapacity,
                               FnRefCalc &&fnRefCalc, FnSeriesApprox &&fnSeriesApprox,
                               FnCreatingTable &&fnCreatingTable, std::unique_ptr<MB2RenderDataBase> &result);

        // Uses a loaded reference as-is and only regenerates the approximations.
        static RFFResult createRenderDataFromReference(ParallelRenderState &state, const FractalSettings &frt,
                                                       bool computeShaderUsed, ApproxTableBuffer &buffer,
                                                       std::unique_ptr<MB2Reference<Num>> &&reference,
                                                       FnListeners::FnSeriesApproxW &&fnSeriesApprox,
                                                       FnListeners::FnCreatingTableW &&fnCreatingTable,
                                                       std::unique_ptr<MB2RenderDataBase> &result);

        RFFResult regenerateApprox(FnListeners::FnSeriesApproxW &&fnSeriesApprox,
                                   FnListeners::FnCreatingTableW &&fnCreatingTable) override;

        [[nodiscard]] MB2ReferenceBase *getReference() const override { return reference.get(); }

        [[nodiscard]] MB2Perturbator<Num> *getPerturbator() const override { return perturbator.get(); }

        [[nodiscard]] RFFResult translate(double logZoom, dex dcMax, const FrtPerturbSettings &ptbSettings,
                       const fixed_point_complex &newCenter, FnListeners::FnSeriesApproxW &&fnSeriesApprox) override;

        template<FnListeners::FnSeriesApprox FnSeriesApprox>
        RFFResult generateSeriesApproxTerms(dex dcMax, FnSeriesApprox &&fnSeriesApprox);

        void applyAutoMaxIteration();

        void applyAutoMaxIterationForPeriod(itt::ptb targetPeriod) override;

    private:
        static itt::ptb mulSatU128(itt::ptb a, itt::ptb b) noexcept {
            constexpr itt::ptb MAX_U128 = ~itt::ptb(0);
            return (b != 0 && a > MAX_U128 / b) ? MAX_U128 : (a * b);
        }

        // Computes ceil(baseMax * targetPeriod / refPeriod) without 128-bit overflow.
        static itt::ptb scaleRatioCeilU128(itt::ptb baseMax, itt::ptb targetPeriod, itt::ptb refPeriod) noexcept {
            if (refPeriod == 0 || targetPeriod == 0 || baseMax == 0) {
                return 0;
            }
            constexpr itt::ptb MAX_U128 = ~itt::ptb(0);
            const itt::ptb q = baseMax / refPeriod;
            const itt::ptb rem = baseMax % refPeriod;
            const itt::ptb hiPart = mulSatU128(q, targetPeriod);
            itt::ptb loPart = 0;
            if (rem > 0) {
                if (rem <= MAX_U128 / targetPeriod) {
                    loPart = (rem * targetPeriod + refPeriod - 1) / refPeriod;
                } else {
                    const double ratio = static_cast<double>(rem) / static_cast<double>(refPeriod);
                    loPart = static_cast<itt::ptb>(std::ceil(ratio * static_cast<double>(targetPeriod)));
                }
            }
            return (hiPart > MAX_U128 - loPart) ? MAX_U128 : (hiPart + loPart);
        }
    };


    template<Number Num>
    template<FnListeners::FnRefCalc FnRefCalc, FnListeners::FnSeriesApprox FnSeriesApprox,
             FnListeners::FnCreatingTable FnCreatingTable>
    RFFResult MB2RenderData<Num>::createRenderData(ParallelRenderState &state, const FractalSettings &frt, bool computeShaderUsed,
                               ApproxTableBuffer &buffer, dex dcMax, int64_t exp10, uint64_t refInitialCapacity,
                               FnRefCalc &&fnRefCalc, FnSeriesApprox &&fnSeriesApprox,
                               FnCreatingTable &&fnCreatingTable, std::unique_ptr<MB2RenderDataBase> &result) {
        result = std::make_unique<MB2RenderData>(state, frt, computeShaderUsed, buffer);
        MB2RenderData &instance = dynamic_cast<MB2RenderData &>(*result);
        const RFFResult r = MB2Reference<Num>::generateReference(state, frt.general, frt.reference, exp10, refInitialCapacity,
                                                               dcMax, std::move(fnRefCalc), instance.reference);
        if (r != RFFResult::SUCCESS) return r;

        instance.effectivePeriod = instance.reference->longestPeriod();
        instance.baseMaxIteration = instance.fractalSettings.perturb.maxIteration;
        instance.zoomedOutBeyondRef = false;
        instance.usedFpgFrontierPeriod = false;
        instance.applyAutoMaxIteration();
        return instance.regenerateApprox(std::move(fnSeriesApprox), std::move(fnCreatingTable));
    }

    template<Number Num>
    RFFResult MB2RenderData<Num>::createRenderDataFromReference(
            ParallelRenderState &state, const FractalSettings &frt, const bool computeShaderUsed,
            ApproxTableBuffer &buffer, std::unique_ptr<MB2Reference<Num>> &&reference,
            FnListeners::FnSeriesApproxW &&fnSeriesApprox, FnListeners::FnCreatingTableW &&fnCreatingTable,
            std::unique_ptr<MB2RenderDataBase> &result) {
        if (!reference) return RFFResult::ERROR_NULL;
        result = std::make_unique<MB2RenderData>(state, frt, computeShaderUsed, buffer);
        MB2RenderData &instance = dynamic_cast<MB2RenderData &>(*result);
        instance.reference = std::move(reference);
        instance.effectivePeriod = instance.reference->longestPeriod();
        instance.baseMaxIteration = instance.fractalSettings.perturb.maxIteration;
        instance.zoomedOutBeyondRef = false;
        instance.usedFpgFrontierPeriod = false;
        instance.applyAutoMaxIteration();
        return instance.regenerateApprox(std::move(fnSeriesApprox), std::move(fnCreatingTable));
    }

    template<Number Num>
    RFFResult MB2RenderData<Num>::regenerateApprox(FnListeners::FnSeriesApproxW &&fnSeriesApprox,
                                                   FnListeners::FnCreatingTableW &&fnCreatingTable) {
        if (!reference) return RFFResult::ERROR_NULL;

        seriesApproxData = std::make_unique<SeriesApproximationData>();
        if (const RFFResult r = generateSeriesApproxTerms(reference->dcMax, std::move(fnSeriesApprox));
            r != RFFResult::SUCCESS) {
            return r;
        }


        table = std::make_unique<MPATable<Num>>(state, *reference, buffer, fractalSettings.general, fractalSettings.mpa,
                                                computeShaderUsed, Num(reference->dcMax), std::move(fnCreatingTable));
        perturbator = std::make_unique<MB2Perturbator<Num>>(
                state, reference->dcMax, fractalSettings.general, fractalSettings.sa, fractalSettings.mpa,
                fractalSettings.perturb, *seriesApproxData, *reference, dynamic_cast<MPATable<Num> &>(*table));
        return state.interruptRequested() ? RFFResult::TERMINATED : RFFResult::SUCCESS;
    }


    template<Number Num>
    template<FnListeners::FnSeriesApprox FnSeriesApprox>
    RFFResult MB2RenderData<Num>::generateSeriesApproxTerms(const dex dcMax, FnSeriesApprox &&fnSeriesApprox) {
        if (!fractalSettings.sa.use)
            return RFFResult::SUCCESS;

        auto &terms = seriesApproxData->terms;
        terms.clear();
        terms.resize(fractalSettings.sa.appliedTermsCount + fractalSettings.sa.validatedTermsCount);
        auto termsTemp = std::vector<complex<dex>>(terms.size());

        const dex epsilon{pow(10, fractalSettings.sa.epsilonPower)};
        std::ranges::fill(terms, complex<dex>::ZERO);
        constexpr dex two{2};
        itt::ref skip = 0;
        auto cursor = reference->makeReferenceView();

        const itt::ref maxSkip = static_cast<itt::ref>(
                std::min<itt::ptb>(reference->longestPeriod() - 1, fractalSettings.perturb.maxIteration));
        for (skip = 0; skip < maxSkip; ++skip) {
            if (state.interruptRequested())
                return RFFResult::TERMINATED;

            fnSeriesApprox(static_cast<double>(skip) / static_cast<double>(reference->longestPeriod()));

            const complex<Num> zn = cursor.get(skip);
            const complex z2 = {dex(zn.re) * two, dex(zn.im) * two};

            // next term
            for (uint32_t currExp = 0; currExp < terms.size(); ++currExp) {

                complex sum = complex<dex>::ZERO;
                for (uint32_t j = 0; j < currExp; ++j) {
                    const complex<dex> tn = terms[j];
                    const complex<dex> ttn = terms[currExp - j - 1];
                    sum += tn * ttn;
                }

                auto coef = z2 * terms[currExp] + (currExp == 0 ? complex<dex>::ONE : sum);
                termsTemp[currExp] = coef.try_normalized_value();
            }


            // validation

            dex lSumMag = dex::ZERO;
            dex rSumMag = dex::ZERO;
            dex dcMaxNs = dcMax;
            for (uint32_t currExp = 0; currExp < terms.size(); ++currExp) {
                if (currExp < fractalSettings.sa.appliedTermsCount) {
                    lSumMag += termsTemp[currExp].max() * dcMaxNs;
                } else {
                    rSumMag += termsTemp[currExp].max() * dcMaxNs;
                }

                dcMaxNs *= dcMax;
            }

            // Validate escape at Z_{skip+1} against all directions of dc using triangle bound |Z_{skip+1}| + |dZ|.
            const complex<Num> zNext = cursor.get(skip + 1);
            const complex<dex> zNextDex{dex(zNext.re), dex(zNext.im)};
            const dex maxPointNorm = zNextDex.norm() + lSumMag * dex(1.4142135623730951);
            dex bailoutDex(fractalSettings.general.bailout);
            bailoutDex.normalize();
            if (lSumMag * epsilon < rSumMag || maxPointNorm > bailoutDex)
                break;

            std::copy_n(termsTemp.begin(), terms.size(), terms.begin());
        }

        seriesApproxData->skippedIterations = skip;
        return RFFResult::SUCCESS;
    }


    template<Number Num>
    RFFResult MB2RenderData<Num>::translate(const double logZoom, const dex dcMax, const FrtPerturbSettings &ptbSettings,
                                       const fixed_point_complex &newCenter,
                                       FnListeners::FnSeriesApproxW &&fnSeriesApprox) {
        if (!reference || !perturbator || !table) {
            // try to use incomplete reference
            return RFFResult::ERROR_NULL;
        }


        const int64_t exp10 = Perturbator::getExp10WithSettings(reference->refSettings, logZoom);
        fixed_point_complex center = newCenter.create_variant(exp10);
        const fixed_point_complex refCenter = reference->center.create_variant(exp10);
        fixed_point_complex::sub(center, center, refCenter);

        const dex distance = static_cast<complex<dex>>(center).norm();
        const bool centerInView = !(distance > dcMax);
        zoomedOutBeyondRef = (dcMax > reference->dcMax);

        perturbator->off = {static_cast<dex>(center.get_real()), static_cast<dex>(center.get_imag())};
        perturbator->dcMax = dcMax + distance;
        // Guard MPA whenever panning or zooming out extends |dc + off| past the reference's MPA build radius.
        perturbator->zoomedOutMpaGuard = (perturbator->dcMax > reference->dcMax);

        baseMaxIteration = ptbSettings.maxIteration;
        fractalSettings.perturb = ptbSettings;
        fractalSettings.general.logZoom = logZoom;
        perturbator->updateTipRow(newCenter, dcMax);

        const itt::ptb refPeriod = reference->longestPeriod();
        usedFpgFrontierPeriod = false;
        itt::ptb targetPeriod = refPeriod;
        if (zoomedOutBeyondRef && centerInView && !reference->fpgFrontier.empty()) {
            targetPeriod = reference->lookupFpgPeriod(dcMax);
            usedFpgFrontierPeriod = true;
        }
        applyAutoMaxIterationForPeriod(targetPeriod);
        // Re-validate AT cw precision with 106-bit folded view offset for the translated view.
        const complex_dd_dex offDD = complex_dd_dex::fromFpc(center);
        table->atInfo.updateForView(dcMax, offDD, perturbator->bypassMpa);
        return generateSeriesApproxTerms(perturbator->dcMax, std::move(fnSeriesApprox));
    }

    template<Number Num>
    void MB2RenderData<Num>::applyAutoMaxIteration() {
        applyAutoMaxIterationForPeriod(effectivePeriod > 0 ? effectivePeriod : reference->longestPeriod());
    }

    template<Number Num>
    void MB2RenderData<Num>::applyAutoMaxIterationForPeriod(const itt::ptb targetPeriod) {
        effectivePeriod = std::max<itt::ptb>(1, targetPeriod);
        if (perturbator) {
            perturbator->bypassMpa =
                    zoomedOutBeyondRef &&
                    effectivePeriod < std::max<itt::ptb>(fractalSettings.mpa.minSkipReference, 32);
        }
        auto &ptbSettings = fractalSettings.perturb;
        if (ptbSettings.autoMaxIteration) {
            constexpr itt::ptb MIN_AUTO_ITER = 300;
            const itt::ptb refPeriod = reference->longestPeriod();
            const itt::ptb mult = ptbSettings.autoIterationMultiplier;
            const itt::ptb autoMax = mulSatU128(effectivePeriod, mult);
            if (effectivePeriod < refPeriod && refPeriod > 0) {
                const itt::ptb scaledBase = scaleRatioCeilU128(baseMaxIteration, effectivePeriod, refPeriod);
                ptbSettings.maxIteration = std::max({MIN_AUTO_ITER, autoMax, scaledBase});
            } else {
                ptbSettings.maxIteration = std::max(baseMaxIteration, autoMax);
            }
        }
    }

    using FloatMB2RenderData = MB2RenderData<float>;
    using DoubleMB2RenderData = MB2RenderData<double>;

    using FexMB2RenderData = MB2RenderData<fex>;
    using DexMB2RenderData = MB2RenderData<dex>;

} // namespace merutilm::rff2

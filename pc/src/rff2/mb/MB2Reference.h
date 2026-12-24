//
// Created by Merutilm on 2025-05-18.
// Modified by Opus 5.5 on 2026-11-22
// Modified by Gemini 4 Neon on 2026-11-27, 2026-11-28
// Modified by GPT-6 on 2026-12-23
//

#pragma once
#include <algorithm>
#include <vector>

#include "../app/FnListeners.hpp"
#include "../calc/fixed_point_complex.hpp"
#include "../mrthy/ReferenceData.hpp"
#include "../mrthy/ReferenceView.hpp"
#include "../parallel/ParallelRenderState.h"
#include "../settings/FrtGeneralSettings.hpp"
#include "../settings/FrtReferenceSettings.hpp"
#include "MB2ReferenceGenerationResult.hpp"
#include "MB2ReferenceGenerator.hpp"
#include "RFFResult.hpp"
#include "Reference.hpp"
#include "ReferenceCheckpoint.hpp"

namespace merutilm::rff2 {


    struct MB2ReferenceBase : Reference {

        const FrtGeneralSettings generalSettings;
        const FrtReferenceSettings refSettings;
        fixed_point_complex center;
        const std::vector<itt::ref> period;
        std::vector<ReferenceCheckpoint> checkpoints;
        const complex<dex> fpgBn;
        const double logZoom;
        const dex dcMax;
        const std::vector<FpgPeriodEntry> fpgFrontier;

        MB2ReferenceBase(FrtGeneralSettings generalSettings, FrtReferenceSettings refSettings,
                         fixed_point_complex &&center, std::vector<itt::ref> &&period,
                         std::vector<ReferenceCheckpoint> &&checkpoints, complex<dex> fpgBn, const double logZoom,
                         const dex dcMax, std::vector<FpgPeriodEntry> &&fpgFrontier = {}) :
            generalSettings(std::move(generalSettings)), refSettings(std::move(refSettings)), center(std::move(center)),
            period(std::move(period)), checkpoints(std::move(checkpoints)), fpgBn(std::move(fpgBn)), logZoom(logZoom),
            dcMax(dcMax), fpgFrontier(std::move(fpgFrontier)) {}

        [[nodiscard]] itt::ref longestPeriod() const { return period.back(); }

        // Returns the earliest FPG period triggered by queryDcMax (for zoomed-out views at the reference center).
        [[nodiscard]] itt::ref lookupFpgPeriod(const dex &queryDcMax) const {
            if (fpgFrontier.empty() || !(queryDcMax > dcMax)) {
                return longestPeriod();
            }
            const double q = rff_math::log10(queryDcMax);
            const auto it = std::lower_bound(fpgFrontier.begin(), fpgFrontier.end(), q,
                                             [](const FpgPeriodEntry &e, const double val) { return e.log10Tau >= val; });
            if (it == fpgFrontier.end()) {
                return longestPeriod();
            }
            return std::max<itt::ref>(1, std::min(it->period, longestPeriod()));
        }

        [[nodiscard]] virtual const std::vector<ReturnMapDerivInfo> &getReturnMapDerivs() const = 0;
    };

    template<Number Num>
    class MB2Reference final : public MB2ReferenceBase {

        ReferenceData<Num> data;
        std::vector<complex<double>> compressedArrayLo{};
        std::vector<ReturnMapDerivInfo> returnMapDerivs{};

    public:
        using MB2ReferenceBase::MB2ReferenceBase;


        template<FnListeners::FnRefCalc FnRefCalc>
        static RFFResult generateReference(const ParallelRenderState &state, const FrtGeneralSettings &generalSettings,
                                           const FrtReferenceSettings &refSettings, int32_t exp10,
                                           size_t refInitialCapacity, dex dcMax, FnRefCalc &&fnRefCalc,
                                           std::unique_ptr<MB2Reference> &result);

        // Rebuilds a reference from a saved file without recalculating the orbit.
        static std::unique_ptr<MB2Reference> restore(FrtGeneralSettings generalSettings,
                                                     FrtReferenceSettings refSettings, fixed_point_complex &&center,
                                                     std::vector<itt::ref> &&period,
                                                     std::vector<ReferenceCheckpoint> &&checkpoints,
                                                     complex<dex> fpgBn, double logZoom, dex dcMax,
                                                     ReferenceData<Num> &&data,
                                                     std::vector<complex<double>> &&compressedArrayLo = {},
                                                     std::vector<ReturnMapDerivInfo> &&returnMapDerivs = {},
                                                     std::vector<FpgPeriodEntry> &&fpgFrontier = {});

        [[nodiscard]] ReferenceView<Num> makeReferenceView() const {
            return ReferenceView<Num>(data);
        }

        [[nodiscard]] size_t length() const override;

        [[nodiscard]] const std::vector<complex<Num>> &getCompressedArray() const {
            return data.compressedArray;
        }
        [[nodiscard]] const std::vector<complex<double>> &getCompressedArrayLo() const {
            return compressedArrayLo;
        }
        [[nodiscard]] const std::vector<ReturnMapDerivInfo> &getReturnMapDerivs() const override {
            return returnMapDerivs;
        }
        [[nodiscard]] const ReferenceCompressor &getCompressor() const {
            return data.compressor;
        }
        [[nodiscard]] const ReferenceData<Num> &getReferenceData() const {
            return data;
        }
    };


    template<Number Num>
    template<FnListeners::FnRefCalc FnRefCalc>
    RFFResult MB2Reference<Num>::generateReference(const ParallelRenderState &state,
                                                   const FrtGeneralSettings &generalSettings,
                                                   const FrtReferenceSettings &refSettings, int32_t exp10,
                                                   size_t refInitialCapacity, dex dcMax, FnRefCalc &&fnRefCalc,
                                                   std::unique_ptr<MB2Reference> &result) {
        MB2ReferenceGenerator<Num, FnRefCalc> generator(state, generalSettings, refSettings, exp10, refInitialCapacity,
                                                        dcMax, std::move(fnRefCalc));
        MB2ReferenceGenerationResult<Num> generationResult;
        if (const RFFResult r = generator.generate(generationResult); r != RFFResult::SUCCESS) {
            return r;
        }

        result = std::make_unique<MB2Reference>(
                generalSettings, refSettings, std::move(generationResult.center),
                std::move(generationResult.generatedPeriods), std::move(generationResult.checkpoints),
                static_cast<complex<dex>>(generationResult.fpgBn), generalSettings.logZoom, dcMax,
                std::move(generationResult.fpgFrontier));
        result->data = std::move(generationResult.srpcData);
        result->compressedArrayLo = std::move(generationResult.compressedArrayLo);
        result->returnMapDerivs = std::move(generationResult.returnMapDerivs);

        return RFFResult::SUCCESS;
    }

    template<Number Num>
    std::unique_ptr<MB2Reference<Num>> MB2Reference<Num>::restore(
            FrtGeneralSettings generalSettings, FrtReferenceSettings refSettings, fixed_point_complex &&center,
            std::vector<itt::ref> &&period, std::vector<ReferenceCheckpoint> &&checkpoints, complex<dex> fpgBn,
            const double logZoom, const dex dcMax, ReferenceData<Num> &&data,
            std::vector<complex<double>> &&compressedArrayLo, std::vector<ReturnMapDerivInfo> &&returnMapDerivs,
            std::vector<FpgPeriodEntry> &&fpgFrontier) {
        // Older files at ±i may store a stale final value or fractional limbs left over from a previous step.
        if (center.real.size == 0 && center.imag.compare_abs(1) == 0 && refSettings.center.real.size == 0 &&
            refSettings.center.imag.compare(center.imag.sgn()) == 0) {
            for (auto &checkpoint : checkpoints) {
                const auto [re, im] = imaginaryUnitOrbit(checkpoint.refIteration, center.imag.sgn());
                if (checkpoint.z.real.compare(re) != 0 || checkpoint.z.imag.compare(im) != 0)
                    checkpoint.z = fixed_point_complex(re, im, -1);
            }
        }
        auto result = std::make_unique<MB2Reference>(std::move(generalSettings), std::move(refSettings),
                                                     std::move(center), std::move(period), std::move(checkpoints),
                                                     fpgBn, logZoom, dcMax, std::move(fpgFrontier));
        result->data = std::move(data);
        result->compressedArrayLo = std::move(compressedArrayLo);
        result->returnMapDerivs = std::move(returnMapDerivs);
        return result;
    }

    template<Number Num>
    size_t MB2Reference<Num>::length() const {
        return data.compressedArray.size();
    }
} // namespace merutilm::rff2

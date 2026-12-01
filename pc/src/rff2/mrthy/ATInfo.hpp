//
// Created by Gemini 4 Neon on 2026-11-24.
// Modified by Gemini 4 Neon on 2026-11-27, 2026-11-28
//

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "../calc/complex.hpp"
#include "../calc/iteration_types.hpp"
#include "../calc/rff_math.hpp"
#include "../mb/MB2Reference.h"
#include "../settings/FrtMPASettings.h"
#include "MPAData.hpp"
#include "MPAUtils.hpp"
#include "PA.h"

// Approximation Transform (AT) adapted from FractalShark (https://github.com/mattsaccount364/FractalShark, GPL-3.0; originally Imagina, GPL-3.0).
namespace merutilm::rff2 {

    struct GpuATDataFex {
        itt::GpuUInt128 stepLength{};
        complex<fex> cCoeff = complex<fex>::ZERO;
        complex<fex> invZCoeff = complex<fex>::ZERO;
        complex<fex> refC = complex<fex>::ZERO;
        fex thresholdC = fex::ZERO;
        float sqrEscapeRadius = 0.0f;
        uint32_t enabled = 0;
    };
    static_assert(sizeof(GpuATDataFex) == 80);

    struct GpuATDataDex {
        itt::GpuUInt128 stepLength{};
        complex<dex> cCoeff = complex<dex>::ZERO;
        complex<dex> invZCoeff = complex<dex>::ZERO;
        complex<dex> refC = complex<dex>::ZERO;
        dex thresholdC = dex::ZERO;
        double sqrEscapeRadius = 0.0;
        uint32_t enabled = 0;
        uint32_t pad = 0;
    };
    static_assert(sizeof(GpuATDataDex) == 144);

    template<Number Num>
    struct ATInfo {
        static constexpr bool IS_FP64 = std::is_same_v<Num, double> || std::is_same_v<Num, dex>;

        bool enabled = false;
        bool builtEnabled = false;
        itt::ref stepLength = 0;
        complex<dex> cCoeff = complex<dex>::ZERO;
        complex<dex> invZCoeff = complex<dex>::ZERO;
        complex<dex> refC = complex<dex>::ZERO;
        dex thresholdC = dex::ZERO;
        double sqrEscapeRadius = 0.0;

        static dex normalizeDex(dex v) {
            v.normalize();
            return v;
        }

        static complex<dex> normalizeComplexDex(complex<dex> v) {
            v.re.normalize();
            v.im.normalize();
            return v;
        }

        static fex toNormalizedFex(dex v) {
            v.normalize();
            if (v.mantissa == 0.0) {
                return fex::ZERO;
            }
            fex out{static_cast<int32_t>(v.exp2), static_cast<float>(v.mantissa)};
            out.normalize();
            return out;
        }

        static complex<fex> toNormalizedComplexFex(const complex<dex> &v) {
            return {toNormalizedFex(v.re), toNormalizedFex(v.im)};
        }

        static bool fitsFexExponent(const dex &v) {
            return v.mantissa == 0.0 || (v.exp2 > -(1LL << 28) && v.exp2 < (1LL << 28));
        }

        static bool fitsFexExponent(const complex<dex> &v) {
            return fitsFexExponent(v.re) && fitsFexExponent(v.im);
        }

        static ATInfo build(const MB2Reference<Num> &reference, const MPAData &mpaData, const dex dcMax) {
            ATInfo out{};
            if (!mpaData.buffer || mpaData.info.tablePeriods.empty()) {
                return out;
            }
            const itt::ref longestPeriod = reference.longestPeriod();
            if (longestPeriod < 4) {
                return out;
            }

            const MPAIndexMapper mapperAt1 = mpaData.info.pulledMPACompressor.empty()
                                                     ? MPAUtils::uGetFlattenIndexMapper(mpaData, 1)
                                                     : MPAUtils::cGetFlattenIndexMapper(mpaData, 1);
            if (mapperAt1.mapped == UINT64_MAX || mapperAt1.generatedLevels == 0) {
                return out;
            }

            const auto paAt1 = MPAUtils::getMPAFromMapper<Num>(mpaData, mapperAt1);
            const size_t levels = paAt1.size();
            if (levels == 0) {
                return out;
            }

            const dex eps = normalizeDex(dex(std::pow(10.0, static_cast<double>(mpaData.mpaSettings.epsilonPower))));
            const dex dcMaxNorm = normalizeDex(dcMax);
            const dex dcMaxSqr = normalizeDex(dcMaxNorm * dcMaxNorm);
            const double lambda = IS_FP64 ? std::ldexp(1.0, 256) : std::ldexp(1.0, 32);
            const dex lambdaDex = normalizeDex(dex(lambda));
            const dex variationFactor = IS_FP64 ? dex(32, 1.0) : dex(16, 1.0);
            const dex twoDex(2.0);
            const dex fourDex(4.0);

            auto refView = reference.makeReferenceView();

            // Select the coarsest level whose quadratic return map passes FractalShark §13.13 usability tests.
            for (size_t idx = levels; idx > 0; --idx) {
                const PA<Num> &pa = paAt1[idx - 1];
                if (pa.skip == 0 || rff_math::is_zero(pa.radius) || pa.an.is_zero()) {
                    continue;
                }

                const itt::ref period = pa.skip + MPAUtils::PERTURBATION_REQ;
                if (period < 4 || period > longestPeriod) {
                    continue;
                }

                const complex<Num> zPrevNum = refView.get(period - 1);
                const complex<Num> qNum = refView.get(period);

                const complex<dex> a0 = normalizeComplexDex(complex<dex>{dex(pa.an.re), dex(pa.an.im)});
                const complex<dex> b0 = normalizeComplexDex(complex<dex>{dex(pa.bn.re), dex(pa.bn.im)});
                const dex r0 = normalizeDex(dex(pa.radius));
                const complex<dex> z2 = normalizeComplexDex(complex<dex>{dex(zPrevNum.re), dex(zPrevNum.im)} * twoDex);

                const dex a0Max = a0.max();
                if (rff_math::is_zero(a0Max)) {
                    continue;
                }

                // Absorb the final linearized step r = period - 1 so the map spans the full return [0, period].
                const dex numTerm = eps * z2.max() - b0.max() * dcMaxNorm;
                if (numTerm.mantissa <= 0.0) {
                    continue;
                }
                const dex stepRad = normalizeDex(numTerm / a0Max);
                const dex r1 = r0 < stepRad ? r0 : stepRad;
                if (r1.mantissa <= 0.0) {
                    continue;
                }

                // Subtract dcMax once for the exact Prepare step dz1 = z^2 + dc at r = 0.
                const dex laThreshold = normalizeDex(r1 - dcMaxNorm);
                if (laThreshold.mantissa <= 0.0) {
                    continue;
                }

                const complex<dex> A = normalizeComplexDex(a0 * z2);
                const complex<dex> b1 = normalizeComplexDex(b0 * z2 + complex<dex>::ONE);
                const complex<dex> B = normalizeComplexDex(A + b1);
                const complex<dex> q = normalizeComplexDex(complex<dex>{dex(qNum.re), dex(qNum.im)});

                const dex aNormSqr = normalizeDex(A.norm_sqr());
                if (aNormSqr.mantissa <= 0.0) {
                    continue;
                }

                const complex<dex> atCCoeff = normalizeComplexDex(A * B);
                const dex atCCoeffMax = atCCoeff.max();
                if (atCCoeffMax.mantissa <= 0.0) {
                    continue;
                }

                const complex<dex> atInvZCoeff = normalizeComplexDex(complex<dex>{A.re, -A.im} / aNormSqr);
                const complex<dex> atRefC = normalizeComplexDex(q * A);
                const dex atRefCNormSqr = normalizeDex(atRefC.norm_sqr());
                if (!(atRefCNormSqr < lambdaDex)) {
                    continue;
                }

                const dex rawSqrEsc = normalizeDex(aNormSqr * laThreshold);
                const dex cappedSqrEsc = rawSqrEsc < lambdaDex ? rawSqrEsc : lambdaDex;
                if (!(cappedSqrEsc > fourDex)) {
                    continue;
                }

                const dex lhsVariation = normalizeDex(dcMaxSqr * normalizeDex(atCCoeff.norm_sqr()) * variationFactor);
                if (!(lhsVariation > atRefCNormSqr)) {
                    continue;
                }

                const dex capThreshC = normalizeDex(lambdaDex / atCCoeffMax);
                const dex atThresholdC = dcMaxNorm < capThreshC ? dcMaxNorm : capThreshC;
                if (atThresholdC.mantissa <= 0.0) {
                    continue;
                }

                if constexpr (!IS_FP64) {
                    if (!fitsFexExponent(atCCoeff) || !fitsFexExponent(atInvZCoeff) || !fitsFexExponent(atRefC) ||
                        !fitsFexExponent(atThresholdC)) {
                        continue;
                    }
                }

                const double sqrEscDouble = static_cast<double>(cappedSqrEsc);
                if (!std::isfinite(sqrEscDouble) || sqrEscDouble <= 4.0) {
                    continue;
                }

                out.enabled = true;
                out.builtEnabled = true;
                out.stepLength = period;
                out.cCoeff = atCCoeff;
                out.invZCoeff = atInvZCoeff;
                out.refC = atRefC;
                out.thresholdC = atThresholdC;
                out.sqrEscapeRadius = sqrEscDouble;
                return out;
            }

            return out;
        }

        // Re-validates cw variation precision when reusing a reference at a new zoom/pan view.
        void updateForView(const dex viewDcMax, const bool bypassMpa) {
            if (!builtEnabled || bypassMpa) {
                enabled = false;
                return;
            }
            const dex dcMaxNorm = normalizeDex(viewDcMax);
            const dex dcMaxSqr = normalizeDex(dcMaxNorm * dcMaxNorm);
            const dex variationFactor = IS_FP64 ? dex(32, 1.0) : dex(16, 1.0);
            const dex lhsVariation = normalizeDex(dcMaxSqr * normalizeDex(cCoeff.norm_sqr()) * variationFactor);
            const dex atRefCNormSqr = normalizeDex(refC.norm_sqr());
            enabled = (lhsVariation > atRefCNormSqr);
        }

        [[nodiscard]] GpuATDataFex toGpuFex() const {
            if (!enabled) {
                return {};
            }
            return GpuATDataFex{
                    .stepLength = itt::GpuUInt128::from(stepLength),
                    .cCoeff = toNormalizedComplexFex(cCoeff),
                    .invZCoeff = toNormalizedComplexFex(invZCoeff),
                    .refC = toNormalizedComplexFex(refC),
                    .thresholdC = toNormalizedFex(thresholdC),
                    .sqrEscapeRadius = static_cast<float>(sqrEscapeRadius),
                    .enabled = 1u,
            };
        }

        [[nodiscard]] GpuATDataDex toGpuDex() const {
            if (!enabled) {
                return {};
            }
            return GpuATDataDex{
                    .stepLength = itt::GpuUInt128::from(stepLength),
                    .cCoeff = cCoeff,
                    .invZCoeff = invZCoeff,
                    .refC = refC,
                    .thresholdC = thresholdC,
                    .sqrEscapeRadius = sqrEscapeRadius,
                    .enabled = 1u,
                    .pad = 0u,
            };
        }

        // Advances a pixel from (iteration=0, refIteration=0, dz=0) through the transformed quadratic return map.
        bool initializePixel(const complex<Num> &dc, const itt::ptb maxIteration, complex<Num> &dz,
                             itt::ptb &iteration) const {
            if (!enabled || stepLength == 0 || maxIteration < stepLength) {
                return false;
            }

            const complex<dex> dcDex = normalizeComplexDex(complex<dex>{dex(dc.re), dex(dc.im)});
            if (dcDex.max() > thresholdC) {
                return false;
            }

            const complex<dex> cwDex = normalizeComplexDex(dcDex * cCoeff + refC);
            const bool cwZero = cwDex.re.mantissa == 0.0 && cwDex.im.mantissa == 0.0;
            if (!cwZero) {
                const int64_t maxExp =
                        std::max(cwDex.re.mantissa != 0.0 ? cwDex.re.exp2 : -1000000LL,
                                 cwDex.im.mantissa != 0.0 ? cwDex.im.exp2 : -1000000LL);
                if constexpr (IS_FP64) {
                    if (maxExp < -450LL || maxExp > 200LL) {
                        return false;
                    }
                } else {
                    if (maxExp < -50LL || maxExp > 50LL) {
                        return false;
                    }
                }
            }

            const itt::ptb limit = maxIteration / stepLength;
            itt::ptb steps = 0;

            if constexpr (IS_FP64) {
                const double cwr = static_cast<double>(cwDex.re);
                const double cwi = static_cast<double>(cwDex.im);
                double wr = 0.0;
                double wi = 0.0;
                while (steps < limit) {
                    const double nr = wr * wr - wi * wi + cwr;
                    const double ni = 2.0 * wr * wi + cwi;
                    if (nr * nr + ni * ni > sqrEscapeRadius) {
                        break;
                    }
                    wr = nr;
                    wi = ni;
                    ++steps;
                }
                if (steps == 0) {
                    return false;
                }
                const complex<dex> wDex = normalizeComplexDex(complex<dex>{dex(wr), dex(wi)});
                const complex<dex> dzDex = normalizeComplexDex(wDex * invZCoeff);
                dz = complex<Num>{static_cast<Num>(dzDex.re), static_cast<Num>(dzDex.im)};
            } else {
                const float cwr = static_cast<float>(cwDex.re);
                const float cwi = static_cast<float>(cwDex.im);
                const float sqrEsc = static_cast<float>(sqrEscapeRadius);
                float wr = 0.0f;
                float wi = 0.0f;
                while (steps < limit) {
                    const float nr = wr * wr - wi * wi + cwr;
                    const float ni = 2.0f * wr * wi + cwi;
                    if (nr * nr + ni * ni > sqrEsc) {
                        break;
                    }
                    wr = nr;
                    wi = ni;
                    ++steps;
                }
                if (steps == 0) {
                    return false;
                }
                const complex<dex> wDex = normalizeComplexDex(complex<dex>{dex(static_cast<double>(wr)),
                                                                           dex(static_cast<double>(wi))});
                const complex<dex> dzDex = normalizeComplexDex(wDex * invZCoeff);
                dz = complex<Num>{static_cast<Num>(dzDex.re), static_cast<Num>(dzDex.im)};
            }

            iteration = steps * stepLength;
            return true;
        }
    };

} // namespace merutilm::rff2

//
// Created by Gemini 4 Neon on 2026-11-24.
// Modified by Gemini 4 Neon on 2026-11-27, 2026-11-28, 2026-12-02
// Modified by GPT-6 on 2026-12-24
//

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "../calc/complex.hpp"
#include "../calc/dd_dex.hpp"
#include "../calc/iteration_types.hpp"
#include "../calc/rff_math.hpp"
#include "../mb/MB2Reference.h"
#include "../settings/FrtMPASettings.h"
#include "MPAData.hpp"
#include "MPAUtils.hpp"
#include "PA.h"
#include "PAGenerator.h"

// AT adapted from Matthew Renzelmann's FractalShark (GPL-3.0), based on Zhuoran Yu's Imagina algorithm (AGPL-3.0 project). See NOTICE.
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
        complex<double> cCoeffLo = complex<double>::ZERO;
        complex<double> invZCoeffLo = complex<double>::ZERO;
        complex<double> refCLo = complex<double>::ZERO;
    };
    static_assert(sizeof(GpuATDataDex) == 192);

    // 106-bit EFT double-double inner loop for chaotic-boundary AT orbits (Knuth 1969, Dekker 1971, Joldes et al. 2017).
    namespace at_dd_detail {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#elif defined(__GNUC__)
#define RFF_AT_DD_NO_ASSOC __attribute__((optimize("no-associative-math", "fp-contract=off")))
#endif
#ifndef RFF_AT_DD_NO_ASSOC
#define RFF_AT_DD_NO_ASSOC
#endif

        struct DDWord {
            double hi = 0.0;
            double lo = 0.0;
        };

        RFF_AT_DD_NO_ASSOC inline DDWord ddAdd(const DDWord a, const DDWord b) noexcept {
            const dd_eft::Pair s = dd_eft::twoSum(a.hi, b.hi);
            const dd_eft::Pair t = dd_eft::twoSum(a.lo, b.lo);
            const dd_eft::Pair v = dd_eft::quickTwoSum(s.hi, s.lo + t.hi);
            const dd_eft::Pair r = dd_eft::quickTwoSum(v.hi, t.lo + v.lo);
            return {r.hi, r.lo};
        }

        RFF_AT_DD_NO_ASSOC inline DDWord ddSub(const DDWord a, const DDWord b) noexcept {
            return ddAdd(a, {-b.hi, -b.lo});
        }

        RFF_AT_DD_NO_ASSOC inline DDWord ddMul(const DDWord a, const DDWord b) noexcept {
            const dd_eft::Pair p = dd_eft::twoProd(a.hi, b.hi);
            const dd_eft::Pair r = dd_eft::quickTwoSum(p.hi, std::fma(a.hi, b.lo, a.lo * b.hi) + p.lo);
            return {r.hi, r.lo};
        }

        RFF_AT_DD_NO_ASSOC inline DDWord ddSqr(const DDWord a) noexcept {
            const dd_eft::Pair p = dd_eft::twoProd(a.hi, a.hi);
            const dd_eft::Pair r = dd_eft::quickTwoSum(p.hi, std::fma(2.0 * a.hi, a.lo, p.lo));
            return {r.hi, r.lo};
        }

        RFF_AT_DD_NO_ASSOC inline itt::ptb runLoopDD(const DDWord cwr, const DDWord cwi, const double sqrEscapeRadius,
                                                     const itt::ptb limit, DDWord &wrOut, DDWord &wiOut) noexcept {
            DDWord wr{0.0, 0.0};
            DDWord wi{0.0, 0.0};
            itt::ptb steps = 0;
            while (steps < limit) {
                const DDWord w2r = ddSqr(wr);
                const DDWord w2i = ddSqr(wi);
                const DDWord xy = ddMul(wr, wi);
                const DDWord nr = ddAdd(ddSub(w2r, w2i), cwr);
                const DDWord ni = ddAdd({2.0 * xy.hi, 2.0 * xy.lo}, cwi);
                if (!(nr.hi * nr.hi + ni.hi * ni.hi <= sqrEscapeRadius)) {
                    break;
                }
                wr = nr;
                wi = ni;
                ++steps;
            }
            wrOut = wr;
            wiOut = wi;
            return steps;
        }

#if defined(__clang__)
#pragma clang fp reassociate(on) contract(on)
#endif
#undef RFF_AT_DD_NO_ASSOC
    } // namespace at_dd_detail

    template<Number Num>
    struct ATInfo {
        static constexpr bool IS_FP64 = std::is_same_v<Num, double> || std::is_same_v<Num, dex>;
        // Promote FP64 AT to 106-bit EFT double-double whenever |dw/dcw|_inf / max(1, |w|_inf) exceeds 2^24.
        static constexpr float FP64_DRIFT_THRESH = 16777216.0f;
        // Stop updating FP32 derivative once |w| >= 2^32 (at most 2 squarings left before 2^128 exit).
        static constexpr double FP32_DERIV_MAX_W2 = 1.8446744073709552e19;

        bool enabled = false;
        bool builtEnabled = false;
        itt::ref stepLength = 0;
        complex<dex> cCoeff = complex<dex>::ZERO;
        complex<dex> invZCoeff = complex<dex>::ZERO;
        complex<dex> refC = complex<dex>::ZERO;
        complex<dex> viewRefC = complex<dex>::ZERO;
        complex_dd_dex cCoeffDD = complex_dd_dex::ZERO;
        complex_dd_dex invZCoeffDD = complex_dd_dex::ZERO;
        complex_dd_dex refCDD = complex_dd_dex::ZERO;
        complex_dd_dex viewRefCDD = complex_dd_dex::ZERO;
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

        static ATInfo build(const MB2Reference<Num> &reference, const MPAData &mpaData, const dex dcMax,
                            const std::vector<HighPrecPA<Num>> &rootMainPA = {}) {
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
            const dex variationFactor = IS_FP64 ? dex(64, 1.0) : dex(16, 1.0);
            const dex twoDex(2.0);
            const dex fourDex(4.0);

            auto refView = reference.makeReferenceView();
            const auto &refLo = reference.getCompressedArrayLo();

            // Select the coarsest level whose quadratic return map passes FractalShark §13.13 usability tests.
            for (size_t idx = levels; idx > 0; --idx) {
                const size_t lv = idx - 1;
                const PA<Num> &pa = paAt1[lv];
                if (pa.skip == 0 || rff_math::is_zero(pa.radius) || pa.an.is_zero()) {
                    continue;
                }

                const itt::ref period = pa.skip + MPAUtils::PERTURBATION_REQ;
                if (period < 4 || period > longestPeriod) {
                    continue;
                }

                refView.setIndex(period - 1);
                const complex<Num> zPrevNum = refView.get();
                const size_t zPrevRefIdx = static_cast<size_t>(refView.currentRefIndex());
                refView.setIndex(period);
                const complex<Num> qNum = refView.get();
                const size_t qRefIdx = static_cast<size_t>(refView.currentRefIndex());

                const complex<dex> a0 = normalizeComplexDex(complex<dex>{dex(pa.an.re), dex(pa.an.im)});
                const complex<dex> b0 = normalizeComplexDex(complex<dex>{dex(pa.bn.re), dex(pa.bn.im)});
                const dex r0 = normalizeDex(dex(pa.radius));
                const complex<dex> z2 = normalizeComplexDex(complex<dex>{dex(zPrevNum.re), dex(zPrevNum.im)} * twoDex);

                // Match Theorem 3.11 Euclidean norms strictly when absorbing r = period - 1.
                const dex a0Norm = normalizeDex(a0.norm());
                if (rff_math::is_zero(a0Norm)) {
                    continue;
                }

                // Absorb the final linearized step r = period - 1 so the map spans the full return [0, period].
                const dex numTerm = eps * normalizeDex(z2.norm()) - normalizeDex(b0.norm()) * dcMaxNorm;
                if (numTerm.mantissa <= 0.0) {
                    continue;
                }
                const dex stepRad = normalizeDex(numTerm / a0Norm);
                const dex r1 = r0 < stepRad ? r0 : stepRad;
                if (r1.mantissa <= 0.0) {
                    continue;
                }

                // Subtract dcMax once for the exact Prepare step dz1 = z^2 + dc at r = 0.
                const dex laThreshold = normalizeDex(r1 - dcMaxNorm);
                if (laThreshold.mantissa <= 0.0) {
                    continue;
                }

                // Preserve full 106-bit EFT precision for A, B, cCoeff, invZCoeff, and refC from HighPrecPA + refLo.
                complex_dd_dex a0DD = complex_dd_dex::fromComplex(a0);
                complex_dd_dex b0DD = complex_dd_dex::fromComplex(b0);
                if constexpr (PAGenerator<Num>::USE_DD) {
                    if (lv < rootMainPA.size() && rootMainPA[lv].skip == pa.skip && !rootMainPA[lv].an.isZero()) {
                        a0DD = rootMainPA[lv].an;
                        b0DD = rootMainPA[lv].bn;
                    }
                }
                const complex<double> zPrevLo =
                        (IS_FP64 && zPrevRefIdx < refLo.size()) ? refLo[zPrevRefIdx] : complex<double>::ZERO;
                const complex<double> qLo =
                        (IS_FP64 && qRefIdx < refLo.size()) ? refLo[qRefIdx] : complex<double>::ZERO;
                const complex_dd_dex z2DD = complex_dd_dex::fromComplexWithLo(zPrevNum, zPrevLo).mul2();
                const complex_dd_dex qDD = complex_dd_dex::fromComplexWithLo(qNum, qLo);
                const complex_dd_dex aDD = a0DD * z2DD;
                const complex_dd_dex bDD = aDD + b0DD * z2DD + complex_dd_dex::ONE;
                const dd_dex aNormSqrDD = aDD.re * aDD.re + aDD.im * aDD.im;
                if (aNormSqrDD.isZero()) {
                    continue;
                }
                const complex_dd_dex atCCoeffDD = aDD * bDD;
                const complex_dd_dex atInvZCoeffDD = aDD.reciprocal();
                const complex_dd_dex atRefCDD = qDD * aDD;

                const complex<dex> atCCoeff = normalizeComplexDex(atCCoeffDD.toComplex<dex>());
                const complex<dex> atInvZCoeff = normalizeComplexDex(atInvZCoeffDD.toComplex<dex>());
                const complex<dex> atRefC = normalizeComplexDex(atRefCDD.toComplex<dex>());
                const dex aNormSqr = normalizeDex(aNormSqrDD.toDex());
                const dex atCCoeffMax = atCCoeff.max();
                if (atCCoeffMax.mantissa <= 0.0) {
                    continue;
                }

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
                out.viewRefC = atRefC;
                out.cCoeffDD = atCCoeffDD;
                out.invZCoeffDD = atInvZCoeffDD;
                out.refCDD = atRefCDD;
                out.viewRefCDD = atRefCDD;
                out.thresholdC = atThresholdC;
                out.sqrEscapeRadius = sqrEscDouble;
                return out;
            }

            return out;
        }

        // Folds reference-reuse offset into viewRefC in 106-bit EFT and re-validates cw variation and range.
        void updateForView(const dex viewDcMax, const complex_dd_dex &offDD, const bool bypassMpa) {
            if (!builtEnabled || bypassMpa) {
                enabled = false;
                return;
            }
            viewRefCDD = cCoeffDD * offDD + refCDD;
            viewRefC = normalizeComplexDex(viewRefCDD.toComplex<dex>());
            const dex dcMaxNorm = normalizeDex(viewDcMax);
            const dex dcMaxSqr = normalizeDex(dcMaxNorm * dcMaxNorm);
            const dex lambdaDex = normalizeDex(dex(IS_FP64 ? std::ldexp(1.0, 256) : std::ldexp(1.0, 32)));
            const dex variationFactor = IS_FP64 ? dex(64, 1.0) : dex(16, 1.0);
            const dex lhsVariation = normalizeDex(dcMaxSqr * normalizeDex(cCoeff.norm_sqr()) * variationFactor);
            const dex atViewRefCNormSqr = normalizeDex(viewRefC.norm_sqr());
            if (!(atViewRefCNormSqr < lambdaDex) || !(lhsVariation > atViewRefCNormSqr)) {
                enabled = false;
                return;
            }
            if constexpr (!IS_FP64) {
                if (!fitsFexExponent(viewRefC)) {
                    enabled = false;
                    return;
                }
            }
            enabled = true;
        }

        [[nodiscard]] GpuATDataFex toGpuFex() const {
            if (!enabled) {
                return {};
            }
            return GpuATDataFex{
                    .stepLength = itt::GpuUInt128::from(stepLength),
                    .cCoeff = toNormalizedComplexFex(cCoeff),
                    .invZCoeff = toNormalizedComplexFex(invZCoeff),
                    .refC = toNormalizedComplexFex(viewRefC),
                    .thresholdC = toNormalizedFex(thresholdC),
                    .sqrEscapeRadius = static_cast<float>(sqrEscapeRadius),
                    .enabled = 1u,
            };
        }

        [[nodiscard]] GpuATDataDex toGpuDex() const {
            if (!enabled) {
                return {};
            }
            complex<dex> cHi{};
            complex<double> cLo{};
            complex<dex> invHi{};
            complex<double> invLo{};
            complex<dex> refHi{};
            complex<double> refLoOut{};
            cCoeffDD.toComplexWithLo<dex>(cHi, cLo);
            invZCoeffDD.toComplexWithLo<dex>(invHi, invLo);
            viewRefCDD.toComplexWithLo<dex>(refHi, refLoOut);
            return GpuATDataDex{
                    .stepLength = itt::GpuUInt128::from(stepLength),
                    .cCoeff = cHi,
                    .invZCoeff = invHi,
                    .refC = refHi,
                    .thresholdC = thresholdC,
                    .sqrEscapeRadius = sqrEscapeRadius,
                    .enabled = 1u,
                    .pad = 0u,
                    .cCoeffLo = cLo,
                    .invZCoeffLo = invLo,
                    .refCLo = refLoOut,
            };
        }

        // Advances a pixel from (iteration=0, refIteration=0, dz=0) through the transformed quadratic return map.
        bool initializePixel(const complex<dex> &dcPix, const complex<Num> &dcTotal, const itt::ptb maxIteration,
                             complex<Num> &dz, itt::ptb &iteration) const {
            if (!enabled || stepLength == 0 || maxIteration < stepLength) {
                return false;
            }

            const complex<dex> dcTotalDex = normalizeComplexDex(complex<dex>{dex(dcTotal.re), dex(dcTotal.im)});
            if (dcTotalDex.max() > thresholdC) {
                return false;
            }

            const itt::ptb limit = maxIteration / stepLength;
            itt::ptb steps = 0;

            if constexpr (IS_FP64) {
                const complex_dd_dex cwDD = complex_dd_dex::fromComplex(dcPix) * cCoeffDD + viewRefCDD;
                const bool cwZero = cwDD.isZero();
                int64_t maxExp = -1000000LL;
                if (!cwZero) {
                    maxExp = std::max(!cwDD.re.isZero() ? cwDD.re.exp2 : -1000000LL,
                                      !cwDD.im.isZero() ? cwDD.im.exp2 : -1000000LL);
                    if (maxExp < -450LL || maxExp > 200LL) {
                        return false;
                    }
                }
                double cwrHi = 0.0, cwrLo = 0.0, cwiHi = 0.0, cwiLo = 0.0;
                cwDD.re.toNumWithLo<double>(cwrHi, cwrLo);
                cwDD.im.toNumWithLo<double>(cwiHi, cwiLo);

                // Stage 1: fast FP64 AT with FP32 parameter derivative D_{k+1} = 2*w_k*D_k + 1 sensitivity guard.
                double wr = 0.0;
                double wi = 0.0;
                float dr = 0.0f;
                float di = 0.0f;
                bool promoteDD = false;
                while (steps < limit) {
                    const double nr = wr * wr - wi * wi + cwrHi;
                    const double ni = 2.0 * wr * wi + cwiHi;
                    const double wn2 = nr * nr + ni * ni;
                    if (!(wn2 <= sqrEscapeRadius)) {
                        break;
                    }
                    if (wn2 < FP32_DERIV_MAX_W2) {
                        const float ftx = static_cast<float>(2.0 * wr);
                        const float fty = static_cast<float>(2.0 * wi);
                        const float ndr = ftx * dr - fty * di + 1.0f;
                        const float ndi = ftx * di + fty * dr;
                        const float dmax = std::max(std::fabs(ndr), std::fabs(ndi));
                        const float wmax = std::max(
                                1.0f, std::max(std::fabs(static_cast<float>(nr)), std::fabs(static_cast<float>(ni))));
                        if (!(dmax <= FP64_DRIFT_THRESH * wmax)) {
                            promoteDD = true;
                            break;
                        }
                        dr = ndr;
                        di = ndi;
                    }
                    wr = nr;
                    wi = ni;
                    ++steps;
                }

                complex_dd_dex wDD = complex_dd_dex::ZERO;
                if (promoteDD) {
                    // Stage 2: replay chaotic orbit from w=0 in 106-bit EFT double-double precision.
                    if (cwZero || maxExp >= -400LL) {
                        at_dd_detail::DDWord wdr{}, wdi{};
                        steps = at_dd_detail::runLoopDD({cwrHi, cwrLo}, {cwiHi, cwiLo}, sqrEscapeRadius, limit, wdr,
                                                        wdi);
                        wDD = {dd_dex::fromDoubleWithLo(wdr.hi, wdr.lo), dd_dex::fromDoubleWithLo(wdi.hi, wdi.lo)};
                    } else {
                        const dd_dex sqrEscDD = dd_dex::fromDouble(sqrEscapeRadius);
                        steps = 0;
                        while (steps < limit) {
                            const dd_dex nr = wDD.re * wDD.re - wDD.im * wDD.im + cwDD.re;
                            const dd_dex ni = (wDD.re * wDD.im).mul2() + cwDD.im;
                            const dd_dex n2 = nr * nr + ni * ni;
                            if ((n2 - sqrEscDD).hi > 0.0) {
                                break;
                            }
                            wDD = {nr, ni};
                            ++steps;
                        }
                    }
                } else {
                    wDD = {dd_dex::fromDouble(wr), dd_dex::fromDouble(wi)};
                }
                if (steps == 0) {
                    return false;
                }
                const complex_dd_dex dzDD = wDD * invZCoeffDD;
                dz = dzDD.toComplex<Num>();
            } else {
                const complex<dex> dcPixNorm = normalizeComplexDex(dcPix);
                const complex<dex> cwDex = normalizeComplexDex(dcPixNorm * cCoeff + viewRefC);
                const bool cwZero = cwDex.re.mantissa == 0.0 && cwDex.im.mantissa == 0.0;
                if (!cwZero) {
                    const int64_t maxExp =
                            std::max(cwDex.re.mantissa != 0.0 ? cwDex.re.exp2 : -1000000LL,
                                     cwDex.im.mantissa != 0.0 ? cwDex.im.exp2 : -1000000LL);
                    if (maxExp < -50LL || maxExp > 50LL) {
                        return false;
                    }
                }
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

        // Single-argument overload for callers without reference-reuse offset splitting.
        bool initializePixel(const complex<Num> &dc, const itt::ptb maxIteration, complex<Num> &dz,
                             itt::ptb &iteration) const {
            return initializePixel(complex<dex>{dex(dc.re), dex(dc.im)}, dc, maxIteration, dz, iteration);
        }
    };

} // namespace merutilm::rff2

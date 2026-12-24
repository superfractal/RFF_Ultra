//
// Created by Merutilm on 11/8/26.
// Modified by Gemini 4 Neon on 2026-11-26, 2026-11-27, 2026-11-28, 2026-12-02, 2026-12-04
// Modified by GPT-6 on 2026-12-23
//

#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <thread>
#include <type_traits>
#include <utility>
#include "../app/FnListeners.hpp"
#include "../calc/dd_dex.hpp"
#include "../calc/series_compose.hpp"
#include "../calc/templates.hpp"
#include "../constants/FractalConstants.hpp"
#include "../mrthy/ComplexApproximator.hpp"
#include "../mrthy/SRPCProcessor.hpp"
#include "../parallel/ParallelRenderState.h"
#include "../settings/FrtGeneralSettings.hpp"
#include "../settings/FrtReferenceSettings.hpp"
#include "MB2ReferenceGenerationResult.hpp"
#include "JuliaReference.hpp"
#include "RFFResult.hpp"
#include "ReferenceCheckpoint.hpp"

namespace merutilm::rff2 {


    enum class SpecialCenterType {
        NONE,
        /**
         * -2 + 0i
         */
        M2,
        /**
         * 0 +- 1i
         */
        PM1I
    };

    // For c = ±i the critical orbit is 0, c, -1+c, -c, -1+c, ...
    inline std::pair<int32_t, int32_t> imaginaryUnitOrbit(itt::ref index, int32_t sign) {
        if (index == 0)
            return {0, 0};
        if (index == 1)
            return {0, sign};
        return (index & 1u) ? std::pair{0, -sign} : std::pair{-1, sign};
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    class MB2ReferenceGenerator {
        static constexpr size_t MAX_RETURN_MAP_PREFIX = 4000000;
        static constexpr size_t MAX_RM_LEVELS = 8;
        static constexpr itt::ref MAX_PROMOTE_STEPS = 65536;
        static constexpr bool USE_HIGH_PREC_LO = std::is_same_v<Num, double> || std::is_same_v<Num, dex>;
        static constexpr size_t MAX_HIGH_PREC_LO_ENTRIES = 64000000;
        using RefProcessor = SRPCProcessor<itt::ref, complex<Num>, ComplexApproximator<Num>,
                                           std::conditional_t<USE_HIGH_PREC_LO, complex<double>, void>>;

        struct ReturnMapPoly {
            itt::ref period = 0;
            int degree = 0;
            int64_t shiftLimbs = 0;
            int64_t polyExp2div64 = -1;
            int parentIdx = -1;
            itt::ref subSteps = 0;
            std::vector<fixed_point_complex> coeffs{};
            std::vector<complex<dex>> coeffsDex{};
            std::vector<complex_dd_dex> coeffsDD{};
            std::array<complex_dd_dex, 3> bRemCoeffsDD{};
            complex<dex> aPeriod = complex<dex>::ONE;
            dex maxAOverR = dex::ZERO;
            dex maxBremOverR = dex::ZERO;
            dex maxInvR2 = dex::ZERO;
            dex maxAOverMinCoord = dex::ONE;
            bool prefixHasZeroCoord = false;
            std::vector<complex<dex>> zPrefixDex{};
            std::vector<complex_dd_dex> zSubPrefixDD{};
            bool valid = false;
        };

        // input value
        const ParallelRenderState &state;
        const FrtGeneralSettings &generalSettings;
        const FrtReferenceSettings &refSettings;
        const fixed_point_complex cOrig;
        const int32_t exp10;
        const size_t refInitialCapacity;
        const dex dcMax;
        FnRefCalc fnRefCalc;
        // Compute refSyncRadius2 via exp10 so fex does not underflow to zero at radiusPower >= 23.
        Num refSyncRadius2 = fromDex(rff_math::exp10(
                -static_cast<double>(refSettings.sync.referenceSynchronizationRadiusPower) * 2.0));


        // processing value
        std::unique_ptr<op_thread_pool> sqrTp =
                refSettings.useParallelRefCalculation ? std::make_unique<op_thread_pool>() : nullptr;
        std::unique_ptr<JuliaReferenceSession> juliaSession;
        itt::ref refIteration = 0;
        itt::ref lastCheckpointIter = 0;
        std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> temps{};
        std::vector<ReferenceCheckpoint> checkpoints{};
        fixed_point_complex z = fixed_point_complex(0, 0, exp10);
        fixed_point_complex c = cOrig;
        complex<Num> z0 = complex<Num>::ZERO;
        complex<double> z0Lo = complex<double>::ZERO;
        complex<Num> c0 = static_cast<complex<Num>>(c);
        // Track reference derivatives in extended-exponent dex so float/double cannot overflow or underflow FPG/precision updates.
        complex<dex> fzgAn = complex<dex>::ONE;
        complex<dex> fzgAnPartition = fzgAn;
        complex<dex> fpgBn = complex<dex>::ZERO;
        std::vector<itt::ref> periodArray = std::vector<itt::ref>();
        std::vector<FpgPeriodEntry> fpgFrontier{};
        double fpgMinLog10Tau = 1e300;
        dex fpgMinTauThresh = dex::ZERO;

        // Return-map polynomial skipping state (populated only when refSettings.useReturnMapSkip is enabled).
        std::vector<complex<dex>> rmHistoryDex{};
        dex rmRunningMaxAOverR = dex::ZERO;
        dex rmRunningMaxBremOverR = dex::ZERO;
        dex rmRunningMaxInvR2 = dex::ZERO;
        dex rmRunningMaxAOverMinCoord = dex::ONE;
        bool rmPrefixHasZeroCoord = false;
        bool rmPrefixCapped = false;
        std::vector<ReturnMapPoly> rmStack{};

    public:
        explicit MB2ReferenceGenerator(const ParallelRenderState &state, const FrtGeneralSettings &generalSettings,
                                       const FrtReferenceSettings &refSettings, int32_t exp10,
                                       size_t refInitialCapacity, dex dcMax, FnRefCalc &&fnRefCalc);


        RFFResult generate(MB2ReferenceGenerationResult<Num> &result);

    private:
        static dex toDex(const Num &v);
        static complex<dex> toComplexDex(const complex<Num> &v);
        static Num fromDex(dex v);
        static complex<Num> fromComplexDex(const complex<dex> &v);
        static complex<dex> normalizeC(complex<dex> v);
        static dex dexSqrt(dex v);
        static dex dexNorm(const complex<dex> &v);
        static double dexLog10(dex v);
        static double dexLog2(dex v);
        static void setPowerOfTwo64(fixed_point_decimal &dst, int64_t exp2div64, int64_t shiftLimbs);
        static void setPowerOfTwoBits(fixed_point_decimal &dst, int64_t exp2div64, int64_t negLog2);
        static void rescaleUpByShiftLimbs(fixed_point_decimal &dst, const fixed_point_decimal &src, int64_t shiftLimbs);
        static void rescaleByBitsToExp(fixed_point_decimal &dst, const fixed_point_decimal &src, int64_t shiftBits,
                                       int64_t targetExp2div64);
        static void swapFixedPointComplex(fixed_point_complex &a, fixed_point_complex &b) noexcept;

        void syncReference(const JuliaProjection *projection = nullptr);

        void updatePrecision(int32_t &prevExp2div64);

        bool tryUpdateAnBn(Num &radius2);

        void placeCheckpoint();

        bool tryAppendPeriodCandidate(Num &minZRadius, Num radius2);
        SpecialCenterType resolveSpecialCenterType() const;

        void applyFormula();

        void stepOnceOptimal(int32_t &prevExp2div64, SpecialCenterType specialCenterType);

        RFFResult tryBuildReturnMap(itt::ref p, const complex<dex> &aP, const complex<dex> &bP,
                                    const complex<dex> &zP);

        RFFResult tryPromoteReturnMap(itt::ref p, const complex<dex> &aP, const complex<dex> &bP,
                                      const complex<dex> &zP);

        RFFResult buildReturnMapPoly(itt::ref p, int deg, int64_t shiftLimbs, int64_t buildExp10,
                                     const complex<dex> &aP, const complex<dex> &bP);

        RFFResult promoteReturnMapPoly(int parentIdx, itt::ref m, int deg, int64_t shiftLimbs,
                                       const complex<dex> &aP);

        void emitReturnMapInterior(int lvl, const complex_dd_dex &uDD, const complex<dex> &uDex,
                                   double compressionThreshold, RefProcessor &processor);

        bool tryExecuteReturnMapJump(int lvl, const complex<dex> &preA, const complex<dex> &preB,
                                     const complex<dex> &fpgBn1, const dex &bailoutSqrDex, double compressionThreshold,
                                     RefProcessor &processor, int32_t &prevExp2div64);
    };

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    dex MB2ReferenceGenerator<Num, FnRefCalc>::toDex(const Num &v) {
        if constexpr (std::is_same_v<Num, dex>) {
            dex out = v;
            out.normalize();
            return out;
        } else if constexpr (std::is_same_v<Num, fex>) {
            if (v.mantissa == 0.0f) {
                return dex::ZERO;
            }
            dex out{static_cast<int64_t>(v.exp2), static_cast<double>(v.mantissa)};
            out.normalize();
            return out;
        } else {
            dex out(static_cast<double>(v));
            out.normalize();
            return out;
        }
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    complex<dex> MB2ReferenceGenerator<Num, FnRefCalc>::toComplexDex(const complex<Num> &v) {
        return {toDex(v.re), toDex(v.im)};
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    Num MB2ReferenceGenerator<Num, FnRefCalc>::fromDex(dex v) {
        v.normalize();
        if (v.mantissa == 0.0) {
            return Num(0);
        }
        if constexpr (std::is_same_v<Num, dex>) {
            return v;
        } else if constexpr (std::is_same_v<Num, fex>) {
            const int64_t clamped = std::clamp<int64_t>(v.exp2, -(1LL << 28), (1LL << 28));
            fex out{static_cast<int32_t>(clamped), static_cast<float>(v.mantissa)};
            out.normalize();
            return out;
        } else if constexpr (std::is_same_v<Num, double>) {
            if (v.exp2 > 1000) {
                return v.mantissa > 0.0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
            }
            if (v.exp2 < -1000) {
                return 0.0;
            }
            return std::ldexp(v.mantissa, static_cast<int>(v.exp2));
        } else {
            static_assert(std::is_same_v<Num, float>);
            if (v.exp2 > 120) {
                return v.mantissa > 0.0 ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
            }
            if (v.exp2 < -120) {
                return 0.0f;
            }
            return static_cast<float>(std::ldexp(v.mantissa, static_cast<int>(v.exp2)));
        }
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    complex<Num> MB2ReferenceGenerator<Num, FnRefCalc>::fromComplexDex(const complex<dex> &v) {
        return {fromDex(v.re), fromDex(v.im)};
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    complex<dex> MB2ReferenceGenerator<Num, FnRefCalc>::normalizeC(complex<dex> v) {
        v.re.normalize();
        v.im.normalize();
        return v;
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    dex MB2ReferenceGenerator<Num, FnRefCalc>::dexSqrt(dex v) {
        v.normalize();
        if (v.mantissa <= 0.0) {
            return dex::ZERO;
        }
        if (v.exp2 & 1LL) {
            v.exp2 -= 1;
            v.mantissa *= 2.0;
        }
        dex out{v.exp2 >> 1, std::sqrt(v.mantissa)};
        out.normalize();
        return out;
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    dex MB2ReferenceGenerator<Num, FnRefCalc>::dexNorm(const complex<dex> &v) {
        dex n2 = v.norm_sqr();
        n2.normalize();
        return dexSqrt(n2);
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    double MB2ReferenceGenerator<Num, FnRefCalc>::dexLog10(dex v) {
        v.normalize();
        if (v.mantissa <= 0.0) {
            return -1e30;
        }
        return rff_math::log10(v);
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    double MB2ReferenceGenerator<Num, FnRefCalc>::dexLog2(dex v) {
        v.normalize();
        if (v.mantissa <= 0.0) {
            return -1e30;
        }
        return static_cast<double>(v.exp2) + std::log2(v.mantissa);
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::setPowerOfTwo64(fixed_point_decimal &dst, const int64_t exp2div64,
                                                                const int64_t shiftLimbs) {
        setPowerOfTwoBits(dst, exp2div64, shiftLimbs * 64);
    }

    // Sets dst = 2^(-negLog2) exactly at exp2div64 < 0.
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::setPowerOfTwoBits(fixed_point_decimal &dst, const int64_t exp2div64,
                                                                  const int64_t negLog2) {
        dst.set_exp2div64(exp2div64, false);
        const int64_t totalBits = -64 * exp2div64 - negLog2;
        if (totalBits < 0) {
            dst.zero();
            return;
        }
        const int64_t limbIdx = totalBits >> 6;
        const unsigned bitIdx = static_cast<unsigned>(totalBits & 63);
        const int64_t reqSize = limbIdx + 1;
        dst.try_realloc_inc(reqSize, false);
        mpn_zero(dst.data, limbIdx);
        dst.data[limbIdx] = (mp_limb_t{1} << bitIdx);
        dst.size = reqSize;
    }

    // Reinterprets src * 2^(64 * shiftLimbs) at targetExp2div64 = src.exp2div64 + shiftLimbs without losing bits.
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::rescaleUpByShiftLimbs(fixed_point_decimal &dst,
                                                                      const fixed_point_decimal &src,
                                                                      const int64_t shiftLimbs) {
        const int64_t targetExp2div64 = src.exp2div64 + shiftLimbs;
        const int64_t absSize = std::abs(src.size);
        dst.exp2div64 = targetExp2div64;
        dst.off = -targetExp2div64;
        if (absSize == 0) {
            dst.try_realloc_inc(1, false);
            dst.data = dst.raw + dst.off;
            dst.size = 0;
            return;
        }
        dst.try_realloc_inc(absSize, false);
        dst.data = dst.raw + dst.off;
        mpn_copyi(dst.data, src.data, absSize);
        dst.size = src.size;
    }

    // Computes dst = src * 2^(shiftBits) at targetExp2div64 < 0 with exact bit shifting.
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::rescaleByBitsToExp(fixed_point_decimal &dst,
                                                                   const fixed_point_decimal &src,
                                                                   const int64_t shiftBits,
                                                                   const int64_t targetExp2div64) {
        dst.set_exp2div64(targetExp2div64, false);
        const int64_t absSize = std::abs(src.size);
        if (absSize == 0) {
            return;
        }
        const int64_t netBits = 64 * (src.exp2div64 - targetExp2div64) + shiftBits;
        if (netBits >= 0) {
            const int64_t limbShift = netBits >> 6;
            const unsigned bitShift = static_cast<unsigned>(netBits & 63);
            const int64_t maxSize = absSize + limbShift + (bitShift != 0 ? 1 : 0);
            dst.try_realloc_inc(maxSize, false);
            if (limbShift > 0) {
                mpn_zero(dst.data, limbShift);
            }
            int64_t outSize = absSize + limbShift;
            if (bitShift == 0) {
                mpn_copyi(dst.data + limbShift, src.data, absSize);
            } else {
                const mp_limb_t carry = mpn_lshift(dst.data + limbShift, src.data, absSize, bitShift);
                if (carry != 0) {
                    dst.data[outSize++] = carry;
                }
            }
            dst.size = (src.size < 0) ? -outSize : outSize;
        } else {
            const int64_t rBits = -netBits;
            const int64_t limbShift = rBits >> 6;
            const unsigned bitShift = static_cast<unsigned>(rBits & 63);
            if (limbShift >= absSize) {
                dst.size = 0;
                return;
            }
            const int64_t remLimbs = absSize - limbShift;
            dst.try_realloc_inc(remLimbs, false);
            int64_t outSize = remLimbs;
            if (bitShift == 0) {
                mpn_copyi(dst.data, src.data + limbShift, remLimbs);
            } else {
                mpn_rshift(dst.data, src.data + limbShift, remLimbs, bitShift);
                if (dst.data[outSize - 1] == 0) {
                    --outSize;
                }
            }
            dst.size = (src.size < 0) ? -outSize : outSize;
        }
    }

    // Swaps two fixed_point_complex instances directly without triggering move-assignment on moved-from raw pointers.
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::swapFixedPointComplex(fixed_point_complex &a,
                                                                      fixed_point_complex &b) noexcept {
        auto swapDec = [](fixed_point_decimal &x, fixed_point_decimal &y) noexcept {
            std::swap(x.raw, y.raw);
            std::swap(x.off, y.off);
            std::swap(x.data, y.data);
            std::swap(x.size, y.size);
            std::swap(x.alloc, y.alloc);
            std::swap(x.exp2div64, y.exp2div64);
        };
        swapDec(a.real, b.real);
        swapDec(a.imag, b.imag);
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    MB2ReferenceGenerator<Num, FnRefCalc>::MB2ReferenceGenerator(const ParallelRenderState &state,
                                                                 const FrtGeneralSettings &generalSettings,
                                                                 const FrtReferenceSettings &refSettings,
                                                                 const int32_t exp10, const size_t refInitialCapacity,
                                                                 dex dcMax, FnRefCalc &&fnRefCalc) :
        state(state), generalSettings(generalSettings), refSettings(refSettings),
        cOrig(refSettings.center.create_variant(exp10)), exp10(exp10), refInitialCapacity(refInitialCapacity),
        dcMax(std::move(dcMax)), fnRefCalc(std::move(fnRefCalc)) {}

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::syncReference(const JuliaProjection *projection) {
        auto exportPoint = [&] {
            if constexpr (std::is_same_v<Num, dex>) {
                if (projection) {
                    z0 = projection->high;
                    z0Lo = projection->low;
                    return;
                }
            }
            if constexpr (USE_HIGH_PREC_LO) {
                z.real.export_with_lo<Num>(z0.re, z0Lo.re);
                z.imag.export_with_lo<Num>(z0.im, z0Lo.im);
            } else {
                z0 = static_cast<complex<Num>>(z);
            }
        };

        const auto &[refSyncInterval, refSyncRadiusPower] = refSettings.sync;
        if (refSyncRadiusPower == 0 || refSyncInterval <= 1) {
            exportPoint();
        } else {
            const complex<Num> next = z0 * z0 + c0;
            const Num radius2 = next.norm_sqr();


            if (radius2 < refSyncRadius2 || refIteration % refSyncInterval == 0) {
                exportPoint();
            } else {
                z0 = next.try_normalized_value();
                if constexpr (USE_HIGH_PREC_LO) {
                    // Store exact GMP residual (z - z0) in z0Lo so 106-bit MPA/AT stays exact without altering z0.
                    if constexpr (std::is_same_v<Num, dex>) {
                        const dd_dex diffRe = (projection ? dd_dex::fromDexWithLo(projection->high.re, projection->low.re)
                                                        : dd_dex::fromFpd(z.real)) - dd_dex::fromDex(z0.re);
                        const dd_dex diffIm = (projection ? dd_dex::fromDexWithLo(projection->high.im, projection->low.im)
                                                        : dd_dex::fromFpd(z.imag)) - dd_dex::fromDex(z0.im);
                        const int64_t shRe = diffRe.exp2 - z0.re.exp2;
                        const int64_t shIm = diffIm.exp2 - z0.im.exp2;
                        z0Lo = {diffRe.isZero() || shRe <= -1074 || shRe >= 1020
                                        ? 0.0
                                        : std::ldexp(diffRe.hi + diffRe.lo, static_cast<int>(shRe)),
                                diffIm.isZero() || shIm <= -1074 || shIm >= 1020
                                        ? 0.0
                                        : std::ldexp(diffIm.hi + diffIm.lo, static_cast<int>(shIm))};
                    } else {
                        const dd_dex diffRe = dd_dex::fromFpd(z.real) - dd_dex::fromDouble(z0.re);
                        const dd_dex diffIm = dd_dex::fromFpd(z.imag) - dd_dex::fromDouble(z0.im);
                        z0Lo = {diffRe.toDouble(), diffIm.toDouble()};
                    }
                }
            }
        }
    }
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::updatePrecision(int32_t &prevExp2div64) {
        const int32_t currentExp10 = std::min(-1, exp10 + static_cast<int>(rff_math::log10Approx(fzgAn.max())));
        const int32_t exp2div64 = fixed_point_decimal::exp10_to_exp2div64(currentExp10);
        if (prevExp2div64 != exp2div64) {
            if (!juliaSession || !juliaSession->pending())
                z.set_exp10(currentExp10);
            c = cOrig;
            c.set_exp10(currentExp10);
            for (auto &temp: temps) {
                temp.set_exp10(currentExp10, false);
            }
            prevExp2div64 = exp2div64;
        }
    }
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    bool MB2ReferenceGenerator<Num, FnRefCalc>::tryUpdateAnBn(Num &radius2) {
        if constexpr (rff_math::is_exponent<Num>) {
            complex<Num> z0Norm = z0;
            z0Norm.re.normalize();
            z0Norm.im.normalize();
            radius2 = z0Norm.norm_sqr();
            radius2.normalize();
        } else {
            radius2 = z0.norm_sqr();
        }
        const complex<dex> z0Dex = toComplexDex(z0);
        const dex r2Dex = toDex(radius2);
        const complex<dex> z0TwoDex = (z0Dex * dex(2.0)).try_normalized_value();
        complex<dex> fpgBnTemp = (fpgBn * z0TwoDex + dex::ONE).try_normalized_value();
        const dex bMax = fpgBnTemp.max();
        dex fpgRadius = bMax * dcMax;
        fpgRadius.try_normalize();

        if (refIteration > 0 && !bMax.is_zero()) {
            const bool stopping = (fpgRadius > r2Dex);
            if (stopping || fpgFrontier.empty() || r2Dex < bMax * fpgMinTauThresh) {
                const dex tau = r2Dex.mantissa > 0.0 ? (r2Dex / bMax) : dex::ZERO;
                const double log10Tau = tau.mantissa > 0.0 ? dexLog10(tau) : -1e30;
                const double minDelta = stopping ? 0.0 : 0.05;
                if (fpgFrontier.empty() || log10Tau < fpgMinLog10Tau - minDelta) {
                    fpgFrontier.push_back(FpgPeriodEntry{refIteration, log10Tau});
                    fpgMinLog10Tau = log10Tau;
                    fpgMinTauThresh = tau.mantissa > 0.0 ? (tau * dex(0.8912509381337456)) : dex::ZERO;
                    fpgMinTauThresh.try_normalize();
                }
            }
            if (stopping) {
                return false;
            }
        }
        if (refIteration > 0) {
            fzgAn = (fzgAn * z0TwoDex).try_normalized_value();
            fzgAnPartition = (fzgAnPartition * z0TwoDex).try_normalized_value();
        }
        fpgBn = fpgBnTemp;
        return true;
    }
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::placeCheckpoint() {
        if (juliaSession)
            juliaSession->settle(z);
        checkpoints.emplace_back(z, refIteration, fzgAnPartition);
        fzgAnPartition = complex<dex>::ONE;
        lastCheckpointIter = refIteration;
    }
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    bool MB2ReferenceGenerator<Num, FnRefCalc>::tryAppendPeriodCandidate(Num &minZRadius, Num radius2) {
        if (refIteration > 0 && minZRadius > radius2) {
            minZRadius = radius2;
            periodArray.push_back(refIteration);
            return true;
        }
        return false;
    }
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    SpecialCenterType MB2ReferenceGenerator<Num, FnRefCalc>::resolveSpecialCenterType() const {
        if (c.imag.size == 0 && c.real.compare(-2) == 0) {
            return SpecialCenterType::M2;
        }

        if (c.real.size == 0 && c.imag.compare_abs(1) == 0) {
            return SpecialCenterType::PM1I;
        }
        return SpecialCenterType::NONE;
    }
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::applyFormula() {

        fixed_point_complex::sqr(z, z, temps, sqrTp.get());
        fixed_point_complex::add(z, z, c);
    }
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::stepOnceOptimal(int32_t &prevExp2div64,
                                                                const SpecialCenterType specialCenterType) {

        switch (specialCenterType) {
            using enum SpecialCenterType;
            case NONE:
                // single-threaded for this method
                updatePrecision(prevExp2div64);
                if constexpr (std::is_same_v<Num, dex>) {
                    if (juliaSession) {
                        JuliaProjection out;
                        if (juliaSession->step(refIteration, z, c, out)) {
                            syncReference(&out);
                            break;
                        }
                        if (juliaSession->trySquare(z)) {
                            fixed_point_complex::add(z, z, c);
                            syncReference();
                            break;
                        }
                    }
                }
                applyFormula();
                syncReference();
                break;
            case M2: {
                // The final checkpoint can be saved between partition boundaries.
                if (refIteration == 0) {
                    z.set_exp10(-1);
                    z.real.set(-2, true);
                    z0 = complex<Num>(Num(-2), Num(0));
                } else if (refIteration == 1) {
                    z.real.set(2, true);
                    z0 = complex<Num>(Num(2), Num(0));
                }
                break;
            }
            case PM1I: {
                if (refIteration == 0)
                    z.set_exp10(-1);
                const auto [re, im] = imaginaryUnitOrbit(refIteration + 1, c.imag.sgn());
                z.real.set(re, true);
                z.imag.set(im, true);
                z0 = complex<Num>(Num(re), Num(im));
                break;
            }
        }
    }

    // Fast dex probe at period p to decide if a return-map Taylor polynomial pays off before spending GMP work.
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    RFFResult MB2ReferenceGenerator<Num, FnRefCalc>::tryBuildReturnMap(const itt::ref p, const complex<dex> &aP,
                                                                       const complex<dex> &bP,
                                                                       const complex<dex> &zP) {
        if (rmPrefixCapped || p >= rmHistoryDex.size()) {
            return RFFResult::SUCCESS;
        }
        const double log10A = dexLog10(dexNorm(aP));
        if (log10A < 14.0) {
            return RFFResult::SUCCESS;
        }
        const complex<dex> w1 = normalizeC(aP * zP);
        const double w1Norm = static_cast<double>(dexNorm(w1));
        if (w1Norm > 2.2) {
            return RFFResult::SUCCESS;
        }

        const dex two(2.0);
        const complex<dex> aPNormC = normalizeC(aP);
        const complex<dex> bPNormC = normalizeC(bP);
        dex aPNorm2 = aPNormC.norm_sqr();
        aPNorm2.normalize();
        const complex<dex> invAP = normalizeC(complex<dex>{aPNormC.re / aPNorm2, -aPNormC.im / aPNorm2});
        complex<dex> w = w1;
        complex<dex> probeB = bPNormC;
        double maxW = std::max(w1Norm, 1e-6);
        uint32_t predM = 1;
        constexpr uint32_t MAX_PROBE_M = 20000;

        // Track complex z_kp and B_kp directly so probeB matches the real FPG recurrence without triangle-inequality blowup.
        for (uint32_t m = 2; m <= MAX_PROBE_M; ++m) {
            const complex<dex> zEst = normalizeC(w * invAP);
            dex zEstR2 = zEst.norm_sqr();
            zEstR2.normalize();
            const complex<dex> b1Est = normalizeC(normalizeC(probeB * zEst * two) + dex::ONE);
            dex fpgCheck = b1Est.max() * dcMax;
            fpgCheck.normalize();
            if (fpgCheck > zEstR2) {
                break;
            }
            const complex<dex> wNext = normalizeC(normalizeC(w * w) + w1);
            const double wn = static_cast<double>(dexNorm(wNext));
            if (wn > 2.5) {
                break;
            }
            if (wn > maxW) {
                maxW = wn;
            }
            probeB = normalizeC(normalizeC(probeB * w * two) + bPNormC);
            w = wNext;
            predM = m;
        }

        // True convergence ratio rho = |u_max| * max(|A_p|, 2 * max_{k<p}(|A_k|/|z_k|)) from nearest interior singularity.
        const double log10SingInv = std::max(log10A, dexLog10(rmRunningMaxAOverR) + 0.301029995663981);
        const double log10Rho = std::log10(4.0 * maxW * maxW) - 2.0 * log10A + log10SingInv;
        if (log10Rho > -12.0) {
            return RFFResult::SUCCESS;
        }
        const double digitsPerDeg = -log10Rho;
        const double targetDigits = std::max(30.0, static_cast<double>(-exp10) - 2.0 * log10A + 25.0);
        const int deg = std::max(2, 1 + static_cast<int>(std::ceil(targetDigits / digitsPerDeg)));
        const int maxDeg = std::clamp<int>(refSettings.returnMapMaxDegree,
                                           FrtReferenceSettings::MIN_RETURN_MAP_DEGREE,
                                           FrtReferenceSettings::MAX_RETURN_MAP_DEGREE);
        if (deg > maxDeg) {
            return RFFResult::SUCCESS;
        }

        const uint32_t minBeneficialM = static_cast<uint32_t>(std::ceil(2.0 + 0.9 * deg));
        if (predM < minBeneficialM) {
            return RFFResult::SUCCESS;
        }

        const double maxULog2 = std::log2(32.0 * maxW * maxW) - 2.0 * (log10A / 0.301029995663981);
        const int64_t shiftLimbs = static_cast<int64_t>(std::floor(-maxULog2 / 64.0));
        if (shiftLimbs < 1) {
            return RFFResult::SUCCESS;
        }

        const int64_t buildExp10 = static_cast<int64_t>(exp10) - 25;
        const int64_t initExp2div64 = fixed_point_decimal::exp10_to_exp2div64(buildExp10);
        if (-initExp2div64 <= shiftLimbs + 1) {
            return RFFResult::SUCCESS;
        }

        return buildReturnMapPoly(p, deg, shiftLimbs, buildExp10, aP, bP);
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    RFFResult MB2ReferenceGenerator<Num, FnRefCalc>::buildReturnMapPoly(const itt::ref p, const int deg,
                                                                        const int64_t shiftLimbs,
                                                                        const int64_t buildExp10,
                                                                        const complex<dex> &aP,
                                                                        const complex<dex> &bP) {
        std::vector<fixed_point_complex> P(deg + 1);
        P[0] = cOrig.create_variant(buildExp10);
        const int64_t initExp2div64 = P[0].real.exp2div64;
        P[1] = fixed_point_complex(0.0, 0.0, buildExp10);
        setPowerOfTwo64(P[1].real, initExp2div64, shiftLimbs);
        P[1].imag.zero();
        for (int k = 2; k <= deg; ++k) {
            P[k] = fixed_point_complex(0.0, 0.0, buildExp10);
        }

        fixed_point_complex cBuild = cOrig.create_variant(buildExp10);
        const uint64_t initAlloc = static_cast<uint64_t>(-initExp2div64 * 2 + 4);
        for (auto &pk : P) {
            pk.try_realloc_inc(initAlloc);
        }
        cBuild.try_realloc_inc(initAlloc);

        complex<dex> buildA = complex<dex>::ONE;
        // Track B_rem(u) = dF/dc|_{z1 fixed} = b0 + b1*uTilde + b2*uTilde^2 in 106-bit dd_dex for exact MPA jumps.
        std::array<complex_dd_dex, 3> bRemDD{complex_dd_dex::ZERO, complex_dd_dex::ZERO, complex_dd_dex::ZERO};
        int64_t prevExp2div64 = initExp2div64;
        const dex two(2.0);

        const uint64_t estWork = static_cast<uint64_t>(p) * static_cast<uint64_t>(deg) *
                                 static_cast<uint64_t>(std::max<int64_t>(1, -initExp2div64));
        const uint32_t maxThreads = std::min<uint32_t>(generalSettings.threads, 64u);
        const itt::ref minChunkSteps = std::max<itt::ref>(128, static_cast<itt::ref>(8 * deg));
        const uint32_t maxChunksByLen = (p > 1) ? static_cast<uint32_t>((p - 1) / minChunkSteps) : 0u;
        const uint32_t numChunks = std::min<uint32_t>(maxThreads, maxChunksByLen);
        const bool useParallelBuild = (numChunks >= 2 && deg >= 2 && estWork >= 120000ULL);

        if (!useParallelBuild) {
            fixed_point_complex acc(0.0, 0.0, buildExp10);
            fixed_point_complex term(0.0, 0.0, buildExp10);
            auto bTemps = fixed_point_complex::create_temps(buildExp10);
            acc.try_realloc_inc(initAlloc);
            term.try_realloc_inc(initAlloc);

            for (itt::ref step = 1; step < p; ++step) {
                if (step % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0 && state.interruptRequested()) {
                    return RFFResult::TERMINATED;
                }
                const complex_dd_dex zStepDD = complex_dd_dex::fromFpc(P[0]);
                const complex_dd_dex c1StepDD = complex_dd_dex::fromFpc(P[1]);
                const complex_dd_dex c2StepDD = deg >= 2 ? complex_dd_dex::fromFpc(P[2]) : complex_dd_dex::ZERO;
                const complex<dex> zStepDex = zStepDD.toComplex<dex>();
                // Advance derivative to A_{step+1} before tapering precision so cBuild is never over-truncated at deep near-zeros.
                buildA = normalizeC(buildA * zStepDex * two);
                const int64_t currExp10 =
                        std::min<int64_t>(-1, buildExp10 + static_cast<int64_t>(rff_math::log10Approx(buildA.max())));
                const int64_t currExp2div64 = fixed_point_decimal::exp10_to_exp2div64(currExp10);
                if (currExp2div64 != prevExp2div64) {
                    for (auto &pk : P) {
                        pk.real.set_exp2div64(currExp2div64, true);
                        pk.imag.set_exp2div64(currExp2div64, true);
                    }
                    cBuild = cOrig;
                    cBuild.real.set_exp2div64(currExp2div64, true);
                    cBuild.imag.set_exp2div64(currExp2div64, true);
                    acc.real.set_exp2div64(currExp2div64, false);
                    acc.imag.set_exp2div64(currExp2div64, false);
                    term.real.set_exp2div64(currExp2div64, false);
                    term.imag.set_exp2div64(currExp2div64, false);
                    for (auto &t : bTemps) {
                        t.set_exp2div64(currExp2div64, false);
                    }
                    prevExp2div64 = currExp2div64;
                }

                // Update B_rem(u) <- 2 * P(u) * B_rem(u) + 1 truncated to degree 2 in uTilde (106-bit dd_dex).
                bRemDD[2] = (zStepDD * bRemDD[2] + c1StepDD * bRemDD[1] + c2StepDD * bRemDD[0]).mul2();
                bRemDD[1] = (zStepDD * bRemDD[1] + c1StepDD * bRemDD[0]).mul2();
                bRemDD[0] = (zStepDD * bRemDD[0]).mul2() + dd_dex::ONE;

                // Update coefficients k = deg down to 1 in-place via symmetric convolution.
                for (int k = deg; k >= 1; --k) {
                    if (P[k].is_zero()) {
                        acc.zero();
                    } else {
                        fixed_point_complex::mul(acc, P[0], P[k], bTemps, nullptr);
                        fixed_point_complex::dbl(acc, acc);
                    }
                    const int half = (k - 1) / 2;
                    for (int j = 1; j <= half; ++j) {
                        if (!P[j].is_zero() && !P[k - j].is_zero()) {
                            fixed_point_complex::mul(term, P[j], P[k - j], bTemps, nullptr);
                            fixed_point_complex::dbl(term, term);
                            fixed_point_complex::add(acc, acc, term);
                        }
                    }
                    if ((k & 1) == 0 && !P[k / 2].is_zero()) {
                        fixed_point_complex::sqr(term, P[k / 2], bTemps, nullptr);
                        fixed_point_complex::add(acc, acc, term);
                    }
                    swapFixedPointComplex(P[k], acc);
                }

                fixed_point_complex::sqr(P[0], P[0], bTemps, nullptr);
                fixed_point_complex::add(P[0], P[0], cBuild);
            }
        } else {
            // Parallel Prefix Jet Composition: lock-free chunked jet propagation with staggered pipelined start.
            double realMulsPerStep = 2.0;
            for (int k = 1; k <= deg; ++k) {
                realMulsPerStep += 3.0 + 3.0 * static_cast<double>((k - 1) / 2);
                if ((k & 1) == 0) {
                    realMulsPerStep += 2.0;
                }
            }
            const double n0 = static_cast<double>(-initExp2div64);
            const int64_t endExp10Est =
                    std::min<int64_t>(-1, buildExp10 + static_cast<int64_t>(rff_math::log10Approx(aP.max())));
            const double n1 = static_cast<double>(-fixed_point_decimal::exp10_to_exp2div64(endExp10Est));
            const double gamma = 1.0 - 2.0 / realMulsPerStep;
            const double geomDenom = 1.0 - std::pow(gamma, static_cast<double>(numChunks));

            // Balance both staggered launch latency (geometric ratio) and dynamic limb tapering (cubic integral).
            std::vector<itt::ref> tBounds(numChunks + 1);
            tBounds[0] = 1;
            tBounds[numChunks] = p;
            for (uint32_t i = 1; i < numChunks; ++i) {
                const double frac = (1.0 - std::pow(gamma, static_cast<double>(i))) / geomDenom;
                double s = frac;
                if (std::fabs(n1 - n0) >= 0.5) {
                    const double n0Cube = n0 * n0 * n0;
                    const double n1Cube = n1 * n1 * n1;
                    s = (std::cbrt(n0Cube + frac * (n1Cube - n0Cube)) - n0) / (n1 - n0);
                }
                const itt::ref rawT = 1 + static_cast<itt::ref>(std::llround(s * static_cast<double>(p - 1)));
                tBounds[i] = std::clamp<itt::ref>(rawT, tBounds[i - 1] + 1, p - static_cast<itt::ref>(numChunks - i));
            }

            struct ChunkResult {
                int64_t endExp2div64 = -1;
                int64_t scaleBits = 0;
                std::vector<fixed_point_complex> Q{};
                std::array<complex_dd_dex, 3> bRemLocal{complex_dd_dex::ZERO, complex_dd_dex::ZERO,
                                                        complex_dd_dex::ZERO};
            };

            std::vector<ChunkResult> chunks(numChunks);
            std::atomic<bool> aborted{false};

            auto runChunk = [&](const uint32_t ci, fixed_point_complex zInit, complex<dex> localA,
                                const int64_t startExp2div64) {
                const itt::ref tStart = tBounds[ci];
                const itt::ref tEnd = tBounds[ci + 1];
                int64_t scaleBits = shiftLimbs * 64;
                if (ci > 0) {
                    const double log2Ai = dexLog2(dexNorm(localA));
                    int64_t b = shiftLimbs * 64 - (log2Ai > -1e20 ? static_cast<int64_t>(std::llround(log2Ai)) : 0);
                    const int64_t maxSafeB = -64 * startExp2div64 - 64;
                    if (b > maxSafeB) {
                        b = maxSafeB;
                    }
                    scaleBits = b;
                }

                const uint64_t localAlloc = static_cast<uint64_t>(-startExp2div64 * 2 + 4);
                std::vector<fixed_point_complex> Q(deg + 1);
                Q[0] = std::move(zInit);
                Q[0].try_realloc_inc(localAlloc);
                Q[1].real.set_exp2div64(startExp2div64, false);
                Q[1].imag.set_exp2div64(startExp2div64, false);
                Q[1].try_realloc_inc(localAlloc);
                setPowerOfTwoBits(Q[1].real, startExp2div64, scaleBits);
                for (int k = 2; k <= deg; ++k) {
                    Q[k].real.set_exp2div64(startExp2div64, false);
                    Q[k].imag.set_exp2div64(startExp2div64, false);
                    Q[k].try_realloc_inc(localAlloc);
                }

                fixed_point_complex cLocal = cOrig;
                cLocal.real.set_exp2div64(startExp2div64, true);
                cLocal.imag.set_exp2div64(startExp2div64, true);
                cLocal.try_realloc_inc(localAlloc);

                fixed_point_complex acc{};
                fixed_point_complex term{};
                acc.real.set_exp2div64(startExp2div64, false);
                acc.imag.set_exp2div64(startExp2div64, false);
                term.real.set_exp2div64(startExp2div64, false);
                term.imag.set_exp2div64(startExp2div64, false);
                acc.try_realloc_inc(localAlloc);
                term.try_realloc_inc(localAlloc);

                std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> wTemps{};
                for (auto &t : wTemps) {
                    t.set_exp2div64(startExp2div64, false);
                    t.try_realloc_inc(localAlloc, false);
                }

                std::array<complex_dd_dex, 3> bRemLocal{complex_dd_dex::ZERO, complex_dd_dex::ZERO,
                                                        complex_dd_dex::ZERO};
                int64_t localPrevExp2div64 = startExp2div64;

                for (itt::ref step = tStart; step < tEnd; ++step) {
                    if (step % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0 &&
                        (aborted.load(std::memory_order_relaxed) || state.interruptRequested())) {
                        aborted.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const complex_dd_dex zStepDD = complex_dd_dex::fromFpc(Q[0]);
                    const complex_dd_dex c1StepDD = complex_dd_dex::fromFpc(Q[1]);
                    const complex_dd_dex c2StepDD = deg >= 2 ? complex_dd_dex::fromFpc(Q[2]) : complex_dd_dex::ZERO;
                    const complex<dex> zStepDex = zStepDD.toComplex<dex>();
                    // Advance localA to A_{step+1} before tapering precision so cLocal is never over-truncated at deep near-zeros.
                    localA = normalizeC(localA * zStepDex * two);
                    const int64_t currExp10 =
                            std::min<int64_t>(-1, buildExp10 + static_cast<int64_t>(rff_math::log10Approx(localA.max())));
                    const int64_t currExp2div64 = fixed_point_decimal::exp10_to_exp2div64(currExp10);
                    if (currExp2div64 != localPrevExp2div64) {
                        for (auto &qk : Q) {
                            qk.real.set_exp2div64(currExp2div64, true);
                            qk.imag.set_exp2div64(currExp2div64, true);
                        }
                        cLocal = cOrig;
                        cLocal.real.set_exp2div64(currExp2div64, true);
                        cLocal.imag.set_exp2div64(currExp2div64, true);
                        acc.real.set_exp2div64(currExp2div64, false);
                        acc.imag.set_exp2div64(currExp2div64, false);
                        term.real.set_exp2div64(currExp2div64, false);
                        term.imag.set_exp2div64(currExp2div64, false);
                        for (auto &t : wTemps) {
                            t.set_exp2div64(currExp2div64, false);
                        }
                        localPrevExp2div64 = currExp2div64;
                    }

                    bRemLocal[2] = (zStepDD * bRemLocal[2] + c1StepDD * bRemLocal[1] + c2StepDD * bRemLocal[0]).mul2();
                    bRemLocal[1] = (zStepDD * bRemLocal[1] + c1StepDD * bRemLocal[0]).mul2();
                    bRemLocal[0] = (zStepDD * bRemLocal[0]).mul2() + dd_dex::ONE;

                    for (int k = deg; k >= 1; --k) {
                        if (Q[k].is_zero()) {
                            acc.zero();
                        } else {
                            fixed_point_complex::mul(acc, Q[0], Q[k], wTemps, nullptr);
                            fixed_point_complex::dbl(acc, acc);
                        }
                        const int half = (k - 1) / 2;
                        for (int j = 1; j <= half; ++j) {
                            if (!Q[j].is_zero() && !Q[k - j].is_zero()) {
                                fixed_point_complex::mul(term, Q[j], Q[k - j], wTemps, nullptr);
                                fixed_point_complex::dbl(term, term);
                                fixed_point_complex::add(acc, acc, term);
                            }
                        }
                        if ((k & 1) == 0 && !Q[k / 2].is_zero()) {
                            fixed_point_complex::sqr(term, Q[k / 2], wTemps, nullptr);
                            fixed_point_complex::add(acc, acc, term);
                        }
                        swapFixedPointComplex(Q[k], acc);
                    }

                    fixed_point_complex::sqr(Q[0], Q[0], wTemps, nullptr);
                    fixed_point_complex::add(Q[0], Q[0], cLocal);
                }

                chunks[ci].endExp2div64 = localPrevExp2div64;
                chunks[ci].scaleBits = scaleBits;
                chunks[ci].Q = std::move(Q);
                chunks[ci].bRemLocal = bRemLocal;
            };

            std::vector<std::jthread> workers;
            workers.reserve(numChunks - 1);

            // Stream exact scalar orbit z_t on the main thread, launching each chunk worker immediately at tBounds[i].
            fixed_point_complex zScalar = cOrig.create_variant(buildExp10);
            zScalar.try_realloc_inc(initAlloc);
            fixed_point_complex cScalar = cOrig.create_variant(buildExp10);
            cScalar.try_realloc_inc(initAlloc);
            auto sTemps = fixed_point_complex::create_temps(buildExp10);
            complex<dex> scalarA = complex<dex>::ONE;
            int64_t scalarPrevExp2div64 = initExp2div64;

            {
                fixed_point_complex z0Copy = zScalar;
                workers.emplace_back([&, zInit = std::move(z0Copy)]() mutable {
                    runChunk(0, std::move(zInit), complex<dex>::ONE, initExp2div64);
                });
            }

            uint32_t nextChunk = 1;
            const itt::ref lastStart = tBounds[numChunks - 1];
            for (itt::ref step = 1; step < lastStart; ++step) {
                if (step % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0 && state.interruptRequested()) {
                    aborted.store(true, std::memory_order_relaxed);
                    workers.clear();
                    return RFFResult::TERMINATED;
                }
                const complex<dex> zStepDex = static_cast<complex<dex>>(zScalar);
                scalarA = normalizeC(scalarA * zStepDex * two);
                const int64_t currExp10 =
                        std::min<int64_t>(-1, buildExp10 + static_cast<int64_t>(rff_math::log10Approx(scalarA.max())));
                const int64_t currExp2div64 = fixed_point_decimal::exp10_to_exp2div64(currExp10);
                if (currExp2div64 != scalarPrevExp2div64) {
                    zScalar.real.set_exp2div64(currExp2div64, true);
                    zScalar.imag.set_exp2div64(currExp2div64, true);
                    cScalar = cOrig;
                    cScalar.real.set_exp2div64(currExp2div64, true);
                    cScalar.imag.set_exp2div64(currExp2div64, true);
                    for (auto &t : sTemps) {
                        t.set_exp2div64(currExp2div64, false);
                    }
                    scalarPrevExp2div64 = currExp2div64;
                }

                fixed_point_complex::sqr(zScalar, zScalar, sTemps, nullptr);
                fixed_point_complex::add(zScalar, zScalar, cScalar);

                if (step + 1 == tBounds[nextChunk]) {
                    if (nextChunk < numChunks - 1) {
                        const uint32_t ci = nextChunk;
                        fixed_point_complex zCopy = zScalar;
                        const complex<dex> aCopy = scalarA;
                        const int64_t expCopy = scalarPrevExp2div64;
                        workers.emplace_back([&, ci, zInit = std::move(zCopy), aCopy, expCopy]() mutable {
                            runChunk(ci, std::move(zInit), aCopy, expCopy);
                        });
                    }
                    ++nextChunk;
                }
            }

            // Execute the final chunk directly on the main thread, then wait for all background workers.
            runChunk(numChunks - 1, std::move(zScalar), scalarA, scalarPrevExp2div64);
            workers.clear();

            if (aborted.load(std::memory_order_relaxed) || state.interruptRequested()) {
                return RFFResult::TERMINATED;
            }

            // Compose chunk jets Delta_{i+1}(u) = Phi_i(Delta_i(u) / S_i) mod u^(deg+1) via Brent-Kung composition.
            std::vector<fixed_point_complex> delta = std::move(chunks[0].Q);
            int64_t deltaExp = chunks[0].endExp2div64;
            bRemDD = chunks[0].bRemLocal;

            std::vector<fixed_point_complex> dScaled(deg + 1);
            std::vector<fixed_point_complex> rPoly(deg + 1);
            series_compose::Workspace compWs{};
            std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> cTemps{};

            for (uint32_t ci = 1; ci < numChunks; ++ci) {
                auto &ch = chunks[ci];
                const int64_t floorDiv64 =
                        ch.scaleBits >= 0 ? (ch.scaleBits >> 6) : -((-ch.scaleBits + 63) >> 6);
                const int64_t deltaShiftedExp = deltaExp + floorDiv64;
                const int64_t compExp = std::min<int64_t>({ch.endExp2div64, deltaShiftedExp, -1});
                const uint64_t compAlloc = static_cast<uint64_t>(-compExp * 2 + 4);

                dScaled[0].real.set_exp2div64(compExp, false);
                dScaled[0].imag.set_exp2div64(compExp, false);
                dScaled[0].zero();
                for (int k = 1; k <= deg; ++k) {
                    rescaleByBitsToExp(dScaled[k].real, delta[k].real, ch.scaleBits, compExp);
                    rescaleByBitsToExp(dScaled[k].imag, delta[k].imag, ch.scaleBits, compExp);
                    dScaled[k].try_realloc_inc(compAlloc);
                }
                if (ch.endExp2div64 != compExp) {
                    // Rescale Q[0] alongside Q[1..deg] so composeSeriesMod sees uniform exp2div64 across all coefficients.
                    for (int k = 0; k <= deg; ++k) {
                        ch.Q[k].real.set_exp2div64(compExp, true);
                        ch.Q[k].imag.set_exp2div64(compExp, true);
                    }
                }

                // Compose B_rem(u) <- Phi'_i(Delta_i(u)) * B_rem(u) + B_local_i(Delta_i(u) / S_i) mod u^3 in 106-bit dd_dex.
                const complex_dd_dex d1DD = complex_dd_dex::fromFpc(dScaled[1]);
                const complex_dd_dex d2DD = complex_dd_dex::fromFpc(dScaled[2]);
                const complex_dd_dex q1DD = complex_dd_dex::fromFpc(ch.Q[1]);
                const complex_dd_dex q2DD = complex_dd_dex::fromFpc(ch.Q[2]);
                const complex_dd_dex q3DD = deg >= 3 ? complex_dd_dex::fromFpc(ch.Q[3]) : complex_dd_dex::ZERO;
                const complex_dd_dex d1SqDD = d1DD * d1DD;
                const complex_dd_dex phiP0 = q1DD.mulPow2(ch.scaleBits);
                const complex_dd_dex phiP1 = (q2DD.mul2() * d1DD).mulPow2(ch.scaleBits);
                const complex_dd_dex phiP2 =
                        (q2DD.mul2() * d2DD + (q3DD * dd_dex::fromDouble(3.0)) * d1SqDD).mulPow2(ch.scaleBits);
                const complex_dd_dex bLoc0 = ch.bRemLocal[0];
                const complex_dd_dex bLoc1 = ch.bRemLocal[1] * d1DD;
                const complex_dd_dex bLoc2 = ch.bRemLocal[1] * d2DD + ch.bRemLocal[2] * d1SqDD;
                const complex_dd_dex newB2 = phiP0 * bRemDD[2] + phiP1 * bRemDD[1] + phiP2 * bRemDD[0] + bLoc2;
                const complex_dd_dex newB1 = phiP0 * bRemDD[1] + phiP1 * bRemDD[0] + bLoc1;
                const complex_dd_dex newB0 = phiP0 * bRemDD[0] + bLoc0;
                bRemDD = {newB0, newB1, newB2};

                for (int k = 0; k <= deg; ++k) {
                    rPoly[k].real.set_exp2div64(compExp, false);
                    rPoly[k].imag.set_exp2div64(compExp, false);
                    rPoly[k].try_realloc_inc(compAlloc);
                }
                for (auto &t : cTemps) {
                    t.set_exp2div64(compExp, false);
                    t.try_realloc_inc(compAlloc, false);
                }

                series_compose::composeSeriesMod(rPoly, ch.Q, deg, dScaled, deg, true, compExp, compAlloc, compWs,
                                                 cTemps);

                if (compExp != ch.endExp2div64) {
                    for (int k = 1; k <= deg; ++k) {
                        rPoly[k].real.set_exp2div64(ch.endExp2div64, true);
                        rPoly[k].imag.set_exp2div64(ch.endExp2div64, true);
                    }
                }
                for (int k = 1; k <= deg; ++k) {
                    swapFixedPointComplex(delta[k], rPoly[k]);
                }
                deltaExp = ch.endExp2div64;
            }

            P = std::move(delta);
            P[0] = std::move(chunks[numChunks - 1].Q[0]);
            prevExp2div64 = chunks[numChunks - 1].endExp2div64;
            if (P[0].real.exp2div64 != prevExp2div64) {
                P[0].real.set_exp2div64(prevExp2div64, true);
                P[0].imag.set_exp2div64(prevExp2div64, true);
            }
        }

        // Self-verify L0 P[0] against the main orbit z before accepting the base return-map polynomial.
        {
            const int64_t chkExp = std::min<int64_t>(prevExp2div64, z.real.exp2div64);
            fixed_point_complex zChk = z;
            zChk.real.set_exp2div64(chkExp, true);
            zChk.imag.set_exp2div64(chkExp, true);
            fixed_point_complex p0Chk = P[0];
            p0Chk.real.set_exp2div64(chkExp, true);
            p0Chk.imag.set_exp2div64(chkExp, true);
            fixed_point_complex diffChk{};
            diffChk.real.set_exp2div64(chkExp, false);
            diffChk.imag.set_exp2div64(chkExp, false);
            fixed_point_complex::sub(diffChk, p0Chk, zChk);
            const dex diffNorm = dexNorm(static_cast<complex<dex>>(diffChk));
            const double zLog10 = dexLog10(dexNorm(static_cast<complex<dex>>(z)));
            const double maxAllowedErrLog10 =
                    std::min(static_cast<double>(exp10) + dexLog10(dexNorm(aP)) + 6.0, zLog10 - 12.0);
            if (diffNorm.mantissa > 0.0 && dexLog10(diffNorm) > maxAllowedErrLog10) {
                return RFFResult::SUCCESS;
            }
        }

        ReturnMapPoly poly{};
        poly.period = p;
        poly.degree = deg;
        poly.shiftLimbs = shiftLimbs;
        poly.polyExp2div64 = prevExp2div64;
        poly.parentIdx = -1;
        poly.subSteps = p;
        poly.coeffs = std::move(P);
        poly.coeffsDex.resize(deg + 1);
        poly.coeffsDD.resize(deg + 1);
        for (int k = 0; k <= deg; ++k) {
            poly.coeffsDex[k] = static_cast<complex<dex>>(poly.coeffs[k]);
            poly.coeffsDD[k] = complex_dd_dex::fromFpc(poly.coeffs[k]);
        }
        poly.bRemCoeffsDD = bRemDD;
        poly.aPeriod = aP;
        poly.maxAOverR = rmRunningMaxAOverR;
        poly.maxBremOverR = rmRunningMaxBremOverR;
        poly.maxInvR2 = rmRunningMaxInvR2;
        poly.maxAOverMinCoord = rmRunningMaxAOverMinCoord;
        poly.prefixHasZeroCoord = rmPrefixHasZeroCoord;
        poly.zPrefixDex.assign(rmHistoryDex.begin(), rmHistoryDex.begin() + static_cast<std::ptrdiff_t>(p));
        poly.valid = true;
        rmStack.push_back(std::move(poly));

        rmHistoryDex.clear();
        rmHistoryDex.shrink_to_fit();
        (void)bP;
        return RFFResult::SUCCESS;
    }

    // Fast dex probe for hierarchical promotion F_{p_parent} -> F_{m * p_parent} at a deeper renormalization period.
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    RFFResult MB2ReferenceGenerator<Num, FnRefCalc>::tryPromoteReturnMap(const itt::ref p, const complex<dex> &aP,
                                                                         const complex<dex> &bP,
                                                                         const complex<dex> &zP) {
        if (rmStack.empty() || rmStack.size() >= MAX_RM_LEVELS || p <= rmStack.back().period) {
            return RFFResult::SUCCESS;
        }

        int parentIdx = -1;
        itt::ref m = 0;
        for (int idx = static_cast<int>(rmStack.size()) - 1; idx >= 0; --idx) {
            if (p > rmStack[idx].period && (p % rmStack[idx].period) == 0) {
                const itt::ref quot = p / rmStack[idx].period;
                if (quot >= 2 && quot <= MAX_PROMOTE_STEPS && quot <= (~itt::ref(0)) / rmStack[idx].period) {
                    parentIdx = idx;
                    m = quot;
                    break;
                }
            }
        }
        if (parentIdx < 0) {
            return RFFResult::SUCCESS;
        }

        const auto &parent = rmStack[parentIdx];
        const double log10A = dexLog10(dexNorm(aP));
        const double parentLog10A = dexLog10(dexNorm(parent.aPeriod));
        // Require a genuine deeper renormalization scale before promoting (skips shallow bulb multiples).
        if (log10A < parentLog10A + 2.5) {
            return RFFResult::SUCCESS;
        }

        const complex<dex> w1 = normalizeC(aP * zP);
        const double w1Norm = static_cast<double>(dexNorm(w1));
        if (w1Norm > 2.2) {
            return RFFResult::SUCCESS;
        }

        const dex two(2.0);
        const complex<dex> aPNormC = normalizeC(aP);
        const complex<dex> bPNormC = normalizeC(bP);
        dex aPNorm2 = aPNormC.norm_sqr();
        aPNorm2.normalize();
        const complex<dex> invAP = normalizeC(complex<dex>{aPNormC.re / aPNorm2, -aPNormC.im / aPNorm2});
        complex<dex> w = w1;
        complex<dex> probeB = bPNormC;
        double maxW = std::max(w1Norm, 1e-6);
        uint32_t predM = 1;
        constexpr uint32_t MAX_PROBE_M = 20000;

        // Track complex z_kp and B_kp directly so probeB matches the real FPG recurrence without triangle-inequality blowup.
        for (uint32_t step = 2; step <= MAX_PROBE_M; ++step) {
            const complex<dex> zEst = normalizeC(w * invAP);
            dex zEstR2 = zEst.norm_sqr();
            zEstR2.normalize();
            const complex<dex> b1Est = normalizeC(normalizeC(probeB * zEst * two) + dex::ONE);
            dex fpgCheck = b1Est.max() * dcMax;
            fpgCheck.normalize();
            if (fpgCheck > zEstR2) {
                break;
            }
            const complex<dex> wNext = normalizeC(normalizeC(w * w) + w1);
            const double wn = static_cast<double>(dexNorm(wNext));
            if (wn > 2.5) {
                break;
            }
            if (wn > maxW) {
                maxW = wn;
            }
            probeB = normalizeC(normalizeC(probeB * w * two) + bPNormC);
            w = wNext;
            predM = step;
        }

        // True convergence ratio rho = |u_max| * max(|A_p|, 2 * max_{k<p}(|A_k|/|z_k|)) from nearest interior singularity.
        const double log10SingInv = std::max(log10A, dexLog10(rmRunningMaxAOverR) + 0.301029995663981);
        const double log10Rho = std::log10(4.0 * maxW * maxW) - 2.0 * log10A + log10SingInv;
        if (log10Rho > -3.0) {
            return RFFResult::SUCCESS;
        }
        const double digitsPerDeg = -log10Rho;
        // Require |C_d * u^d| ~ |C_0| * rho^(d-1) <= 10^(exp10 + log10A - 14), targeting 20 guard digits when maxDeg allows.
        const double minRelDigits = std::max(16.0, static_cast<double>(-exp10) - 2.0 * log10A + 14.0);
        const double prefRelDigits = std::max(20.0, static_cast<double>(-exp10) - 2.0 * log10A + 20.0);
        const int minDeg = std::max(2, 1 + static_cast<int>(std::ceil(minRelDigits / digitsPerDeg)));
        const int prefDeg = std::max(minDeg, 1 + static_cast<int>(std::ceil(prefRelDigits / digitsPerDeg)));
        const int maxDeg = std::clamp<int>(refSettings.returnMapMaxDegree,
                                           FrtReferenceSettings::MIN_RETURN_MAP_DEGREE,
                                           FrtReferenceSettings::MAX_RETURN_MAP_DEGREE);
        const int deg = std::min(prefDeg, maxDeg);
        if (minDeg > maxDeg) {
            return RFFResult::SUCCESS;
        }

        const uint32_t minBeneficialM = static_cast<uint32_t>(std::ceil(2.0 + 1.2 * deg));
        if (predM < minBeneficialM) {
            return RFFResult::SUCCESS;
        }

        // Scale uTilde = 2^(64*shiftLimbs) * u so |uTilde| <= 0.85 on operating domain and |u| <= |u_sing| at uTilde = 1.
        const double maxULog2 = std::log2(32.0 * maxW * maxW) - 2.0 * (log10A / 0.301029995663981);
        const int64_t shiftLimbs = static_cast<int64_t>(std::floor(-maxULog2 / 64.0));
        if (shiftLimbs < parent.shiftLimbs) {
            return RFFResult::SUCCESS;
        }

        if (-parent.polyExp2div64 <= shiftLimbs + 1) {
            return RFFResult::SUCCESS;
        }

        return promoteReturnMapPoly(parentIdx, m, deg, shiftLimbs, aP);
    }

    // Promotes rmStack[parentIdx] by m compositions via Brent-Kung series composition (with parallel chunking for large m).
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    RFFResult MB2ReferenceGenerator<Num, FnRefCalc>::promoteReturnMapPoly(const int parentIdx, const itt::ref m,
                                                                          const int deg, const int64_t shiftLimbs,
                                                                          const complex<dex> &aP) {
        const auto &parent = rmStack[parentIdx];
        const int dp = parent.degree;
        const int64_t sp = parent.shiftLimbs;
        const int64_t deltaShift = shiftLimbs - sp;
        const dex two(2.0);
        const dex invSp{64 * sp, 1.0};
        const int64_t startExp = std::min<int64_t>(parent.polyExp2div64, -1);
        const double parentAllowedLog10 = static_cast<double>(exp10) + dexLog10(dexNorm(parent.aPeriod)) - 12.0;

        // Verifies that evaluating parent at uTilde stays inside its convergence radius and GMP accuracy budget.
        auto isParentStepSafe = [&](const complex<dex> &uTilde0) -> bool {
            const dex uNorm = dexNorm(uTilde0);
            if (uNorm > dex(0.85)) {
                return false;
            }
            dex uPow = dex::ONE;
            for (int k = 0; k < dp; ++k) {
                uPow = uPow * uNorm;
                uPow.normalize();
            }
            dex lastErr = dexNorm(parent.coeffsDex[dp]) * uPow;
            lastErr.normalize();
            dex prevErr = dex(4.0) * dexNorm(parent.coeffsDex[dp - 1]) * dexNorm(parent.coeffsDex[1]) * uPow;
            if (dp >= 3) {
                const dex cPrev2 = dexNorm(parent.coeffsDex[dp - 2]);
                if (cPrev2.mantissa > 0.0) {
                    const dex cPrev1 = dexNorm(parent.coeffsDex[dp - 1]);
                    const dex ratioErr = dex(4.0) * (cPrev1 * cPrev1 / cPrev2) * uPow;
                    if (ratioErr > prevErr) {
                        prevErr = ratioErr;
                    }
                }
            }
            prevErr.normalize();
            return dexLog10(std::max(lastErr, prevErr)) <= parentAllowedLog10;
        };

        // Advances a degree-d GMP jet Q and degree-2 106-bit dd_dex B_rem by one application of parent.
        auto advanceJetOnce = [&](std::vector<fixed_point_complex> &Q, std::array<complex_dd_dex, 3> &bRem,
                                  complex<dex> &localA, const std::vector<fixed_point_complex> &pCoeffs,
                                  std::vector<fixed_point_complex> &qEval, std::vector<fixed_point_complex> &uEval,
                                  std::vector<fixed_point_complex> &uTilde, std::vector<fixed_point_complex> &qNext,
                                  fixed_point_complex &sqrTerm, series_compose::Workspace &ws,
                                  std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> &wTemps,
                                  const int64_t curExp) -> bool {
            const int64_t evalExp = curExp - sp;
            const uint64_t alloc = static_cast<uint64_t>(-curExp * 2 + 4);
            const uint64_t evalAlloc = static_cast<uint64_t>(-evalExp * 2 + 4);

            for (auto &t : wTemps) {
                t.set_exp2div64(evalExp, false);
                t.try_realloc_inc(evalAlloc, false);
            }
            for (int k = 0; k <= deg; ++k) {
                qEval[k] = Q[k];
                qEval[k].real.set_exp2div64(evalExp, true);
                qEval[k].imag.set_exp2div64(evalExp, true);
            }
            series_compose::sqrSeriesMod(uEval, qEval, deg, 0, sqrTerm, wTemps);
            for (int k = 0; k <= deg; ++k) {
                rescaleUpByShiftLimbs(uTilde[k].real, uEval[k].real, sp);
                rescaleUpByShiftLimbs(uTilde[k].imag, uEval[k].imag, sp);
                uTilde[k].try_realloc_inc(alloc);
            }

            const complex_dd_dex u0DD = complex_dd_dex::fromFpc(uTilde[0]);
            if (!isParentStepSafe(u0DD.toComplex<dex>())) {
                return false;
            }

            // Propagate degree-2 106-bit B_rem(u) and localA through step z_{j*p} -> z_{j*p+1} -> z_{(j+1)*p}.
            const complex_dd_dex q0DD = complex_dd_dex::fromFpc(Q[0]);
            const complex_dd_dex q1DD = complex_dd_dex::fromFpc(Q[1]);
            const complex_dd_dex q2DD = deg >= 2 ? complex_dd_dex::fromFpc(Q[2]) : complex_dd_dex::ZERO;
            const complex_dd_dex u1DD = complex_dd_dex::fromFpc(uTilde[1]);
            const complex_dd_dex u2DD = deg >= 2 ? complex_dd_dex::fromFpc(uTilde[2]) : complex_dd_dex::ZERO;

            const complex_dd_dex b1_2 = (q0DD * bRem[2] + q1DD * bRem[1] + q2DD * bRem[0]).mul2();
            const complex_dd_dex b1_1 = (q0DD * bRem[1] + q1DD * bRem[0]).mul2();
            const complex_dd_dex b1_0 = (q0DD * bRem[0]).mul2() + dd_dex::ONE;

            complex_dd_dex pD1 = complex_dd_dex::ZERO;
            complex_dd_dex u0Pow = complex_dd_dex::ONE;
            for (int k = 1; k <= dp; ++k) {
                pD1 = pD1 + (parent.coeffsDD[k] * dd_dex::fromDouble(static_cast<double>(k))) * u0Pow;
                u0Pow = u0Pow * u0DD;
            }
            complex_dd_dex pD2 = complex_dd_dex::ZERO;
            complex_dd_dex pD3 = complex_dd_dex::ZERO;
            if (dp >= 2) {
                complex_dd_dex pow2 = complex_dd_dex::ONE;
                for (int k = 2; k <= dp; ++k) {
                    const double c2 = static_cast<double>(k) * static_cast<double>(k - 1);
                    pD2 = pD2 + (parent.coeffsDD[k] * dd_dex::fromDouble(c2)) * pow2;
                    pow2 = pow2 * u0DD;
                }
            }
            if (dp >= 3) {
                complex_dd_dex pow3 = complex_dd_dex::ONE;
                for (int k = 3; k <= dp; ++k) {
                    const double c3 = static_cast<double>(k) * static_cast<double>(k - 1) * static_cast<double>(k - 2);
                    pD3 = pD3 + (parent.coeffsDD[k] * dd_dex::fromDouble(c3)) * pow3;
                    pow3 = pow3 * u0DD;
                }
            }

            const int64_t spBits = 64 * sp;
            const complex_dd_dex gp0 = pD1.mulPow2(spBits);
            const complex_dd_dex gp1 = (pD2 * u1DD).mulPow2(spBits);
            const complex_dd_dex gp2 = (pD2 * u2DD + (pD3 * dd_dex::fromDouble(0.5)) * (u1DD * u1DD)).mulPow2(spBits);

            const complex_dd_dex br0 = parent.bRemCoeffsDD[0];
            const complex_dd_dex br1 = parent.bRemCoeffsDD[1];
            const complex_dd_dex br2 = parent.bRemCoeffsDD[2];
            const complex_dd_dex brAt0 = br0 + u0DD * (br1 + u0DD * br2);
            const complex_dd_dex brPrime = br1 + br2.mul2() * u0DD;
            const complex_dd_dex brAt1 = brPrime * u1DD;
            const complex_dd_dex brAt2 = brPrime * u2DD + br2 * (u1DD * u1DD);

            bRem[2] = gp0 * b1_2 + gp1 * b1_1 + gp2 * b1_0 + brAt2;
            bRem[1] = gp0 * b1_1 + gp1 * b1_0 + brAt1;
            bRem[0] = gp0 * b1_0 + brAt0;
            localA = normalizeC(normalizeC(localA * q0DD.toComplex<dex>() * two) * gp0.toComplex<dex>());

            for (auto &t : wTemps) {
                t.set_exp2div64(curExp, false);
            }
            series_compose::composeSeriesMod(qNext, pCoeffs, dp, uTilde, deg, false, curExp, alloc, ws, wTemps);
            for (int k = 0; k <= deg; ++k) {
                swapFixedPointComplex(Q[k], qNext[k]);
            }
            return true;
        };

        std::vector<fixed_point_complex> P(deg + 1);
        std::array<complex_dd_dex, 3> bRemDD{};
        std::vector<complex_dd_dex> zSubPrefixDD(static_cast<size_t>(m), complex_dd_dex::ZERO);
        int64_t finalExp2div64 = startExp;

        const uint64_t estWork = static_cast<uint64_t>(m) * static_cast<uint64_t>(deg) * static_cast<uint64_t>(dp) *
                                 static_cast<uint64_t>(std::max<int64_t>(1, -startExp));
        const uint32_t maxThreads = std::min<uint32_t>(generalSettings.threads, 32u);
        const uint32_t maxChunksByLen = (m > 2) ? static_cast<uint32_t>((m - 1) / 8) : 0u;
        const uint32_t numChunks = std::min<uint32_t>(maxThreads, maxChunksByLen);
        const bool useParallelPromote = (numChunks >= 2 && m >= 24 && estWork >= 120000ULL);
        bool promotionUnsafe = false;

        if (!useParallelPromote) {
            const uint64_t initAlloc = static_cast<uint64_t>(-startExp * 2 + 4);
            const int64_t evalExp = startExp - sp;
            const uint64_t evalAlloc = static_cast<uint64_t>(-evalExp * 2 + 4);

            for (int k = 0; k <= deg; ++k) {
                if (k <= dp) {
                    rescaleByBitsToExp(P[k].real, parent.coeffs[k].real, -64 * k * deltaShift, startExp);
                    rescaleByBitsToExp(P[k].imag, parent.coeffs[k].imag, -64 * k * deltaShift, startExp);
                } else {
                    P[k].real.set_exp2div64(startExp, false);
                    P[k].imag.set_exp2div64(startExp, false);
                    P[k].zero();
                }
                P[k].try_realloc_inc(initAlloc);
            }
            bRemDD[0] = parent.bRemCoeffsDD[0];
            bRemDD[1] = parent.bRemCoeffsDD[1].mulPow2(-64 * deltaShift);
            bRemDD[2] = parent.bRemCoeffsDD[2].mulPow2(-128 * deltaShift);

            std::vector<fixed_point_complex> pCoeffs(dp + 1);
            for (int k = 0; k <= dp; ++k) {
                pCoeffs[k] = parent.coeffs[k];
                pCoeffs[k].real.set_exp2div64(startExp, true);
                pCoeffs[k].imag.set_exp2div64(startExp, true);
                pCoeffs[k].try_realloc_inc(initAlloc);
            }
            std::vector<fixed_point_complex> qEval, uEval, uTilde, qNext;
            series_compose::configureSeries(qEval, static_cast<size_t>(deg + 1), evalExp, evalAlloc);
            series_compose::configureSeries(uEval, static_cast<size_t>(deg + 1), evalExp, evalAlloc);
            series_compose::configureSeries(uTilde, static_cast<size_t>(deg + 1), startExp, initAlloc);
            series_compose::configureSeries(qNext, static_cast<size_t>(deg + 1), startExp, initAlloc);
            fixed_point_complex sqrTerm{};
            sqrTerm.real.set_exp2div64(evalExp, false);
            sqrTerm.imag.set_exp2div64(evalExp, false);
            sqrTerm.try_realloc_inc(evalAlloc);
            series_compose::Workspace ws{};
            std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> wTemps{};
            for (auto &t : wTemps) {
                t.set_exp2div64(evalExp, false);
                t.try_realloc_inc(evalAlloc, false);
            }

            complex<dex> buildA = parent.aPeriod;
            int64_t curExp = startExp;
            for (itt::ref step = 1; step < m; ++step) {
                if ((step & 63u) == 0 && state.interruptRequested()) {
                    return RFFResult::TERMINATED;
                }
                zSubPrefixDD[static_cast<size_t>(step)] = complex_dd_dex::fromFpc(P[0]);
                if (!advanceJetOnce(P, bRemDD, buildA, pCoeffs, qEval, uEval, uTilde, qNext, sqrTerm, ws, wTemps,
                                    curExp)) {
                    promotionUnsafe = true;
                    break;
                }
            }
            finalExp2div64 = curExp;
        } else {
            // Parallel Prefix Jet Composition across m macro-steps of parent.
            std::vector<itt::ref> tBounds(numChunks + 1);
            tBounds[0] = 1;
            tBounds[numChunks] = m;
            for (uint32_t i = 1; i < numChunks; ++i) {
                const itt::ref rawT = 1 + ((m - 1) * i) / numChunks;
                tBounds[i] = std::clamp<itt::ref>(rawT, tBounds[i - 1] + 1, m - static_cast<itt::ref>(numChunks - i));
            }

            struct PromoteChunk {
                int64_t endExp2div64 = -1;
                int64_t scaleBits = 0;
                std::vector<fixed_point_complex> Q{};
                std::array<complex_dd_dex, 3> bRemLocal{complex_dd_dex::ZERO, complex_dd_dex::ZERO,
                                                        complex_dd_dex::ZERO};
            };
            std::vector<PromoteChunk> chunks(numChunks);
            std::atomic<bool> aborted{false};
            std::atomic<bool> unsafeFlag{false};

            auto runPromoteChunk = [&](const uint32_t ci, fixed_point_complex zInit, complex<dex> localA,
                                       const int64_t chunkStartExp) {
                const itt::ref tStart = tBounds[ci];
                const itt::ref tEnd = tBounds[ci + 1];
                int64_t curExp = std::clamp<int64_t>(chunkStartExp, parent.polyExp2div64, -1);
                const uint64_t localAlloc = static_cast<uint64_t>(-curExp * 2 + 4);
                const int64_t evalExp = curExp - sp;
                const uint64_t evalAlloc = static_cast<uint64_t>(-evalExp * 2 + 4);

                int64_t scaleBits = shiftLimbs * 64;
                std::vector<fixed_point_complex> Q(deg + 1);
                std::array<complex_dd_dex, 3> bRemLocal{complex_dd_dex::ZERO, complex_dd_dex::ZERO,
                                                        complex_dd_dex::ZERO};
                if (ci == 0) {
                    for (int k = 0; k <= deg; ++k) {
                        if (k <= dp) {
                            rescaleByBitsToExp(Q[k].real, parent.coeffs[k].real, -64 * k * deltaShift, curExp);
                            rescaleByBitsToExp(Q[k].imag, parent.coeffs[k].imag, -64 * k * deltaShift, curExp);
                        } else {
                            Q[k].real.set_exp2div64(curExp, false);
                            Q[k].imag.set_exp2div64(curExp, false);
                            Q[k].zero();
                        }
                        Q[k].try_realloc_inc(localAlloc);
                    }
                    bRemLocal[0] = parent.bRemCoeffsDD[0];
                    bRemLocal[1] = parent.bRemCoeffsDD[1].mulPow2(-64 * deltaShift);
                    bRemLocal[2] = parent.bRemCoeffsDD[2].mulPow2(-128 * deltaShift);
                } else {
                    const double log2Ai = dexLog2(dexNorm(localA));
                    int64_t b = shiftLimbs * 64 - (log2Ai > -1e20 ? static_cast<int64_t>(std::llround(log2Ai)) : 0);
                    const int64_t maxSafeB = -64 * curExp - 64;
                    if (b > maxSafeB) {
                        b = maxSafeB;
                    }
                    scaleBits = b;
                    Q[0] = std::move(zInit);
                    Q[0].real.set_exp2div64(curExp, true);
                    Q[0].imag.set_exp2div64(curExp, true);
                    Q[0].try_realloc_inc(localAlloc);
                    Q[1].real.set_exp2div64(curExp, false);
                    Q[1].imag.set_exp2div64(curExp, false);
                    Q[1].try_realloc_inc(localAlloc);
                    setPowerOfTwoBits(Q[1].real, curExp, scaleBits);
                    for (int k = 2; k <= deg; ++k) {
                        Q[k].real.set_exp2div64(curExp, false);
                        Q[k].imag.set_exp2div64(curExp, false);
                        Q[k].try_realloc_inc(localAlloc);
                    }
                }

                std::vector<fixed_point_complex> pCoeffs(dp + 1);
                for (int k = 0; k <= dp; ++k) {
                    pCoeffs[k] = parent.coeffs[k];
                    pCoeffs[k].real.set_exp2div64(curExp, true);
                    pCoeffs[k].imag.set_exp2div64(curExp, true);
                    pCoeffs[k].try_realloc_inc(localAlloc);
                }
                std::vector<fixed_point_complex> qEval, uEval, uTilde, qNext;
                series_compose::configureSeries(qEval, static_cast<size_t>(deg + 1), evalExp, evalAlloc);
                series_compose::configureSeries(uEval, static_cast<size_t>(deg + 1), evalExp, evalAlloc);
                series_compose::configureSeries(uTilde, static_cast<size_t>(deg + 1), curExp, localAlloc);
                series_compose::configureSeries(qNext, static_cast<size_t>(deg + 1), curExp, localAlloc);
                fixed_point_complex sqrTerm{};
                sqrTerm.real.set_exp2div64(evalExp, false);
                sqrTerm.imag.set_exp2div64(evalExp, false);
                sqrTerm.try_realloc_inc(evalAlloc);
                series_compose::Workspace ws{};
                std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> wTemps{};
                for (auto &t : wTemps) {
                    t.set_exp2div64(evalExp, false);
                    t.try_realloc_inc(evalAlloc, false);
                }

                for (itt::ref step = tStart; step < tEnd; ++step) {
                    if ((step & 63u) == 0 && (aborted.load(std::memory_order_relaxed) ||
                                              unsafeFlag.load(std::memory_order_relaxed) || state.interruptRequested())) {
                        aborted.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (!advanceJetOnce(Q, bRemLocal, localA, pCoeffs, qEval, uEval, uTilde, qNext, sqrTerm, ws, wTemps,
                                        curExp)) {
                        unsafeFlag.store(true, std::memory_order_relaxed);
                        return;
                    }
                }

                chunks[ci].endExp2div64 = curExp;
                chunks[ci].scaleBits = scaleBits;
                chunks[ci].Q = std::move(Q);
                chunks[ci].bRemLocal = bRemLocal;
            };

            std::vector<std::jthread> workers;
            workers.reserve(numChunks - 1);

            workers.emplace_back([&]() {
                fixed_point_complex dummy{};
                runPromoteChunk(0, std::move(dummy), parent.aPeriod, startExp);
            });

            int64_t sExp = startExp;
            int64_t sCoeffsExp = startExp;
            std::vector<fixed_point_complex> sParentCoeffs(dp + 1);
            auto syncScalarParentCoeffs = [&](const int64_t targetExp) {
                const uint64_t sAlloc = static_cast<uint64_t>(-targetExp * 2 + 4);
                for (int k = 0; k <= dp; ++k) {
                    sParentCoeffs[k] = parent.coeffs[k];
                    sParentCoeffs[k].real.set_exp2div64(targetExp, true);
                    sParentCoeffs[k].imag.set_exp2div64(targetExp, true);
                    sParentCoeffs[k].try_realloc_inc(sAlloc);
                }
                sCoeffsExp = targetExp;
            };
            syncScalarParentCoeffs(sExp);

            fixed_point_complex zScalar = sParentCoeffs[0];
            complex<dex> scalarA = parent.aPeriod;
            std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> sTemps{};
            fixed_point_complex uScalar{}, uTildeScalar{}, mulTmp{};

            auto stepScalarParent = [&](fixed_point_complex &zs, complex<dex> &sa, int64_t &se,
                                        const bool updateA) -> bool {
                if (se != sCoeffsExp) {
                    syncScalarParentCoeffs(se);
                }
                const int64_t evalExp = se - sp;
                const uint64_t evalAlloc = static_cast<uint64_t>(-evalExp * 2 + 4);
                const uint64_t sAlloc = static_cast<uint64_t>(-se * 2 + 4);
                fixed_point_complex zEval = zs;
                zEval.real.set_exp2div64(evalExp, true);
                zEval.imag.set_exp2div64(evalExp, true);
                uScalar.real.set_exp2div64(evalExp, false);
                uScalar.imag.set_exp2div64(evalExp, false);
                uScalar.try_realloc_inc(evalAlloc);
                for (auto &t : sTemps) {
                    t.set_exp2div64(evalExp, false);
                    t.try_realloc_inc(evalAlloc, false);
                }
                fixed_point_complex::sqr(uScalar, zEval, sTemps, nullptr);
                rescaleUpByShiftLimbs(uTildeScalar.real, uScalar.real, sp);
                rescaleUpByShiftLimbs(uTildeScalar.imag, uScalar.imag, sp);

                const complex<dex> uTildeDex = static_cast<complex<dex>>(uTildeScalar);
                if (!isParentStepSafe(uTildeDex)) {
                    return false;
                }
                if (updateA) {
                    const complex<dex> zStepDex = static_cast<complex<dex>>(zs);
                    complex<dex> pD1 = complex<dex>::ZERO;
                    complex<dex> uPow = complex<dex>::ONE;
                    for (int k = 1; k <= dp; ++k) {
                        pD1 = normalizeC(pD1 + parent.coeffsDex[k] * dex(static_cast<double>(k)) * uPow);
                        uPow = normalizeC(uPow * uTildeDex);
                    }
                    sa = normalizeC(normalizeC(sa * zStepDex * two) * normalizeC(pD1 * invSp));
                }

                for (auto &t : sTemps) {
                    t.set_exp2div64(se, false);
                }
                mulTmp.real.set_exp2div64(se, false);
                mulTmp.imag.set_exp2div64(se, false);
                mulTmp.try_realloc_inc(sAlloc);
                zs = sParentCoeffs[dp];
                for (int k = dp - 1; k >= 0; --k) {
                    fixed_point_complex::mul(mulTmp, zs, uTildeScalar, sTemps, nullptr);
                    fixed_point_complex::add(zs, mulTmp, sParentCoeffs[k]);
                }
                return true;
            };

            uint32_t nextChunk = 1;
            for (itt::ref step = 1; step < m; ++step) {
                if ((step & 63u) == 0 && state.interruptRequested()) {
                    aborted.store(true, std::memory_order_relaxed);
                    workers.clear();
                    return RFFResult::TERMINATED;
                }
                if (unsafeFlag.load(std::memory_order_relaxed)) {
                    break;
                }
                zSubPrefixDD[static_cast<size_t>(step)] = complex_dd_dex::fromFpc(zScalar);

                if (step == tBounds[nextChunk] && nextChunk < numChunks - 1) {
                    const uint32_t ci = nextChunk;
                    fixed_point_complex zCopy = zScalar;
                    const complex<dex> aCopy = scalarA;
                    const int64_t expCopy = sExp;
                    workers.emplace_back([&, ci, zInit = std::move(zCopy), aCopy, expCopy]() mutable {
                        runPromoteChunk(ci, std::move(zInit), aCopy, expCopy);
                    });
                    ++nextChunk;
                } else if (step == tBounds[numChunks - 1] && nextChunk == numChunks - 1) {
                    break;
                }

                if (!stepScalarParent(zScalar, scalarA, sExp, true)) {
                    unsafeFlag.store(true, std::memory_order_relaxed);
                    break;
                }
            }

            if (!unsafeFlag.load(std::memory_order_relaxed) && !aborted.load(std::memory_order_relaxed)) {
                fixed_point_complex zLastCopy = zScalar;
                int64_t fExp = sExp;
                complex<dex> dummyA = scalarA;
                for (itt::ref step = tBounds[numChunks - 1] + 1; step < m; ++step) {
                    if (!stepScalarParent(zLastCopy, dummyA, fExp, false)) {
                        unsafeFlag.store(true, std::memory_order_relaxed);
                        break;
                    }
                    zSubPrefixDD[static_cast<size_t>(step)] = complex_dd_dex::fromFpc(zLastCopy);
                }
            }
            if (!unsafeFlag.load(std::memory_order_relaxed) && !aborted.load(std::memory_order_relaxed)) {
                runPromoteChunk(numChunks - 1, std::move(zScalar), scalarA, sExp);
            }
            workers.clear();

            if (state.interruptRequested()) {
                return RFFResult::TERMINATED;
            }
            if (unsafeFlag.load(std::memory_order_relaxed) || aborted.load(std::memory_order_relaxed)) {
                promotionUnsafe = true;
            } else {
                // Compose promotion chunk jets via Brent-Kung series composition.
                std::vector<fixed_point_complex> delta = std::move(chunks[0].Q);
                int64_t deltaExp = chunks[0].endExp2div64;
                bRemDD = chunks[0].bRemLocal;

                std::vector<fixed_point_complex> dScaled(deg + 1);
                std::vector<fixed_point_complex> rPoly(deg + 1);
                series_compose::Workspace compWs{};
                std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> cTemps{};

                for (uint32_t ci = 1; ci < numChunks; ++ci) {
                    auto &ch = chunks[ci];
                    const int64_t floorDiv64 =
                            ch.scaleBits >= 0 ? (ch.scaleBits >> 6) : -((-ch.scaleBits + 63) >> 6);
                    const int64_t deltaShiftedExp = deltaExp + floorDiv64;
                    const int64_t compExp = std::min<int64_t>({ch.endExp2div64, deltaShiftedExp, -1});
                    const uint64_t compAlloc = static_cast<uint64_t>(-compExp * 2 + 4);

                    dScaled[0].real.set_exp2div64(compExp, false);
                    dScaled[0].imag.set_exp2div64(compExp, false);
                    dScaled[0].zero();
                    for (int k = 1; k <= deg; ++k) {
                        rescaleByBitsToExp(dScaled[k].real, delta[k].real, ch.scaleBits, compExp);
                        rescaleByBitsToExp(dScaled[k].imag, delta[k].imag, ch.scaleBits, compExp);
                        dScaled[k].try_realloc_inc(compAlloc);
                    }
                    if (ch.endExp2div64 != compExp) {
                        for (int k = 0; k <= deg; ++k) {
                            ch.Q[k].real.set_exp2div64(compExp, true);
                            ch.Q[k].imag.set_exp2div64(compExp, true);
                        }
                    }

                    const complex_dd_dex d1DD = complex_dd_dex::fromFpc(dScaled[1]);
                    const complex_dd_dex d2DD = complex_dd_dex::fromFpc(dScaled[2]);
                    const complex_dd_dex q1DD = complex_dd_dex::fromFpc(ch.Q[1]);
                    const complex_dd_dex q2DD = complex_dd_dex::fromFpc(ch.Q[2]);
                    const complex_dd_dex q3DD = deg >= 3 ? complex_dd_dex::fromFpc(ch.Q[3]) : complex_dd_dex::ZERO;
                    const complex_dd_dex d1SqDD = d1DD * d1DD;
                    const complex_dd_dex phiP0 = q1DD.mulPow2(ch.scaleBits);
                    const complex_dd_dex phiP1 = (q2DD.mul2() * d1DD).mulPow2(ch.scaleBits);
                    const complex_dd_dex phiP2 =
                            (q2DD.mul2() * d2DD + (q3DD * dd_dex::fromDouble(3.0)) * d1SqDD).mulPow2(ch.scaleBits);
                    const complex_dd_dex bLoc0 = ch.bRemLocal[0];
                    const complex_dd_dex bLoc1 = ch.bRemLocal[1] * d1DD;
                    const complex_dd_dex bLoc2 = ch.bRemLocal[1] * d2DD + ch.bRemLocal[2] * d1SqDD;
                    const complex_dd_dex newB2 = phiP0 * bRemDD[2] + phiP1 * bRemDD[1] + phiP2 * bRemDD[0] + bLoc2;
                    const complex_dd_dex newB1 = phiP0 * bRemDD[1] + phiP1 * bRemDD[0] + bLoc1;
                    const complex_dd_dex newB0 = phiP0 * bRemDD[0] + bLoc0;
                    bRemDD = {newB0, newB1, newB2};

                    for (int k = 0; k <= deg; ++k) {
                        rPoly[k].real.set_exp2div64(compExp, false);
                        rPoly[k].imag.set_exp2div64(compExp, false);
                        rPoly[k].try_realloc_inc(compAlloc);
                    }
                    for (auto &t : cTemps) {
                        t.set_exp2div64(compExp, false);
                        t.try_realloc_inc(compAlloc, false);
                    }

                    series_compose::composeSeriesMod(rPoly, ch.Q, deg, dScaled, deg, true, compExp, compAlloc, compWs,
                                                     cTemps);

                    if (compExp != ch.endExp2div64) {
                        for (int k = 1; k <= deg; ++k) {
                            rPoly[k].real.set_exp2div64(ch.endExp2div64, true);
                            rPoly[k].imag.set_exp2div64(ch.endExp2div64, true);
                        }
                    }
                    for (int k = 1; k <= deg; ++k) {
                        swapFixedPointComplex(delta[k], rPoly[k]);
                    }
                    deltaExp = ch.endExp2div64;
                }

                P = std::move(delta);
                P[0] = std::move(chunks[numChunks - 1].Q[0]);
                finalExp2div64 = chunks[numChunks - 1].endExp2div64;
                if (P[0].real.exp2div64 != finalExp2div64) {
                    P[0].real.set_exp2div64(finalExp2div64, true);
                    P[0].imag.set_exp2div64(finalExp2div64, true);
                }
            }
        }

        if (promotionUnsafe) {
            return RFFResult::SUCCESS;
        }

        // Self-verify P[0] against the main orbit z (which carries ~sqrt(p_L0) * 10^(exp10) * |A_p| rounding vs buildExp10).
        {
            const int64_t chkExp = std::min<int64_t>(finalExp2div64, z.real.exp2div64);
            fixed_point_complex zChk = z;
            zChk.real.set_exp2div64(chkExp, true);
            zChk.imag.set_exp2div64(chkExp, true);
            fixed_point_complex p0Chk = P[0];
            p0Chk.real.set_exp2div64(chkExp, true);
            p0Chk.imag.set_exp2div64(chkExp, true);
            fixed_point_complex diffChk{};
            diffChk.real.set_exp2div64(chkExp, false);
            diffChk.imag.set_exp2div64(chkExp, false);
            fixed_point_complex::sub(diffChk, p0Chk, zChk);
            const dex diffNorm = dexNorm(static_cast<complex<dex>>(diffChk));
            const double zLog10 = dexLog10(dexNorm(static_cast<complex<dex>>(z)));
            const double maxAllowedErrLog10 =
                    std::min(static_cast<double>(exp10) + dexLog10(dexNorm(aP)) + 6.0, zLog10 - 12.0);
            if (diffNorm.mantissa > 0.0 && dexLog10(diffNorm) > maxAllowedErrLog10) {
                return RFFResult::SUCCESS;
            }
        }

        ReturnMapPoly poly{};
        poly.period = parent.period * m;
        poly.degree = deg;
        poly.shiftLimbs = shiftLimbs;
        poly.polyExp2div64 = finalExp2div64;
        poly.parentIdx = parentIdx;
        poly.subSteps = m;
        poly.coeffs = std::move(P);
        poly.coeffsDex.resize(deg + 1);
        poly.coeffsDD.resize(deg + 1);
        for (int k = 0; k <= deg; ++k) {
            poly.coeffsDex[k] = static_cast<complex<dex>>(poly.coeffs[k]);
            poly.coeffsDD[k] = complex_dd_dex::fromFpc(poly.coeffs[k]);
        }
        poly.bRemCoeffsDD = bRemDD;
        poly.aPeriod = aP;
        poly.maxAOverR = rmRunningMaxAOverR;
        poly.maxBremOverR = rmRunningMaxBremOverR;
        poly.maxInvR2 = rmRunningMaxInvR2;
        poly.maxAOverMinCoord = rmRunningMaxAOverMinCoord;
        poly.prefixHasZeroCoord = rmPrefixHasZeroCoord;
        poly.zSubPrefixDD = std::move(zSubPrefixDD);
        poly.valid = true;
        rmStack.push_back(std::move(poly));
        return RFFResult::SUCCESS;
    }

    // Recursively emits interior orbit points [1..p-1] via O(1) SRPC or 106-bit cancellation-free perturbation fallback.
    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    void MB2ReferenceGenerator<Num, FnRefCalc>::emitReturnMapInterior(const int lvl, const complex_dd_dex &uDD,
                                                                      const complex<dex> &uDex,
                                                                      const double compressionThreshold,
                                                                      RefProcessor &processor) {
        const auto &poly = rmStack[lvl];
        dex maxCompRelDev = poly.maxAOverMinCoord * dexNorm(uDex);
        maxCompRelDev.normalize();
        const bool canDirectSrpc = !poly.prefixHasZeroCoord && (compressionThreshold > 0.0) &&
                                   (maxCompRelDev < dex(compressionThreshold * 0.25));
        if (canDirectSrpc && processor.tryPutPrefixUnit(poly.period - 1)) {
            return;
        }

        if (poly.parentIdx < 0) {
            const dex two(2.0);
            complex<dex> dz = uDex;
            for (itt::ref k = 1; k < poly.period; ++k) {
                const complex<dex> &Zk = poly.zPrefixDex[static_cast<size_t>(k)];
                if constexpr (USE_HIGH_PREC_LO) {
                    processor.put(fromComplexDex(normalizeC(Zk + dz)), complex<double>::ZERO);
                } else {
                    processor.put(fromComplexDex(normalizeC(Zk + dz)));
                }
                dz = normalizeC((Zk * two + dz) * dz);
            }
            return;
        }

        const auto &parent = rmStack[poly.parentIdx];
        const int64_t pShiftBits = 64 * parent.shiftLimbs;
        emitReturnMapInterior(poly.parentIdx, uDD, uDex, compressionThreshold, processor);

        // Compute initial landing delta dz_1 = sum_{k=1}^{dp} C_k * uTilde0^k in 106-bit dd_dex (zero cancellation).
        const complex_dd_dex uTilde0 = uDD.mulPow2(pShiftBits);
        complex_dd_dex dz = parent.coeffsDD[parent.degree];
        for (int k = parent.degree - 1; k >= 1; --k) {
            dz = dz * uTilde0 + parent.coeffsDD[k];
        }
        dz = dz * uTilde0;

        for (itt::ref j = 1; j < poly.subSteps; ++j) {
            const complex_dd_dex &Zj = poly.zSubPrefixDD[static_cast<size_t>(j)];
            const complex_dd_dex zj = Zj + dz;
            if constexpr (USE_HIGH_PREC_LO) {
                complex<Num> zHi;
                complex<double> zLo;
                zj.toComplexWithLo<Num>(zHi, zLo);
                processor.put(zHi, zLo);
            } else {
                processor.put(zj.toComplex<Num>());
            }

            const complex_dd_dex ujDD = zj * zj;
            const complex<dex> ujDex = ujDD.toComplex<dex>();
            emitReturnMapInterior(poly.parentIdx, ujDD, ujDex, compressionThreshold, processor);

            if (j + 1 < poly.subSteps) {
                const complex_dd_dex du = (Zj.mul2() + dz) * dz;
                const complex_dd_dex duTilde = du.mulPow2(pShiftBits);
                const complex_dd_dex uBaseTilde = (Zj * Zj).mulPow2(pShiftBits);
                const complex_dd_dex uNewTilde = uBaseTilde + duTilde;
                complex_dd_dex diffRatio = parent.coeffsDD[1];
                complex_dd_dex uBasePow = complex_dd_dex::ONE;
                complex_dd_dex geomSum = complex_dd_dex::ONE;
                for (int k = 2; k <= parent.degree; ++k) {
                    uBasePow = uBasePow * uBaseTilde;
                    geomSum = geomSum * uNewTilde + uBasePow;
                    diffRatio = diffRatio + parent.coeffsDD[k] * geomSum;
                }
                dz = duTilde * diffRatio;
            }
        }
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    bool MB2ReferenceGenerator<Num, FnRefCalc>::tryExecuteReturnMapJump(
            const int lvl, const complex<dex> &preA, const complex<dex> &preB, const complex<dex> &fpgBn1,
            const dex &bailoutSqrDex, const double compressionThreshold, RefProcessor &processor,
            int32_t &prevExp2div64) {
        const auto &poly = rmStack[lvl];
        if (refIteration > (~itt::ref(0)) - poly.period) {
            return false;
        }
        const dex two(2.0);
        const complex<dex> z0Dex = static_cast<complex<dex>>(z);

        // Reject if FPG termination could happen inside the interior steps 1..p-1: |2*z*B+1|*dcMax <= (2|B|/|z| + 1/|z|^2)*dcMax.
        dex innerFpgBound = (dex(4.0) * (poly.maxAOverR * fpgBn1.max() + poly.maxBremOverR) + two * poly.maxInvR2) * dcMax;
        innerFpgBound.normalize();
        if (innerFpgBound > dex(0.5)) {
            return false;
        }

        // Fast dex check on |uTilde| and highest-order truncation error before running GMP.
        const complex<dex> uDex = normalizeC(z0Dex * z0Dex);
        const dex invS{64 * poly.shiftLimbs, 1.0};
        const complex<dex> uTildeDex = normalizeC(uDex * invS);
        const dex uTildeNorm = dexNorm(uTildeDex);
        if (uTildeNorm > dex(0.85)) {
            return false;
        }

        // For promoted levels without direct SRPC, fall back to a lower level if interior drift exceeds 5%.
        dex maxCompRelDev = poly.maxAOverMinCoord * dexNorm(uDex);
        maxCompRelDev.normalize();
        const bool canDirectSrpc = !poly.prefixHasZeroCoord && (compressionThreshold > 0.0) &&
                                   (maxCompRelDev < dex(compressionThreshold * 0.25));
        if (poly.parentIdx >= 0 && !canDirectSrpc && !(maxCompRelDev < dex(0.05))) {
            return false;
        }

        dex uPow = dex::ONE;
        for (int k = 0; k < poly.degree; ++k) {
            uPow = uPow * uTildeNorm;
            uPow.normalize();
        }
        dex lastTermErr = dexNorm(poly.coeffsDex[poly.degree]) * uPow;
        lastTermErr.normalize();
        // Guard against accidental cancellation in coeffs[degree] using the previous term's geometric envelope.
        dex prevEnvErr =
                dex(4.0) * dexNorm(poly.coeffsDex[poly.degree - 1]) * dexNorm(poly.coeffsDex[1]) * uPow;
        if (poly.degree >= 3) {
            const dex cPrev2 = dexNorm(poly.coeffsDex[poly.degree - 2]);
            if (cPrev2.mantissa > 0.0) {
                const dex cPrev1 = dexNorm(poly.coeffsDex[poly.degree - 1]);
                const dex ratioErr = dex(4.0) * (cPrev1 * cPrev1 / cPrev2) * uPow;
                if (ratioErr > prevEnvErr) {
                    prevEnvErr = ratioErr;
                }
            }
        }
        prevEnvErr.normalize();
        const dex truncBound = std::max(lastTermErr, prevEnvErr);
        const double allowedLog10 = static_cast<double>(exp10) + dexLog10(dexNorm(poly.aPeriod)) - 12.0;
        if (dexLog10(truncBound) > allowedLog10) {
            return false;
        }

        const int64_t evalExp2div64 = poly.polyExp2div64 - poly.shiftLimbs;
        fixed_point_complex zEval = z;
        zEval.real.set_exp2div64(evalExp2div64, true);
        zEval.imag.set_exp2div64(evalExp2div64, true);

        fixed_point_complex uVal(0.0, 0.0, -1);
        uVal.real.set_exp2div64(evalExp2div64, false);
        uVal.imag.set_exp2div64(evalExp2div64, false);
        uVal.try_realloc_inc(static_cast<uint64_t>(-evalExp2div64 * 2 + 4));

        std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> jTemps{};
        for (auto &t : jTemps) {
            t.set_exp2div64(evalExp2div64, false);
            t.try_realloc_inc(static_cast<uint64_t>(-evalExp2div64 * 2 + 4), false);
        }
        fixed_point_complex::sqr(uVal, zEval, jTemps, nullptr);

        fixed_point_complex uTilde;
        rescaleUpByShiftLimbs(uTilde.real, uVal.real, poly.shiftLimbs);
        rescaleUpByShiftLimbs(uTilde.imag, uVal.imag, poly.shiftLimbs);

        for (auto &t : jTemps) {
            t.set_exp2div64(poly.polyExp2div64, false);
        }

        // Horner evaluation of the rescaled return-map polynomial at uTilde.
        fixed_point_complex zNext = poly.coeffs[poly.degree];
        fixed_point_complex mulTmp(0.0, 0.0, -1);
        mulTmp.real.set_exp2div64(poly.polyExp2div64, false);
        mulTmp.imag.set_exp2div64(poly.polyExp2div64, false);
        mulTmp.try_realloc_inc(static_cast<uint64_t>(-poly.polyExp2div64 * 2 + 4));

        for (int k = poly.degree - 1; k >= 0; --k) {
            fixed_point_complex::mul(mulTmp, zNext, uTilde, jTemps, nullptr);
            fixed_point_complex::add(zNext, mulTmp, poly.coeffs[k]);
        }

        const complex<dex> zNextDex = static_cast<complex<dex>>(zNext);
        if (!(zNextDex.norm_sqr() < bailoutSqrDex)) {
            return false;
        }

        // Evaluate G'_p(u) and B_rem(u) in 106-bit dd_dex.
        const complex_dd_dex uDD = complex_dd_dex::fromFpc(uVal);
        const complex_dd_dex uTildeDD = uDD.mulPow2(64 * poly.shiftLimbs);
        complex_dd_dex derivScaledDD = complex_dd_dex::ZERO;
        complex_dd_dex uTildePowDD = complex_dd_dex::ONE;
        for (int k = 1; k <= poly.degree; ++k) {
            derivScaledDD = derivScaledDD + (poly.coeffsDD[k] * dd_dex::fromDouble(static_cast<double>(k))) * uTildePowDD;
            uTildePowDD = uTildePowDD * uTildeDD;
        }
        const complex<dex> gPrime = derivScaledDD.mulPow2(64 * poly.shiftLimbs).template toComplex<dex>();
        const complex<dex> bRemAtU =
                (poly.bRemCoeffsDD[0] + uTildeDD * (poly.bRemCoeffsDD[1] + uTildeDD * poly.bRemCoeffsDD[2]))
                        .template toComplex<dex>();
        const complex<dex> newFzgAnDex = normalizeC(normalizeC(preA * z0Dex * two) * gPrime);
        const complex<dex> newFpgBnDex = normalizeC(gPrime * fpgBn1 + bRemAtU);
        // fzgAnPartition was already multiplied by 2*z0 in tryUpdateAnBn, so multiply only by gPrime here.
        const complex<dex> newFzgAnPartDex = normalizeC(fzgAnPartition * gPrime);

        emitReturnMapInterior(lvl, uDD, uDex, compressionThreshold, processor);

        complex<Num> zNextNum;
        if constexpr (USE_HIGH_PREC_LO) {
            complex<double> zNextLo;
            zNext.real.export_with_lo<Num>(zNextNum.re, zNextLo.re);
            zNext.imag.export_with_lo<Num>(zNextNum.im, zNextLo.im);
            processor.put(zNextNum, zNextLo);
            z0Lo = zNextLo;
        } else {
            zNextNum = static_cast<complex<Num>>(zNext);
            processor.put(zNextNum);
        }

        // Update conservative interior bounds over the jumped range [refIteration+1 .. refIteration+p-1] for future promotions.
        if (rmStack.size() < MAX_RM_LEVELS) {
            const dex stepMul = two * dexNorm(normalizeC(z0Dex * preA));
            const complex<dex> bRemAtStart = normalizeC(preB - preA);
            const dex b1RemNorm = dexNorm(normalizeC(z0Dex * bRemAtStart * two + dex::ONE));
            dex jumpAOverR = two * stepMul * poly.maxAOverR;
            jumpAOverR.normalize();
            if (jumpAOverR > rmRunningMaxAOverR) {
                rmRunningMaxAOverR = jumpAOverR;
            }
            dex jumpBremOverR = two * (b1RemNorm * poly.maxAOverR + poly.maxBremOverR);
            jumpBremOverR.normalize();
            if (jumpBremOverR > rmRunningMaxBremOverR) {
                rmRunningMaxBremOverR = jumpBremOverR;
            }
            dex jumpInvR2 = two * poly.maxInvR2;
            jumpInvR2.normalize();
            if (jumpInvR2 > rmRunningMaxInvR2) {
                rmRunningMaxInvR2 = jumpInvR2;
            }
            dex jumpAOverMin = two * stepMul * poly.maxAOverMinCoord;
            jumpAOverMin.normalize();
            if (jumpAOverMin > rmRunningMaxAOverMinCoord) {
                rmRunningMaxAOverMinCoord = jumpAOverMin;
            }
            if (poly.prefixHasZeroCoord || !(maxCompRelDev < dex(0.5))) {
                rmPrefixHasZeroCoord = true;
            }
        }

        // Commit jumped state and force updatePrecision to resync c and temps if stepping resumes later.
        z = std::move(zNext);
        z0 = zNextNum;
        fzgAn = newFzgAnDex;
        fzgAnPartition = newFzgAnPartDex;
        fpgBn = newFpgBnDex;
        prevExp2div64 = 0;
        refIteration += poly.period;

        if (refIteration - lastCheckpointIter >= refSettings.partitionSize) {
            placeCheckpoint();
        }
        return true;
    }

    template<Number Num, FnListeners::FnRefCalc FnRefCalc>
    RFFResult MB2ReferenceGenerator<Num, FnRefCalc>::generate(MB2ReferenceGenerationResult<Num> &result) {
        if (state.interruptRequested()) {
            return RFFResult::TERMINATED;
        }

        checkpoints.reserve(generalSettings.threads + 1);
        z.try_realloc_inc(-z.real.exp2div64 * 2 + 2);

        dex bailoutDex(generalSettings.bailout);
        bailoutDex.normalize();
        dex bailoutSqrDex = bailoutDex * bailoutDex;
        bailoutSqrDex.normalize();
        Num bailoutSqr;
        if constexpr (std::is_same_v<Num, float>) {
            const double b = std::min(generalSettings.bailout, Constants::Fractal::BAILOUT_FLOAT_SAFE_MAX);
            bailoutSqr = static_cast<float>(b * b);
        } else if constexpr (std::is_same_v<Num, double>) {
            const double b = std::min(generalSettings.bailout, Constants::Fractal::BAILOUT_DOUBLE_SAFE_MAX);
            bailoutSqr = b * b;
        } else if constexpr (std::is_same_v<Num, fex>) {
            bailoutSqr = static_cast<fex>(bailoutSqrDex);
        } else {
            bailoutSqr = bailoutSqrDex;
        }


        Num minZRadius = Num(1);
        auto [minCompressSize, compressionThresholdPower] = refSettings.compression;

        const double compressionThreshold = compressionThresholdPower <= 0 ? 0 : pow(10, -compressionThresholdPower);

        RefProcessor processor(minCompressSize, refInitialCapacity, ComplexApproximator<Num>(compressionThreshold),
                               USE_HIGH_PREC_LO ? MAX_HIGH_PREC_LO_ENTRIES : 0);
        if constexpr (USE_HIGH_PREC_LO) {
            processor.put(complex<Num>::ZERO, complex<double>::ZERO);
        } else {
            processor.put(complex<Num>::ZERO);
        }


        int32_t prevExp2div64 = 0;

        auto fn = std::forward<FnRefCalc>(fnRefCalc);
        const SpecialCenterType specialCenterType = resolveSpecialCenterType();
        const bool useRm = refSettings.useReturnMapSkip && specialCenterType == SpecialCenterType::NONE;
        if constexpr (std::is_same_v<Num, dex>) {
            if (refSettings.juliaPlan && !useRm && !refSettings.useFixedPrecision &&
                specialCenterType == SpecialCenterType::NONE && generalSettings.threads >= 3) {
                juliaSession = refSettings.juliaPlan->start(cOrig, exp10, generalSettings.logZoom,
                        generalSettings.threads, refSettings.partitionSize, state.stopToken());
            }
        }
        if (useRm) {
            rmHistoryDex.push_back(complex<dex>::ZERO);
        }
        Num radius2;


        for (refIteration = 0;;) {
            if ((juliaSession || refIteration % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0) &&
                state.interruptRequested()) {
                return RFFResult::TERMINATED;
            }

            // Capture pre-update A_p and B_p before tryUpdateAnBn advances them for Return-Map Skip.
            const complex<dex> preA = useRm ? fzgAn : complex<dex>::ONE;
            const complex<dex> preB = useRm ? fpgBn : complex<dex>::ZERO;

            if (!tryUpdateAnBn(radius2) || !(radius2 < bailoutSqr)) {
                break;
            }

            const bool isNewPeriod = tryAppendPeriodCandidate(minZRadius, radius2);

            if (useRm) {
                if (isNewPeriod && refIteration >= 8) {
                    const complex<dex> zExactDex = static_cast<complex<dex>>(z);
                    if (rmStack.empty()) {
                        if (const RFFResult buildRes = tryBuildReturnMap(refIteration, preA, preB, zExactDex);
                            buildRes != RFFResult::SUCCESS) {
                            return buildRes;
                        }
                    } else if (rmStack.size() < MAX_RM_LEVELS) {
                        if (const RFFResult promRes = tryPromoteReturnMap(refIteration, preA, preB, zExactDex);
                            promRes != RFFResult::SUCCESS) {
                            return promRes;
                        }
                    }
                }

                // Update interior prefix bounds strictly after checking p so k = p is excluded from 1..p-1.
                if (refIteration > 0 && ((rmStack.empty() && !rmPrefixCapped) ||
                                         (!rmStack.empty() && rmStack.size() < MAX_RM_LEVELS))) {
                    const complex<dex> zCurDex = toComplexDex(z0);
                    const dex absRe{zCurDex.re.exp2, std::fabs(zCurDex.re.mantissa)};
                    const dex absIm{zCurDex.im.exp2, std::fabs(zCurDex.im.mantissa)};
                    dex minCoord = absRe;
                    if (cOrig.imag.size != 0) {
                        if (absRe.mantissa <= 0.0 || absIm.mantissa <= 0.0) {
                            rmPrefixHasZeroCoord = true;
                        } else if (absIm < minCoord) {
                            minCoord = absIm;
                        }
                    } else if (absRe.mantissa <= 0.0) {
                        rmPrefixHasZeroCoord = true;
                    }
                    if (!rmPrefixHasZeroCoord && minCoord.mantissa > 0.0) {
                        dex aOverMinCoord = preA.max() / minCoord;
                        aOverMinCoord.normalize();
                        if (aOverMinCoord > rmRunningMaxAOverMinCoord) {
                            rmRunningMaxAOverMinCoord = aOverMinCoord;
                        }
                    }
                    const dex r2Dex = toDex(radius2);
                    if (r2Dex.mantissa > 0.0) {
                        const dex rDex = dexSqrt(r2Dex);
                        dex aOverR = preA.max() / rDex;
                        aOverR.normalize();
                        if (aOverR > rmRunningMaxAOverR) {
                            rmRunningMaxAOverR = aOverR;
                        }
                        const complex<dex> bRem = normalizeC(preB - preA);
                        dex bOverR = bRem.max() / rDex;
                        bOverR.normalize();
                        if (bOverR > rmRunningMaxBremOverR) {
                            rmRunningMaxBremOverR = bOverR;
                        }
                        dex invR2 = dex::ONE / r2Dex;
                        invR2.normalize();
                        if (invR2 > rmRunningMaxInvR2) {
                            rmRunningMaxInvR2 = invR2;
                        }
                    }
                }

                if (!rmStack.empty()) {
                    const complex<dex> fpgBn1 = fpgBn;
                    bool jumped = false;
                    for (int lvl = static_cast<int>(rmStack.size()) - 1; lvl >= 0; --lvl) {
                        if (refIteration >= rmStack[lvl].period && (refIteration % rmStack[lvl].period) == 0) {
                            if (tryExecuteReturnMapJump(lvl, preA, preB, fpgBn1, bailoutSqrDex, compressionThreshold,
                                                        processor, prevExp2div64)) {
                                fn(refIteration);
                                jumped = true;
                                break;
                            }
                        }
                    }
                    if (jumped) {
                        continue;
                    }
                }
            }

            if (refIteration % refSettings.partitionSize == 0)
                placeCheckpoint();

            fn(refIteration);
            stepOnceOptimal(prevExp2div64, specialCenterType);
            if constexpr (USE_HIGH_PREC_LO) {
                processor.put(z0, z0Lo);
            } else {
                processor.put(z0);
            }

            if (useRm && rmStack.empty() && !rmPrefixCapped) {
                if (rmHistoryDex.size() < MAX_RETURN_MAP_PREFIX) {
                    rmHistoryDex.push_back(toComplexDex(z0));
                } else {
                    rmPrefixCapped = true;
                    rmHistoryDex.clear();
                    rmHistoryDex.shrink_to_fit();
                }
            }

            ++refIteration;
        }

        periodArray.push_back(refIteration);
        if (juliaSession) {
            juliaSession->settle(z);
            juliaSession.reset();
        }
        checkpoints.emplace_back(z, refIteration, fzgAnPartition);

        std::vector<complex<double>> compressedArrayLo{};
        SRPCData<itt::ref, complex<Num>> finishedData;
        if constexpr (USE_HIGH_PREC_LO) {
            finishedData = std::move(processor).finish(compressedArrayLo);
        } else {
            finishedData = std::move(processor).finish();
        }

        std::vector<ReturnMapDerivInfo> returnMapDerivs{};
        returnMapDerivs.reserve(rmStack.size());
        for (const auto &poly : rmStack) {
            if (!poly.valid || poly.degree < 1) {
                continue;
            }
            ReturnMapDerivInfo info{};
            info.period = poly.period;
            info.shiftLimbs = poly.shiftLimbs;
            info.gPrimeCoeffsDD.resize(static_cast<size_t>(poly.degree));
            const int64_t shiftBits = 64 * poly.shiftLimbs;
            for (int k = 1; k <= poly.degree; ++k) {
                info.gPrimeCoeffsDD[static_cast<size_t>(k - 1)] =
                        (poly.coeffsDD[static_cast<size_t>(k)] * dd_dex::fromDouble(static_cast<double>(k)))
                                .mulPow2(shiftBits);
            }
            info.bRemCoeffsDD = poly.bRemCoeffsDD;
            returnMapDerivs.push_back(std::move(info));
        }

        result = MB2ReferenceGenerationResult<Num>{.center = std::move(cOrig),
                                                 .generatedPeriods = std::move(periodArray),
                                                 .fpgBn = std::move(fpgBn),
                                                 .checkpoints = std::move(checkpoints),
                                                 .srpcData = std::move(finishedData),
                                                 .compressedArrayLo = std::move(compressedArrayLo),
                                                 .returnMapDerivs = std::move(returnMapDerivs),
                                                 .fpgFrontier = std::move(fpgFrontier)};
        return RFFResult::SUCCESS;
    }
} // namespace merutilm::rff2

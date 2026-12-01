//
// Created by Gemini 4 Neon on 2026-11-26.
// Modified by Gemini 4 Neon on 2026-11-28
//

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <type_traits>

#include "../calc/complex.hpp"
#include "../calc/iteration_types.hpp"
#include "../calc/rff_math.hpp"
#include "../constants/FractalConstants.hpp"
#include "../mrthy/MPAUtils.hpp"
#include "../parallel/ParallelRenderState.h"
#include "../settings/ExpPeriodPredictorSettings.hpp"
#include "MB2RenderData.hpp"

// Clean-room post-reference period prediction via Ball Method (Claude Heiland-Allen / mathr), perturbation Newton-Raphson, and minibrot size estimation (see NOTICE).
namespace merutilm::rff2 {

    enum class MB2PeriodPredictionStatus : uint8_t {
        IDLE,
        RUNNING,
        FOUND,
        ESCAPED,
        MAX_PERIOD_REACHED,
        TIMED_OUT,
        CANCELLED,
        NO_REFERENCE,
    };

    struct MB2PeriodPredictionResult {
        MB2PeriodPredictionStatus status = MB2PeriodPredictionStatus::IDLE;
        itt::ptb period = 0;
        itt::ptb reachedPeriod = 0;
        itt::ptb searchedMaxPeriod = 0;
        itt::ref referencePeriod = 0;
        complex<dex> targetDc = complex<dex>::ZERO;
        complex<dex> predictedDc = complex<dex>::ZERO;
        dex searchRadius = dex::ZERO;
        double estimatedLogZoom = 0.0;
        bool hasCenterEstimate = false;
        bool hasZoomEstimate = false;
        bool newtonConverged = false;
        uint32_t newtonIterations = 0;
        uint64_t stepsTaken = 0;
        uint64_t mpaSkips = 0;
        double elapsedMs = 0.0;
    };

    class MB2PeriodPredictor {
        static constexpr double MB2_LOG_ZOOM_OFFSET = 2.0;
        static constexpr uint32_t MAX_NEWTON_ITERATIONS = 16;

        static dex normalizeDex(dex v) {
            v.normalize();
            return v;
        }

        static complex<dex> normalizeComplex(complex<dex> v) {
            v.re.normalize();
            v.im.normalize();
            return v;
        }

        // Exact dex square root handling odd binary exponents properly.
        static dex safeSqrt(dex v) {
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

        static dex safeNorm(const complex<dex> &z) {
            const dex n2 = normalizeDex(z.re * z.re + z.im * z.im);
            return safeSqrt(n2);
        }

        static complex<dex> negComplex(const complex<dex> &v) { return {-v.re, -v.im}; }

        static complex<dex> safeDiv(const complex<dex> &num, const complex<dex> &den) {
            const complex<dex> dn = normalizeComplex(den);
            const dex d2 = normalizeDex(dn.re * dn.re + dn.im * dn.im);
            if (d2.mantissa <= 0.0) {
                return complex<dex>::ZERO;
            }
            return normalizeComplex(
                    complex<dex>{(num.re * dn.re + num.im * dn.im) / d2, (num.im * dn.re - num.re * dn.im) / d2});
        }

        template<Number Num>
        static dex toDex(const Num &v) {
            if constexpr (std::is_same_v<Num, dex>) {
                return normalizeDex(v);
            } else if constexpr (std::is_same_v<Num, fex>) {
                if (v.mantissa == 0.0f) {
                    return dex::ZERO;
                }
                return normalizeDex(dex{static_cast<int64_t>(v.exp2), static_cast<double>(v.mantissa)});
            } else {
                return normalizeDex(dex(static_cast<double>(v)));
            }
        }

        template<Number Num>
        static complex<dex> toComplexDex(const complex<Num> &v) {
            return {toDex(v.re), toDex(v.im)};
        }

        template<Number Num>
        static Num toQueryNum(dex v) {
            v.normalize();
            if (v.mantissa <= 0.0) {
                return Num(0);
            }
            if constexpr (std::is_same_v<Num, dex>) {
                return v;
            } else if constexpr (std::is_same_v<Num, fex>) {
                if (v.exp2 > (1LL << 28)) {
                    return fex{1 << 28, 1.0f};
                }
                if (v.exp2 < -(1LL << 28)) {
                    return fex::ZERO;
                }
                fex out{static_cast<int32_t>(v.exp2), static_cast<float>(v.mantissa)};
                out.normalize();
                return out;
            } else if constexpr (std::is_same_v<Num, double>) {
                if (v.exp2 > 1000) {
                    return std::numeric_limits<double>::max();
                }
                if (v.exp2 < -1000) {
                    return 0.0;
                }
                return std::ldexp(v.mantissa, static_cast<int>(v.exp2));
            } else {
                static_assert(std::is_same_v<Num, float>);
                if (v.exp2 > 120) {
                    return std::numeric_limits<float>::max();
                }
                if (v.exp2 < -120) {
                    return 0.0f;
                }
                return static_cast<float>(std::ldexp(v.mantissa, static_cast<int>(v.exp2)));
            }
        }

        // Stateless MPA lookup supporting both compressed and uncompressed tables with a skip cap.
        template<Number Num>
        static const PA<Num> *lookupCapped(const MPAData &mpaData, ReferenceView<Num> &refView,
                                           const itt::ref refIter, const dex &queryRad, const itt::ptb maxSkip) {
            if (refIter == 0 || !mpaData.buffer || maxSkip == 0) {
                return nullptr;
            }
            if constexpr (std::is_same_v<Num, fex>) {
                if (queryRad.exp2 > (1LL << 28)) {
                    return nullptr;
                }
            } else if constexpr (std::is_same_v<Num, double>) {
                if (queryRad.exp2 > 1000) {
                    return nullptr;
                }
            } else if constexpr (std::is_same_v<Num, float>) {
                if (queryRad.exp2 > 120) {
                    return nullptr;
                }
            }
            const MPAIndexMapper mapper = mpaData.info.pulledMPACompressor.empty()
                                                  ? MPAUtils::uGetFlattenIndexMapper(mpaData, refIter)
                                                  : MPAUtils::cGetFlattenIndexMapper(mpaData, refIter);
            if (mapper.mapped == UINT64_MAX || mapper.generatedLevels == 0) {
                return nullptr;
            }
            const auto tableSpan = MPAUtils::getMPAFromMapper<Num>(mpaData, mapper);
            const Num q = toQueryNum<Num>(queryRad);
            const PA<Num> *chosen = nullptr;
            for (size_t j = tableSpan.size(); j > 0; --j) {
                const PA<Num> &cand = tableSpan[j - 1];
                if (cand.skip > 0 && static_cast<itt::ptb>(cand.skip) <= maxSkip && cand.isValid(q)) {
                    chosen = &cand;
                    break;
                }
            }
            if (chosen != nullptr) {
                refView.setIndex(refIter + chosen->skip);
            }
            return chosen;
        }

        // Selects the highest MPA level whose linearization error stays within 25% of the propagated ball radius.
        template<Number Num>
        static const PA<Num> *lookupCappedBall(const MPAData &mpaData, ReferenceView<Num> &refView,
                                               const itt::ref refIter, const dex &dzNorm, const dex &ballR,
                                               const dex &dc0Norm, const dex &r, const dex &mpaEpsDex,
                                               const dex &dcRatio, const itt::ptb maxSkip, dex &outNewBallR) {
            if (refIter == 0 || !mpaData.buffer || maxSkip == 0) {
                return nullptr;
            }
            const dex two(2.0);
            const dex quarter(0.25);
            const dex queryRad = normalizeDex((dzNorm + ballR) * two);
            if constexpr (std::is_same_v<Num, fex>) {
                if (queryRad.exp2 > (1LL << 28)) {
                    return nullptr;
                }
            } else if constexpr (std::is_same_v<Num, double>) {
                if (queryRad.exp2 > 1000) {
                    return nullptr;
                }
            } else if constexpr (std::is_same_v<Num, float>) {
                if (queryRad.exp2 > 120) {
                    return nullptr;
                }
            }
            const MPAIndexMapper mapper = mpaData.info.pulledMPACompressor.empty()
                                                  ? MPAUtils::uGetFlattenIndexMapper(mpaData, refIter)
                                                  : MPAUtils::cGetFlattenIndexMapper(mpaData, refIter);
            if (mapper.mapped == UINT64_MAX || mapper.generatedLevels == 0) {
                return nullptr;
            }
            const auto tableSpan = MPAUtils::getMPAFromMapper<Num>(mpaData, mapper);
            const Num q = toQueryNum<Num>(queryRad);
            for (size_t j = tableSpan.size(); j > 0; --j) {
                const PA<Num> &cand = tableSpan[j - 1];
                if (cand.skip == 0 || static_cast<itt::ptb>(cand.skip) > maxSkip || !cand.isValid(q)) {
                    continue;
                }
                const complex<dex> paA = toComplexDex(cand.an);
                const complex<dex> paB = toComplexDex(cand.bn);
                const dex paANorm = safeNorm(paA);
                const dex paBNorm = safeNorm(paB);
                const dex baseNewBallR = normalizeDex(paANorm * ballR + paBNorm * r);
                const dex paRadDex = toDex(cand.radius);
                const dex qRatio = paRadDex.mantissa > 0.0 ? normalizeDex(queryRad / paRadDex) : dex::ONE;
                const dex relErr = normalizeDex(mpaEpsDex * std::max(qRatio, dcRatio));
                const dex centerScale = normalizeDex(paANorm * dzNorm + paBNorm * dc0Norm);
                const dex absErr = normalizeDex(relErr * centerScale);
                if (absErr <= normalizeDex(baseNewBallR * quarter)) {
                    outNewBallR = normalizeDex(baseNewBallR + absErr);
                    refView.setIndex(refIter + cand.skip);
                    return &cand;
                }
            }
            return nullptr;
        }

        // Evaluates (z_p, dz_p/dz_1, dz_p/dc) at an exact period p using perturbation and optional MPA skips.
        template<Number Num>
        static bool evaluateAtPeriod(const ParallelRenderState &state, const MB2Reference<Num> &reference,
                                     const MPAData *mpaData, const bool allowMpa, const complex<dex> &dc,
                                     const itt::ptb period, complex<dex> &outZ, complex<dex> &outA,
                                     complex<dex> &outB) {
            const itt::ref maxRefIter = reference.longestPeriod();
            const dex refDcMax = normalizeDex(reference.dcMax);
            const bool useMpa = allowMpa && mpaData != nullptr && mpaData->buffer != nullptr && safeNorm(dc) <= refDcMax;
            const dex two(2.0);
            const dex escapeSqr(1e16);

            ReferenceView<Num> refView = reference.makeReferenceView();
            complex<dex> dz = complex<dex>::ZERO;
            complex<dex> a = complex<dex>::ONE;
            complex<dex> b = complex<dex>::ZERO;
            itt::ptb iter = 0;
            itt::ref refIter = 0;
            uint64_t steps = 0;

            while (iter < period) {
                if ((steps & (Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL - 1)) == 0 &&
                    state.interruptRequested()) {
                    return false;
                }

                const complex<dex> Z = toComplexDex(refView.get());
                const complex<dex> z = normalizeComplex(Z + dz);
                if (iter > 0) {
                    a = normalizeComplex(a * z * two);
                }
                b = normalizeComplex(b * z * two + complex<dex>::ONE);
                dz = normalizeComplex((Z * two + dz) * dz + dc);

                refView.next();
                ++refIter;
                ++iter;
                ++steps;

                const complex<dex> zNew = normalizeComplex(toComplexDex(refView.get()) + dz);
                if (zNew.norm_sqr() > escapeSqr) {
                    return false;
                }
                if (refIter == maxRefIter || zNew.max() < dz.max()) {
                    refView.reset();
                    refIter = 0;
                    dz = zNew;
                }

                if (useMpa && refIter > 0 && iter < period) {
                    const itt::ptb rem = period - iter;
                    const dex queryRad = normalizeDex(safeNorm(dz) * two);
                    if (const PA<Num> *pa = lookupCapped<Num>(*mpaData, refView, refIter, queryRad, rem);
                        pa != nullptr) {
                        const complex<dex> paA = toComplexDex(pa->an);
                        const complex<dex> paB = toComplexDex(pa->bn);
                        dz = normalizeComplex(paA * dz + paB * dc);
                        a = normalizeComplex(paA * a);
                        b = normalizeComplex(paA * b + paB);
                        iter += pa->skip;
                        refIter += pa->skip;
                        ++steps;

                        const complex<dex> zAfter = normalizeComplex(toComplexDex(refView.get()) + dz);
                        if (zAfter.norm_sqr() > escapeSqr) {
                            return false;
                        }
                        if (refIter == maxRefIter || zAfter.max() < dz.max()) {
                            refView.reset();
                            refIter = 0;
                            dz = zAfter;
                        }
                    }
                }
            }

            outZ = normalizeComplex(toComplexDex(refView.get()) + dz);
            outA = a;
            outB = b;
            return true;
        }

    public:
        using FnProgress = std::function<void(itt::ptb)>;

        template<Number Num>
        static MB2PeriodPredictionResult predictTyped(const ParallelRenderState &state,
                                                      const MB2RenderData<Num> &renderData,
                                                      const complex<dex> &dcTarget, const dex &searchRadius,
                                                      const ExpPeriodPredictorSettings &predSettings,
                                                      const FnProgress &onProgress = {},
                                                      const uint32_t timeLimitMs = 0) {
            const auto t0 = std::chrono::steady_clock::now();
            MB2PeriodPredictionResult result{};
            result.targetDc = normalizeComplex(dcTarget);
            result.searchRadius = normalizeDex(searchRadius);

            if (!renderData.reference) {
                result.status = MB2PeriodPredictionStatus::NO_REFERENCE;
                return result;
            }

            const MB2Reference<Num> &reference = *renderData.reference;
            const itt::ref maxRefIter = reference.longestPeriod();
            result.referencePeriod = maxRefIter;
            if (maxRefIter == 0 || result.searchRadius.mantissa <= 0.0) {
                result.status = MB2PeriodPredictionStatus::NO_REFERENCE;
                return result;
            }

            itt::ptb maxPeriod = 0;
            if (predSettings.maxSearchPeriod > 0) {
                maxPeriod = static_cast<itt::ptb>(predSettings.maxSearchPeriod);
            } else {
                // Auto mode scales with both the current reference period and Max Iteration so high periods are covered.
                maxPeriod = std::max({renderData.fractalSettings.perturb.maxIteration,
                                      static_cast<itt::ptb>(maxRefIter) * static_cast<itt::ptb>(64),
                                      static_cast<itt::ptb>(10000000)});
            }
            result.searchedMaxPeriod = maxPeriod;

            const complex<dex> dc0 = result.targetDc;
            const dex dc0Norm = safeNorm(dc0);
            const dex r = result.searchRadius;
            const dex refDcMax = normalizeDex(reference.dcMax);
            const MPAData *mpaData = (renderData.table && renderData.table->data.buffer) ? &renderData.table->data
                                                                                         : nullptr;
            const bool useMpa = predSettings.useMpaAcceleration && mpaData != nullptr &&
                                normalizeDex(dc0Norm + r) <= refDcMax;
            const double mpaEps = std::pow(10.0, static_cast<double>(renderData.fractalSettings.mpa.epsilonPower));
            const dex mpaEpsDex = normalizeDex(dex(mpaEps));
            const dex dcRatio = refDcMax.mantissa > 0.0 ? normalizeDex(normalizeDex(dc0Norm + r) / refDcMax)
                                                        : dex::ONE;
            const dex two(2.0);

            ReferenceView<Num> refView = reference.makeReferenceView();
            const complex<dex> c0 = normalizeComplex(toComplexDex(refView.get(1)) + dc0);
            const dex cBound = normalizeDex(safeNorm(c0) + r);
            const dex escapeLimit = std::max(normalizeDex(dex(2.0)), cBound);
            refView.reset();

            complex<dex> dz = complex<dex>::ZERO;
            dex ballR = dex::ZERO;
            itt::ptb iter = 0;
            itt::ref refIter = 0;

            result.status = MB2PeriodPredictionStatus::MAX_PERIOD_REACHED;

            while (iter < maxPeriod) {
                if ((result.stepsTaken & (Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL - 1)) == 0) {
                    if (state.interruptRequested()) {
                        result.status = MB2PeriodPredictionStatus::CANCELLED;
                        result.reachedPeriod = iter;
                        break;
                    }
                    if (timeLimitMs > 0) {
                        const double elapsed =
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                                        .count();
                        if (elapsed >= static_cast<double>(timeLimitMs)) {
                            result.status = MB2PeriodPredictionStatus::TIMED_OUT;
                            result.reachedPeriod = iter;
                            break;
                        }
                    }
                    if (onProgress) {
                        onProgress(iter);
                    }
                }

                const complex<dex> Z = toComplexDex(refView.get());
                const complex<dex> z = normalizeComplex(Z + dz);
                const dex zNorm = safeNorm(z);
                ballR = normalizeDex((zNorm * two + ballR) * ballR + r);
                dz = normalizeComplex((Z * two + dz) * dz + dc0);

                refView.next();
                ++refIter;
                ++iter;
                ++result.stepsTaken;

                const complex<dex> zNew = normalizeComplex(toComplexDex(refView.get()) + dz);
                const dex zNewNorm = safeNorm(zNew);
                if (zNewNorm < ballR) {
                    result.status = MB2PeriodPredictionStatus::FOUND;
                    result.period = iter;
                    break;
                }
                if (zNewNorm > normalizeDex(ballR + escapeLimit)) {
                    result.status = MB2PeriodPredictionStatus::ESCAPED;
                    result.reachedPeriod = iter;
                    break;
                }
                if (refIter == maxRefIter || zNew.max() < dz.max()) {
                    refView.reset();
                    refIter = 0;
                    dz = zNew;
                }

                if (useMpa && refIter > 0 && iter < maxPeriod) {
                    const itt::ptb rem = maxPeriod - iter;
                    const dex dzNorm = safeNorm(dz);
                    dex newBallR = dex::ZERO;
                    if (const PA<Num> *pa = lookupCappedBall<Num>(*mpaData, refView, refIter, dzNorm, ballR, dc0Norm,
                                                                  r, mpaEpsDex, dcRatio, rem, newBallR);
                        pa != nullptr) {
                        const complex<dex> paA = toComplexDex(pa->an);
                        const complex<dex> paB = toComplexDex(pa->bn);
                        dz = normalizeComplex(paA * dz + paB * dc0);
                        ballR = newBallR;
                        iter += pa->skip;
                        refIter += pa->skip;
                        ++result.mpaSkips;
                        ++result.stepsTaken;

                        const complex<dex> zAfter = normalizeComplex(toComplexDex(refView.get()) + dz);
                        const dex zAfterNorm = safeNorm(zAfter);
                        if (zAfterNorm < ballR) {
                            result.status = MB2PeriodPredictionStatus::FOUND;
                            result.period = iter;
                            break;
                        }
                        if (zAfterNorm > normalizeDex(ballR + escapeLimit)) {
                            result.status = MB2PeriodPredictionStatus::ESCAPED;
                            result.reachedPeriod = iter;
                            break;
                        }
                        if (refIter == maxRefIter || zAfter.max() < dz.max()) {
                            refView.reset();
                            refIter = 0;
                            dz = zAfter;
                        }
                    }
                }
            }

            if (result.status == MB2PeriodPredictionStatus::FOUND) {
                complex<dex> bestDc = dc0;
                complex<dex> bestA = complex<dex>::ONE;
                complex<dex> bestB = complex<dex>::ZERO;
                dex bestZNorm = dex::ZERO;
                const dex maxOffset = normalizeDex(r * dex(8.0));
                // Use MPA during derivative/Newton evaluation only when MPA tolerance is tight or period is large.
                const bool newtonUseMpa = predSettings.useMpaAcceleration && (mpaEps <= 1e-9 || result.period > 50000);

                complex<dex> initZ;
                complex<dex> initA;
                complex<dex> initB;
                if (evaluateAtPeriod(state, reference, mpaData, newtonUseMpa, dc0, result.period, initZ, initA,
                                     initB)) {
                    bestA = initA;
                    bestB = initB;
                    bestZNorm = safeNorm(initZ);
                    if (!initB.is_zero()) {
                        const complex<dex> step0 = normalizeComplex(negComplex(safeDiv(initZ, initB)));
                        if (safeNorm(step0) <= maxOffset) {
                            bestDc = normalizeComplex(dc0 + step0);
                            result.hasCenterEstimate = true;
                        }
                    }
                }

                if (predSettings.refineWithNewton && result.hasCenterEstimate) {
                    complex<dex> currDc = bestDc;
                    dex prevStepNorm = dex::ZERO;
                    uint32_t stallCount = 0;
                    bool exactBaselineSet = false;

                    for (uint32_t k = 0; k < MAX_NEWTON_ITERATIONS; ++k) {
                        if (state.interruptRequested()) {
                            break;
                        }
                        if (timeLimitMs > 0) {
                            const double elapsed =
                                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                                            .count();
                            if (elapsed >= static_cast<double>(timeLimitMs)) {
                                break;
                            }
                        }
                        complex<dex> evZ;
                        complex<dex> evA;
                        complex<dex> evB;
                        if (!evaluateAtPeriod(state, reference, mpaData, newtonUseMpa, currDc,
                                              result.period, evZ, evA, evB)) {
                            break;
                        }
                        ++result.newtonIterations;
                        const dex evZNorm = safeNorm(evZ);
                        if (!exactBaselineSet || evZNorm < bestZNorm) {
                            exactBaselineSet = true;
                            bestZNorm = evZNorm;
                            bestDc = currDc;
                            bestA = evA;
                            bestB = evB;
                        }
                        if (evB.is_zero()) {
                            break;
                        }
                        const complex<dex> step = normalizeComplex(negComplex(safeDiv(evZ, evB)));
                        const dex stepNorm = safeNorm(step);
                        const complex<dex> scaleProd = normalizeComplex(evA * evB);
                        const dex scaleMax = scaleProd.max();
                        if (evZNorm.is_zero() ||
                            (!scaleMax.is_zero() && normalizeDex(stepNorm * scaleMax) < dex(1e-12))) {
                            const complex<dex> finalDc = normalizeComplex(currDc + step);
                            if (safeNorm(normalizeComplex(finalDc - dc0)) <= maxOffset) {
                                bestDc = finalDc;
                                bestA = evA;
                                bestB = evB;
                            }
                            result.newtonConverged = true;
                            break;
                        }
                        if (k > 0 && stepNorm >= prevStepNorm) {
                            if (++stallCount >= 3) {
                                break;
                            }
                        } else {
                            stallCount = 0;
                        }
                        prevStepNorm = stepNorm;

                        const complex<dex> nextDc = normalizeComplex(currDc + step);
                        if (safeNorm(normalizeComplex(nextDc - dc0)) > maxOffset) {
                            break;
                        }
                        currDc = nextDc;
                    }
                }

                result.predictedDc = bestDc;
                const complex<dex> mbScale = normalizeComplex(bestA * bestB);
                const dex mbScaleMax = mbScale.max();
                if (!mbScaleMax.is_zero()) {
                    const double logScale = rff_math::log10(mbScaleMax);
                    if (logScale > -1e15 && logScale < 1e15) {
                        result.estimatedLogZoom = std::max(Constants::Fractal::ZOOM_MIN, logScale + MB2_LOG_ZOOM_OFFSET);
                        result.hasZoomEstimate = true;
                    }
                }
            }

            const auto t1 = std::chrono::steady_clock::now();
            result.elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return result;
        }

        static MB2PeriodPredictionResult predict(const ParallelRenderState &state,
                                                 const MB2RenderDataBase &renderData, const complex<dex> &dcTarget,
                                                 const dex &searchRadius,
                                                 const ExpPeriodPredictorSettings &predSettings,
                                                 const FnProgress &onProgress = {},
                                                 const uint32_t timeLimitMs = 0) {
            if (const auto *d = dynamic_cast<const FloatMB2RenderData *>(&renderData)) {
                return predictTyped(state, *d, dcTarget, searchRadius, predSettings, onProgress, timeLimitMs);
            }
            if (const auto *d = dynamic_cast<const DoubleMB2RenderData *>(&renderData)) {
                return predictTyped(state, *d, dcTarget, searchRadius, predSettings, onProgress, timeLimitMs);
            }
            if (const auto *d = dynamic_cast<const FexMB2RenderData *>(&renderData)) {
                return predictTyped(state, *d, dcTarget, searchRadius, predSettings, onProgress, timeLimitMs);
            }
            if (const auto *d = dynamic_cast<const DexMB2RenderData *>(&renderData)) {
                return predictTyped(state, *d, dcTarget, searchRadius, predSettings, onProgress, timeLimitMs);
            }
            return MB2PeriodPredictionResult{.status = MB2PeriodPredictionStatus::NO_REFERENCE};
        }
    };

} // namespace merutilm::rff2

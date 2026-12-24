//
// Created by Merutilm on 9/26/26.
// Sensitivity-Tapered Multiple Shooting (STMS) Algorithm by GPT-6 Astra on 2026-09-10
// Re-Implemented by Merutilm on 2026-09-13
// Modified by Gemini 4 Neon on 2026-11-27, 2026-11-28
// Modified by GPT-6 on 2026-12-18, 2026-12-19
//

#include "MB2Locator.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <thread>

#include "../calc/dd_dex.hpp"
#include "../calc/iteration_types.hpp"
#include "../calc/series_compose.hpp"

namespace merutilm::rff2 {

    MB2Locator::MB2Locator(const ParallelRenderState &state, const MB2RenderDataBase &data,
                           const ExpLocatorSettings &locSettings, FnListeners::FnLocatingMB2W &&fnLocatingMB2W) :
        state(state), reference(*data.getReference()), locSettings(locSettings), threads(data.fractalSettings.general.threads),
        currCenter(data.fractalSettings.reference.center), fnLocatingMB2W(std::move(fnLocatingMB2W)) {}

    fixed_point_complex MB2Locator::calcCenterOffset(const MB2ReferenceBase &reference) {


        const int64_t exp10 = Perturbator::logZoomToExp10(reference.logZoom);
        std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> temps =
                fixed_point_complex::create_temps(exp10);
        fixed_point_complex off(0.0, 0.0, exp10);
        calcCenterOffset(off, reference.checkpoints.back().z.create_variant(exp10),
                         fixed_point_complex(reference.fpgBn, exp10), temps);
        return off;
    }

    void MB2Locator::calcCenterOffset(fixed_point_complex &result, const fixed_point_complex &z,
                                      const fixed_point_complex &bn,
                                      std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> &temps) {
        fixed_point_complex::div(result, z, bn, temps);
        result.neg();
    }

    PartitionStatus MB2Locator::processPartition(const uint32_t partitionIndex, const int64_t dcCurrExp10,
                                                 const int64_t aimExp10, ThreadTempCache &cache) {

        const ReferenceCheckpoint &currentCheckpoint = checkpoints[partitionIndex];
        const ReferenceCheckpoint &nextCheckpoint = checkpoints[partitionIndex + 1];
        auto &blockResult = blockResults[partitionIndex];

        const itt::ref startIteration = currentCheckpoint.refIteration;
        const itt::ref endIteration = nextCheckpoint.refIteration;


        const int64_t cutDigitCount = getCutDigitCount(approxAmplitudes[partitionIndex]);
        const int64_t srcExp10 = aimExp10 / 2;
        const int64_t exp10Decrement = std::max(static_cast<int64_t>(1), srcExp10 - dcCurrExp10);

        // magic number 3 and 64 is experimental, appropriate value is unknown.
        // magic number 4 in latter is double-step behind newton precision.
        const int64_t exp10 = locSettings.burst ? std::max(srcExp10 - exp10Decrement * 3 + cutDigitCount - 64, aimExp10)
                                                : std::max(srcExp10 - exp10Decrement * 4, aimExp10);

        int64_t currentExp10 = exp10;
        cache.z = currentCheckpoint.z;
        cache.zExpected = nextCheckpoint.z;
        cache.c = currCenter;
        fixed_point_complex &z = cache.z;
        fixed_point_complex &zExpected = cache.zExpected;
        fixed_point_complex &c = cache.c;
        z.set_exp10(currentExp10);
        c.set_exp10(currentExp10);
        for (auto &t: cache.temps) {
            t.set_exp10(currentExp10);
        }

        auto &an = blockResult.an;
        auto &bn = blockResult.bn;
        an.one();
        bn.zero();
        an.set_exp10(currentExp10);
        bn.set_exp10(currentExp10);

        int64_t prevExp2div64 = 0;

        // An, Bn generation
        for (itt::ref iteration = startIteration; iteration < endIteration; ++iteration) {

            if (state.interruptRequested() && iteration % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL)
                return PartitionStatus::INTERRUPTED;

            if (iteration > 0) {
                fixed_point_complex::mul(an, an, z, cache.temps);
                fixed_point_complex::dbl(an, an);
            }

            fixed_point_complex::mul(bn, bn, z, cache.temps);
            fixed_point_complex::dbl(bn, bn);
            bn.add_one();

            const complex<dex> zBeforeSqr = locSettings.burst ? static_cast<complex<dex>>(z) : complex<dex>::ZERO;
            fixed_point_complex::sqr(z, z, cache.temps);
            fixed_point_complex::add(z, z, c);


            // the code below is currently not working for specific location, i dont know why
            if (locSettings.burst) {

                if (static_cast<complex<dex>>(z).max() > dex(1e8)) {
                    return PartitionStatus::ERROR_BURST_Z_ESCAPED;
                }

                // Use the conservative minimum of pre- and post-step sensitivity so sub-period zeros never over-truncate z_{k+1}.
                const complex<dex> anDex = static_cast<complex<dex>>(an);
                const complex<dex> anNextEst = (anDex * zBeforeSqr * dex(2.0)).try_normalized_value();
                const int64_t cutDigit = std::min(getCutDigitCount(anDex), getCutDigitCount(anNextEst));
                currentExp10 = std::clamp(exp10 + cutDigit, exp10, static_cast<int64_t>(-1));
                const int64_t exp2div64 = fixed_point_decimal::exp10_to_exp2div64(currentExp10);

                if (exp2div64 != prevExp2div64) {
                    z.set_exp10(currentExp10);
                    c = currCenter;
                    c.set_exp10(currentExp10);
                    for (auto &t: cache.temps) {
                        t.set_exp10(currentExp10, false);
                    }
                    an.set_exp10(currentExp10);
                    bn.set_exp10(currentExp10);
                    prevExp2div64 = exp2div64;
                }
            }
        }


        zExpected.set_exp10(currentExp10);
        blockResult.residual.set_exp10(currentExp10);
        fixed_point_complex::sub(blockResult.residual, z, zExpected);

        blockResult.fzgAn = static_cast<complex<dex>>(an);
        return PartitionStatus::SUCCESS;
    }

    PartitionStatus MB2Locator::processPartitions(const int64_t dcCurrExp10, const int64_t aimExp10,
                                                  std::mutex &partitionPickerMutex, uint32_t &processedPartition,
                                                  ThreadTempCache &cache) {
        while (true) {
            uint32_t partitionIndex = 0;
            {
                std::scoped_lock lock(partitionPickerMutex);
                if (processedPartition >= checkpoints.size() - 1) {
                    return PartitionStatus::SUCCESS;
                }

                partitionIndex = processedPartition++;
                fnLocatingMB2W(dcCurrExp10, partitionIndex, static_cast<uint32_t>(checkpoints.size() - 1));
            }

            const PartitionStatus result = processPartition(partitionIndex, dcCurrExp10, aimExp10, cache);

            if (result != PartitionStatus::SUCCESS)
                return result;
        }
    }

    void MB2Locator::translateCenter(fixed_point_complex &dc, const fixed_point_complex &t,
                                     const fixed_point_complex &u) {
        prevCenter = currCenter;
        fixed_point_complex::add(temp, t, checkpoints.back().z);
        calcCenterOffset(dc, temp, u, threadTempCaches[0].temps);
        fixed_point_complex::add(currCenter, currCenter, dc);
    }

    void MB2Locator::rebaseCheckpoints(const fixed_point_complex &dc, const std::vector<fixed_point_complex> &tt,
                                       const std::vector<fixed_point_complex> &ut) {
        for (uint32_t i = 1; i < checkpoints.size(); ++i) {
            auto &checkpoint = checkpoints[i];

            fixed_point_complex::mul(temp, dc, ut[i], threadTempCaches[0].temps);
            fixed_point_complex::add(checkpoint.z, checkpoint.z, tt[i]);
            fixed_point_complex::add(checkpoint.z, checkpoint.z, temp);
        }
    }

    void MB2Locator::calculateAmplitudes(complex<dex> &fzgAn, complex<dex> &fpgBn, std::vector<fixed_point_complex> &tt,
                                         std::vector<fixed_point_complex> &ut) {
        fzgAn = complex<dex>::ONE;
        tt[0].zero();
        ut[0].zero();


        for (uint32_t i = 0; i < blockResults.size(); ++i) {
            const auto &blockResult = blockResults[i];
            fzgAn = (fzgAn * blockResult.fzgAn).try_normalized_value();

            fixed_point_complex::mul(tt[i + 1], tt[i], blockResult.an, threadTempCaches[0].temps);
            fixed_point_complex::add(tt[i + 1], tt[i + 1], blockResult.residual);

            fixed_point_complex::mul(ut[i + 1], ut[i], blockResult.an, threadTempCaches[0].temps);
            fixed_point_complex::add(ut[i + 1], ut[i + 1], blockResult.bn);
        }
        fpgBn = static_cast<complex<dex>>(ut.back());
    }

    int64_t MB2Locator::getCutDigitCount(const complex<dex> &an) { return rff_math::log10Approx(an.max()); }
    void MB2Locator::prepareApproxAmplitudes() {
        complex<dex> an = complex<dex>::ONE;
        for (uint32_t i = 0; i < static_cast<uint32_t>(blockResults.size()); ++i) {
            approxAmplitudes[i] = an;
            an *= blockResults[i].fzgAn;
            an = an.try_normalized_value();
        }
    }

    void MB2Locator::reserveExp10(fixed_point_complex &dc, std::vector<fixed_point_complex> &tt,
                                  std::vector<fixed_point_complex> &ut, const int64_t aimExp10) {

        // partition size A
        // maximum value 2^A
        // 2^A => (2^6)^(A/6) => 64^(A/6)
        // can be squared. multiplying 2
        const uint64_t alloc =
                -fixed_point_decimal::exp10_to_exp2div64(aimExp10 - Constants::Fractal::EXP10_ADDITION) * 2 + 1;
        const uint64_t abnAlloc =
                -fixed_point_decimal::exp10_to_exp2div64(aimExp10 - Constants::Fractal::EXP10_ADDITION) * 2 +
                reference.refSettings.partitionSize / 3 + 1;

        currCenter.try_realloc_inc(alloc);
        dc.try_realloc_inc(alloc);
        temp.try_realloc_inc(alloc);

        for (auto &tt0: tt) {
            tt0.try_realloc_inc(alloc);
        }
        for (auto &ut0: ut) {
            ut0.try_realloc_inc(alloc);
        }
        for (auto &checkpoint: checkpoints) {
            checkpoint.z.try_realloc_inc(alloc);
        }
        for (auto &threadTempCache: threadTempCaches) {
            threadTempCache.z.try_realloc_inc(alloc);
            threadTempCache.zExpected.try_realloc_inc(alloc);
            threadTempCache.c.try_realloc_inc(alloc);
            for (auto &t: threadTempCache.temps) {
                t.try_realloc_inc(abnAlloc);
            }
        }
        for (auto &blockResult: blockResults) {
            blockResult.an.try_realloc_inc(abnAlloc);
            blockResult.bn.try_realloc_inc(abnAlloc);
            blockResult.residual.try_realloc_inc(abnAlloc);
        }
    }

    void MB2Locator::setExp10(fixed_point_complex &dc, std::vector<fixed_point_complex> &tt,
                              std::vector<fixed_point_complex> &ut, const int64_t exp10) {

        currCenter.set_exp10(exp10);
        dc.set_exp10(exp10);
        temp.set_exp10(exp10);

        for (auto &tt0: tt) {
            tt0.set_exp10(exp10);
        }
        for (auto &ut0: ut) {
            ut0.set_exp10(exp10);
        }
        for (auto &checkpoint: checkpoints) {
            checkpoint.z.set_exp10(exp10);
        }
        for (auto &threadTempCache: threadTempCaches) {
            threadTempCache.z.set_exp10(exp10);
            threadTempCache.zExpected.set_exp10(exp10);
            threadTempCache.c.set_exp10(exp10);
            for (auto &t: threadTempCache.temps) {
                t.set_exp10(exp10);
            }
        }
        for (auto &blockResult: blockResults) {
            blockResult.an.set_exp10(exp10);
            blockResult.bn.set_exp10(exp10);
            blockResult.residual.set_exp10(exp10);
        }
    }

    bool MB2Locator::checkAndUpdateHistory(std::array<int64_t, EXP10_HISTORY_LENGTH> &exp10History,
                                           const int64_t dcCurrExp10, const bool burst) {
        for (uint32_t i = 1; i < static_cast<uint32_t>(exp10History.size()); ++i) {
            exp10History[i - 1] = exp10History[i];
        }
        exp10History.back() = dcCurrExp10;
        if (exp10History.front() - dcCurrExp10 <= 1 || dcCurrExp10 - exp10History[exp10History.size() - 2] > 10) {
            if (burst) {
                vkh::logger::log_err("Failed to locate minibrot using 'Burst-locate'. Please uncheck the “Use "
                                     "Burst-locate” box and try again.");
                return false;
            } else {
                vkh::logger::log_err(
                        "Failed to locate minibrot. it might be a bug! please report this issue to developer.");
                return false;
            }
        }
        return true;
    }

    void MB2Locator::solvePartitionsParallel(const int64_t aimExp10, const int64_t dcCurrExp10) {


        std::vector<std::unique_ptr<std::jthread>> threadPool(threads);
        // ReSharper disable once CppTooWideScope
        std::mutex partitionPickerMutex;
        // ReSharper disable once CppTooWideScope
        uint32_t processedPartition = 0;


        for (uint32_t i = 0; i < threadPool.size(); ++i) {
            threadPool[i] = std::make_unique<std::jthread>(
                    [this, dcCurrExp10, aimExp10, &partitionPickerMutex, &processedPartition, i] {
                        status[i] = processPartitions(dcCurrExp10, aimExp10, partitionPickerMutex, processedPartition,
                                                      threadTempCaches[i]);
                    });
        }

        // wait for complete
        for (const auto &thread: threadPool) {
            if (thread->joinable()) {
                thread->join();
            }
        }
    }
    void MB2Locator::refreshInfos(const complex<dex> &fzgAn, const complex<dex> &fpgBn, const fixed_point_complex &dc,
                                  complex<dex> &mbScale, double &aimLogZoom, int64_t &aimExp10, dex &dcd) {
        mbScale = fzgAn * fpgBn;
        aimLogZoom = rff_math::log10(mbScale.max());
        aimExp10 = Perturbator::logZoomToExp10(aimLogZoom + MB2_LOG_ZOOM_OFFSET);
        dcd = static_cast<complex<dex>>(dc).max();
    }

    bool MB2Locator::shouldAbort(const ParallelRenderState &state, const std::vector<PartitionStatus> &status) {
        if (state.interruptRequested()) {
            return true;
        }

        return std::ranges::any_of(status, [](const PartitionStatus &s) { return s != PartitionStatus::SUCCESS; });
    }

    std::optional<MB2LocateResult> MB2Locator::locate(const double viewWidth, const double viewHeight) {
        if (state.interruptRequested() || reference.checkpoints.empty() || reference.period.empty())
            return std::nullopt;

        const auto &rmDerivs = reference.getReturnMapDerivs();
        if (locSettings.fastEstimate && rmDerivs.empty()) {
            auto estimate = estimateCenter(viewWidth, viewHeight);
            if (state.interruptRequested())
                return std::nullopt;
            if (estimate) {
                vkh::logger::log("Locate Minibrot used the fast estimate (period {}).", itt::u128tostr(estimate->estimatedPeriod));
                return estimate;
            }
        }

        checkpoints = reference.checkpoints;
        if (!rmDerivs.empty()) {
            bool hasSkippedGap = false;
            for (size_t i = 0; i + 1 < checkpoints.size(); ++i) {
                if (checkpoints[i + 1].refIteration - checkpoints[i].refIteration > reference.refSettings.partitionSize) {
                    hasSkippedGap = true;
                    break;
                }
            }
            if (hasSkippedGap || reference.longestPeriod() >= rmDerivs[0].period * 2) {
                return locateWithReturnMap();
            }
        }

        if (checkpoints.size() < 2)
            return std::nullopt;

        auto dc = calcCenterOffset(reference);
        if (reference.dcMax < static_cast<complex<dex>>(dc).max()) {
            if (locSettings.fastEstimate && rmDerivs.empty()) {
                auto result = locateExtended(viewWidth, viewHeight);
                if (result || state.interruptRequested())
                    return result;
            }
            vkh::logger::log_err("Center could not be found");
            return std::nullopt;
        }
        if (locSettings.fastEstimate && rmDerivs.empty())
            vkh::logger::log("Fast estimate unavailable. Using the standard locator.");
        return refine(std::move(dc));
    }

    std::optional<MB2LocateResult> MB2Locator::refine(fixed_point_complex dc) {
        const int64_t refExp10 = Perturbator::logZoomToExp10(reference.logZoom);
        double aimLogZoom = reference.logZoom * 2;
        int64_t aimExp10 = refExp10 * 2;

        if (checkpoints.size() > std::numeric_limits<uint32_t>::max())
            return std::nullopt;

        // copy checkpoints
        blockResults.resize(checkpoints.size() - 1, BlockResult{
                                                            .residual = fixed_point_complex(0.0, 0.0, refExp10),
                                                            .fzgAn = complex<dex>::ONE,
                                                    });

        for (uint32_t i = 0; i < blockResults.size(); i++) {
            blockResults[i].fzgAn = checkpoints[i + 1].fzgAn;
        }

        approxAmplitudes.resize(checkpoints.size() - 1);
        status.resize(threads);
        threadTempCaches.resize(threads);

        complex<dex> fzgAn = complex<dex>::ONE;
        complex<dex> fpgBn = complex<dex>::ZERO;

        std::vector tt(checkpoints.size(), fixed_point_complex{0.0, 0.0, refExp10});
        std::vector ut(checkpoints.size(), fixed_point_complex{0.0, 0.0, refExp10});

        currCenter.set_exp10(refExp10);
        temp.set_exp10(refExp10);
        for (auto &t: threadTempCaches[0].temps) {
            t.set_exp10(refExp10);
        }


        fixed_point_complex::add(currCenter, currCenter, dc);

        dex dcd = static_cast<complex<dex>>(dc).max();
        complex<dex> mbScale = complex<dex>::ONE;

        std::array<int64_t, EXP10_HISTORY_LENGTH> exp10History{};
        // Fill with a large positive sentinel so low-zoom offsets (dcCurrExp10 = -1) do not false-abort on iteration 0.
        exp10History.fill(1000000);

        reserveExp10(dc, tt, ut, aimExp10);

        do {

            const int64_t dcCurrExp10 = dcd.is_zero() ? aimExp10 : rff_math::log10Approx(dcd);
            if (!checkAndUpdateHistory(exp10History, dcCurrExp10, locSettings.burst)) {
                return std::nullopt;
            }

            prepareApproxAmplitudes();
            solvePartitionsParallel(aimExp10, dcCurrExp10);
            if (shouldAbort(state, status))
                return std::nullopt;
            setExp10(dc, tt, ut, aimExp10);
            calculateAmplitudes(fzgAn, fpgBn, tt, ut);
            translateCenter(dc, tt.back(), ut.back());
            rebaseCheckpoints(dc, tt, ut);
            refreshInfos(fzgAn, fpgBn, dc, mbScale, aimLogZoom, aimExp10, dcd);

            if (mbScale.is_zero()) {
                vkh::logger::log_err("minibrot size cannot be measured");
                return std::nullopt;
            }

        } while (rff_math::log10(dcd) > -aimLogZoom);

        const auto resultLogZoom = aimLogZoom + MB2_LOG_ZOOM_OFFSET;

        return MB2LocateResult{.center = std::move(currCenter), .logZoom = resultLogZoom};
    }

    namespace {
        constexpr int MAX_LOCATOR_RM_DEGREE = 96;
        constexpr uint64_t MAX_LOCATOR_RAW_STEPS = 10000000ULL;

        enum class EvalStatus : uint8_t { SUCCESS, INTERRUPTED, ESCAPED, FAILED };

        struct LevelPlan {
            itt::ref period = 0;
            int parentIdx = -1;
            itt::ref subSteps = 0;
            int64_t shiftLimbs = 1;
            double log10A = 0.0;
            double digitsPerDeg = 10.0;
            complex<dex> aPeriodEst = complex<dex>::ONE;
        };

        struct LocatorPoly {
            itt::ref period = 0;
            int degree = 0;
            int64_t shiftLimbs = 1;
            int64_t polyExp2div64 = -1;
            std::vector<fixed_point_complex> coeffs{};
            std::vector<complex<dex>> coeffsDex{};
            std::vector<complex_dd_dex> coeffsDD{};
            std::array<complex_dd_dex, 3> bRemCoeffsDD{};
            complex<dex> aPeriod = complex<dex>::ONE;
            complex_dd_dex gPrime0DD = complex_dd_dex::ONE;
            bool valid = false;
        };

        complex<dex> normalizeC(complex<dex> v) {
            v.re.normalize();
            v.im.normalize();
            return v;
        }

        dex dexSqrt(dex v) {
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

        dex dexNorm(const complex<dex> &v) {
            dex n2 = v.norm_sqr();
            n2.normalize();
            return dexSqrt(n2);
        }

        double dexLog10(dex v) {
            v.normalize();
            if (v.mantissa <= 0.0) {
                return -1e30;
            }
            return rff_math::log10(v);
        }

        double dexLog2(dex v) {
            v.normalize();
            if (v.mantissa <= 0.0) {
                return -1e30;
            }
            return static_cast<double>(v.exp2) + std::log2(v.mantissa);
        }

        // Sets dst = 2^(-negLog2) exactly at exp2div64 < 0.
        void setPowerOfTwoBits(fixed_point_decimal &dst, const int64_t exp2div64, const int64_t negLog2) {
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

        void setPowerOfTwo64(fixed_point_decimal &dst, const int64_t exp2div64, const int64_t shiftLimbs) {
            setPowerOfTwoBits(dst, exp2div64, shiftLimbs * 64);
        }

        // Reinterprets src * 2^(64 * shiftLimbs) at src.exp2div64 + shiftLimbs without losing bits.
        void rescaleUpByShiftLimbs(fixed_point_decimal &dst, const fixed_point_decimal &src, const int64_t shiftLimbs) {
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
        void rescaleByBitsToExp(fixed_point_decimal &dst, const fixed_point_decimal &src, const int64_t shiftBits,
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

        void rescaleComplexToExp(fixed_point_complex &dst, const fixed_point_complex &src, const int64_t shiftBits,
                                 const int64_t targetExp2div64, const uint64_t allocLimbs) {
            rescaleByBitsToExp(dst.real, src.real, shiftBits, targetExp2div64);
            rescaleByBitsToExp(dst.imag, src.imag, shiftBits, targetExp2div64);
            dst.try_realloc_inc(allocLimbs);
        }

        // Converts an O(1)-scaled 106-bit complex_dd_dex to fixed_point_complex at exp2div64 preserving all 106 bits.
        fixed_point_complex ddDexToFpcAtExp(const complex_dd_dex &v, const int64_t exp2div64, const uint64_t allocLimbs) {
            const int64_t exp10Approx =
                    static_cast<int64_t>(std::floor(static_cast<double>(exp2div64) * 64.0 * 0.301029995663981)) - 2;
            auto mkDex = [](const int64_t e, const double m) {
                dex d{e, m};
                d.normalize();
                return d;
            };
            fixed_point_complex hi(mkDex(v.re.exp2, v.re.hi), mkDex(v.im.exp2, v.im.hi), exp10Approx);
            fixed_point_complex lo(mkDex(v.re.exp2, v.re.lo), mkDex(v.im.exp2, v.im.lo), exp10Approx);
            hi.real.set_exp2div64(exp2div64, true);
            hi.imag.set_exp2div64(exp2div64, true);
            lo.real.set_exp2div64(exp2div64, true);
            lo.imag.set_exp2div64(exp2div64, true);
            hi.try_realloc_inc(allocLimbs);
            lo.try_realloc_inc(allocLimbs);
            fixed_point_complex::add(hi, hi, lo);
            return hi;
        }

        // Computes out = num / denDD at outExp2div64 with power-of-two normalization to prevent overflow/underflow.
        bool scaledDivByDD(fixed_point_complex &out, const fixed_point_complex &num, const complex_dd_dex &denDD,
                           const int64_t outExp2div64) {
            const double denLog2 = dexLog2(dexNorm(denDD.toComplex<dex>()));
            if (denLog2 < -1e20) {
                return false;
            }
            if (num.is_zero()) {
                out.real.set_exp2div64(outExp2div64, false);
                out.imag.set_exp2div64(outExp2div64, false);
                out.zero();
                return true;
            }
            const double numLog2 = dexLog2(dexNorm(static_cast<complex<dex>>(num)));
            if (numLog2 < -1e20) {
                out.real.set_exp2div64(outExp2div64, false);
                out.imag.set_exp2div64(outExp2div64, false);
                out.zero();
                return true;
            }

            const int64_t numShift = -static_cast<int64_t>(std::llround(numLog2));
            const int64_t denShift = -static_cast<int64_t>(std::llround(denLog2));
            const double qLog2 = numLog2 - denLog2;
            const int64_t reqFracBits = static_cast<int64_t>(std::ceil(qLog2)) - 64 * outExp2div64 + 128;
            const int64_t divExp2div64 = (reqFracBits > 64) ? -((reqFracBits + 63) >> 6) : -4;
            const uint64_t divAlloc = static_cast<uint64_t>(-divExp2div64 * 2 + 8);

            fixed_point_complex numS{};
            rescaleComplexToExp(numS, num, numShift, divExp2div64, divAlloc);
            fixed_point_complex denS = ddDexToFpcAtExp(denDD.mulPow2(denShift), divExp2div64, divAlloc);
            if (denS.is_zero()) {
                return false;
            }

            fixed_point_complex qS{};
            qS.real.set_exp2div64(divExp2div64, false);
            qS.imag.set_exp2div64(divExp2div64, false);
            qS.try_realloc_inc(divAlloc);
            std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> temps{};
            for (auto &t : temps) {
                t.set_exp2div64(divExp2div64, false);
                t.try_realloc_inc(divAlloc, false);
            }
            fixed_point_complex::div(qS, numS, denS, temps, nullptr);

            const uint64_t outAlloc = static_cast<uint64_t>(-outExp2div64 * 2 + 8);
            rescaleComplexToExp(out, qS, denShift - numShift, outExp2div64, outAlloc);
            return true;
        }

        // Computes out = (curZ * dcStep) / dzStep at outExp2div64 with power-of-two normalization.
        bool scaledSecantQuotient(fixed_point_complex &out, const fixed_point_complex &curZ,
                                  const fixed_point_complex &dcStep, const fixed_point_complex &dzStep,
                                  const int64_t outExp2div64) {
            if (dzStep.is_zero()) {
                return false;
            }
            if (curZ.is_zero() || dcStep.is_zero()) {
                out.real.set_exp2div64(outExp2div64, false);
                out.imag.set_exp2div64(outExp2div64, false);
                out.zero();
                return true;
            }
            const double zLog2 = dexLog2(dexNorm(static_cast<complex<dex>>(curZ)));
            const double dcLog2 = dexLog2(dexNorm(static_cast<complex<dex>>(dcStep)));
            const double dzLog2 = dexLog2(dexNorm(static_cast<complex<dex>>(dzStep)));
            if (dzLog2 < -1e20) {
                return false;
            }
            if (zLog2 < -1e20 || dcLog2 < -1e20) {
                out.real.set_exp2div64(outExp2div64, false);
                out.imag.set_exp2div64(outExp2div64, false);
                out.zero();
                return true;
            }

            const int64_t zShift = -static_cast<int64_t>(std::llround(zLog2));
            const int64_t dcShift = -static_cast<int64_t>(std::llround(dcLog2));
            const int64_t dzShift = -static_cast<int64_t>(std::llround(dzLog2));
            const double qLog2 = zLog2 + dcLog2 - dzLog2;
            const int64_t reqFracBits = static_cast<int64_t>(std::ceil(qLog2)) - 64 * outExp2div64 + 128;
            const int64_t divExp2div64 = (reqFracBits > 64) ? -((reqFracBits + 63) >> 6) : -4;
            const uint64_t divAlloc = static_cast<uint64_t>(-divExp2div64 * 2 + 8);

            fixed_point_complex zS{}, dcS{}, dzS{}, prodS{}, qS{};
            rescaleComplexToExp(zS, curZ, zShift, divExp2div64, divAlloc);
            rescaleComplexToExp(dcS, dcStep, dcShift, divExp2div64, divAlloc);
            rescaleComplexToExp(dzS, dzStep, dzShift, divExp2div64, divAlloc);
            if (dzS.is_zero()) {
                return false;
            }
            prodS.real.set_exp2div64(divExp2div64, false);
            prodS.imag.set_exp2div64(divExp2div64, false);
            prodS.try_realloc_inc(divAlloc);
            qS.real.set_exp2div64(divExp2div64, false);
            qS.imag.set_exp2div64(divExp2div64, false);
            qS.try_realloc_inc(divAlloc);

            std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> temps{};
            for (auto &t : temps) {
                t.set_exp2div64(divExp2div64, false);
                t.try_realloc_inc(divAlloc, false);
            }
            fixed_point_complex::mul(prodS, zS, dcS, temps, nullptr);
            fixed_point_complex::div(qS, prodS, dzS, temps, nullptr);

            const uint64_t outAlloc = static_cast<uint64_t>(-outExp2div64 * 2 + 8);
            rescaleComplexToExp(out, qS, dzShift - zShift - dcShift, outExp2div64, outAlloc);
            return true;
        }

        // Derives the exact hierarchical return-map plan and empirical convergence rate from reference metadata.
        std::vector<LevelPlan> buildLevelPlans(const std::vector<ReturnMapDerivInfo> &rmDerivs,
                                               const itt::ref targetPeriod) {
            std::vector<LevelPlan> plans;
            plans.reserve(rmDerivs.size());
            for (const auto &info : rmDerivs) {
                if (info.period < 2 || info.period > targetPeriod || info.gPrimeCoeffsDD.empty()) {
                    continue;
                }
                int parentIdx = -1;
                if (!plans.empty()) {
                    for (int j = static_cast<int>(plans.size()) - 1; j >= 0; --j) {
                        if (info.period > plans[j].period && (info.period % plans[j].period) == 0) {
                            parentIdx = j;
                            break;
                        }
                    }
                    if (parentIdx < 0) {
                        continue;
                    }
                }
                const complex<dex> aEst = info.gPrimeCoeffsDD[0].toComplex<dex>();
                const double log10A = dexLog10(dexNorm(aEst));
                if (log10A < 1.0) {
                    continue;
                }
                const double shiftDigits = static_cast<double>(info.shiftLimbs) * 64.0 * 0.301029995663981;
                double maxLog10Slope = log10A - shiftDigits;
                for (size_t k = 2; k <= info.gPrimeCoeffsDD.size(); ++k) {
                    const double gk = dexLog10(dexNorm(info.gPrimeCoeffsDD[k - 1].toComplex<dex>()));
                    if (gk > -1e20) {
                        const double ratio = gk - std::log10(static_cast<double>(k)) - log10A;
                        maxLog10Slope = std::max(maxLog10Slope, ratio / static_cast<double>(k - 1));
                    }
                }
                // Actual max |uTilde| on the operating domain |w| <= 2.5 is min(0.85, 2^(64*s) * 6.25 / |A_p|^2).
                const double log10UTildeMax =
                        std::min(std::log10(0.85), shiftDigits + std::log10(6.25) - 2.0 * log10A);
                const double log10RhoActual = maxLog10Slope + log10UTildeMax;
                const double digitsPerDeg = std::clamp(-log10RhoActual, 1.0, 200.0);

                LevelPlan plan{};
                plan.period = info.period;
                plan.parentIdx = parentIdx;
                plan.subSteps = (parentIdx >= 0) ? (info.period / plans[parentIdx].period) : info.period;
                plan.shiftLimbs = std::max<int64_t>(1, info.shiftLimbs);
                plan.log10A = log10A;
                plan.digitsPerDeg = digitsPerDeg;
                plan.aPeriodEst = aEst;
                plans.push_back(plan);
            }
            return plans;
        }

        int chooseLevelDegree(const LevelPlan &plan, const int64_t buildExp10, const int extraDeg) {
            const double neededDigits = std::max(28.0, static_cast<double>(-buildExp10) - 2.0 * plan.log10A + 28.0);
            const int rawDeg = 1 + static_cast<int>(std::ceil(neededDigits / plan.digitsPerDeg)) + 2 + extraDeg;
            return std::clamp(rawDeg, 2, MAX_LOCATOR_RM_DEGREE);
        }

        // Builds the base L0 return-map polynomial at cOrig using parallel prefix jet composition and limb tapering.
        EvalStatus buildBasePoly(const ParallelRenderState &state, const uint32_t threads,
                                 const fixed_point_complex &cOrig, const LevelPlan &plan, const int deg,
                                 const int64_t buildExp10, LocatorPoly &outPoly) {
            const itt::ref p = plan.period;
            const int64_t shiftLimbs = plan.shiftLimbs;
            std::vector<fixed_point_complex> P(deg + 1);
            P[0] = cOrig.create_variant(buildExp10);
            const int64_t initExp2div64 = P[0].real.exp2div64;
            if (-initExp2div64 <= shiftLimbs + 1) {
                return EvalStatus::FAILED;
            }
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
            std::array<complex_dd_dex, 3> bRemDD{complex_dd_dex::ZERO, complex_dd_dex::ZERO, complex_dd_dex::ZERO};
            int64_t prevExp2div64 = initExp2div64;
            const dex two(2.0);
            const dex bailoutSqr(1e16);

            const uint64_t estWork = static_cast<uint64_t>(p) * static_cast<uint64_t>(deg) *
                                     static_cast<uint64_t>(std::max<int64_t>(1, -initExp2div64));
            const uint32_t maxThreads = std::min<uint32_t>(std::max<uint32_t>(1u, threads), 64u);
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
                        return EvalStatus::INTERRUPTED;
                    }
                    const complex_dd_dex zStepDD = complex_dd_dex::fromFpc(P[0]);
                    const complex_dd_dex c1StepDD = complex_dd_dex::fromFpc(P[1]);
                    const complex_dd_dex c2StepDD = deg >= 2 ? complex_dd_dex::fromFpc(P[2]) : complex_dd_dex::ZERO;
                    const complex<dex> zStepDex = zStepDD.toComplex<dex>();
                    if (zStepDex.norm_sqr() > bailoutSqr) {
                        return EvalStatus::ESCAPED;
                    }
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

                    bRemDD[2] = (zStepDD * bRemDD[2] + c1StepDD * bRemDD[1] + c2StepDD * bRemDD[0]).mul2();
                    bRemDD[1] = (zStepDD * bRemDD[1] + c1StepDD * bRemDD[0]).mul2();
                    bRemDD[0] = (zStepDD * bRemDD[0]).mul2() + dd_dex::ONE;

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
                        series_compose::swapFpc(P[k], acc);
                    }

                    fixed_point_complex::sqr(P[0], P[0], bTemps, nullptr);
                    fixed_point_complex::add(P[0], P[0], cBuild);
                }
            } else {
                double realMulsPerStep = 2.0;
                for (int k = 1; k <= deg; ++k) {
                    realMulsPerStep += 3.0 + 3.0 * static_cast<double>((k - 1) / 2);
                    if ((k & 1) == 0) {
                        realMulsPerStep += 2.0;
                    }
                }
                const double n0 = static_cast<double>(-initExp2div64);
                const int64_t endExp10Est = std::min<int64_t>(
                        -1, buildExp10 + static_cast<int64_t>(rff_math::log10Approx(plan.aPeriodEst.max())));
                const double n1 = static_cast<double>(-fixed_point_decimal::exp10_to_exp2div64(endExp10Est));
                const double gamma = 1.0 - 2.0 / realMulsPerStep;
                const double geomDenom = 1.0 - std::pow(gamma, static_cast<double>(numChunks));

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
                    tBounds[i] =
                            std::clamp<itt::ref>(rawT, tBounds[i - 1] + 1, p - static_cast<itt::ref>(numChunks - i));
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
                std::atomic<bool> escaped{false};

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
                            (aborted.load(std::memory_order_relaxed) || escaped.load(std::memory_order_relaxed) ||
                             state.interruptRequested())) {
                            aborted.store(true, std::memory_order_relaxed);
                            return;
                        }
                        const complex_dd_dex zStepDD = complex_dd_dex::fromFpc(Q[0]);
                        const complex_dd_dex c1StepDD = complex_dd_dex::fromFpc(Q[1]);
                        const complex_dd_dex c2StepDD = deg >= 2 ? complex_dd_dex::fromFpc(Q[2]) : complex_dd_dex::ZERO;
                        const complex<dex> zStepDex = zStepDD.toComplex<dex>();
                        if (zStepDex.norm_sqr() > bailoutSqr) {
                            escaped.store(true, std::memory_order_relaxed);
                            return;
                        }
                        localA = normalizeC(localA * zStepDex * two);
                        const int64_t currExp10 = std::min<int64_t>(
                                -1, buildExp10 + static_cast<int64_t>(rff_math::log10Approx(localA.max())));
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
                            series_compose::swapFpc(Q[k], acc);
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
                        return EvalStatus::INTERRUPTED;
                    }
                    if (escaped.load(std::memory_order_relaxed)) {
                        break;
                    }
                    const complex<dex> zStepDex = static_cast<complex<dex>>(zScalar);
                    if (zStepDex.norm_sqr() > bailoutSqr) {
                        escaped.store(true, std::memory_order_relaxed);
                        break;
                    }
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

                if (!escaped.load(std::memory_order_relaxed) && !aborted.load(std::memory_order_relaxed)) {
                    runChunk(numChunks - 1, std::move(zScalar), scalarA, scalarPrevExp2div64);
                }
                workers.clear();

                if (state.interruptRequested() || aborted.load(std::memory_order_relaxed)) {
                    return EvalStatus::INTERRUPTED;
                }
                if (escaped.load(std::memory_order_relaxed)) {
                    return EvalStatus::ESCAPED;
                }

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
                        for (int k = 1; k <= deg; ++k) {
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
                        series_compose::swapFpc(delta[k], rPoly[k]);
                    }
                    deltaExp = ch.endExp2div64;
                }

                P = std::move(delta);
                P[0] = std::move(chunks[numChunks - 1].Q[0]);
                prevExp2div64 = chunks[numChunks - 1].endExp2div64;
            }

            outPoly = LocatorPoly{};
            outPoly.period = p;
            outPoly.degree = deg;
            outPoly.shiftLimbs = shiftLimbs;
            outPoly.polyExp2div64 = prevExp2div64;
            outPoly.coeffs = std::move(P);
            outPoly.coeffsDex.resize(deg + 1);
            outPoly.coeffsDD.resize(deg + 1);
            for (int k = 0; k <= deg; ++k) {
                outPoly.coeffsDex[k] = static_cast<complex<dex>>(outPoly.coeffs[k]);
                outPoly.coeffsDD[k] = complex_dd_dex::fromFpc(outPoly.coeffs[k]);
            }
            outPoly.bRemCoeffsDD = bRemDD;
            outPoly.gPrime0DD = outPoly.coeffsDD[1].mulPow2(64 * shiftLimbs);
            outPoly.aPeriod = outPoly.gPrime0DD.toComplex<dex>();
            outPoly.valid = true;
            return EvalStatus::SUCCESS;
        }

        // Promotes parent by m macro-steps via parallel Brent-Kung series composition.
        EvalStatus promoteLocatorPoly(const ParallelRenderState &state, const uint32_t threads,
                                      const LocatorPoly &parent, const itt::ref m, const int deg,
                                      const int64_t shiftLimbs, const int64_t buildExp10, LocatorPoly &outPoly,
                                      bool &outDomainExceeded) {
            outDomainExceeded = false;
            const int dp = parent.degree;
            const int64_t sp = parent.shiftLimbs;
            const int64_t deltaShift = shiftLimbs - sp;
            if (deltaShift < 0 || -parent.polyExp2div64 <= shiftLimbs + 1) {
                return EvalStatus::FAILED;
            }
            const dex two(2.0);
            const dex invSp{64 * sp, 1.0};
            const int64_t startExp = std::min<int64_t>(parent.polyExp2div64, -1);
            const double parentAllowedLog10 = static_cast<double>(buildExp10) + dexLog10(dexNorm(parent.aPeriod)) - 10.0;

            auto isParentStepSafe = [&](const complex<dex> &uTilde0, bool &domainHit) -> bool {
                const dex uNorm = dexNorm(uTilde0);
                if (uNorm > dex(0.85)) {
                    domainHit = true;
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
                prevErr.normalize();
                return dexLog10(std::max(lastErr, prevErr)) <= parentAllowedLog10;
            };

            auto advanceJetOnce = [&](std::vector<fixed_point_complex> &Q, std::array<complex_dd_dex, 3> &bRem,
                                      complex<dex> &localA, const std::vector<fixed_point_complex> &pCoeffs,
                                      std::vector<fixed_point_complex> &qEval, std::vector<fixed_point_complex> &uEval,
                                      std::vector<fixed_point_complex> &uTilde, std::vector<fixed_point_complex> &qNext,
                                      fixed_point_complex &sqrTerm, series_compose::Workspace &ws,
                                      std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> &wTemps,
                                      const int64_t curExp, bool &domainHit) -> bool {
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
                if (!isParentStepSafe(u0DD.toComplex<dex>(), domainHit)) {
                    return false;
                }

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
                        const double c3 =
                                static_cast<double>(k) * static_cast<double>(k - 1) * static_cast<double>(k - 2);
                        pD3 = pD3 + (parent.coeffsDD[k] * dd_dex::fromDouble(c3)) * pow3;
                        pow3 = pow3 * u0DD;
                    }
                }

                const int64_t spBits = 64 * sp;
                const complex_dd_dex gp0 = pD1.mulPow2(spBits);
                const complex_dd_dex gp1 = (pD2 * u1DD).mulPow2(spBits);
                const complex_dd_dex gp2 =
                        (pD2 * u2DD + (pD3 * dd_dex::fromDouble(0.5)) * (u1DD * u1DD)).mulPow2(spBits);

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
                    series_compose::swapFpc(Q[k], qNext[k]);
                }
                return true;
            };

            std::vector<fixed_point_complex> P(deg + 1);
            std::array<complex_dd_dex, 3> bRemDD{};
            int64_t finalExp2div64 = startExp;

            const uint64_t estWork = static_cast<uint64_t>(m) * static_cast<uint64_t>(deg) * static_cast<uint64_t>(dp) *
                                     static_cast<uint64_t>(std::max<int64_t>(1, -startExp));
            const uint32_t maxThreads = std::min<uint32_t>(std::max<uint32_t>(1u, threads), 32u);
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
                for (itt::ref step = 1; step < m; ++step) {
                    if ((step & 63u) == 0 && state.interruptRequested()) {
                        return EvalStatus::INTERRUPTED;
                    }
                    bool domHit = false;
                    if (!advanceJetOnce(P, bRemDD, buildA, pCoeffs, qEval, uEval, uTilde, qNext, sqrTerm, ws, wTemps,
                                        startExp, domHit)) {
                        outDomainExceeded = domHit;
                        promotionUnsafe = true;
                        break;
                    }
                }
                finalExp2div64 = startExp;
            } else {
                std::vector<itt::ref> tBounds(numChunks + 1);
                tBounds[0] = 1;
                tBounds[numChunks] = m;
                for (uint32_t i = 1; i < numChunks; ++i) {
                    const itt::ref rawT = 1 + ((m - 1) * i) / numChunks;
                    tBounds[i] =
                            std::clamp<itt::ref>(rawT, tBounds[i - 1] + 1, m - static_cast<itt::ref>(numChunks - i));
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
                std::atomic<bool> domFlag{false};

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
                                                  unsafeFlag.load(std::memory_order_relaxed) ||
                                                  state.interruptRequested())) {
                            aborted.store(true, std::memory_order_relaxed);
                            return;
                        }
                        bool domHit = false;
                        if (!advanceJetOnce(Q, bRemLocal, localA, pCoeffs, qEval, uEval, uTilde, qNext, sqrTerm, ws,
                                            wTemps, curExp, domHit)) {
                            if (domHit) {
                                domFlag.store(true, std::memory_order_relaxed);
                            }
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

                const int64_t sExp = startExp;
                const uint64_t sAlloc = static_cast<uint64_t>(-sExp * 2 + 4);
                std::vector<fixed_point_complex> sParentCoeffs(dp + 1);
                for (int k = 0; k <= dp; ++k) {
                    sParentCoeffs[k] = parent.coeffs[k];
                    sParentCoeffs[k].real.set_exp2div64(sExp, true);
                    sParentCoeffs[k].imag.set_exp2div64(sExp, true);
                    sParentCoeffs[k].try_realloc_inc(sAlloc);
                }

                fixed_point_complex zScalar = sParentCoeffs[0];
                complex<dex> scalarA = parent.aPeriod;
                std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> sTemps{};
                fixed_point_complex uScalar{}, uTildeScalar{}, mulTmp{};

                auto stepScalarParent = [&](fixed_point_complex &zs, complex<dex> &sa) -> bool {
                    const int64_t evalExp = sExp - sp;
                    const uint64_t evalAlloc = static_cast<uint64_t>(-evalExp * 2 + 4);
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
                    bool domHit = false;
                    if (!isParentStepSafe(uTildeDex, domHit)) {
                        if (domHit) {
                            domFlag.store(true, std::memory_order_relaxed);
                        }
                        return false;
                    }
                    const complex<dex> zStepDex = static_cast<complex<dex>>(zs);
                    complex<dex> pD1 = complex<dex>::ZERO;
                    complex<dex> uPow = complex<dex>::ONE;
                    for (int k = 1; k <= dp; ++k) {
                        pD1 = normalizeC(pD1 + parent.coeffsDex[k] * dex(static_cast<double>(k)) * uPow);
                        uPow = normalizeC(uPow * uTildeDex);
                    }
                    sa = normalizeC(normalizeC(sa * zStepDex * two) * normalizeC(pD1 * invSp));

                    for (auto &t : sTemps) {
                        t.set_exp2div64(sExp, false);
                    }
                    mulTmp.real.set_exp2div64(sExp, false);
                    mulTmp.imag.set_exp2div64(sExp, false);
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
                        return EvalStatus::INTERRUPTED;
                    }
                    if (unsafeFlag.load(std::memory_order_relaxed)) {
                        break;
                    }
                    if (step == tBounds[nextChunk] && nextChunk < numChunks - 1) {
                        const uint32_t ci = nextChunk;
                        fixed_point_complex zCopy = zScalar;
                        const complex<dex> aCopy = scalarA;
                        workers.emplace_back([&, ci, zInit = std::move(zCopy), aCopy]() mutable {
                            runPromoteChunk(ci, std::move(zInit), aCopy, sExp);
                        });
                        ++nextChunk;
                    } else if (step == tBounds[numChunks - 1] && nextChunk == numChunks - 1) {
                        break;
                    }
                    if (!stepScalarParent(zScalar, scalarA)) {
                        unsafeFlag.store(true, std::memory_order_relaxed);
                        break;
                    }
                }

                if (!unsafeFlag.load(std::memory_order_relaxed) && !aborted.load(std::memory_order_relaxed)) {
                    runPromoteChunk(numChunks - 1, std::move(zScalar), scalarA, sExp);
                }
                workers.clear();

                if (state.interruptRequested()) {
                    return EvalStatus::INTERRUPTED;
                }
                if (unsafeFlag.load(std::memory_order_relaxed) || aborted.load(std::memory_order_relaxed)) {
                    outDomainExceeded = domFlag.load(std::memory_order_relaxed);
                    promotionUnsafe = true;
                } else {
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
                            for (int k = 1; k <= deg; ++k) {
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

                        series_compose::composeSeriesMod(rPoly, ch.Q, deg, dScaled, deg, true, compExp, compAlloc,
                                                         compWs, cTemps);

                        if (compExp != ch.endExp2div64) {
                            for (int k = 1; k <= deg; ++k) {
                                rPoly[k].real.set_exp2div64(ch.endExp2div64, true);
                                rPoly[k].imag.set_exp2div64(ch.endExp2div64, true);
                            }
                        }
                        for (int k = 1; k <= deg; ++k) {
                            series_compose::swapFpc(delta[k], rPoly[k]);
                        }
                        deltaExp = ch.endExp2div64;
                    }

                    P = std::move(delta);
                    P[0] = std::move(chunks[numChunks - 1].Q[0]);
                    finalExp2div64 = chunks[numChunks - 1].endExp2div64;
                }
            }

            if (promotionUnsafe) {
                return EvalStatus::FAILED;
            }

            outPoly = LocatorPoly{};
            outPoly.period = parent.period * m;
            outPoly.degree = deg;
            outPoly.shiftLimbs = shiftLimbs;
            outPoly.polyExp2div64 = finalExp2div64;
            outPoly.coeffs = std::move(P);
            outPoly.coeffsDex.resize(deg + 1);
            outPoly.coeffsDD.resize(deg + 1);
            for (int k = 0; k <= deg; ++k) {
                outPoly.coeffsDex[k] = static_cast<complex<dex>>(outPoly.coeffs[k]);
                outPoly.coeffsDD[k] = complex_dd_dex::fromFpc(outPoly.coeffs[k]);
            }
            outPoly.bRemCoeffsDD = bRemDD;
            outPoly.gPrime0DD = outPoly.coeffsDD[1].mulPow2(64 * shiftLimbs);
            outPoly.aPeriod = outPoly.gPrime0DD.toComplex<dex>();
            outPoly.valid = true;
            return EvalStatus::SUCCESS;
        }

        // Attempts one return-map jump of period poly.period from (curZ, curA, curBDD) with truncation error verification.
        bool tryLocatorJump(const LocatorPoly &poly, const int64_t buildExp10, fixed_point_complex &curZ,
                            complex<dex> &curA, complex_dd_dex &curBDD) {
            const dex two(2.0);
            const complex<dex> z0Dex = static_cast<complex<dex>>(curZ);
            const complex<dex> uDex = normalizeC(z0Dex * z0Dex);
            const dex invS{64 * poly.shiftLimbs, 1.0};
            const complex<dex> uTildeDex = normalizeC(uDex * invS);
            const dex uTildeNorm = dexNorm(uTildeDex);
            if (uTildeNorm > dex(0.85)) {
                return false;
            }

            dex uPow = dex::ONE;
            for (int k = 0; k < poly.degree; ++k) {
                uPow = uPow * uTildeNorm;
                uPow.normalize();
            }
            dex lastTermErr = dexNorm(poly.coeffsDex[poly.degree]) * uPow;
            lastTermErr.normalize();
            dex prevEnvErr = dex(4.0) * dexNorm(poly.coeffsDex[poly.degree - 1]) * dexNorm(poly.coeffsDex[1]) * uPow;
            prevEnvErr.normalize();
            const double allowedLog10 = static_cast<double>(buildExp10) + dexLog10(dexNorm(poly.aPeriod)) - 10.0;
            if (dexLog10(std::max(lastTermErr, prevEnvErr)) > allowedLog10) {
                return false;
            }

            const int64_t evalExp2div64 = poly.polyExp2div64 - poly.shiftLimbs;
            fixed_point_complex zEval = curZ;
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
            if (zNextDex.norm_sqr() > dex(1e16)) {
                return false;
            }

            const complex_dd_dex z0DD = complex_dd_dex::fromFpc(curZ);
            const complex_dd_dex uDD = complex_dd_dex::fromFpc(uVal);
            const complex_dd_dex uTildeDD = uDD.mulPow2(64 * poly.shiftLimbs);
            complex_dd_dex derivScaledDD = complex_dd_dex::ZERO;
            complex_dd_dex uTildePowDD = complex_dd_dex::ONE;
            for (int k = 1; k <= poly.degree; ++k) {
                derivScaledDD =
                        derivScaledDD + (poly.coeffsDD[k] * dd_dex::fromDouble(static_cast<double>(k))) * uTildePowDD;
                uTildePowDD = uTildePowDD * uTildeDD;
            }
            const complex_dd_dex gPrimeDD = derivScaledDD.mulPow2(64 * poly.shiftLimbs);
            const complex_dd_dex bRemAtU =
                    poly.bRemCoeffsDD[0] + uTildeDD * (poly.bRemCoeffsDD[1] + uTildeDD * poly.bRemCoeffsDD[2]);
            const complex_dd_dex b1DD = (curBDD * z0DD).mul2() + dd_dex::ONE;

            curBDD = gPrimeDD * b1DD + bRemAtU;
            curA = normalizeC(normalizeC(curA * z0Dex * two) * gPrimeDD.toComplex<dex>());
            curZ = std::move(zNext);
            return true;
        }

        // Evaluates exact z_P(c), A_P(c), and 106-bit B_P(c) for targetPeriod using hierarchical return maps.
        EvalStatus evalOrbitWithReturnMap(const ParallelRenderState &state, const uint32_t threads,
                                          const fixed_point_complex &c, const itt::ref targetPeriod,
                                          const int64_t buildExp10, const std::vector<LevelPlan> &plans,
                                          const int64_t reportExp10, const FnListeners::FnLocatingMB2W &fnReport,
                                          fixed_point_complex &outZ, complex<dex> &outA, complex_dd_dex &outBDD) {
            const uint32_t totalStages = static_cast<uint32_t>(plans.size()) + 1u;
            std::vector<LocatorPoly> stack(plans.size());

            fnReport(reportExp10, 0u, totalStages);
            const int deg0 = chooseLevelDegree(plans[0], buildExp10, 0);
            if (const EvalStatus st = buildBasePoly(state, threads, c, plans[0], deg0, buildExp10, stack[0]);
                st != EvalStatus::SUCCESS) {
                return st;
            }

            itt::ref curIter = stack[0].period;
            fixed_point_complex curZ = stack[0].coeffs[0];
            complex<dex> curA = stack[0].aPeriod;
            complex_dd_dex curBDD = stack[0].gPrime0DD + stack[0].bRemCoeffsDD[0];

            for (size_t idx = 1; idx < plans.size(); ++idx) {
                fnReport(reportExp10, static_cast<uint32_t>(idx), totalStages);
                const int pIdx = plans[idx].parentIdx;
                if (pIdx < 0 || !stack[pIdx].valid) {
                    continue;
                }
                const int deg = chooseLevelDegree(plans[idx], buildExp10, 0);
                bool domExceeded = false;
                EvalStatus st = promoteLocatorPoly(state, threads, stack[pIdx], plans[idx].subSteps, deg,
                                                   plans[idx].shiftLimbs, buildExp10, stack[idx], domExceeded);
                if (st == EvalStatus::INTERRUPTED) {
                    return st;
                }
                // Retry once with higher parent degree if truncation bound was tight without exceeding |uTilde| <= 0.85.
                if (st != EvalStatus::SUCCESS && !domExceeded && stack[pIdx].degree < MAX_LOCATOR_RM_DEGREE) {
                    const int bumpedDeg = std::min(MAX_LOCATOR_RM_DEGREE, stack[pIdx].degree + 16);
                    EvalStatus rebuildSt = EvalStatus::FAILED;
                    if (pIdx == 0) {
                        rebuildSt = buildBasePoly(state, threads, c, plans[0], bumpedDeg, buildExp10, stack[0]);
                    } else if (plans[pIdx].parentIdx >= 0 && stack[plans[pIdx].parentIdx].valid) {
                        bool dummyDom = false;
                        rebuildSt = promoteLocatorPoly(state, threads, stack[plans[pIdx].parentIdx],
                                                       plans[pIdx].subSteps, bumpedDeg, plans[pIdx].shiftLimbs,
                                                       buildExp10, stack[pIdx], dummyDom);
                    }
                    if (rebuildSt == EvalStatus::INTERRUPTED) {
                        return rebuildSt;
                    }
                    if (rebuildSt == EvalStatus::SUCCESS) {
                        st = promoteLocatorPoly(state, threads, stack[pIdx], plans[idx].subSteps, deg,
                                                plans[idx].shiftLimbs, buildExp10, stack[idx], domExceeded);
                        if (st == EvalStatus::INTERRUPTED) {
                            return st;
                        }
                    }
                }
                if (st == EvalStatus::SUCCESS && stack[idx].period <= targetPeriod) {
                    curIter = stack[idx].period;
                    curZ = stack[idx].coeffs[0];
                    curA = stack[idx].aPeriod;
                    curBDD = stack[idx].gPrime0DD + stack[idx].bRemCoeffsDD[0];
                }
            }

            fnReport(reportExp10, static_cast<uint32_t>(plans.size()), totalStages);

            const dex two(2.0);
            const dex bailoutSqr(1e16);
            uint64_t rawSteps = 0;
            fixed_point_complex cRaw{};
            std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> rawTemps{};
            int64_t rawExp2div64 = 0;

            while (curIter < targetPeriod) {
                if (state.interruptRequested()) {
                    return EvalStatus::INTERRUPTED;
                }
                const itt::ref remaining = targetPeriod - curIter;
                bool jumped = false;
                for (int lvl = static_cast<int>(stack.size()) - 1; lvl >= 0; --lvl) {
                    if (!stack[lvl].valid || stack[lvl].period > remaining) {
                        continue;
                    }
                    if (tryLocatorJump(stack[lvl], buildExp10, curZ, curA, curBDD)) {
                        curIter += stack[lvl].period;
                        jumped = true;
                        break;
                    }
                }
                if (jumped) {
                    rawExp2div64 = 0;
                    continue;
                }

                if (rawSteps >= MAX_LOCATOR_RAW_STEPS) {
                    return EvalStatus::FAILED;
                }
                const complex_dd_dex z0DD = complex_dd_dex::fromFpc(curZ);
                const complex<dex> z0Dex = z0DD.toComplex<dex>();
                if (z0Dex.norm_sqr() > bailoutSqr) {
                    return EvalStatus::ESCAPED;
                }
                if (curIter > 0) {
                    curA = normalizeC(curA * z0Dex * two);
                }
                curBDD = (curBDD * z0DD).mul2() + dd_dex::ONE;

                const int64_t currExp10 =
                        std::min<int64_t>(-1, buildExp10 + static_cast<int64_t>(rff_math::log10Approx(curA.max())));
                const int64_t currExp2div64 = fixed_point_decimal::exp10_to_exp2div64(currExp10);
                if (currExp2div64 != rawExp2div64) {
                    const uint64_t rawAlloc = static_cast<uint64_t>(-currExp2div64 * 2 + 4);
                    curZ.real.set_exp2div64(currExp2div64, true);
                    curZ.imag.set_exp2div64(currExp2div64, true);
                    curZ.try_realloc_inc(rawAlloc);
                    cRaw = c;
                    cRaw.real.set_exp2div64(currExp2div64, true);
                    cRaw.imag.set_exp2div64(currExp2div64, true);
                    cRaw.try_realloc_inc(rawAlloc);
                    for (auto &t : rawTemps) {
                        t.set_exp2div64(currExp2div64, false);
                        t.try_realloc_inc(rawAlloc, false);
                    }
                    rawExp2div64 = currExp2div64;
                }
                fixed_point_complex::sqr(curZ, curZ, rawTemps, nullptr);
                fixed_point_complex::add(curZ, curZ, cRaw);
                ++curIter;
                ++rawSteps;
            }

            outZ = std::move(curZ);
            outA = curA;
            outBDD = curBDD;
            return EvalStatus::SUCCESS;
        }
    } // namespace

    std::optional<MB2LocateResult> MB2Locator::locateWithReturnMap() {
        const itt::ref targetPeriod = reference.longestPeriod();
        const std::vector<LevelPlan> plans = buildLevelPlans(reference.getReturnMapDerivs(), targetPeriod);
        if (plans.empty()) {
            vkh::logger::log_err("Return-map plan is unavailable for locating minibrot.");
            return std::nullopt;
        }

        const int64_t refExp10 = Perturbator::logZoomToExp10(reference.logZoom);
        double aimLogZoom = reference.logZoom * 2.0;
        int64_t aimExp10 = refExp10 * 2;

        const int64_t initExp2div64 = fixed_point_decimal::exp10_to_exp2div64(refExp10);
        const uint64_t initAlloc = static_cast<uint64_t>(-initExp2div64 * 2 + 8);
        currCenter = reference.center.create_variant(refExp10);
        currCenter.real.set_exp2div64(initExp2div64, true);
        currCenter.imag.set_exp2div64(initExp2div64, true);
        currCenter.try_realloc_inc(initAlloc);

        fixed_point_complex dc{};
        if (!scaledDivByDD(dc, checkpoints.back().z, complex_dd_dex::fromComplex(reference.fpgBn), initExp2div64)) {
            vkh::logger::log_err("Center could not be found");
            return std::nullopt;
        }
        dc.neg();
        fixed_point_complex::add(currCenter, currCenter, dc);

        dex dcd = static_cast<complex<dex>>(dc).max();
        if (reference.dcMax < dcd) {
            vkh::logger::log_err("Center could not be found");
            return std::nullopt;
        }

        const int64_t minExp10ForL0 =
                -static_cast<int64_t>(std::ceil(static_cast<double>(plans[0].shiftLimbs + 4) * 64.0 * 0.301029995663981));

        complex<dex> fzgAn = complex<dex>::ONE;
        complex<dex> fpgBn = reference.fpgBn;
        bool hasPrev = false;
        fixed_point_complex prevC{};
        fixed_point_complex prevZ{};
        int64_t prevBuildExp10 = refExp10;
        std::array<int64_t, EXP10_HISTORY_LENGTH> exp10History{};
        // Fill with a large positive sentinel so low-zoom offsets (dcCurrExp10 = -1) do not false-abort on iteration 0.
        exp10History.fill(1000000);
        constexpr int MAX_NEWTON_ITERS = 64;

        for (int iter = 0; iter < MAX_NEWTON_ITERS; ++iter) {
            const int64_t dcCurrExp10 = dcd.is_zero() ? aimExp10 : rff_math::log10Approx(dcd);
            if (!checkAndUpdateHistory(exp10History, dcCurrExp10, false)) {
                return std::nullopt;
            }

            const int64_t srcExp10 = std::min(refExp10, aimExp10 / 2);
            const int64_t gained = std::max<int64_t>(0, srcExp10 - dcCurrExp10);
            const int64_t nextTargetExp10 =
                    std::max<int64_t>(aimExp10 - 24, dcCurrExp10 - std::max<int64_t>(56, gained * 2 + 32));
            const int64_t abGuard = (!fpgBn.is_zero() && fzgAn.max() > fpgBn.max())
                                            ? static_cast<int64_t>(std::ceil(dexLog10(fzgAn.max() / fpgBn.max())))
                                            : 0;
            const int64_t buildExp10 =
                    std::min(nextTargetExp10 - 32 - std::max<int64_t>(0, abGuard), minExp10ForL0);
            const int64_t buildExp2div64 = fixed_point_decimal::exp10_to_exp2div64(buildExp10);
            if (currCenter.real.exp2div64 > buildExp2div64) {
                currCenter.real.set_exp2div64(buildExp2div64, true);
                currCenter.imag.set_exp2div64(buildExp2div64, true);
                currCenter.try_realloc_inc(static_cast<uint64_t>(-buildExp2div64 * 2 + 8));
            }

            fixed_point_complex evalZ{};
            complex<dex> evalA = complex<dex>::ONE;
            complex_dd_dex evalBnDD = complex_dd_dex::ZERO;
            EvalStatus evStatus = evalOrbitWithReturnMap(state, threads, currCenter, targetPeriod, buildExp10, plans,
                                                         dcCurrExp10, fnLocatingMB2W, evalZ, evalA, evalBnDD);

            // Damp the step toward prevC if an aggressive Newton/Secant jump left the bounded basin.
            for (int damp = 0; damp < 4 && (evStatus == EvalStatus::ESCAPED || evStatus == EvalStatus::FAILED) && hasPrev;
                 ++damp) {
                const int64_t commonExp = std::min(currCenter.real.exp2div64, prevC.real.exp2div64);
                fixed_point_complex midC = currCenter;
                fixed_point_complex pCopy = prevC;
                const uint64_t cAlloc = static_cast<uint64_t>(-commonExp * 2 + 8);
                midC.real.set_exp2div64(commonExp, true);
                midC.imag.set_exp2div64(commonExp, true);
                pCopy.real.set_exp2div64(commonExp, true);
                pCopy.imag.set_exp2div64(commonExp, true);
                midC.try_realloc_inc(cAlloc);
                pCopy.try_realloc_inc(cAlloc);
                fixed_point_complex::add(midC, midC, pCopy);
                fixed_point_complex::hlv(midC, midC);
                currCenter = std::move(midC);
                evStatus = evalOrbitWithReturnMap(state, threads, currCenter, targetPeriod, buildExp10, plans,
                                                  dcCurrExp10, fnLocatingMB2W, evalZ, evalA, evalBnDD);
            }

            if (evStatus == EvalStatus::INTERRUPTED) {
                return std::nullopt;
            }
            if (evStatus != EvalStatus::SUCCESS) {
                vkh::logger::log_err("Failed to locate minibrot using return-map evaluator.");
                return std::nullopt;
            }

            fzgAn = evalA;
            fpgBn = evalBnDD.toComplex<dex>();
            const complex<dex> mbScale = normalizeC(fzgAn * fpgBn);
            if (mbScale.is_zero()) {
                vkh::logger::log_err("minibrot size cannot be measured");
                return std::nullopt;
            }
            aimLogZoom = rff_math::log10(mbScale.max());
            aimExp10 = Perturbator::logZoomToExp10(aimLogZoom + MB2_LOG_ZOOM_OFFSET);

            const int64_t stepExp10 = std::min(buildExp10, aimExp10 - 16);
            const int64_t stepExp2div64 = fixed_point_decimal::exp10_to_exp2div64(stepExp10);

            bool stepComputed = false;
            if (evalZ.is_zero()) {
                dc.real.set_exp2div64(stepExp2div64, false);
                dc.imag.set_exp2div64(stepExp2div64, false);
                dc.zero();
                stepComputed = true;
            } else if (hasPrev) {
                const int64_t cExp = std::min(currCenter.real.exp2div64, prevC.real.exp2div64);
                const uint64_t cAlloc = static_cast<uint64_t>(-cExp * 2 + 8);
                fixed_point_complex cCur = currCenter;
                fixed_point_complex cPrv = prevC;
                cCur.real.set_exp2div64(cExp, true);
                cCur.imag.set_exp2div64(cExp, true);
                cPrv.real.set_exp2div64(cExp, true);
                cPrv.imag.set_exp2div64(cExp, true);
                cCur.try_realloc_inc(cAlloc);
                cPrv.try_realloc_inc(cAlloc);
                fixed_point_complex dcStep{};
                dcStep.real.set_exp2div64(cExp, false);
                dcStep.imag.set_exp2div64(cExp, false);
                dcStep.try_realloc_inc(cAlloc);
                fixed_point_complex::sub(dcStep, cCur, cPrv);

                const int64_t zExp = std::min(evalZ.real.exp2div64, prevZ.real.exp2div64);
                const uint64_t zAlloc = static_cast<uint64_t>(-zExp * 2 + 8);
                fixed_point_complex zCur = evalZ;
                fixed_point_complex zPrv = prevZ;
                zCur.real.set_exp2div64(zExp, true);
                zCur.imag.set_exp2div64(zExp, true);
                zPrv.real.set_exp2div64(zExp, true);
                zPrv.imag.set_exp2div64(zExp, true);
                zCur.try_realloc_inc(zAlloc);
                zPrv.try_realloc_inc(zAlloc);
                fixed_point_complex dzStep{};
                dzStep.real.set_exp2div64(zExp, false);
                dzStep.imag.set_exp2div64(zExp, false);
                dzStep.try_realloc_inc(zAlloc);
                fixed_point_complex::sub(dzStep, zCur, zPrv);

                if (!dcStep.is_zero() && !dzStep.is_zero()) {
                    const double dcStepLog10 = dexLog10(dexNorm(static_cast<complex<dex>>(dcStep)));
                    const double secantPrecDigits =
                            dcStepLog10 - static_cast<double>(prevBuildExp10) - static_cast<double>(abGuard);
                    const complex_dd_dex predDzDD = evalBnDD * complex_dd_dex::fromFpc(dcStep);
                    const complex_dd_dex diffDD = complex_dd_dex::fromFpc(dzStep) - predDzDD;
                    const dex predNorm = dexNorm(predDzDD.toComplex<dex>());
                    const dex diffNorm = dexNorm(diffDD.toComplex<dex>());
                    // Switch from 106-bit Newton to full-GMP Secant once linear-basin agreement exceeds 22 digits.
                    if (secantPrecDigits >= 32.0 && predNorm.mantissa > 0.0 && diffNorm < predNorm * dex(1e-22)) {
                        if (scaledSecantQuotient(dc, evalZ, dcStep, dzStep, stepExp2div64)) {
                            dc.neg();
                            stepComputed = true;
                        }
                    }
                }
            }

            if (!stepComputed) {
                if (!scaledDivByDD(dc, evalZ, evalBnDD, stepExp2div64)) {
                    vkh::logger::log_err("Failed to compute Newton offset in return-map locator.");
                    return std::nullopt;
                }
                dc.neg();
            }

            prevC = currCenter;
            prevZ = std::move(evalZ);
            prevBuildExp10 = buildExp10;
            hasPrev = true;

            const int64_t addExp = std::min(currCenter.real.exp2div64, dc.real.exp2div64);
            const uint64_t addAlloc = static_cast<uint64_t>(-addExp * 2 + 8);
            currCenter.real.set_exp2div64(addExp, true);
            currCenter.imag.set_exp2div64(addExp, true);
            currCenter.try_realloc_inc(addAlloc);
            dc.real.set_exp2div64(addExp, true);
            dc.imag.set_exp2div64(addExp, true);
            dc.try_realloc_inc(addAlloc);
            fixed_point_complex::add(currCenter, currCenter, dc);

            dcd = static_cast<complex<dex>>(dc).max();
            const bool precSufficient = (buildExp10 <= aimExp10 - 16);
            if (precSufficient && (dcd.is_zero() || rff_math::log10(dcd) <= -aimLogZoom)) {
                const double resultLogZoom = aimLogZoom + MB2_LOG_ZOOM_OFFSET;
                currCenter.set_exp10(aimExp10);
                return MB2LocateResult{.center = std::move(currCenter), .logZoom = resultLogZoom};
            }
            if (!precSufficient && (dcd.is_zero() || rff_math::log10(dcd) <= -aimLogZoom)) {
                // Force one final verification pass at full aimExp10 when an early low-precision step hits 0.
                const int64_t forceExp10 = std::max<int64_t>(buildExp10 + 16, aimExp10 + 1);
                dcd = dex{static_cast<int64_t>(std::llround(static_cast<double>(forceExp10) / 0.301029995663981)), 1.0};
                dcd.normalize();
            }
        }

        vkh::logger::log_err("Failed to locate minibrot within maximum return-map iterations.");
        return std::nullopt;
    }
} // namespace merutilm::rff2

//
// Created by Merutilm on 2025-05-18.
// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-26, 2026-11-27, 2026-12-02
//

#pragma once
#include <vector>

#include <algorithm>

#include "../data/ApproxTableBuffer.h"
#include "../mb/MB2Reference.h"
#include "../parallel/ParallelRenderState.h"
#include "../util/ArrayUtils.hpp"
#include "ATInfo.hpp"
#include "MPAData.hpp"
#include "MPAIndexMapper.hpp"
#include "MPAIndexMapperUtils.hpp"
#include "MPAInfo.hpp"
#include "MPAUtils.hpp"
#include "MPAView.hpp"
#include "PAGenerator.h"
#include "SRPCUnit.hpp"
#include "SRPCUtils.hpp"

#include "vulkan-helper/base/logger.hpp"

namespace merutilm::rff2 {

    // MP-Approximation table.
    // prefix c: For compressed table.
    // prefix u: For uncompressed table. Arithmetic overflowing is not permitted.
    template<Number Num>
    struct MPATable {

        using PartialPA = std::vector<std::pair<std::optional<PAGenerator<Num>>, std::optional<PAGenerator<Num>>>>;

        // table caches
        MPAData data;
        ATInfo<Num> atInfo;

        const FrtGeneralSettings generalSettings;
        const bool computeShaderUsed;

        template<FnListeners::FnCreatingTable FnCreatingTable>
        explicit MPATable(const ParallelRenderState &state, const MB2Reference<Num> &reference,
                          ApproxTableBuffer &buffer, const FrtGeneralSettings &generalSettings,
                          const FrtMPASettings &mpaSettings, bool computeShaderUsed, Num dcMax,
                          FnCreatingTable &&fnCreatingTable);


    private:
        [[nodiscard]] bool tryInit(ApproxTableBuffer &buffer, const MB2Reference<Num> &reference,
                                   const FrtMPASettings &mpaSettings);

        void fitBufferSize() const;

        std::span<PA<Num>> getMutableMPAFromMapper(MPAIndexMapper flattenIndexMapper);


        struct LevelRmDeriv {
            const ReturnMapDerivInfo *info = nullptr;
            complex_dd_dex inv2Zpm1 = complex_dd_dex::ZERO;
        };

        // Evaluates exact 106-bit PA coefficients for a compressed return-map jump at u = z_n^2.
        static bool evalRmJumpPA(const LevelRmDeriv &rm, const complex_dd_dex &uDD, itt::ref skip, Num radius,
                                 HighPrecPA<Num> &out) {
            if constexpr (PAGenerator<Num>::USE_DD) {
                const complex_dd_dex uTilde = uDD.mulPow2(64 * rm.info->shiftLimbs);
                if (uTilde.maxAbsDouble() > 0.85) {
                    return false;
                }
                const auto &gp = rm.info->gPrimeCoeffsDD;
                complex_dd_dex gPrime = gp.back();
                for (size_t k = gp.size() - 1; k > 0; --k) {
                    gPrime = gPrime * uTilde + gp[k - 1];
                }
                const auto &br = rm.info->bRemCoeffsDD;
                const complex_dd_dex bRem = br[0] + uTilde * (br[1] + uTilde * br[2]);
                out.skip = skip;
                out.an = gPrime * rm.inv2Zpm1;
                out.bn = (bRem - dd_dex::ONE) * rm.inv2Zpm1;
                out.radius = radius;
                return true;
            } else {
                return false;
            }
        }

        bool cTryJumpTableGeneration(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                     std::vector<PAGenerator<Num>> &currentPA,
                                     const std::vector<HighPrecPA<Num>> &rootMainPA,
                                     const std::vector<LevelRmDeriv> &levelRm, bool hasAnyRmDeriv,
                                     ReferenceView<Num> &jumpRefView, const std::vector<complex<double>> &refLo,
                                     std::vector<bool> &generationAvailable, itt::ref &pulledTableIndex,
                                     size_t &compIndex, size_t &nextCompUnitIdx, size_t &flattenTableIndex,
                                     itt::ref &iteration);

        void uVerifyPA(const std::vector<itt::ref> &itCountLim, const std::vector<itt::ref> &tablePeriods,
                       std::vector<bool> &generationAvailable, std::vector<PAGenerator<Num>> &currentPA,
                       std::vector<itt::ref> &currentPASkips, std::vector<bool> *isPartial, PartialPA *partialPA,
                       std::vector<HighPrecPA<Num>> *rootMainPA, itt::ref iteration);

        void cVerifyPA(const std::vector<itt::ref> &itCountLim, const std::vector<itt::ref> &tablePeriods,
                       std::vector<bool> &generationAvailable, std::vector<PAGenerator<Num>> &currentPA,
                       std::vector<HighPrecPA<Num>> &rootMainPA,
                       const std::vector<MPAIndexMapper> &currentStartMapper, itt::ref iteration);

        void cRefreshCounter(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                             const std::vector<itt::ref> &tablePeriods, std::vector<bool> &generationAvailable,
                             std::vector<PAGenerator<Num>> &currentPA, itt::ref iteration);

        void uRefreshCounter(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                             const std::vector<itt::ref> &tablePeriods, std::vector<bool> &generationAvailable,
                             std::vector<PAGenerator<Num>> &currentPA, std::vector<itt::ref> &currentPASkips,
                             std::vector<bool> *isPartial, itt::ref iteration);

        void uStepOnce(std::vector<itt::ref> &itCount, const std::vector<itt::ref> &itCountLim,
                       const std::vector<itt::ref> &tablePeriods, std::vector<PAGenerator<Num>> &currentPA,
                       std::vector<itt::ref> &currentPASkips, size_t &flattenTableIndex, itt::ref &iteration);

        void cStepOnce(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                       const std::vector<itt::ref> &tablePeriods, std::vector<bool> &generationAvailable,
                       std::vector<PAGenerator<Num>> &currentPA, const std::vector<HighPrecPA<Num>> &rootMainPA,
                       const std::vector<LevelRmDeriv> &levelRm, bool hasAnyRmDeriv, ReferenceView<Num> &jumpRefView,
                       const std::vector<complex<double>> &refLo, std::vector<MPAIndexMapper> &currentStartMapper,
                       itt::ref &pulledTableIndex, size_t &compIndex, size_t &nextCompUnitIdx,
                       size_t &flattenTableIndex, itt::ref &iteration);

        template<FnListeners::FnCreatingTable FnCreatingTable>
        bool cGenerateUncompressedPrefixParallel(const ParallelRenderState &state, const MB2Reference<Num> &reference,
                                                 Num dcMax, float epsilon, std::vector<itt::ref> &itCount,
                                                 std::vector<itt::ref> &itCountLim,
                                                 std::vector<bool> &generationAvailable,
                                                 std::vector<PAGenerator<Num>> &currentPA,
                                                 std::vector<HighPrecPA<Num>> &rootMainPA,
                                                 std::vector<MPAIndexMapper> &currentStartMapper,
                                                 itt::ref &pulledTableIndex, size_t &compIndex,
                                                 size_t &nextCompUnitIdx, size_t &flattenTableIndex,
                                                 itt::ref &iteration, FnCreatingTable &&fnCreatingTable);

        template<FnListeners::FnCreatingTable FnCreatingTable>
        void generateTable(const ParallelRenderState &state, const MB2Reference<Num> &reference, Num dcMax,
                           FnCreatingTable &&fnCreatingTable);

        void cInitIterationCountVec(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                    std::vector<bool> &generationAvailable) const;

        void uGenerateIterationCountVec(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                        std::vector<bool> &generationAvailable, std::vector<bool> &isPartial,
                                        itt::ref iteration) const;

        template<FnListeners::FnCreatingTable FnCreatingTable>
        void cGenerateTable(const ParallelRenderState &state, const MB2Reference<Num> &reference, Num dcMax,
                            std::vector<HighPrecPA<Num>> &rootMainPA, FnCreatingTable &&fnCreatingTable);


        void uConfigurePartialPA(const std::vector<itt::ref> &tablePeriods, const std::vector<itt::ref> &itCountLim,
                                 std::vector<PAGenerator<Num>> &currentPA, std::vector<bool> &isPartial,
                                 PartialPA &partialPA);

        void uGluePartialPA(const std::vector<itt::ref> &tablePeriod, uint32_t threadCount,
                            std::vector<PartialPA> &partialPAs, std::vector<HighPrecPA<Num>> &rootMainPA);

        template<FnListeners::FnCreatingTable FnCreatingTable>
        void uGenerateTable(const ParallelRenderState &state, const MB2Reference<Num> &reference, Num dcMax,
                            std::vector<HighPrecPA<Num>> &rootMainPA, FnCreatingTable &&fnCreatingTable);
#ifndef NDEBUG
        void checkZero(const ParallelRenderState &state);
#endif


    public:
        [[nodiscard]] MPAView<Num> makeMPAView() const;
    };

    // DEFINITION OF MPA TABLE


    template<Number Num>
    template<FnListeners::FnCreatingTable FnCreatingTable>
    MPATable<Num>::MPATable(const ParallelRenderState &state, const MB2Reference<Num> &reference,
                            ApproxTableBuffer &buffer, const FrtGeneralSettings &generalSettings,
                            const FrtMPASettings &mpaSettings, const bool computeShaderUsed, Num dcMax,
                            FnCreatingTable &&fnCreatingTable) : generalSettings(generalSettings),
        computeShaderUsed(computeShaderUsed) {
        if (tryInit(buffer, reference, mpaSettings)) {
            generateTable(state, reference, dcMax, fnCreatingTable);
        }
    }


    //[re] init mpa periods and compressors
    template<Number Num>
    bool MPATable<Num>::tryInit(ApproxTableBuffer &buffer, const MB2Reference<Num> &reference, const FrtMPASettings &mpaSettings) {
        const auto &referencePeriod = reference.period;
        const itt::ref longestPeriod = reference.longestPeriod();

        if (const int minSkip = mpaSettings.minSkipReference; longestPeriod < minSkip) {
            return false;
        }
        data.buffer = &buffer;
        data.mpaSettings = mpaSettings;
        data.info = MPAInfo(referencePeriod, reference.getCompressor(), mpaSettings);
        return true;
    }



    template<Number Num>
    void MPATable<Num>::fitBufferSize() const {


        const itt::ref longestPeriod = data.info.tablePeriods.back();

        itt::ref tableLen = data.info.tableElementCounts.back();
        itt::ref mapperLen = 0;

        if (data.info.pulledMPACompressor.empty()) {
            mapperLen = longestPeriod + 1;
        } else {
            const auto pulledTableIndex =
                    MPAIndexMapperUtils::iterationToPulledTableIndex(data.info, longestPeriod + 1);
            const auto compressedIndex = SRPCUtils::compress(data.info.pulledMPACompressor, pulledTableIndex);
            mapperLen = compressedIndex;

            for (const auto &compressor: data.info.pulledMPACompressor) {
                const size_t i = ArrayUtils::binarySearch(data.info.skippableIterationCounts, compressor.range() + 1);
                RFF_ASSERT(i != UINT64_MAX);
                tableLen -= data.info.tableElementCounts[i] - (i + 1);
            }
        }

        if (static_cast<itt::ref>(static_cast<size_t>(tableLen)) != tableLen) {
            throw vkh::exception_invalid_state("table buffer overflow");
        }

        if (static_cast<itt::ref>(static_cast<size_t>(mapperLen)) != mapperLen) {
            throw vkh::exception_invalid_state("mapper buffer overflow");
        }

        data.buffer->resize<PA<Num>>(static_cast<size_t>(tableLen), static_cast<size_t>(mapperLen), computeShaderUsed);
    }

    template<Number Num>
    std::span<PA<Num>> MPATable<Num>::getMutableMPAFromMapper(const MPAIndexMapper flattenIndexMapper) {
        const size_t levels = data.info.tablePeriods.size();
        size_t size = flattenIndexMapper.generatedLevels;
        MPAUtils::debugCheckMPAFromMapper(data.buffer->mpaTable.sizeUsed, flattenIndexMapper.mapped, levels, size);
        PA<Num> *start = data.buffer->mpaTable.interpret<PA<Num>>() + flattenIndexMapper.mapped;
        return std::span<PA<Num>>(start, size);
    }

    template<Number Num>
    bool MPATable<Num>::cTryJumpTableGeneration(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                                std::vector<PAGenerator<Num>> &currentPA,
                                                const std::vector<HighPrecPA<Num>> &rootMainPA,
                                                const std::vector<LevelRmDeriv> &levelRm, const bool hasAnyRmDeriv,
                                                ReferenceView<Num> &jumpRefView,
                                                const std::vector<complex<double>> &refLo,
                                                std::vector<bool> &generationAvailable, itt::ref &pulledTableIndex,
                                                size_t &compIndex, size_t &nextCompUnitIdx, size_t &flattenTableIndex,
                                                itt::ref &iteration) {

        const auto &compUnits = data.info.pulledMPACompressor;
        while (nextCompUnitIdx < compUnits.size() && compUnits[nextCompUnitIdx].end < pulledTableIndex + 1) {
            ++nextCompUnitIdx;
        }
        if (nextCompUnitIdx >= compUnits.size() || compUnits[nextCompUnitIdx].start != pulledTableIndex + 1) {
            return false;
        }
        const PulledMPACompressionUnit *containedTool = &compUnits[nextCompUnitIdx];
        const auto &tablePeriods = data.info.tablePeriods;
        const size_t levels = tablePeriods.size();
        const auto &skippableIterationsCount = data.info.skippableIterationCounts;
        const size_t level = ArrayUtils::binarySearch(skippableIterationsCount, containedTool->end - containedTool->start + 2);
        // count itself and periodic point, +2

        size_t generatedLevels = 0;
        while (generatedLevels < levels && itCount[generatedLevels] == 0 &&
               itCountLim[generatedLevels] == tablePeriods[generatedLevels]) {
            ++generatedLevels;
        }
#ifndef NDEBUG
        assert(generatedLevels == MPAIndexMapperUtils::iterationToGeneratedLevels(data.info, iteration));
#endif
        const auto mainReferenceMPA = getMutableMPAFromMapper({0, generatedLevels});

        if (level >= mainReferenceMPA.size() || level + 1 > generatedLevels) {
            throw vkh::exception_invalid_state(
                    "Invalid level detected. it might be a bug! Please contact the developer and "
                    "attach the current location file (.rfl)");
        }

        const PA<Num> &mainReferencePA = mainReferenceMPA[level];
        const itt::ref skip = mainReferencePA.skip;

        auto mpa = getMutableMPAFromMapper({.mapped = flattenTableIndex, .generatedLevels = generatedLevels});


        for (uint32_t i = level + 1; i < levels; ++i) {
            if (i <= level && itCount[i] != 0) {
                vkh::logger::log("WARNING : Failed to compress!! \n what : the table period count {} is not zero.",
                                 itt::u128tostr(itCount[i]));
                return false;
            }
            if (itCount[i] + skip > tablePeriods[i] - MPAUtils::PERTURBATION_REQ) {
                vkh::logger::log("WARNING : Failed to compress!! \n what : the table period count {} + "
                                 "skip {} exceeds its period {}.",
                                 itt::u128tostr(itCount[i]), itt::u128tostr(skip), itt::u128tostr(tablePeriods[i]));
                return false;
            }
        }

        const itt::ref jumpStartIter = iteration;
        pulledTableIndex += skippableIterationsCount[level];
        ++compIndex;
        ++nextCompUnitIdx;
        iteration += skip;
        flattenTableIndex += generatedLevels;

        // Evaluate u = z_{n}^2 at the jump entry n = jumpStartIter - 1 for exact return-map jump derivatives.
        bool haveJumpU = false;
        complex_dd_dex uDD = complex_dd_dex::ZERO;
        if constexpr (PAGenerator<Num>::USE_DD) {
            if (hasAnyRmDeriv && jumpStartIter > 0) {
                bool needU = false;
                for (size_t i = 0; i <= level; ++i) {
                    if (levelRm[i].info != nullptr) {
                        needU = true;
                        break;
                    }
                }
                if (needU) {
                    jumpRefView.setIndex(jumpStartIter - 1);
                    const complex<Num> zHi = jumpRefView.get();
                    const size_t refIdx = static_cast<size_t>(jumpRefView.currentRefIndex());
                    const complex<double> zLo = (refIdx < refLo.size()) ? refLo[refIdx] : complex<double>::ZERO;
                    const complex_dd_dex zDD = complex_dd_dex::fromComplexWithLo(zHi, zLo);
                    uDD = zDD * zDD;
                    haveJumpU = true;
                }
            }
        }

        HighPrecPA<Num> exactLevelPA{};
        bool hasExactLevelPA = false;
        for (size_t i = 0; i < level + 1; ++i) {
            if constexpr (PAGenerator<Num>::USE_DD) {
                HighPrecPA<Num> exactPA{};
                if (haveJumpU && levelRm[i].info != nullptr &&
                    evalRmJumpPA(levelRm[i], uDD, mainReferenceMPA[i].skip, mainReferenceMPA[i].radius, exactPA)) {
                    mpa[i] = PA<Num>{exactPA.skip, exactPA.an.template toComplex<Num>(),
                                     exactPA.bn.template toComplex<Num>(), exactPA.radius};
                    if (i == level) {
                        exactLevelPA = exactPA;
                        hasExactLevelPA = true;
                    }
                } else {
                    mpa[i] = mainReferenceMPA[i];
                }
            } else {
                mpa[i] = mainReferenceMPA[i];
            }
            currentPA[i].reuse(iteration);
            itCount[i] = 0;
            itCountLim[i] = MPAUtils::PERTURBATION_REQ;
            generationAvailable[i] = false;
        }

        if (level + 1 < levels) {
            itCount[level + 1] += skip;
            if constexpr (PAGenerator<Num>::USE_DD) {
                if (hasExactLevelPA) {
                    currentPA[level + 1].merge(exactLevelPA);
                } else {
                    const auto &rootPA = rootMainPA[level];
                    assert(rootPA.skip == skip);
                    if (rootPA.skip == skip) {
                        currentPA[level + 1].merge(rootPA);
                    } else {
                        currentPA[level + 1].merge(mainReferencePA);
                    }
                }
            } else {
                currentPA[level + 1].merge(mainReferencePA);
            }
        }
        return true;
    }

    template<Number Num>
    void MPATable<Num>::uVerifyPA(const std::vector<itt::ref> &itCountLim, const std::vector<itt::ref> &tablePeriods,
                                  std::vector<bool> &generationAvailable, std::vector<PAGenerator<Num>> &currentPA,
                                  std::vector<itt::ref> &currentPASkips, std::vector<bool> *isPartial,
                                  PartialPA *partialPA, std::vector<HighPrecPA<Num>> *rootMainPA, itt::ref iteration) {

        // reset current and lower level count when it reached limit
        // table period is exponential
        // Amortized O(1)

        size_t level = 0;
        const size_t levels = tablePeriods.size();

#ifndef NDEBUG
        if (currentPASkips[level] > tablePeriods[level] - MPAUtils::PERTURBATION_REQ) {
            throw vkh::exception_invalid_state("skip count is exceeded");
        }
#endif

        while (level < levels && (currentPASkips[level] == tablePeriods[level] - MPAUtils::PERTURBATION_REQ ||
                                  itCountLim[level] != tablePeriods[level] || !generationAvailable[level])) {

            if (itCountLim[level] == tablePeriods[level] && generationAvailable[level]) {


                if (isPartial && partialPA && (*isPartial)[level]) {
                    (*partialPA)[level].first.emplace(currentPA[level]);
                    (*isPartial)[level] = false;
                } else {
                    const MPAIndexMapper flattenIndexMapper =
                            data.buffer->flattenIndexMapper.interpret<MPAIndexMapper>()[static_cast<size_t>(
                                    currentPA[level].start)];
#ifndef NDEBUG
                    if (level >= flattenIndexMapper.generatedLevels) {
                        throw std::invalid_argument("invalid level provided");
                    }
#endif
                    auto pa = getMutableMPAFromMapper(flattenIndexMapper);
                    pa[level] = currentPA[level].build();
                    if constexpr (PAGenerator<Num>::USE_DD) {
                        if (rootMainPA != nullptr && currentPA[level].start == 1) {
                            (*rootMainPA)[level] = currentPA[level].buildHighPrec();
                        }
                    }
                }

                generationAvailable[level] = false;
            }

            if (level < levels - 1) {
                currentPASkips[level + 1] += currentPASkips[level];
                currentPA[level + 1].merge(currentPA[level]);
            }
            currentPASkips[level] = 0;
            currentPA[level].reuse(iteration);
            ++level;
        }
    }

    template<Number Num>
    void MPATable<Num>::cVerifyPA(const std::vector<itt::ref> &itCountLim, const std::vector<itt::ref> &tablePeriods,
                                  std::vector<bool> &generationAvailable, std::vector<PAGenerator<Num>> &currentPA,
                                  std::vector<HighPrecPA<Num>> &rootMainPA,
                                  const std::vector<MPAIndexMapper> &currentStartMapper, itt::ref iteration) {
        // reset current and lower level count when it reached limit
        // table period is exponential
        // Amortized O(1)

        size_t level = 0;
        const size_t levels = tablePeriods.size();

        while (level < levels && (currentPA[level].skip == tablePeriods[level] - MPAUtils::PERTURBATION_REQ ||
                                  itCountLim[level] != tablePeriods[level] || !generationAvailable[level])) {

            if (itCountLim[level] == tablePeriods[level] && generationAvailable[level]) {
                const MPAIndexMapper flattenIndexMapper = currentStartMapper[level];
#ifndef NDEBUG
                const MPAIndexMapper refMapper = MPAUtils::cGetFlattenIndexMapper(data, currentPA[level].start);
                assert(flattenIndexMapper.mapped == refMapper.mapped);
                assert(flattenIndexMapper.generatedLevels == refMapper.generatedLevels);
#endif

                auto pa = getMutableMPAFromMapper(flattenIndexMapper);
#ifndef NDEBUG
                if (level >= flattenIndexMapper.generatedLevels) {
                    throw std::invalid_argument("invalid level provided");
                }
#endif

                pa[level] = currentPA[level].build();
                if constexpr (PAGenerator<Num>::USE_DD) {
                    if (currentPA[level].start == 1) {
                        rootMainPA[level] = currentPA[level].buildHighPrec();
                    }
                }
                generationAvailable[level] = false;
            }

            if (level < levels - 1) {
                currentPA[level + 1].merge(currentPA[level]);
            }
            currentPA[level].reuse(iteration);
            ++level;
        }
    }


    template<Number Num>
    void MPATable<Num>::cRefreshCounter(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                        const std::vector<itt::ref> &tablePeriods,
                                        std::vector<bool> &generationAvailable,
                                        std::vector<PAGenerator<Num>> &currentPA, itt::ref iteration) {


        // reset current and lower level count when it reached limit
        // table period is exponential
        // Amortized O(1)

        size_t level = 0;

        while (level < tablePeriods.size() - 1 && itCount[level] == itCountLim[level]) {
            itCount[level + 1] += itCount[level];
            currentPA[level + 1].merge(currentPA[level]);
            currentPA[level].reuse(iteration);
            ++level;
        }

        while (level > 0) {
            --level;
            itCountLim[level] = std::min(tablePeriods[level], itCountLim[level + 1] - itCount[level + 1]);
            itCount[level] = 0;
            generationAvailable[level] = itCountLim[level] == tablePeriods[level];
        }
    }


    template<Number Num>
    void MPATable<Num>::uRefreshCounter(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                        const std::vector<itt::ref> &tablePeriods,
                                        std::vector<bool> &generationAvailable,
                                        std::vector<PAGenerator<Num>> &currentPA, std::vector<itt::ref> &currentPASkips,
                                        std::vector<bool> *isPartial, itt::ref iteration) {


        // reset current and lower level count when it reached limit
        // Amortized O(1)

        size_t level = 0;

        while (level < tablePeriods.size() - 1 && itCount[level] == itCountLim[level]) {
            itCount[level + 1] += itCount[level];
            currentPASkips[level + 1] += currentPASkips[level];
            currentPA[level + 1].merge(currentPA[level]);

            if (isPartial)
                (*isPartial)[level] = false;
            currentPASkips[level] = 0;
            currentPA[level].reuse(iteration);
            ++level;
        }

        while (level > 0) {
            --level;
            itCountLim[level] = std::min(tablePeriods[level], itCountLim[level + 1] - itCount[level + 1]);
            itCount[level] = 0;
            generationAvailable[level] = itCountLim[level] == tablePeriods[level];
        }
    }

    template<Number Num>
    void MPATable<Num>::uStepOnce(std::vector<itt::ref> &itCount, const std::vector<itt::ref> &itCountLim,
                                  const std::vector<itt::ref> &tablePeriods, std::vector<PAGenerator<Num>> &currentPA,
                                  std::vector<itt::ref> &currentPASkips, size_t &flattenTableIndex,
                                  itt::ref &iteration) {
        size_t levels = 0;
        while (levels < tablePeriods.size() && itCount[levels] == 0 && itCountLim[levels] == tablePeriods[levels]) {
            ++levels;
        }


        if (levels > 0) {
            MPAUtils::debugCheckMPAFromMapper(data.buffer->mpaTable.sizeUsed, flattenTableIndex, tablePeriods.size(), levels);
            RFF_ASSERT(data.buffer->flattenIndexMapper.sizeUsed > iteration);
            data.buffer->flattenIndexMapper.interpret<MPAIndexMapper>()[static_cast<size_t>(iteration)] = {
                    flattenTableIndex, levels};
            flattenTableIndex += levels;
        } else {
            RFF_ASSERT(data.buffer->flattenIndexMapper.sizeUsed > iteration);
            data.buffer->flattenIndexMapper.interpret<MPAIndexMapper>()[static_cast<size_t>(iteration)] = {UINT64_MAX,
                                                                                                           0};
        }
        currentPA[0].step();
        ++currentPASkips[0];
        ++itCount[0];
        ++iteration;
    }


    template<Number Num>
    void MPATable<Num>::cStepOnce(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                  const std::vector<itt::ref> &tablePeriods, std::vector<bool> &generationAvailable,
                                  std::vector<PAGenerator<Num>> &currentPA,
                                  const std::vector<HighPrecPA<Num>> &rootMainPA,
                                  const std::vector<LevelRmDeriv> &levelRm, const bool hasAnyRmDeriv,
                                  ReferenceView<Num> &jumpRefView, const std::vector<complex<double>> &refLo,
                                  std::vector<MPAIndexMapper> &currentStartMapper, itt::ref &pulledTableIndex,
                                  size_t &compIndex, size_t &nextCompUnitIdx, size_t &flattenTableIndex,
                                  itt::ref &iteration) {
        size_t levels = 0;
        while (levels < tablePeriods.size() && itCount[levels] == 0 && itCountLim[levels] == tablePeriods[levels]) {
            ++levels;
        }

        bool jumped = false;
        if (levels > 0) {
#ifndef NDEBUG
            assert(compIndex == SRPCUtils::compress(data.info.pulledMPACompressor, pulledTableIndex));
#endif
            const MPAIndexMapper mapper = {.mapped = flattenTableIndex, .generatedLevels = levels};
            RFF_ASSERT(data.buffer->flattenIndexMapper.sizeUsed > compIndex);
            data.buffer->flattenIndexMapper.interpret<MPAIndexMapper>()[compIndex] = mapper;
            for (size_t k = 0; k < levels; ++k) {
                currentStartMapper[k] = mapper;
            }

            jumped = cTryJumpTableGeneration(itCount, itCountLim, currentPA, rootMainPA, levelRm, hasAnyRmDeriv,
                                             jumpRefView, refLo, generationAvailable, pulledTableIndex, compIndex,
                                             nextCompUnitIdx, flattenTableIndex, iteration);
        }

        if (!jumped) {
            if (levels > 0) {
                ++pulledTableIndex;
                // Recompute compIndex only if a jump was rejected at a compression unit boundary; otherwise O(1).
                const auto &compUnits = data.info.pulledMPACompressor;
                if (nextCompUnitIdx < compUnits.size() && compUnits[nextCompUnitIdx].start <= pulledTableIndex &&
                    pulledTableIndex <= compUnits[nextCompUnitIdx].end) {
                    compIndex = SRPCUtils::compress(compUnits, pulledTableIndex);
                } else {
                    ++compIndex;
                }
                flattenTableIndex += levels;
            }

            currentPA[0].step();
            ++itCount[0];
            ++iteration;
        }
    }

    template<Number Num>
    template<FnListeners::FnCreatingTable FnCreatingTable>
    void MPATable<Num>::generateTable(const ParallelRenderState &state, const MB2Reference<Num> &reference, Num dcMax,
                                      FnCreatingTable &&fnCreatingTable) {


        const auto &tablePeriods = data.info.tablePeriods;
        const itt::ref longestPeriod = tablePeriods.back();

        if (longestPeriod < data.mpaSettings.minSkipReference)
            return;

        fitBufferSize();

        // iteration starts from 1, the first value is garbage
        data.buffer->flattenIndexMapper.interpret<MPAIndexMapper>()[0] = {};

        std::vector<HighPrecPA<Num>> rootMainPA(tablePeriods.size());
        if (data.info.pulledMPACompressor.empty()) {
            uGenerateTable(state, reference, dcMax, rootMainPA, std::forward<FnCreatingTable>(fnCreatingTable));
        } else {
            cGenerateTable(state, reference, dcMax, rootMainPA, std::forward<FnCreatingTable>(fnCreatingTable));
        }

        if (!state.interruptRequested()) {
            atInfo = ATInfo<Num>::build(reference, data, reference.dcMax, rootMainPA);
        }
    }

    template<Number Num>
    void MPATable<Num>::cInitIterationCountVec(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                               std::vector<bool> &generationAvailable) const {
        // input vector must be empty.
        const auto &tablePeriods = data.info.tablePeriods;
        const size_t levels = tablePeriods.size();
        itCount.resize(levels, 0);
        itCountLim = tablePeriods;
        generationAvailable.resize(levels, true);
    }


    template<Number Num>
    void MPATable<Num>::uGenerateIterationCountVec(std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim,
                                                   std::vector<bool> &generationAvailable, std::vector<bool> &isPartial,
                                                   const itt::ref iteration) const {

        const auto &tablePeriods = data.info.tablePeriods;
        const size_t levels = tablePeriods.size();
        itCount.resize(levels);
        itCountLim.resize(levels);
        generationAvailable.resize(levels);
        isPartial.resize(levels);

        itt::ref remainder = iteration - 1;
        itt::ref lim = ~itt::ref(0);

        for (size_t i = levels; i > 0; --i) {
            const size_t level = i - 1;
            const itt::ref p = tablePeriods[level];
            const itt::ref quotient = remainder / p;

            lim = std::min(tablePeriods[level], lim - quotient * p);
            remainder -= quotient * p;

            itCount[level] = remainder;
            itCountLim[level] = lim;
            generationAvailable[level] = lim == p && itCount[level] < lim - MPAUtils::PERTURBATION_REQ;
            isPartial[level] = remainder > 0;
        }

        for (size_t level = levels - 1; level > 0; --level) {
            itCount[level] -= itCount[level - 1];
        }
    }

    template<Number Num>
    template<FnListeners::FnCreatingTable FnCreatingTable>
    bool MPATable<Num>::cGenerateUncompressedPrefixParallel(
            const ParallelRenderState &state, const MB2Reference<Num> &reference, Num dcMax, const float epsilon,
            std::vector<itt::ref> &itCount, std::vector<itt::ref> &itCountLim, std::vector<bool> &generationAvailable,
            std::vector<PAGenerator<Num>> &currentPA, std::vector<HighPrecPA<Num>> &rootMainPA,
            std::vector<MPAIndexMapper> &currentStartMapper, itt::ref &pulledTableIndex, size_t &compIndex,
            size_t &nextCompUnitIdx, size_t &flattenTableIndex, itt::ref &iteration, FnCreatingTable &&fnCreatingTable) {
        const auto &tablePeriods = data.info.tablePeriods;
        const auto &skippableCounts = data.info.skippableIterationCounts;
        const size_t levels = tablePeriods.size();
        const uint32_t maxThreads = generalSettings.threads;
        if (maxThreads < 2 || levels < 2 || data.info.pulledMPACompressor.empty()) {
            return false;
        }

        // Find the largest uncompressed prefix [1, 1 + mult * tablePeriods[L]) strictly before the first compression unit.
        const itt::ref firstCompStart = data.info.pulledMPACompressor.front().start;
        size_t prefixLevel = levels;
        itt::ref prefixMult = 0;
        for (size_t i = levels - 1; i > 0; --i) {
            const size_t lv = i - 1;
            if (skippableCounts[lv] < firstCompStart) {
                const itt::ref maxByComp = (firstCompStart - 1) / skippableCounts[lv];
                const itt::ref maxParentSafe =
                        (tablePeriods[lv + 1] > MPAUtils::PERTURBATION_REQ + 1)
                                ? (tablePeriods[lv + 1] - MPAUtils::PERTURBATION_REQ - 1) / tablePeriods[lv]
                                : 0;
                const itt::ref mult = std::min(maxByComp, maxParentSafe);
                if (mult >= 1) {
                    prefixLevel = lv;
                    prefixMult = mult;
                    break;
                }
            }
        }
        if (prefixLevel >= levels - 1 || prefixMult == 0) {
            return false;
        }

        const itt::ref prefixSteps = prefixMult * tablePeriods[prefixLevel];
        const itt::ref minChunk = std::max<itt::ref>(tablePeriods[0], 4096);
        if (prefixSteps < 32768 || prefixSteps < minChunk * 2) {
            return false;
        }
        const uint32_t threadCount =
                std::min<uint32_t>(maxThreads, static_cast<uint32_t>(prefixSteps / minChunk));
        if (threadCount < 2) {
            return false;
        }

        const itt::ref longestPeriod = tablePeriods.back();
        const itt::ref itInterval = std::max<itt::ref>(tablePeriods[0], prefixSteps / threadCount + 1);
        const uint32_t actualWorkers =
                static_cast<uint32_t>(std::min<itt::ref>(threadCount, (prefixSteps + itInterval - 1) / itInterval));

        std::vector<PartialPA> partialPAs(actualWorkers);
        for (auto &v : partialPAs) {
            v.resize(levels);
        }

        std::vector<std::jthread> threads;
        threads.reserve(actualWorkers);
        for (uint32_t i = 0; i < actualWorkers; ++i) {
            threads.emplace_back([this, &reference, &state, &fnCreatingTable, dcMax, epsilon, i, itInterval,
                                  prefixSteps, longestPeriod, actualWorkers, &tablePeriods, levels, &partialPAs,
                                  &rootMainPA]() {
                const itt::ref startIteration = itInterval * i + 1;
                const itt::ref endIteration = std::min(startIteration + itInterval - 1, prefixSteps);
                if (startIteration > endIteration || state.interruptRequested()) {
                    return;
                }

                std::vector<itt::ref> wItCount;
                std::vector<itt::ref> wItCountLim;
                std::vector<bool> wGenAvail;
                std::vector<bool> wIsPartial;
                uGenerateIterationCountVec(wItCount, wItCountLim, wGenAvail, wIsPartial, startIteration);
                std::vector<itt::ref> wSkips = MPAUtils::uGenerateCurrentPASkips(tablePeriods, wItCount);

                size_t wFlattenIdx =
                        MPAIndexMapperUtils::iterationToNearestFlattenTableIndex(data.info, startIteration);
                itt::ref wPulledIdx =
                        MPAIndexMapperUtils::iterationToNearestPulledTableIndex(data.info, startIteration);
                std::vector<PAGenerator<Num>> wCurrentPA(levels,
                                                         PAGenerator<Num>(reference, epsilon, dcMax, startIteration));
                std::vector<MPAIndexMapper> wStartMapper(levels);
                itt::ref wIter = startIteration;

                while (wIter <= endIteration) {
                    if (wIter % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0) {
                        if (state.interruptRequested()) {
                            return;
                        }
                        if (i == 0) {
                            fnCreatingTable(std::min(1.0, static_cast<double>(wIter) * actualWorkers /
                                                                  static_cast<double>(longestPeriod)));
                        }
                    }

                    size_t genLv = 0;
                    while (genLv < levels && wItCount[genLv] == 0 && wItCountLim[genLv] == tablePeriods[genLv]) {
                        ++genLv;
                    }
                    if (genLv > 0) {
                        const MPAIndexMapper mapper{.mapped = wFlattenIdx, .generatedLevels = genLv};
                        RFF_ASSERT(data.buffer->flattenIndexMapper.sizeUsed > wPulledIdx);
                        data.buffer->flattenIndexMapper.interpret<MPAIndexMapper>()[static_cast<size_t>(wPulledIdx)] =
                                mapper;
                        for (size_t k = 0; k < genLv; ++k) {
                            wStartMapper[k] = mapper;
                        }
                        ++wPulledIdx;
                        wFlattenIdx += genLv;
                    }

                    wCurrentPA[0].step();
                    ++wSkips[0];
                    ++wItCount[0];
                    ++wIter;

                    size_t lv = 0;
                    while (lv < levels && (wSkips[lv] == tablePeriods[lv] - MPAUtils::PERTURBATION_REQ ||
                                           wItCountLim[lv] != tablePeriods[lv] || !wGenAvail[lv])) {
                        if (wItCountLim[lv] == tablePeriods[lv] && wGenAvail[lv]) {
                            if (wIsPartial[lv]) {
                                partialPAs[i][lv].first.emplace(wCurrentPA[lv]);
                                wIsPartial[lv] = false;
                            } else {
                                auto pa = getMutableMPAFromMapper(wStartMapper[lv]);
                                pa[lv] = wCurrentPA[lv].build();
                                if constexpr (PAGenerator<Num>::USE_DD) {
                                    if (wCurrentPA[lv].start == 1) {
                                        rootMainPA[lv] = wCurrentPA[lv].buildHighPrec();
                                    }
                                }
                            }
                            wGenAvail[lv] = false;
                        }
                        if (lv < levels - 1) {
                            wSkips[lv + 1] += wSkips[lv];
                            wCurrentPA[lv + 1].merge(wCurrentPA[lv]);
                        }
                        wSkips[lv] = 0;
                        wCurrentPA[lv].reuse(wIter);
                        ++lv;
                    }

                    uRefreshCounter(wItCount, wItCountLim, tablePeriods, wGenAvail, wCurrentPA, wSkips, &wIsPartial,
                                    wIter);
                }

                uConfigurePartialPA(tablePeriods, wItCountLim, wCurrentPA, wIsPartial, partialPAs[i]);
            });
        }
        threads.clear();

        if (state.interruptRequested()) {
            return true;
        }

        // Glue completed boundary PAs for levels 0..prefixLevel into mpaTable.
        for (size_t lv = 0; lv <= prefixLevel; ++lv) {
            std::optional<PAGenerator<Num>> preservingPA = std::nullopt;
            for (uint32_t j = 1; j < actualWorkers; ++j) {
                auto &prevPA = partialPAs[j - 1][lv].second;
                if (prevPA.has_value()) {
                    if (!preservingPA.has_value()) {
                        preservingPA.emplace(*prevPA);
                    }
                    preservingPA->merge(*partialPAs[j][lv].first);
                    if (preservingPA->skip == tablePeriods[lv] - MPAUtils::PERTURBATION_REQ) {
                        const PA<Num> pa = preservingPA->build();
                        const size_t fIdx =
                                MPAIndexMapperUtils::iterationToFlattenTableIndex(data.info, preservingPA->start) + lv;
                        if constexpr (PAGenerator<Num>::USE_DD) {
                            if (preservingPA->start == 1) {
                                rootMainPA[lv] = preservingPA->buildHighPrec();
                            }
                        }
                        preservingPA.reset();
                        data.buffer->mpaTable.interpret<PA<Num>>()[fIdx] = pa;
                    }
                }
            }
        }

        // Reconstruct live sequential state at iteration = prefixSteps + 1 so compressed jumps can resume cleanly.
        iteration = prefixSteps + 1;
        pulledTableIndex = prefixMult * skippableCounts[prefixLevel];
        compIndex = static_cast<size_t>(pulledTableIndex);
        nextCompUnitIdx = 0;
        flattenTableIndex = static_cast<size_t>(prefixMult * data.info.tableElementCounts[prefixLevel] +
                                                (levels - 1 - prefixLevel));
#ifndef NDEBUG
        assert(flattenTableIndex == MPAIndexMapperUtils::iterationToFlattenTableIndex(data.info, iteration));
        assert(pulledTableIndex == MPAIndexMapperUtils::iterationToPulledTableIndex(data.info, iteration));
#endif

        for (size_t lv = 0; lv <= prefixLevel; ++lv) {
            currentPA[lv].reuse(iteration);
        }
        const size_t parentLv = prefixLevel + 1;
        currentPA[parentLv].reuse(1);
        if (partialPAs[0][parentLv].second.has_value()) {
            currentPA[parentLv].merge(*partialPAs[0][parentLv].second);
        }
        for (uint32_t j = 1; j < actualWorkers; ++j) {
            if (partialPAs[j][parentLv].first.has_value()) {
                currentPA[parentLv].merge(*partialPAs[j][parentLv].first);
            }
        }
        for (size_t lv = parentLv + 1; lv < levels; ++lv) {
            currentPA[lv].reuse(1);
        }
        const MPAIndexMapper rootMapper{.mapped = 0, .generatedLevels = levels};
        for (size_t lv = parentLv; lv < levels; ++lv) {
            currentStartMapper[lv] = rootMapper;
        }

        std::fill(itCount.begin(), itCount.end(), itt::ref(0));
        itCountLim = tablePeriods;
        std::fill(generationAvailable.begin(), generationAvailable.end(), true);
        itCount[parentLv] = prefixSteps;
        for (size_t l = parentLv; l > 0; --l) {
            const size_t lv = l - 1;
            itCountLim[lv] = std::min(tablePeriods[lv], itCountLim[lv + 1] - itCount[lv + 1]);
            itCount[lv] = 0;
            generationAvailable[lv] = (itCountLim[lv] == tablePeriods[lv]);
        }

        return true;
    }

    template<Number Num>
    template<FnListeners::FnCreatingTable FnCreatingTable>
    void MPATable<Num>::cGenerateTable(const ParallelRenderState &state, const MB2Reference<Num> &reference, Num dcMax,
                                       std::vector<HighPrecPA<Num>> &rootMainPA, FnCreatingTable &&fnCreatingTable) {


        const auto &tablePeriods = data.info.tablePeriods;
        const itt::ref longestPeriod = tablePeriods.back();
        const size_t levels = tablePeriods.size();
        const auto epsilonPower = data.mpaSettings.epsilonPower;
        const float epsilon = std::pow(10.f, epsilonPower);
        itt::ref iteration = 1;


        std::vector<itt::ref> itCount;
        std::vector<itt::ref> itCountLim;
        std::vector<bool> generationAvailable;
        std::vector<PAGenerator<Num>> currentPA(levels, PAGenerator<Num>(reference, epsilon, dcMax, 1));
        rootMainPA.assign(levels, HighPrecPA<Num>{});
        std::vector<MPAIndexMapper> currentStartMapper(levels);
        std::vector<LevelRmDeriv> levelRm(levels);
        bool hasAnyRmDeriv = false;
        const auto &refLo = reference.getCompressedArrayLo();
        auto jumpRefView = reference.makeReferenceView();
        if constexpr (PAGenerator<Num>::USE_DD) {
            const auto &rmDerivs = reference.getReturnMapDerivs();
            if (!rmDerivs.empty()) {
                for (size_t lv = 0; lv < levels; ++lv) {
                    for (const auto &rm : rmDerivs) {
                        if (rm.period == tablePeriods[lv] && !rm.gPrimeCoeffsDD.empty()) {
                            jumpRefView.setIndex(rm.period - 1);
                            const complex<Num> zHi = jumpRefView.get();
                            const size_t refIdx = static_cast<size_t>(jumpRefView.currentRefIndex());
                            const complex<double> zLo =
                                    (refIdx < refLo.size()) ? refLo[refIdx] : complex<double>::ZERO;
                            const complex_dd_dex z2DD = complex_dd_dex::fromComplexWithLo(zHi, zLo).mul2();
                            if (!z2DD.isZero()) {
                                levelRm[lv] = {.info = &rm, .inv2Zpm1 = z2DD.reciprocal()};
                                hasAnyRmDeriv = true;
                            }
                            break;
                        }
                    }
                }
                jumpRefView.reset();
            }
        }

        cInitIterationCountVec(itCount, itCountLim, generationAvailable);

        itt::ref pulledTableIndex = 0;
        size_t compIndex = 0;
        size_t nextCompUnitIdx = 0;
        size_t flattenTableIndex = 0;

        cGenerateUncompressedPrefixParallel(state, reference, dcMax, epsilon, itCount, itCountLim, generationAvailable,
                                            currentPA, rootMainPA, currentStartMapper, pulledTableIndex, compIndex,
                                            nextCompUnitIdx, flattenTableIndex, iteration, fnCreatingTable);
        if (state.interruptRequested()) {
            return;
        }

        uint64_t loopTicks = 0;
        while (iteration <= longestPeriod) {
            if ((loopTicks++ & (Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL - 1)) == 0) {
                if (state.interruptRequested()) {
                    return;
                }
                fnCreatingTable(static_cast<double>(iteration) / static_cast<double>(longestPeriod));
            }

            cStepOnce(itCount, itCountLim, tablePeriods, generationAvailable, currentPA, rootMainPA, levelRm,
                      hasAnyRmDeriv, jumpRefView, refLo, currentStartMapper, pulledTableIndex, compIndex,
                      nextCompUnitIdx, flattenTableIndex, iteration);
            cVerifyPA(itCountLim, tablePeriods, generationAvailable, currentPA, rootMainPA, currentStartMapper,
                      iteration);
            cRefreshCounter(itCount, itCountLim, tablePeriods, generationAvailable, currentPA, iteration);
        }
        fnCreatingTable(1.0);
#ifndef NDEBUG
        checkZero(state);
#endif
    }

    template<Number Num>
    void MPATable<Num>::uConfigurePartialPA(const std::vector<itt::ref> &tablePeriods,
                                            const std::vector<itt::ref> &itCountLim,
                                            std::vector<PAGenerator<Num>> &currentPA, std::vector<bool> &isPartial,
                                            PartialPA &partialPA) {
        const size_t levels = tablePeriods.size();

        for (size_t j = 1; j < levels; ++j) {
            currentPA[j].merge(currentPA[j - 1]);
        }


        for (size_t j = 0; j < levels; ++j) {
            auto &pp = partialPA[j];

            if (isPartial[j]) {
                pp.first.emplace(currentPA[j]);
            }
            if (tablePeriods[j] == itCountLim[j]) {
                pp.second.emplace(currentPA[j]);
            }
        }


        for (size_t j = 0; j < levels; ++j) {
            auto &pp = partialPA[j];
            if (pp.first.has_value() && pp.first->skip == 0)
                pp.first.reset();
            if (pp.second.has_value() && pp.second->skip == 0)
                pp.second.reset();
        }
    }

    template<Number Num>
    void MPATable<Num>::uGluePartialPA(const std::vector<itt::ref> &tablePeriod, const uint32_t threadCount,
                                       std::vector<PartialPA> &partialPAs, std::vector<HighPrecPA<Num>> &rootMainPA) {

        const size_t levels = tablePeriod.size();

        for (size_t i = 0; i < levels; ++i) {

            std::optional<PAGenerator<Num>> preservingPA = std::nullopt;

            for (size_t j = 1; j < threadCount; ++j) {

                auto &referencePA = partialPAs[j - 1][i].second;

                if (referencePA.has_value()) {

                    if (!preservingPA.has_value())
                        preservingPA.emplace(*referencePA);

#ifndef NDEBUG
                    if (!partialPAs[j][i].first.has_value())
                        throw vkh::exception_invalid_state("that is a bug");
#endif
                    preservingPA->merge(*partialPAs[j][i].first);

                    if (preservingPA->skip == tablePeriod[i] - MPAUtils::PERTURBATION_REQ) {
                        PA<Num> pa = preservingPA->build();
                        const size_t flattenIndex =
                                MPAIndexMapperUtils::iterationToFlattenTableIndex(data.info, preservingPA->start) + i;
#ifndef NDEBUG
                        if (flattenIndex == UINT64_MAX ||
                            data.buffer->mpaTable.interpret<PA<Num>>()[flattenIndex].skip != 0)
                            throw vkh::exception_invalid_state("already assigned or flatten index cannot be found");
#endif
                        if constexpr (PAGenerator<Num>::USE_DD) {
                            if (preservingPA->start == 1) {
                                rootMainPA[i] = preservingPA->buildHighPrec();
                            }
                        }
                        preservingPA.reset();
                        data.buffer->mpaTable.interpret<PA<Num>>()[flattenIndex] = pa;
                    }
                }
            }
        }
    }
    template<Number Num>
    template<FnListeners::FnCreatingTable FnCreatingTable>
    void MPATable<Num>::uGenerateTable(const ParallelRenderState &state, const MB2Reference<Num> &reference, Num dcMax,
                                       std::vector<HighPrecPA<Num>> &rootMainPA, FnCreatingTable &&fnCreatingTable) {

        const auto &tablePeriods = data.info.tablePeriods;
        const itt::ref longestPeriod = tablePeriods.back();
        const size_t levels = tablePeriods.size();
        const auto epsilonPower = data.mpaSettings.epsilonPower;
        const float epsilon = std::pow(10.f, epsilonPower);
        const uint32_t threadCount = generalSettings.threads;
        rootMainPA.assign(levels, HighPrecPA<Num>{});


        const itt::ref itInterval = std::max(tablePeriods[0], longestPeriod / threadCount + 1);
        std::vector<PartialPA> partialPAs(threadCount);
        std::vector<std::unique_ptr<std::jthread>> threads(threadCount);

        for (auto &v: partialPAs) {
            v.resize(levels);
        }


        for (size_t i = 0; i < threadCount; ++i) {


            threads[i] = std::make_unique<std::jthread>([this, &reference, &state, &fnCreatingTable, dcMax, i,
                                                         itInterval, &tablePeriods, longestPeriod, epsilon, levels,
                                                         &partialPAs, &rootMainPA, threadCount] {
                const itt::ref startIteration = itInterval * i + 1;
                if (startIteration > longestPeriod || state.interruptRequested()) {
                    return;
                }

                std::vector<itt::ref> itCount;
                std::vector<itt::ref> itCountLim;
                std::vector<bool> generationAvailable;
                std::vector<bool> isPartial;
                uGenerateIterationCountVec(itCount, itCountLim, generationAvailable, isPartial, startIteration);
                std::vector<itt::ref> currentPASkips = MPAUtils::uGenerateCurrentPASkips(tablePeriods, itCount);

                size_t flattenTableIndex =
                        MPAIndexMapperUtils::iterationToNearestFlattenTableIndex(data.info, startIteration);
                std::vector<PAGenerator<Num>> currentPA(levels,
                                                        PAGenerator<Num>(reference, epsilon, dcMax, startIteration));

                itt::ref iteration = startIteration;


                while (iteration <= std::min(startIteration + itInterval - 1, longestPeriod)) {
                    if (iteration % Constants::Fractal::HOTPATH_INTERRUPT_CHECK_INTERVAL == 0) {
                        if (state.interruptRequested())
                            return;

                        // #ifndef NDEBUG
                        //                             fnCreatingTable(
                        //                                     std::min(longestPeriod, iteration),
                        //                                     std::min(1.0, static_cast<double>(iteration) /
                        //                                     static_cast<double>(longestPeriod)));
                        // #else
                        if (i == 0) {
                            fnCreatingTable(std::min(1.0, static_cast<double>(iteration) * threadCount /
                                                                  static_cast<double>(longestPeriod)));
                        }
                        // #endif
                    }

                    uStepOnce(itCount, itCountLim, tablePeriods, currentPA, currentPASkips, flattenTableIndex,
                              iteration);
                    uVerifyPA(itCountLim, tablePeriods, generationAvailable, currentPA, currentPASkips, &isPartial,
                              &partialPAs[i], i == 0 ? &rootMainPA : nullptr, iteration);
                    uRefreshCounter(itCount, itCountLim, tablePeriods, generationAvailable, currentPA, currentPASkips,
                                    &isPartial, iteration);
                }

                uConfigurePartialPA(tablePeriods, itCountLim, currentPA, isPartial, partialPAs[i]);
            });
            // #ifndef NDEBUG
            //                 if (threads[i]->joinable())
            //                     threads[i]->join();
            // #endif
        }

        for (const auto &thread: threads) {
            if (thread->joinable())
                thread->join();
        }

        if (state.interruptRequested())
            return;

        uGluePartialPA(tablePeriods, threadCount, partialPAs, rootMainPA);

#ifndef NDEBUG
        checkZero(state);
#endif
    }

#ifndef NDEBUG
    template<Number Num>
    void MPATable<Num>::checkZero(const ParallelRenderState &state) {
        for (size_t i = 0; i < data.buffer->mpaTable.sizeUsed; ++i) {
            auto &pa = data.buffer->mpaTable.interpret<PA<Num>>()[i];
            if (state.interruptRequested())
                return;
            if (pa.skip == 0) {
                throw vkh::exception_invalid_state(std::format("zero skips detected at index {}", std::to_string(i)));
            }
        }
    }
#endif



    template<Number Num>
    MPAView<Num> MPATable<Num>::makeMPAView() const {
        return MPAView<Num>(data);
    }

} // namespace merutilm::rff2

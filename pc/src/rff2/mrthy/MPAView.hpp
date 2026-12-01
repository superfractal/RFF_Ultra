//
// Created by Merutilm on 11/9/26.
// Modified by Gemini 4 Neon on 2026-11-27, 2026-11-28
//

#pragma once
#include "../calc/iteration_types.hpp"
#include "MPAUtils.hpp"
#include "SRPCCursor.hpp"
namespace merutilm::rff2 {


    template<Number Num>
    class MPAView : public SRPCCursor<itt::ref> {
        const MPAData &data;
        itt::ref nextExpectedRefIteration = 0;
        size_t levelCount = 0;
        itt::ref pulledTableSize;

        std::vector<itt::ref> itCount;
        std::vector<itt::ref> itCountLim;

    public:
        explicit MPAView(const MPAData &data);

        void reset() {
            SRPCCursor::reset();
            nextExpectedRefIteration = 1;
            itCount = data.info.tablePeriods;
            itCountLim = data.info.tablePeriods;
            std::ranges::fill(itCount, 0);
            levelCount = data.info.tablePeriods.size();
        }

        [[nodiscard]] const PA<Num> *lookup(ReferenceView<Num> &referenceView, itt::ref refIteration,
                                            const complex<Num> &dz, const complex<Num> *dcGuard = nullptr) noexcept;


        void lookupBatch(std::array<PA<Num>, RFF_SIMD_CHUNK_SIZE> &results,
                         const std::array<itt::ref, RFF_SIMD_CHUNK_SIZE> &refIterations,
                         const std::array<complex<Num>, RFF_SIMD_CHUNK_SIZE> &dzs,
                         const std::array<uint8_t, RFF_SIMD_CHUNK_SIZE> &finishes) noexcept;

        [[nodiscard]] bool hasNthNext(size_t level) const;

    private:
        [[nodiscard]] const PA<Num> *uLookup(ReferenceView<Num> &referenceView, itt::ref refIteration,
                                             const complex<Num> &dz, const complex<Num> *dcGuard) noexcept;
        [[nodiscard]] const PA<Num> *cLookup(ReferenceView<Num> &referenceView, itt::ref refIteration,
                                             const complex<Num> &dz, const complex<Num> *dcGuard) noexcept;

        void nextPulledTableIndex();

        void jumpPulledTableIndex(size_t level);

        void jumpReference(ReferenceView<Num> &referenceView, itt::ref skip);

        void measureLevelCount(size_t startLevel);
    };

    template<Number Num>
    MPAView<Num>::MPAView(const MPAData &data) : SRPCCursor(data.info.pulledMPACompressor), data(data) {
        pulledTableSize =
                MPAIndexMapperUtils::iterationToPulledTableIndex(data.info, data.info.tablePeriods.back() + 1);
        reset();
    }

    template<Number Num>
    const PA<Num> *MPAView<Num>::lookup(ReferenceView<Num> &referenceView, const itt::ref refIteration,
                                        const complex<Num> &dz, const complex<Num> *const dcGuard) noexcept {
        if (data.info.pulledMPACompressor.empty()) {
            return uLookup(referenceView, refIteration, dz, dcGuard);
        } else {
            return cLookup(referenceView, refIteration, dz, dcGuard);
        }
    }
    template<Number Num>
    void MPAView<Num>::lookupBatch(std::array<PA<Num>, 16> &results, const std::array<itt::ref, 16> &refIterations,
                                   const std::array<complex<Num>, 16> &dzs,
                                   const std::array<uint8_t, 16> &finishes) noexcept {
        // TODO Change to AVX512 instructions
        // if (mpaPeriod == nullptr) {
        //     std::ranges::fill(results, PA<Num>::IDENTITY);
        //     return;
        // }
        //
        // std::array<MPAIndexMapper, RFF_SIMD_CHUNK_SIZE> mapperTemp;
        // std::array<Num, RFF_SIMD_CHUNK_SIZE> radiusTemp;
        // std::array<std::span<const PA<Num>>, RFF_SIMD_CHUNK_SIZE> tableTemp;
        //
        // for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
        //     mapperTemp[i] = getFlattenIndexMapper(refIterations[i]);
        //     if (mapperTemp[i].mapped == UINT64_MAX) {
        //         mapperTemp[i].mapped = 0;
        //     } else
        //         MPAUtils::debugCheckMPAFromMapper(buffer.mpaTable.sizeUsed, mapperTemp[i].mapped,
        //                                 data.info.tablePeriods.size(), mapperTemp[i].generatedLevels);
        //     tableTemp[i] = getMPAFromMapper(mapperTemp[i]);
        //     radiusTemp[i] = dzs[i].max();
        // }
        //
        // switch (mpaSettings.selectionMethod) {
        //     using enum FrtMPASelectionMethod;
        //     case LOWEST: {
        //         for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
        //             const PA<Num> *pa = &PA<Num>::IDENTITY;
        //             if (!finishes[i]) {
        //                 for (const PA<Num> &test: tableTemp[i]) {
        //                     if (test.isValid(radiusTemp[i]))
        //                         pa = &test;
        //                     else
        //                         break;
        //                 }
        //             }
        //             results[i] = *pa;
        //         }
        //         break;
        //     }
        //     case HIGHEST: {
        //         for (uint32_t i = 0; i < RFF_SIMD_CHUNK_SIZE; ++i) {
        //             const PA<Num> *pa = &PA<Num>::IDENTITY;
        //             if (!finishes[i] && !tableTemp[i].empty() && tableTemp[i].front().isValid(radiusTemp[i])) {
        //                 for (size_t j = tableTemp[i].size(); j > 0; --j) {
        //                     const PA<Num> &test = tableTemp[i][j - 1];
        //                     if (test.isValid(radiusTemp[i])) {
        //                         pa = &test;
        //                         break;
        //                     }
        //                 }
        //             }
        //             results[i] = *pa;
        //         }
        //         break;
        //     }
        //     default:
        //         break;
        // }
    }
    template<Number Num>
    bool MPAView<Num>::hasNthNext(const size_t level) const {
        return originalIndex + data.info.skippableIterationCounts[level] < pulledTableSize;
    }


    template<Number Num>
    const PA<Num> *MPAView<Num>::uLookup(ReferenceView<Num> &referenceView, const itt::ref refIteration,
                                         const complex<Num> &dz, const complex<Num> *const dcGuard) noexcept {
        if (refIteration == 0 || !data.buffer) {
            return nullptr;
        }

        const MPAIndexMapper mapper = MPAUtils::uGetFlattenIndexMapper(data, refIteration);
        if (mapper.mapped == UINT64_MAX) {
            return nullptr;
        }

        MPAUtils::debugCheckMPAFromMapper(data.buffer->mpaTable.sizeUsed, mapper.mapped, data.info.tablePeriods.size(),
                                          mapper.generatedLevels);

        const auto table = MPAUtils::getMPAFromMapper<Num>(data, mapper);
        const Num dzMag = dz.max();
        const Num dcMag = dcGuard != nullptr ? dcGuard->max() : Num(0);
        auto isEntryValid = [&](const PA<Num> &entry) noexcept -> bool {
            if (!entry.isValid(dzMag)) {
                return false;
            }
            if (dcGuard == nullptr) {
                return true;
            }
            if (!entry.isValid(dcMag)) {
                return false;
            }
            // Enforce |an|*|dz| + |bn|*|dc| < |an|*radius when |dc| may exceed the reference's build dcMax.
            const Num anMag = entry.an.max();
            if (rff_math::is_zero(anMag)) {
                return false;
            }
            const Num bnMag = entry.bn.max();
            if constexpr (std::is_same_v<Num, float> || std::is_same_v<Num, double>) {
                return (dzMag + (bnMag / anMag) * dcMag) < entry.radius;
            } else {
                return (anMag * dzMag + bnMag * dcMag) < (anMag * entry.radius);
            }
        };

        const PA<Num> *pa = nullptr;
        for (size_t j = table.size(); j > 0; --j) {
            if (const PA<Num> *test = &table[j - 1]; isEntryValid(*test)) {
                pa = test;
                break;
            }
        }
        if (pa != nullptr) {
            referenceView.setIndex(refIteration + pa->skip); // O(1)
            return pa;
        }
        return nullptr;
    }

    template<Number Num>
    const PA<Num> *MPAView<Num>::cLookup(ReferenceView<Num> &referenceView, const itt::ref refIteration,
                                         const complex<Num> &dz, const complex<Num> *const dcGuard) noexcept {
        if (refIteration == 0) {
            reset();
            return nullptr;
        }
        if (!data.buffer || nextExpectedRefIteration != refIteration) {
            return nullptr;
        }


#ifndef NDEBUG
        auto [mapped, generatedLevels] =
                MPAIndexMapperUtils::iterationToPulledTableIndexMapper(data.info, refIteration);
        assert(generatedLevels == levelCount);
        assert(mapped == originalIndex);
        const auto compressed = SRPCUtils::compress(data.info.pulledMPACompressor, originalIndex);
        assert(compressed == refIndex);
#endif
        const MPAIndexMapper mapper =
                MPAUtils::cGetFlattenIndexMapperFromCompressedPulledIndex(data, refIndex, levelCount);

        if (mapper.mapped == UINT64_MAX) {
            nextPulledTableIndex();
            return nullptr;
        }

        MPAUtils::debugCheckMPAFromMapper(data.buffer->mpaTable.sizeUsed, mapper.mapped, data.info.tablePeriods.size(),
                                          mapper.generatedLevels);

        const auto table = MPAUtils::getMPAFromMapper<Num>(data, mapper);
        const Num dzMag = dz.max();
        const Num dcMag = dcGuard != nullptr ? dcGuard->max() : Num(0);
        auto isEntryValid = [&](const PA<Num> &entry) noexcept -> bool {
            if (!entry.isValid(dzMag)) {
                return false;
            }
            if (dcGuard == nullptr) {
                return true;
            }
            if (!entry.isValid(dcMag)) {
                return false;
            }
            const Num anMag = entry.an.max();
            if (rff_math::is_zero(anMag)) {
                return false;
            }
            const Num bnMag = entry.bn.max();
            if constexpr (std::is_same_v<Num, float> || std::is_same_v<Num, double>) {
                return (dzMag + (bnMag / anMag) * dcMag) < entry.radius;
            } else {
                return (anMag * dzMag + bnMag * dcMag) < (anMag * entry.radius);
            }
        };

        const PA<Num> *pa = nullptr;
        size_t chosenLevel = 0;
        for (size_t j = table.size(); j > 0; --j) {
            const size_t level = j - 1;
            if (const PA<Num> *test = &table[level]; isEntryValid(*test)) {
                pa = test;
                chosenLevel = level;
                break;
            }
        }

        if (pa != nullptr) {
            if (chosenLevel > 0) {
                if (hasNthNext(chosenLevel)) {
                    jumpPulledTableIndex(chosenLevel);
                }
            } else if (hasNthNext(0)) {
                nextPulledTableIndex();
            }
            jumpReference(referenceView, pa->skip);
            return pa;
        }

        if (hasNthNext(0))
            nextPulledTableIndex();
        return nullptr;
    }

    template<Number Num>
    void MPAView<Num>::nextPulledTableIndex() {
#ifndef NDEBUG
        assert(data.info.pulledMPACompressor.size() > 0);
        assert(itCount[0] == 0);
        assert(itCountLim[0] == data.info.tablePeriods[0]);
#endif

        nextExpectedRefIteration += data.info.tablePeriods[0];
        itCount[0] = data.info.tablePeriods[0]; // next pulled mpa sequence
        measureLevelCount(0);
        next(); // SRPCCursor::originalIndex is equal to pulledTableIndex
    }


    template<Number Num>
    void MPAView<Num>::jumpPulledTableIndex(const size_t level) {

#ifndef NDEBUG
        for (size_t i = 0; i <= level; ++i) {
            assert(itCount[i] == 0);
            assert(itCountLim[i] == data.info.tablePeriods[i]);
        }
#endif
        nextExpectedRefIteration += data.info.tablePeriods[level];
        itCount[level] = data.info.tablePeriods[level]; // sequence jumping
        measureLevelCount(level);
        if (originalIndex == 0) {
            originalIndex = data.info.skippableIterationCounts[level];
            refIndex = static_cast<size_t>(data.info.compressedSkippableIterationCounts[level]);
            startedUnitCount = data.info.compressionUnitCounts[level];
        } else
            jump(data.info.skippableIterationCounts[level]);
    }
    template<Number Num>
    void MPAView<Num>::jumpReference(ReferenceView<Num> &referenceView, itt::ref skip) {
        if (skip == data.info.tablePeriods.back() - MPAUtils::PERTURBATION_REQ) {
            referenceView.endpoint();
        } else
            referenceView.jump(skip);
    }

    template<Number Num>
    void MPAView<Num>::measureLevelCount(const size_t startLevel) {
        levelCount = 0;
        const auto &tablePeriods = data.info.tablePeriods;

        size_t level = startLevel;
        while (level < tablePeriods.size() - 1 && itCount[level] == itCountLim[level]) {
            itCount[level + 1] += itCount[level];
            ++level;
        }

        levelCount = 0;
        while (level > 0) {
            --level;
            itCountLim[level] = std::min(tablePeriods[level], itCountLim[level + 1] - itCount[level + 1]);
            itCount[level] = 0;
            levelCount += (itCountLim[level] == tablePeriods[level]);
        }


        if (levelCount == 0) {
            assert(itCountLim[0] > 0);
            itCount[0] = itCountLim[0];
            nextExpectedRefIteration += itCountLim[0];
            measureLevelCount(0);
        }
    }

} // namespace merutilm::rff2

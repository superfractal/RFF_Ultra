//
// Created by Merutilm on 11/7/26.
// Modified by Gemini 4 Neon on 2026-11-26, 2026-11-27
//

#pragma once
#include <algorithm>
#include <type_traits>
#include <variant>
#include <vector>

#include <cassert>
#include "SRPCCursor.hpp"
#include "SRPCData.hpp"
#include "SRPCSegment.hpp"
namespace merutilm::rff2 {

    // Segment-based Recursive Pattern-approximate Compression (SRPC)
    template<typename Index, typename Data, typename Approx, typename SideData = void>
    class SRPCProcessor {
        static constexpr bool HAS_SIDE = !std::is_void_v<SideData>;
        using SideStorage = std::conditional_t<HAS_SIDE, std::vector<SideData>, std::monostate>;

        SRPCData<Index, Data> result;
        size_t refIndex = 1;
        SRPCUnit<Index> currentBuildingUnit{};
        std::vector<SRPCSegment<Index>> segmentStack{};

        std::vector<Data> tempBuffer{};
        SideStorage sideResult{};
        SideStorage tempSideBuffer{};
        size_t maxSideCapacity = 0;
        bool trackSide = false;
        bool minCompressSizeReached = false;
        uint32_t minCompressSize = 0; // set 0 to disable compression
        Approx approx;

    public:
        explicit SRPCProcessor(const uint32_t minCompressSize, size_t initialResultCapacity, Approx approx,
                               const size_t maxSideCapacity = 0) :
            maxSideCapacity(HAS_SIDE ? maxSideCapacity : 0), trackSide(HAS_SIDE && maxSideCapacity > 0),
            minCompressSize(minCompressSize), approx(std::move(approx)) {
            tempBuffer.reserve(minCompressSize);
            result.compressedArray.reserve(initialResultCapacity);
            if constexpr (HAS_SIDE) {
                if (trackSide) {
                    tempSideBuffer.reserve(minCompressSize);
                    sideResult.reserve(std::min(initialResultCapacity, maxSideCapacity));
                }
            }
        }

        // Closes any in-progress matching segment so subsequent writes start cleanly at refIndex = 1.
        void flushSegment() {
            if (segmentStack.empty()) {
                return;
            }
            refIndex = 1;
            segmentStack.clear();
            currentBuildingUnit.end = result.uncompressedSize - 1;
            addCompressorIfEnough();
            minCompressSizeReached = false;
        }

        // Emits an O(1) compression unit for a prefix [1..len] already verified to match the initial orbit.
        bool tryPutPrefixUnit(const Index len) {
            if (minCompressSize == 0 || len < minCompressSize || result.uncompressedSize <= len) {
                return false;
            }
            flushSegment();
            SRPCUnit<Index> unit{};
            unit.start = result.uncompressedSize;
            unit.end = result.uncompressedSize + len - 1;
            unit.recoverIndex = result.compressedArray.size();
            result.compressor.push_back(unit);
            result.uncompressedSize += len;
            return true;
        }


        void put(const Data &value) {
            if constexpr (HAS_SIDE) {
                put(value, SideData{});
            } else {
                putImpl(value, nullptr);
            }
        }

        template<typename S = SideData>
            requires(!std::is_void_v<S>)
        void put(const Data &value, const S &sideValue) {
            putImpl(value, &sideValue);
        }

        SRPCData<Index, Data> finish() && {
            if (!segmentStack.empty()) {
                currentBuildingUnit.end = result.uncompressedSize - 1;
                addCompressorIfEnough();
            }
            return std::move(result);
        }

        template<typename S = SideData>
            requires(!std::is_void_v<S>)
        SRPCData<Index, Data> finish(std::vector<S> &sideOut) && {
            if (!segmentStack.empty()) {
                currentBuildingUnit.end = result.uncompressedSize - 1;
                addCompressorIfEnough();
            }
            assert(!trackSide || sideResult.size() == result.compressedArray.size());
            sideOut = std::move(sideResult);
            return std::move(result);
        }

    private:
        void disableSideTracking() {
            if constexpr (HAS_SIDE) {
                trackSide = false;
                sideResult.clear();
                sideResult.shrink_to_fit();
                tempSideBuffer.clear();
                tempSideBuffer.shrink_to_fit();
            }
        }

        void pushCompressed(const Data &value, const void *sidePtr) {
            result.compressedArray.push_back(value);
            if constexpr (HAS_SIDE) {
                if (trackSide) {
                    if (sideResult.size() >= maxSideCapacity) {
                        disableSideTracking();
                    } else {
                        sideResult.push_back(*static_cast<const SideData *>(sidePtr));
                    }
                }
            }
        }

        void putImpl(const Data &value, const void *sidePtr) {
            if (minCompressSize > 0 && refIndex < result.compressedArray.size() &&
                approx.approximately(value, result.compressedArray[refIndex])) {
                processSegment(value, sidePtr);
            } else if (segmentStack.empty()) {
                pushCompressed(value, sidePtr);
            } else {
                // clear and add compressor unit
                refIndex = 1;
                segmentStack.clear();
                currentBuildingUnit.end = result.uncompressedSize - 1; // without current index
                addCompressorIfEnough();
                minCompressSizeReached = false;
                if (minCompressSize > 0 && refIndex < result.compressedArray.size() &&
                    approx.approximately(value, result.compressedArray[refIndex])) {
                    processSegment(value, sidePtr);
                } else {
                    pushCompressed(value, sidePtr);
                }
            }

            ++result.uncompressedSize;
        }

        void addCompressorIfEnough() {
            if (minCompressSizeReached) {
                currentBuildingUnit.recoverIndex = result.compressedArray.size();
                result.compressor.push_back(currentBuildingUnit);
            } else {
                for (const auto &v: tempBuffer) {
                    result.compressedArray.push_back(v);
                }
                tempBuffer.clear();
                if constexpr (HAS_SIDE) {
                    if (trackSide) {
                        if (sideResult.size() + tempSideBuffer.size() > maxSideCapacity) {
                            disableSideTracking();
                        } else {
                            sideResult.insert(sideResult.end(), tempSideBuffer.begin(), tempSideBuffer.end());
                            tempSideBuffer.clear();
                        }
                    }
                }
            }
        }

        void processSegment(const Data &value, const void *sidePtr) {
            if (segmentStack.empty()) {
                assert(refIndex == 1);
                const auto maxCompressionSize = result.uncompressedSize - 1;
                // pushing root segment
                segmentStack.push_back({
                        .remained = maxCompressionSize,
                        .maxCompressionSize = maxCompressionSize,
                        .referenceIndexToRecover = refIndex,
                        .nextChildUnitIndex = 0,
                });
                currentBuildingUnit.start = result.uncompressedSize;
            }

            SRPCSegment<Index> *topPtr = &segmentStack.back();
            assert(topPtr->remained > 0);
            --topPtr->remained;
            ++refIndex;

            // push_back or clear
            if (!minCompressSizeReached) {
                if (tempBuffer.size() < minCompressSize) {
                    tempBuffer.push_back(value);
                    if constexpr (HAS_SIDE) {
                        if (trackSide) {
                            tempSideBuffer.push_back(*static_cast<const SideData *>(sidePtr));
                        }
                    }
                }
                if (tempBuffer.size() == minCompressSize) {
                    minCompressSizeReached = true;
                    tempBuffer.clear();
                    if constexpr (HAS_SIDE) {
                        if (trackSide) {
                            tempSideBuffer.clear();
                        }
                    }
                }
            }

            if (topPtr->remained == 0) {
                // if 'remained' is zero, pop and do recover
                SRPCCursor<Index>::popEndedSegments(topPtr, segmentStack, result.compressor, refIndex);
                if (segmentStack.empty()) {
                    // if root segment is deleted, add compressor unit
                    topPtr = nullptr;
                    currentBuildingUnit.end = result.uncompressedSize;
                    addCompressorIfEnough(); // containing current index
                    minCompressSizeReached = false;
                }
            }
            if (topPtr && topPtr->nextChildUnitIndex < result.compressor.size()) {
                const auto &unit = result.compressor[topPtr->nextChildUnitIndex];
                if (topPtr->remained > 0 && unit.start - 1 == topPtr->maxCompressionSize - topPtr->remained) {
                    const auto maxCompressionSize = std::min(unit.range(), topPtr->remained);
                    // pushing child segment (referencing area may also be deleted by other compressor unit)
                    ++topPtr->nextChildUnitIndex;
                    segmentStack.push_back({.remained = maxCompressionSize,
                                            .maxCompressionSize = maxCompressionSize,
                                            .referenceIndexToRecover = refIndex,
                                            .nextChildUnitIndex = 0});
                    topPtr = &segmentStack[segmentStack.size() - 2];
                    // if vector resizes, top pointer may be a dangling pointer
                    refIndex = 1;
                }
            }
        }
    };
} // namespace merutilm::rff2

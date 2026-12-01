//
// Created by Merutilm on 2025-05-22.
// Modified by Gemini 4 Neon on 2026-11-26, 2026-11-27, 2026-11-28
//

#pragma once

#include <bit>
#include <limits>
#include <type_traits>
#include <vector>

#include "../calc/complex.hpp"
#include "../calc/dd_dex.hpp"
#include "../mb/MB2Reference.h"
#include "PA.h"

namespace merutilm::rff2 {


    // Host-only 106-bit PA snapshot cached for root entries merged across SRPC compression jumps.
    template<Number Num>
    struct HighPrecPA {
        static constexpr bool USE_DD = std::is_same_v<Num, double> || std::is_same_v<Num, dex>;
        using CoeffType = std::conditional_t<USE_DD, complex_dd_dex, complex<Num>>;

        itt::ref skip = 0;
        CoeffType an = CoeffType::ONE;
        CoeffType bn = CoeffType::ZERO;
        Num radius = Num(0);
    };


    template<Number Num>
    struct PAGenerator {
        static constexpr bool USE_DD = std::is_same_v<Num, double> || std::is_same_v<Num, dex>;
        using DDStorage = std::conditional_t<USE_DD, complex_dd_dex, uint8_t>;

        itt::ref start;
        itt::ref skip = 0;
        const float epsilon;

        SRPCDataView<itt::ref, complex<Num>> view;
        const std::vector<complex<double>> *refLo;
        const Num dcMax;
        complex<Num> an = complex<Num>::ONE;
        complex<Num> bn = complex<Num>::ZERO;
        DDStorage anDD = makeInitOne();
        DDStorage bnDD = makeInitZero();
        Num radius = makeInitRadius();

        explicit PAGenerator(const MB2Reference<Num> &reference, float epsilon, Num dcMax, itt::ref start);

        void reuse(itt::ref start);

        void merge(const PAGenerator &target);

        void merge(const HighPrecPA<Num> &target);

        void merge(const PA<Num> &target);

        template<typename P>
        void merge(const P &target);

        void step();

        [[nodiscard]] PA<Num> build() const {
            if constexpr (std::is_same_v<Num, fex> || std::is_same_v<Num, dex>) {
                // Keep exported extended-exponent PA coefficients normalized so GPU apply() never overflows mantissas.
                complex<Num> anOut = an;
                complex<Num> bnOut = bn;
                Num radOut = radius;
                anOut.re.normalize();
                anOut.im.normalize();
                bnOut.re.normalize();
                bnOut.im.normalize();
                radOut.normalize();
                return PA<Num>{skip, anOut, bnOut, radOut};
            } else {
                return PA<Num>{skip, an, bn, radius};
            }
        }

        [[nodiscard]] HighPrecPA<Num> buildHighPrec() const {
            if constexpr (USE_DD) {
                return HighPrecPA<Num>{skip, anDD, bnDD, radius};
            } else {
                return HighPrecPA<Num>{skip, an, bn, radius};
            }
        }

    private:
        static Num makeInitRadius() noexcept {
            // Use a finite type-specific initial radius to avoid +Inf under -ffast-math.
            if constexpr (std::is_same_v<Num, float>) {
                return std::numeric_limits<float>::max();
            } else if constexpr (std::is_same_v<Num, double>) {
                return std::numeric_limits<double>::max();
            } else if constexpr (std::is_same_v<Num, fex>) {
                return fex{1 << 27, 0.5f};
            } else {
                return dex{1LL << 40, 0.5};
            }
        }

        static bool fitsDouble(const complex_dd_dex &v) noexcept {
            const bool reOk = (v.re.hi == 0.0) || (v.re.exp2 < 1000);
            const bool imOk = (v.im.hi == 0.0) || (v.im.exp2 < 1000);
            return reOk && imOk;
        }

        static bool fitsFloat(const complex<float> &v) noexcept {
            const uint32_t reBits = std::bit_cast<uint32_t>(v.re);
            const uint32_t imBits = std::bit_cast<uint32_t>(v.im);
            return ((reBits & 0x7F800000u) != 0x7F800000u) && ((imBits & 0x7F800000u) != 0x7F800000u) &&
                   v.max() < 1e34f;
        }

        static constexpr DDStorage makeInitOne() noexcept {
            if constexpr (USE_DD) {
                return complex_dd_dex::ONE;
            } else {
                return 0;
            }
        }

        static constexpr DDStorage makeInitZero() noexcept {
            if constexpr (USE_DD) {
                return complex_dd_dex::ZERO;
            } else {
                return 0;
            }
        }
    };


    template<Number Num>
    void PAGenerator<Num>::reuse(itt::ref start) {
        this->start = start;
        this->skip = 0;
        an = complex<Num>::ONE;
        bn = complex<Num>::ZERO;
        if constexpr (USE_DD) {
            anDD = complex_dd_dex::ONE;
            bnDD = complex_dd_dex::ZERO;
        }
        radius = makeInitRadius();
    }

    template<Number Num>
    PAGenerator<Num>::PAGenerator(const MB2Reference<Num> &reference, const float epsilon, Num dcMax,
                                  const itt::ref start) :
        start(start), epsilon(epsilon), view(reference.makeReferenceView()), refLo(&reference.getCompressedArrayLo()),
        dcMax(dcMax) {}

    template<Number Num>
    void PAGenerator<Num>::merge(const PAGenerator &target) {
#ifndef NDEBUG
        if (target.start != 1 && this->start + this->skip != target.start) {
            throw std::invalid_argument("value not match");
        }
#endif
        merge<PAGenerator>(target);
    }

    template<Number Num>
    void PAGenerator<Num>::merge(const HighPrecPA<Num> &target) {
        merge<HighPrecPA<Num>>(target);
    }

    template<Number Num>
    void PAGenerator<Num>::merge(const PA<Num> &target) {
        merge<PA<Num>>(target);
    }

    template<Number Num>
    template<typename P>
    void PAGenerator<Num>::merge(const P &target) {

        this->skip += target.skip;

#ifdef NDEBUG
        if (rff_math::is_zero(this->radius) || rff_math::is_zero(target.radius)) {
            this->radius = Num(0);
            return; //skip useless operation
        }
#endif
        this->radius = rff_math::try_normalized_value(
                std::clamp((target.radius - bn.max() * this->dcMax) / an.max(), Num(0), this->radius));

        if constexpr (USE_DD) {
            if constexpr (std::is_same_v<P, PAGenerator>) {
                anDD = target.anDD * anDD;
                bnDD = target.anDD * bnDD + target.bnDD;
            } else if constexpr (std::is_same_v<P, HighPrecPA<Num>>) {
                anDD = target.an * anDD;
                bnDD = target.an * bnDD + target.bn;
            } else {
                const complex_dd_dex tAn = complex_dd_dex::fromComplex(target.an);
                const complex_dd_dex tBn = complex_dd_dex::fromComplex(target.bn);
                anDD = tAn * anDD;
                bnDD = tAn * bnDD + tBn;
            }
            if constexpr (std::is_same_v<Num, double>) {
                // Invalidate PA when coefficients exceed IEEE binary64 range instead of clamping to +-1e308.
                if (!fitsDouble(anDD) || !fitsDouble(bnDD)) {
                    this->radius = 0.0;
                    an = complex<double>::ZERO;
                    bn = complex<double>::ZERO;
                } else {
                    an = anDD.template toComplex<double>();
                    bn = bnDD.template toComplex<double>();
                }
            } else {
                an = anDD.template toComplex<Num>();
                bn = bnDD.template toComplex<Num>();
            }
        } else {
            const complex<Num> anMerge = target.an * an;
            const complex<Num> bnMerge = target.an * bn + target.bn;
            an = anMerge.try_normalized_value();
            bn = bnMerge.try_normalized_value();
            if constexpr (std::is_same_v<Num, float>) {
                if (!fitsFloat(an) || !fitsFloat(bn)) {
                    this->radius = 0.0f;
                    an = complex<float>::ZERO;
                    bn = complex<float>::ZERO;
                }
            }
        }
    }

    template<Number Num>
    void PAGenerator<Num>::step() {
        const itt::ref iter = this->start + this->skip++; // k+n

#ifdef NDEBUG
        if (rff_math::is_zero(this->radius)) return; //skip useless operation
#endif
        // Advance sequentially in O(1) via SRPCDataView cursor; resync only after a jump or early-zero skip.
        if (view.currentOriginalIndex() != iter) {
            view.setIndex(iter);
        }
        const complex<Num> zHi = view.get();
        const size_t refIdx = static_cast<size_t>(view.currentRefIndex());
        view.next();

        const complex<Num> z2 = 2.0f * zHi;
        this->radius = rff_math::try_normalized_value(
                std::clamp((this->epsilon * z2.max() - bn.max() * this->dcMax) / an.max(), Num(0), this->radius));

        if constexpr (USE_DD) {
            const complex<double> zLo =
                    (refLo != nullptr && refIdx < refLo->size()) ? (*refLo)[refIdx] : complex<double>::ZERO;
            const complex_dd_dex z2DD = complex_dd_dex::fromComplexWithLo(zHi, zLo).mul2();
            anDD = anDD * z2DD;
            bnDD = bnDD * z2DD + dd_dex::ONE;
            if constexpr (std::is_same_v<Num, double>) {
                if (!fitsDouble(anDD) || !fitsDouble(bnDD)) {
                    this->radius = 0.0;
                    an = complex<double>::ZERO;
                    bn = complex<double>::ZERO;
                } else {
                    an = anDD.template toComplex<double>();
                    bn = bnDD.template toComplex<double>();
                }
            } else {
                an = anDD.template toComplex<Num>();
                bn = bnDD.template toComplex<Num>();
            }
        } else {
            an = (an * z2).try_normalized_value();
            bn = (bn * z2 + Num(1)).try_normalized_value();
            if constexpr (std::is_same_v<Num, float>) {
                if (!fitsFloat(an) || !fitsFloat(bn)) {
                    this->radius = 0.0f;
                    an = complex<float>::ZERO;
                    bn = complex<float>::ZERO;
                }
            }
        }
    }
} // namespace merutilm::rff2

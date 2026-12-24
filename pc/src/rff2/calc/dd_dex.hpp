//
// Created by Gemini 4 Neon on 2026-11-27.
// Modified by GPT-6 on 2026-12-24
//

#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "complex.hpp"
#include "exponent.hpp"
#include "fixed_point_complex.hpp"
#include "fixed_point_decimal.hpp"

// 106-bit extended-exponent Double-Word (EFT TwoSum / FMA TwoProd; Knuth 1969, Joldes-Muller-Popescu ACM TOMS 2017).
namespace merutilm::rff2 {

    namespace dd_eft {
        struct Pair {
            double hi;
            double lo;
        };

#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#elif defined(__GNUC__)
#define RFF_DD_NO_ASSOC __attribute__((optimize("no-associative-math", "fp-contract=off")))
#endif
#ifndef RFF_DD_NO_ASSOC
#define RFF_DD_NO_ASSOC
#endif

        RFF_DD_NO_ASSOC inline Pair twoSum(const double a, const double b) noexcept {
            const double s = a + b;
            const double bb = s - a;
            const double e = (a - (s - bb)) + (b - bb);
            return {s, e};
        }

        RFF_DD_NO_ASSOC inline Pair quickTwoSum(const double a, const double b) noexcept {
            const double s = a + b;
            const double e = b - (s - a);
            return {s, e};
        }

        RFF_DD_NO_ASSOC inline Pair twoProd(const double a, const double b) noexcept {
            const double p = a * b;
            const double e = std::fma(a, b, -p);
            return {p, e};
        }

        // Exact power-of-two scaling of a finite double without calling std::ldexp (valid for |shift| <= 1000).
        inline double scalePow2Fast(const double v, const int shift) noexcept {
            if (v == 0.0 || shift == 0) {
                return v;
            }
            if (shift <= -1022) {
                return 0.0;
            }
            const uint64_t scaleBits = static_cast<uint64_t>(shift + 1023) << 52u;
            return v * std::bit_cast<double>(scaleBits);
        }

        // Exact power-of-two scaling for arbitrary int64_t exponent shifts.
        inline double scalePow2(const double v, int64_t shift) noexcept {
            if (v == 0.0 || shift == 0) {
                return v;
            }
            if (shift < -1075) {
                return 0.0;
            }
            if (shift > 1023) {
                return std::copysign(1e308, v);
            }
            if (shift >= -1020) {
                const uint64_t scaleBits = static_cast<uint64_t>(shift + 1023) << 52u;
                return v * std::bit_cast<double>(scaleBits);
            }
            // Split subnormal-range downward shift into two exact power-of-two multiplies.
            const double half = v * std::bit_cast<double>(static_cast<uint64_t>(1023 - 512) << 52u);
            const uint64_t remBits = static_cast<uint64_t>(shift + 512 + 1023) << 52u;
            return half * std::bit_cast<double>(remBits);
        }
    } // namespace dd_eft

    struct dd_dex {
        int64_t exp2 = 0;
        double hi = 0.0;
        double lo = 0.0;

        static const dd_dex ZERO;
        static const dd_dex ONE;

        constexpr dd_dex() noexcept = default;
        constexpr dd_dex(const int64_t e, const double h, const double l) noexcept : exp2(e), hi(h), lo(l) {}

        RFF_DD_NO_ASSOC void normalize() noexcept {
            if (hi == 0.0) {
                if (lo == 0.0) {
                    exp2 = 0;
                    return;
                }
                hi = lo;
                lo = 0.0;
            }
            const dd_eft::Pair s = dd_eft::twoSum(hi, lo);
            hi = s.hi;
            lo = s.lo;
            if (hi == 0.0) {
                exp2 = 0;
                lo = 0.0;
                return;
            }
            const uint64_t bits = std::bit_cast<uint64_t>(hi);
            const int rawExp = static_cast<int>((bits >> 52u) & 0x7ffULL);
            if (rawExp == 0x7ff) {
                return;
            }
            if (rawExp == 0) {
                // Subnormal hi: shift up by 2^54 first so exponent extraction is exact.
                hi *= 0x1p54;
                lo *= 0x1p54;
                exp2 -= 54;
                const uint64_t nbits = std::bit_cast<uint64_t>(hi);
                const int nexp = static_cast<int>((nbits >> 52u) & 0x7ffULL) - 1023;
                exp2 += nexp;
                hi = std::bit_cast<double>((nbits & 0x800fffffffffffffULL) | 0x3ff0000000000000ULL);
                lo = dd_eft::scalePow2(lo, -nexp);
                return;
            }
            const int unbiased = rawExp - 1023;
            if (unbiased != 0) {
                exp2 += unbiased;
                hi = std::bit_cast<double>((bits & 0x800fffffffffffffULL) | 0x3ff0000000000000ULL);
                lo = dd_eft::scalePow2(lo, -unbiased);
            }
        }

        [[nodiscard]] static dd_dex fromDouble(const double v) noexcept {
            dd_dex out{0, v, 0.0};
            out.normalize();
            return out;
        }

        [[nodiscard]] static dd_dex fromDoubleWithLo(const double h, const double l) noexcept {
            dd_dex out{0, h, l};
            out.normalize();
            return out;
        }

        [[nodiscard]] static dd_dex fromDex(const dex &v) noexcept {
            dd_dex out{v.exp2, v.mantissa, 0.0};
            out.normalize();
            return out;
        }

        [[nodiscard]] static dd_dex fromDexWithLo(const dex &v, const double loAtExp) noexcept {
            dd_dex out{v.exp2, v.mantissa, loAtExp};
            out.normalize();
            return out;
        }

        [[nodiscard]] static dd_dex fromFpd(const fixed_point_decimal &x) noexcept {
            double h = 0.0;
            double l = 0.0;
            mp_size_t e = 0;
            x.export_dd(h, l, e);
            dd_dex out{static_cast<int64_t>(e), h, l};
            out.normalize();
            return out;
        }

        [[nodiscard]] dd_dex mul2() const noexcept {
            if (hi == 0.0) {
                return ZERO;
            }
            return {exp2 + 1, hi, lo};
        }

        [[nodiscard]] dd_dex mulPow2(const int64_t shift) const noexcept {
            if (hi == 0.0) {
                return ZERO;
            }
            return {exp2 + shift, hi, lo};
        }

        [[nodiscard]] dd_dex operator-() const noexcept { return {exp2, -hi, -lo}; }

        [[nodiscard]] bool isZero() const noexcept { return hi == 0.0 && lo == 0.0; }

        [[nodiscard]] dex toDex() const noexcept {
            if (hi == 0.0) {
                return dex::ZERO;
            }
            // hi + lo is already normalized with |hi| in [1, 2) and |lo| <= 0.5 ulp(hi), so hi is nearest-even.
            dex out{exp2, hi};
            out.normalize();
            return out;
        }

        [[nodiscard]] double toDouble() const noexcept {
            if (hi == 0.0) {
                return 0.0;
            }
            return dd_eft::scalePow2(hi, exp2);
        }

        template<Number Num>
        void toNumWithLo(Num &hiOut, double &loOut) const noexcept {
            if (hi == 0.0) {
                hiOut = Num(0);
                loOut = 0.0;
                return;
            }
            if constexpr (std::is_same_v<Num, dex>) {
                hiOut = dex{exp2, hi};
                loOut = lo;
            } else if constexpr (std::is_same_v<Num, double>) {
                hiOut = dd_eft::scalePow2(hi, exp2);
                loOut = dd_eft::scalePow2(lo, exp2);
            } else {
                hiOut = toNum<Num>();
                loOut = 0.0;
            }
        }

        template<Number Num>
        [[nodiscard]] Num toNum() const noexcept {
            if constexpr (std::is_same_v<Num, dex>) {
                return toDex();
            } else if constexpr (std::is_same_v<Num, double>) {
                return toDouble();
            } else if constexpr (std::is_same_v<Num, fex>) {
                if (hi == 0.0) {
                    return fex::ZERO;
                }
                fex out{static_cast<int32_t>(exp2), static_cast<float>(hi)};
                out.normalize();
                return out;
            } else {
                return static_cast<Num>(toDouble());
            }
        }

        RFF_DD_NO_ASSOC friend dd_dex operator+(const dd_dex &a, const dd_dex &b) noexcept {
            if (a.hi == 0.0) {
                return b;
            }
            if (b.hi == 0.0) {
                return a;
            }
            const dd_dex *big = &a;
            const dd_dex *small = &b;
            if (a.exp2 < b.exp2) {
                big = &b;
                small = &a;
            }
            const int64_t diff = big->exp2 - small->exp2;
            if (diff > 112) {
                return *big;
            }
            const double sHi = dd_eft::scalePow2Fast(small->hi, -static_cast<int>(diff));
            const double sLo = dd_eft::scalePow2Fast(small->lo, -static_cast<int>(diff));
            const dd_eft::Pair s = dd_eft::twoSum(big->hi, sHi);
            const dd_eft::Pair t = dd_eft::twoSum(big->lo, sLo);
            const dd_eft::Pair c = dd_eft::twoSum(s.hi, s.lo + t.hi);
            const dd_eft::Pair r = dd_eft::twoSum(c.hi, c.lo + t.lo);
            dd_dex out{big->exp2, r.hi, r.lo};
            out.normalize();
            return out;
        }

        RFF_DD_NO_ASSOC friend dd_dex operator-(const dd_dex &a, const dd_dex &b) noexcept { return a + (-b); }

        RFF_DD_NO_ASSOC friend dd_dex operator*(const dd_dex &a, const dd_dex &b) noexcept {
            if (a.hi == 0.0 || b.hi == 0.0) {
                return ZERO;
            }
            const dd_eft::Pair p = dd_eft::twoProd(a.hi, b.hi);
            const double cross = std::fma(a.hi, b.lo, a.lo * b.hi);
            const dd_eft::Pair r = dd_eft::twoSum(p.hi, p.lo + cross);
            dd_dex out{a.exp2 + b.exp2, r.hi, r.lo};
            out.normalize();
            return out;
        }

        // 106-bit reciprocal via one Newton-Raphson refinement on normalized mantissa (Knuth/Joldes-Muller-Popescu).
        RFF_DD_NO_ASSOC [[nodiscard]] dd_dex reciprocal() const noexcept {
            if (hi == 0.0) {
                return ZERO;
            }
            const dd_dex aNorm{0, hi, lo};
            const dd_dex x0 = fromDouble(1.0 / hi);
            dd_dex x1 = x0 + x0 * (ONE - aNorm * x0);
            x1.exp2 -= exp2;
            return x1;
        }

        RFF_DD_NO_ASSOC friend dd_dex operator/(const dd_dex &a, const dd_dex &b) noexcept {
            return a * b.reciprocal();
        }
    };

    inline constexpr dd_dex dd_dex::ZERO{0, 0.0, 0.0};
    inline constexpr dd_dex dd_dex::ONE{0, 1.0, 0.0};

    struct complex_dd_dex {
        dd_dex re = dd_dex::ZERO;
        dd_dex im = dd_dex::ZERO;

        static const complex_dd_dex ZERO;
        static const complex_dd_dex ONE;

        constexpr complex_dd_dex() noexcept = default;
        constexpr complex_dd_dex(const dd_dex &r, const dd_dex &i) noexcept : re(r), im(i) {}

        [[nodiscard]] complex_dd_dex mul2() const noexcept { return {re.mul2(), im.mul2()}; }

        [[nodiscard]] complex_dd_dex mulPow2(const int64_t shift) const noexcept {
            return {re.mulPow2(shift), im.mulPow2(shift)};
        }

        [[nodiscard]] static complex_dd_dex fromFpc(const fixed_point_complex &c) noexcept {
            return {dd_dex::fromFpd(c.real), dd_dex::fromFpd(c.imag)};
        }

        template<Number Num>
        void toComplexWithLo(complex<Num> &hiOut, complex<double> &loOut) const noexcept {
            re.toNumWithLo<Num>(hiOut.re, loOut.re);
            im.toNumWithLo<Num>(hiOut.im, loOut.im);
        }

        template<Number Num>
        [[nodiscard]] static complex_dd_dex fromComplex(const complex<Num> &c) noexcept {
            if constexpr (std::is_same_v<Num, dex>) {
                return {dd_dex::fromDex(c.re), dd_dex::fromDex(c.im)};
            } else if constexpr (std::is_same_v<Num, fex>) {
                dd_dex r{static_cast<int64_t>(c.re.exp2), static_cast<double>(c.re.mantissa), 0.0};
                dd_dex i{static_cast<int64_t>(c.im.exp2), static_cast<double>(c.im.mantissa), 0.0};
                r.normalize();
                i.normalize();
                return {r, i};
            } else {
                return {dd_dex::fromDouble(static_cast<double>(c.re)), dd_dex::fromDouble(static_cast<double>(c.im))};
            }
        }

        template<Number Num>
        [[nodiscard]] static complex_dd_dex fromComplexWithLo(const complex<Num> &c,
                                                              const complex<double> &lo) noexcept {
            if constexpr (std::is_same_v<Num, dex>) {
                return {dd_dex::fromDexWithLo(c.re, lo.re), dd_dex::fromDexWithLo(c.im, lo.im)};
            } else if constexpr (std::is_same_v<Num, double>) {
                return {dd_dex::fromDoubleWithLo(c.re, lo.re), dd_dex::fromDoubleWithLo(c.im, lo.im)};
            } else {
                return fromComplex(c);
            }
        }

        template<Number Num>
        [[nodiscard]] complex<Num> toComplex() const noexcept {
            return {re.toNum<Num>(), im.toNum<Num>()};
        }

        template<Number Num>
        [[nodiscard]] Num maxNum() const noexcept {
            return std::max(rff_math::abs(re.toNum<Num>()), rff_math::abs(im.toNum<Num>()));
        }

        [[nodiscard]] bool isZero() const noexcept { return re.isZero() && im.isZero(); }

        [[nodiscard]] double maxAbsDouble() const noexcept {
            return std::max(std::fabs(re.toDouble()), std::fabs(im.toDouble()));
        }

        [[nodiscard]] complex_dd_dex operator-() const noexcept { return {-re, -im}; }

        [[nodiscard]] complex_dd_dex reciprocal() const noexcept {
            const dd_dex n2 = re * re + im * im;
            if (n2.isZero()) {
                return ZERO;
            }
            const dd_dex invN2 = n2.reciprocal();
            return {re * invN2, (-im) * invN2};
        }

        friend complex_dd_dex operator+(const complex_dd_dex &a, const complex_dd_dex &b) noexcept {
            return {a.re + b.re, a.im + b.im};
        }

        friend complex_dd_dex operator-(const complex_dd_dex &a, const complex_dd_dex &b) noexcept {
            return {a.re - b.re, a.im - b.im};
        }

        friend complex_dd_dex operator+(const complex_dd_dex &a, const dd_dex &b) noexcept {
            return {a.re + b, a.im};
        }

        friend complex_dd_dex operator-(const complex_dd_dex &a, const dd_dex &b) noexcept {
            return {a.re - b, a.im};
        }

        friend complex_dd_dex operator*(const complex_dd_dex &a, const dd_dex &b) noexcept {
            return {a.re * b, a.im * b};
        }

        friend complex_dd_dex operator*(const complex_dd_dex &a, const complex_dd_dex &b) noexcept {
            return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
        }
    };

    inline constexpr complex_dd_dex complex_dd_dex::ZERO{dd_dex::ZERO, dd_dex::ZERO};
    inline constexpr complex_dd_dex complex_dd_dex::ONE{dd_dex::ONE, dd_dex::ZERO};

#if defined(__clang__)
#pragma clang fp reassociate(on) contract(on)
#endif
#undef RFF_DD_NO_ASSOC

} // namespace merutilm::rff2

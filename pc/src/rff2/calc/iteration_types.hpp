//
// Created by Merutilm on 10/24/26.
// Modified by Gemini 4 Neon on 2026-11-27
//

#pragma once
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <compare>
#include <cstdint>
#include <gmp.h>
#include <string>
#include <type_traits>

namespace merutilm::rff2::itt {
    using uint128_t = __uint128_t;
    using ref = uint128_t;
    using ptb = uint128_t;

    // 128-bit unsigned integer layout matching GLSL UInt128 (std430, 8-byte aligned).
    struct GpuUInt128 {
        uint64_t lo = 0;
        uint64_t hi = 0;

        constexpr GpuUInt128() noexcept = default;
        constexpr GpuUInt128(const uint64_t lo, const uint64_t hi) noexcept : lo(lo), hi(hi) {}
        constexpr GpuUInt128(const ptb v) noexcept :
            lo(static_cast<uint64_t>(v)), hi(static_cast<uint64_t>(v >> 64)) {}

        [[nodiscard]] static constexpr GpuUInt128 from(const ptb v) noexcept {
            return {static_cast<uint64_t>(v), static_cast<uint64_t>(v >> 64)};
        }

        [[nodiscard]] constexpr ptb toPtb() const noexcept {
            return static_cast<ptb>(lo) | (static_cast<ptb>(hi) << 64);
        }

        constexpr operator ptb() const noexcept { return toPtb(); }
    };
    static_assert(sizeof(GpuUInt128) == 16);
    static_assert(alignof(GpuUInt128) == 8);
    static_assert(std::is_trivially_copyable_v<GpuUInt128>);

#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#elif defined(__GNUC__) && !defined(RFF_ITER_DD_NO_ASSOC)
#define RFF_ITER_DD_NO_ASSOC __attribute__((optimize("no-associative-math", "fp-contract=off")))
#endif
#ifndef RFF_ITER_DD_NO_ASSOC
#define RFF_ITER_DD_NO_ASSOC
#endif

    // 128-bit (106-bit significand) double-double iteration value matching GLSL dvec2 (Knuth 1969, Dekker 1971).
    struct alignas(16) IterDD {
        double hi = 0.0;
        double lo = 0.0;

        RFF_ITER_DD_NO_ASSOC [[nodiscard]] static IterDD twoSum(const double a, const double b) noexcept {
            const double s = a + b;
            const double bb = s - a;
            const double e = (a - (s - bb)) + (b - bb);
            return {s, e};
        }

        RFF_ITER_DD_NO_ASSOC [[nodiscard]] static IterDD quickTwoSum(const double a, const double b) noexcept {
            const double s = a + b;
            const double e = b - (s - a);
            return {s, e};
        }

        RFF_ITER_DD_NO_ASSOC [[nodiscard]] static IterDD addDouble(const IterDD &a, const double b) noexcept {
            const IterDD s = twoSum(a.hi, b);
            return quickTwoSum(s.hi, s.lo + a.lo);
        }

        [[nodiscard]] static constexpr IterDD fromDouble(const double v) noexcept { return {v, 0.0}; }

        RFF_ITER_DD_NO_ASSOC [[nodiscard]] static IterDD fromU128(const ptb v) noexcept {
            const auto lo64 = static_cast<uint64_t>(v);
            const auto hi64 = static_cast<uint64_t>(v >> 64);
            const double d3 = static_cast<double>(static_cast<uint32_t>(hi64 >> 32)) * 79228162514264337593543950336.0;
            const double d2 = static_cast<double>(static_cast<uint32_t>(hi64 & 0xFFFFFFFFull)) * 18446744073709551616.0;
            const double d1 = static_cast<double>(static_cast<uint32_t>(lo64 >> 32)) * 4294967296.0;
            const double d0 = static_cast<double>(static_cast<uint32_t>(lo64 & 0xFFFFFFFFull));
            IterDD r = twoSum(d3, d2);
            r = addDouble(r, d1);
            r = addDouble(r, d0);
            return r;
        }

        RFF_ITER_DD_NO_ASSOC [[nodiscard]] static IterDD fromU128Frac(const ptb v, const double frac) noexcept {
            return addDouble(fromU128(v), frac);
        }

        [[nodiscard]] ptb toUInt128() const noexcept {
            const uint64_t hiBits = std::bit_cast<uint64_t>(hi);
            if (((hiBits >> 52) & 0x7FFull) == 0x7FFull || hi <= 0.0) {
                return 0;
            }
            constexpr double TWO_128 = 340282366920938463463374607431768211456.0;
            constexpr ptb MAX_U128 = ~static_cast<ptb>(0);
            if (hi > TWO_128 || (hi == TWO_128 && lo >= 0.0)) {
                return MAX_U128;
            }
            if (hi == TWO_128) {
                const double negFl = -std::floor(lo);
                if (negFl >= TWO_128) {
                    return 0;
                }
                return static_cast<ptb>(0) - static_cast<ptb>(negFl);
            }
            const double fh = std::floor(hi);
            const double fl = (fh == hi) ? std::floor(lo) : 0.0;
            const auto hiInt = static_cast<ptb>(fh);
            if (fl >= 0.0) {
                if (fl >= TWO_128) {
                    return MAX_U128;
                }
                const auto loAdd = static_cast<ptb>(fl);
                return (hiInt > MAX_U128 - loAdd) ? MAX_U128 : (hiInt + loAdd);
            }
            const double negFl = -fl;
            if (negFl >= TWO_128) {
                return 0;
            }
            const auto loSub = static_cast<ptb>(negFl);
            return (hiInt > loSub) ? (hiInt - loSub) : 0;
        }

        [[nodiscard]] constexpr double toDouble() const noexcept { return hi; }

        [[nodiscard]] constexpr bool isZero() const noexcept { return hi == 0.0 && lo == 0.0; }

        [[nodiscard]] constexpr bool operator==(const IterDD &) const noexcept = default;

        [[nodiscard]] constexpr auto operator<=>(const IterDD &) const noexcept = default;
    };
    static_assert(sizeof(IterDD) == 16);
    static_assert(alignof(IterDD) == 16);
    static_assert(std::is_trivially_copyable_v<IterDD>);

#if defined(__clang__)
#if defined(__FAST_MATH__)
#pragma clang fp reassociate(on) contract(on)
#else
#pragma clang fp reassociate(off) contract(on)
#endif
#endif
#undef RFF_ITER_DD_NO_ASSOC


    inline std::string u128tostr(const uint128_t value) {
        if (value == 0)
            return "0";

        const std::array limbs{static_cast<uint64_t>(value), static_cast<uint64_t>(value >> 64)};
        if (limbs[1] == 0) {
            return std::to_string(limbs[0]);
        }

        mpz_t z;
        mpz_init(z);
        mpz_import(z, 2, -1, sizeof(uint64_t), 0, 0, limbs.data());
        char *str;
        int len = gmp_asprintf(&str, "%Zd", z);
        mpz_clear(z);
        assert(len >= 0);
        std::string result = str;
        free(str);
        return result;
    }

    // std::string -> uint128_t
    inline uint128_t strtou128(const std::string &str) {
        mpz_t z;
        mpz_init(z);
        int success = mpz_set_str(z, str.data(), 10);
        assert(success == 0);
        mpz_mod_2exp(z, z, 128);
        std::array<uint64_t, 2> limbs{};
        mpz_export(limbs.data(), nullptr, -1, sizeof(uint64_t), 0, 0, z);
        mpz_clear(z);
        const uint128_t result = limbs[0] + (static_cast<uint128_t>(limbs[1]) << 64);
        return result;
    }
} // namespace merutilm::rff2::itt

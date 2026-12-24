//
// Created by Merutilm on 2025-05-18.
// Modified by Gemini 4 Neon on 2026-11-27
// Modified by GPT-6 on 2026-12-24
//

#pragma once
#include "../calc/complex.hpp"
#include "../calc/iteration_types.hpp"
namespace merutilm::rff2 {

    template<Number Num>
    struct PA {
        // 8-byte aligned 128-bit skip matching GLSL std430 UInt128 directly without host conversion.
        itt::GpuUInt128 skip;
        complex<Num> an;
        complex<Num> bn;
        Num radius;

        static const PA IDENTITY;

        // PA<float> has 36 bytes of members and 4 bytes of implicit tail padding for an 8-byte aligned stride of 40 bytes.


        explicit constexpr PA() : PA(0, complex<Num>::ONE, complex<Num>::ZERO, Num(0)) {};

        explicit constexpr PA(const itt::ref skip, const complex<Num> an, const complex<Num> bn, const Num radius) :
            skip(itt::GpuUInt128::from(skip)), an(an), bn(bn), radius(radius) {}

        [[nodiscard]] constexpr complex<Num> apply(const complex<Num> dz, const complex<Num> dc) const {
            return an * dz + bn * dc;
        }


        [[nodiscard]] bool isValid(const Num dzRad) const { return dzRad < radius; }
    };


    template<Number Num>
    constexpr PA<Num> PA<Num>::IDENTITY = PA();


} // namespace merutilm::rff2

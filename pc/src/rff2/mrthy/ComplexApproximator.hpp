//
// Created by Merutilm on 11/8/26.
// Modified by Gemini 4 Neon on 2026-11-28
//

#pragma once
#include "../calc/complex.hpp"
#include "../calc/rff_math.hpp"
namespace merutilm::rff2 {

    template<Number Num>
    class ComplexApproximator {
        double compressionThreshold;
    public:
        explicit ComplexApproximator(const double compressionThreshold) : compressionThreshold(compressionThreshold) {
        }

        [[nodiscard]] bool approximately(const complex<Num> &a, const complex<Num> &b) {
            // Compare |b - a| <= |a| * thresh without division to avoid zero-div and dex->double Inf UB.
            const Num thresh = Num(compressionThreshold);
            return rff_math::abs(b.re - a.re) <= rff_math::abs(a.re) * thresh &&
                   rff_math::abs(b.im - a.im) <= rff_math::abs(a.im) * thresh;
        }
    };
}
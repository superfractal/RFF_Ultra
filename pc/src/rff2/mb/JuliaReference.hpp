//
// Modified by GPT-6 on 2026-12-23
//

// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "../calc/fixed_point_complex.hpp"
#include <memory>
#include <stop_token>

namespace merutilm::rff2 {
    struct JuliaProjection {
        complex<dex> high;
        complex<double> low;
    };

    class JuliaReferenceSession {
    public:
        virtual ~JuliaReferenceSession() = default;
        virtual bool pending() const = 0;
        virtual bool trySquare(fixed_point_complex &) { return false; }
        virtual void settle(fixed_point_complex &z) = 0;
        virtual bool step(int64_t index, fixed_point_complex &z, const fixed_point_complex &c,
                          JuliaProjection &out) = 0;
    };

    // A short-lived search result, never part of the saved location or settings.
    class JuliaReferencePlan {
    public:
        virtual bool supportsFFT() const { return false; }
        virtual void enableFFT(bool) {}
        virtual ~JuliaReferencePlan() = default;
        virtual std::unique_ptr<JuliaReferenceSession> start(const fixed_point_complex &center, int exp10, double zoom,
                                                             unsigned threads, unsigned partition,
                                                             std::stop_token stop) = 0;
    };
}

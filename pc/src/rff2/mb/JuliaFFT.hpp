//
// Modified by GPT-6 on 2026-12-23
//

// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <gmp.h>

namespace merutilm::rff2::julia_fft {
    inline constexpr int limit = 8192;
    struct Square {
        int real, twiceImag;
        mp_limb_t lowReal, lowImag;
    };

    // Input magnitudes share a grid. On success the arrays hold the truncated square.
    bool fixed(mp_limb_t *x, int nx, mp_limb_t *y, int ny, int cut, Square &result);
    bool launch(mpf_ptr x, mpf_ptr y, mpf_srcptr r, mpf_srcptr i);
}

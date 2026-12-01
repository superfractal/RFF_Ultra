//
// Created by Gemini 4 Neon on 2026-11-27.
// Modified by Gemini 4 Neon on 2026-11-28
//

#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "fixed_point_complex.hpp"

// Truncated power-series arithmetic and Brent-Kung (1978) baby-step giant-step composition mod x^(d+1) with Karatsuba multiplication.
namespace merutilm::rff2::series_compose {

    inline void swapFpc(fixed_point_complex &a, fixed_point_complex &b) noexcept {
        auto swapDec = [](fixed_point_decimal &x, fixed_point_decimal &y) noexcept {
            std::swap(x.raw, y.raw);
            std::swap(x.off, y.off);
            std::swap(x.data, y.data);
            std::swap(x.size, y.size);
            std::swap(x.alloc, y.alloc);
            std::swap(x.exp2div64, y.exp2div64);
        };
        swapDec(a.real, b.real);
        swapDec(a.imag, b.imag);
    }

    inline void configureSeries(std::vector<fixed_point_complex> &vec, const size_t count, const int64_t exp2div64,
                                const uint64_t allocLimbs) {
        if (vec.size() < count) {
            vec.resize(count);
        }
        for (size_t i = 0; i < count; ++i) {
            vec[i].real.set_exp2div64(exp2div64, false);
            vec[i].imag.set_exp2div64(exp2div64, false);
            vec[i].try_realloc_inc(allocLimbs);
        }
    }

    // Reusable scratch buffers eliminating per-step heap allocations during repeated series composition.
    struct Workspace {
        int preparedMaxDeg = -1;
        int preparedMaxS = -1;
        int64_t preparedExp = 0;
        uint64_t preparedAlloc = 0;

        fixed_point_complex term{};
        fixed_point_complex prod{};
        std::vector<fixed_point_complex> acc{};
        std::vector<fixed_point_complex> nextAcc{};
        std::vector<fixed_point_complex> blk{};
        std::vector<std::vector<fixed_point_complex>> gPow{};
        std::vector<fixed_point_complex> kZ0{};
        std::vector<fixed_point_complex> kZ1{};
        std::vector<fixed_point_complex> kZ2{};
        std::vector<fixed_point_complex> kASum{};
        std::vector<fixed_point_complex> kBSum{};

        void prepare(const int degF, const int degOut, const int64_t exp2div64, const uint64_t allocLimbs) {
            const int s = degF >= 4 ? static_cast<int>(std::ceil(std::sqrt(static_cast<double>(degF + 1)))) : 1;
            const bool needConfig = (degOut > preparedMaxDeg) || (s > preparedMaxS) || (exp2div64 != preparedExp) ||
                                    (allocLimbs > preparedAlloc);
            if (!needConfig) {
                return;
            }
            const int maxD = std::max(degOut, preparedMaxDeg);
            const int maxS = std::max(s, preparedMaxS);
            const size_t len = static_cast<size_t>(maxD + 1);

            term.real.set_exp2div64(exp2div64, false);
            term.imag.set_exp2div64(exp2div64, false);
            term.try_realloc_inc(allocLimbs);
            prod.real.set_exp2div64(exp2div64, false);
            prod.imag.set_exp2div64(exp2div64, false);
            prod.try_realloc_inc(allocLimbs);

            configureSeries(acc, len, exp2div64, allocLimbs);
            configureSeries(nextAcc, len, exp2div64, allocLimbs);
            configureSeries(blk, len, exp2div64, allocLimbs);
            configureSeries(kZ0, len, exp2div64, allocLimbs);
            configureSeries(kZ1, len, exp2div64, allocLimbs);
            configureSeries(kZ2, len, exp2div64, allocLimbs);
            configureSeries(kASum, len, exp2div64, allocLimbs);
            configureSeries(kBSum, len, exp2div64, allocLimbs);

            if (gPow.size() < static_cast<size_t>(maxS + 1)) {
                gPow.resize(static_cast<size_t>(maxS + 1));
            }
            for (int r = 1; r <= maxS; ++r) {
                configureSeries(gPow[r], len, exp2div64, allocLimbs);
            }

            preparedMaxDeg = maxD;
            preparedMaxS = maxS;
            preparedExp = exp2div64;
            preparedAlloc = allocLimbs;
        }
    };

    // Symmetric truncated squaring dst = a^2 mod x^(deg+1) skipping leading zeros 0..aStart-1.
    inline void sqrSeriesMod(std::vector<fixed_point_complex> &dst, const std::vector<fixed_point_complex> &a,
                             const int deg, const int aStart, fixed_point_complex &term,
                             std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> &temps) {
        const int outStart = aStart * 2;
        for (int k = 0; k < std::min(outStart, deg + 1); ++k) {
            dst[k].zero();
        }
        for (int k = outStart; k <= deg; ++k) {
            dst[k].zero();
            for (int j = aStart; 2 * j < k; ++j) {
                if (!a[j].is_zero() && !a[k - j].is_zero()) {
                    fixed_point_complex::mul(term, a[j], a[k - j], temps, nullptr);
                    fixed_point_complex::dbl(term, term);
                    fixed_point_complex::add(dst[k], dst[k], term);
                }
            }
            if ((k & 1) == 0 && (k / 2) >= aStart && !a[k / 2].is_zero()) {
                fixed_point_complex::sqr(term, a[k / 2], temps, nullptr);
                fixed_point_complex::add(dst[k], dst[k], term);
            }
        }
    }

    // Direct schoolbook truncated series multiplication dst[0..outLen-1] = (a * b) mod x^outLen.
    inline void mulRawMod(fixed_point_complex *dst, const fixed_point_complex *a, const int lenA,
                          const fixed_point_complex *b, const int lenB, const int outLen,
                          fixed_point_complex &term,
                          std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> &temps) {
        for (int k = 0; k < outLen; ++k) {
            dst[k].zero();
            const int jMin = std::max(0, k - (lenB - 1));
            const int jMax = std::min(k, lenA - 1);
            for (int j = jMin; j <= jMax; ++j) {
                if (!a[j].is_zero() && !b[k - j].is_zero()) {
                    fixed_point_complex::mul(term, a[j], b[k - j], temps, nullptr);
                    fixed_point_complex::add(dst[k], dst[k], term);
                }
            }
        }
    }

    // Truncated series multiplication dst = (a * b) mod x^(deg+1) with leading-zero pruning and 1-level Karatsuba.
    inline void mulSeriesMod(std::vector<fixed_point_complex> &dst, const std::vector<fixed_point_complex> &a,
                             const int aStart, const std::vector<fixed_point_complex> &b, const int bStart,
                             const int deg, Workspace &ws,
                             std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> &temps) {
        const int outStart = aStart + bStart;
        for (int k = 0; k < std::min(outStart, deg + 1); ++k) {
            dst[k].zero();
        }
        if (outStart > deg) {
            return;
        }
        const int len = deg - outStart + 1;
        const int lenA = std::min(len, static_cast<int>(a.size()) - aStart);
        const int lenB = std::min(len, static_cast<int>(b.size()) - bStart);
        if (lenA <= 0 || lenB <= 0) {
            for (int k = outStart; k <= deg; ++k) {
                dst[k].zero();
            }
            return;
        }

        // Karatsuba wins on GMP complex products once both active slices reach length >= 8 (len >= 10).
        if (len < 10 || lenA < 8 || lenB < 8) {
            mulRawMod(dst.data() + outStart, a.data() + aStart, lenA, b.data() + bStart, lenB, len, ws.term, temps);
            return;
        }

        const int m = len / 2;
        const int aLoLen = std::min(m, lenA);
        const int aHiLen = std::max(0, lenA - m);
        const int bLoLen = std::min(m, lenB);
        const int bHiLen = std::max(0, lenB - m);
        const int z0Len = std::min(len, aLoLen + bLoLen - 1);
        const int sumALen = std::max(aLoLen, aHiLen);
        const int sumBLen = std::max(bLoLen, bHiLen);
        const int z1Len = std::max(0, len - m);
        const int z2CalcLen = (aHiLen > 0 && bHiLen > 0) ? std::min(z1Len, aHiLen + bHiLen - 1) : 0;

        mulRawMod(ws.kZ0.data(), a.data() + aStart, aLoLen, b.data() + bStart, bLoLen, z0Len, ws.term, temps);
        if (z2CalcLen > 0) {
            mulRawMod(ws.kZ2.data(), a.data() + aStart + m, aHiLen, b.data() + bStart + m, bHiLen, z2CalcLen, ws.term,
                      temps);
        }

        for (int i = 0; i < sumALen; ++i) {
            if (i < aLoLen) {
                ws.kASum[i] = a[aStart + i];
                if (i < aHiLen) {
                    fixed_point_complex::add(ws.kASum[i], ws.kASum[i], a[aStart + m + i]);
                }
            } else {
                ws.kASum[i] = a[aStart + m + i];
            }
        }
        for (int i = 0; i < sumBLen; ++i) {
            if (i < bLoLen) {
                ws.kBSum[i] = b[bStart + i];
                if (i < bHiLen) {
                    fixed_point_complex::add(ws.kBSum[i], ws.kBSum[i], b[bStart + m + i]);
                }
            } else {
                ws.kBSum[i] = b[bStart + m + i];
            }
        }

        mulRawMod(ws.kZ1.data(), ws.kASum.data(), sumALen, ws.kBSum.data(), sumBLen, z1Len, ws.term, temps);

        for (int i = 0; i < z1Len; ++i) {
            if (i < z0Len) {
                fixed_point_complex::sub(ws.kZ1[i], ws.kZ1[i], ws.kZ0[i]);
            }
            if (i < z2CalcLen) {
                fixed_point_complex::sub(ws.kZ1[i], ws.kZ1[i], ws.kZ2[i]);
            }
        }

        for (int k = 0; k < len; ++k) {
            dst[outStart + k].zero();
            if (k < z0Len) {
                dst[outStart + k] = ws.kZ0[k];
            }
            if (k >= m && (k - m) < z1Len) {
                fixed_point_complex::add(dst[outStart + k], dst[outStart + k], ws.kZ1[k - m]);
            }
            if (k >= 2 * m && (k - 2 * m) < z2CalcLen) {
                fixed_point_complex::add(dst[outStart + k], dst[outStart + k], ws.kZ2[k - 2 * m]);
            }
        }
    }

    // Evaluates F(G(x)) mod x^(degOut+1) using direct Horner for effDegF<=3 and Brent-Kung baby-step giant-step for effDegF>=4.
    inline void composeSeriesMod(std::vector<fixed_point_complex> &dst, const std::vector<fixed_point_complex> &F,
                                 const int degF, const std::vector<fixed_point_complex> &G, const int degOut,
                                 const bool gZeroConst, const int64_t exp2div64, const uint64_t allocLimbs,
                                 Workspace &ws,
                                 std::array<fixed_point_decimal, fixed_point_complex::TEMPS_COUNT> &temps) {
        const int effDegF = gZeroConst ? std::min(degF, degOut) : degF;
        if (effDegF <= 0) {
            dst[0] = F[0];
            for (int k = 1; k <= degOut; ++k) {
                dst[k].zero();
            }
            return;
        }

        ws.prepare(effDegF, degOut, exp2div64, allocLimbs);

        if (effDegF <= 3) {
            ws.acc[0] = F[effDegF];
            for (int k = 1; k <= degOut; ++k) {
                ws.acc[k].zero();
            }
            const int gStart = gZeroConst ? 1 : 0;
            for (int m = effDegF - 1; m >= 0; --m) {
                const int nextDeg = gZeroConst ? (degOut - m) : degOut;
                mulSeriesMod(ws.nextAcc, ws.acc, 0, G, gStart, nextDeg, ws, temps);
                if (F[m].real.exp2div64 == exp2div64 && F[m].imag.exp2div64 == exp2div64) {
                    fixed_point_complex::add(ws.nextAcc[0], ws.nextAcc[0], F[m]);
                } else {
                    // Rescale mismatched constant/low coefficient to compExp before fixed-point addition.
                    ws.prod = F[m];
                    ws.prod.real.set_exp2div64(exp2div64, true);
                    ws.prod.imag.set_exp2div64(exp2div64, true);
                    fixed_point_complex::add(ws.nextAcc[0], ws.nextAcc[0], ws.prod);
                }
                for (int k = nextDeg + 1; k <= degOut; ++k) {
                    ws.nextAcc[k].zero();
                }
                std::swap(ws.acc, ws.nextAcc);
            }
            for (int k = 0; k <= degOut; ++k) {
                if (dst[k].real.exp2div64 == exp2div64 && dst[k].imag.exp2div64 == exp2div64) {
                    swapFpc(dst[k], ws.acc[k]);
                } else {
                    dst[k] = ws.acc[k];
                }
            }
            return;
        }

        // Brent-Kung (1978) baby-step giant-step: s = ceil(sqrt(effDegF + 1)), ~2*sqrt(effDegF) series multiplications.
        const int s = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(effDegF + 1))));
        const int numBlocks = (effDegF + 1 + s - 1) / s;

        for (int k = 0; k <= degOut; ++k) {
            ws.gPow[1][k] = G[k];
        }
        if (gZeroConst) {
            ws.gPow[1][0].zero();
        }
        for (int r = 2; r <= s; ++r) {
            if ((r & 1) == 0) {
                const int half = r / 2;
                sqrSeriesMod(ws.gPow[r], ws.gPow[half], degOut, gZeroConst ? half : 0, ws.term, temps);
            } else {
                mulSeriesMod(ws.gPow[r], ws.gPow[r - 1], gZeroConst ? (r - 1) : 0, ws.gPow[1], gZeroConst ? 1 : 0,
                             degOut, ws, temps);
            }
        }

        auto buildBlock = [&](std::vector<fixed_point_complex> &blk, const int j, const int limitDeg) {
            const int base = j * s;
            for (int k = 0; k <= limitDeg; ++k) {
                blk[k].zero();
            }
            if (base <= effDegF && !F[base].is_zero()) {
                blk[0] = F[base];
                if (blk[0].real.exp2div64 != exp2div64) {
                    blk[0].real.set_exp2div64(exp2div64, true);
                }
                if (blk[0].imag.exp2div64 != exp2div64) {
                    blk[0].imag.set_exp2div64(exp2div64, true);
                }
            }
            for (int r = 1; r < s && base + r <= effDegF; ++r) {
                const auto &coeff = F[base + r];
                if (coeff.is_zero()) {
                    continue;
                }
                const int kStart = gZeroConst ? r : 0;
                for (int k = kStart; k <= limitDeg; ++k) {
                    if (!ws.gPow[r][k].is_zero()) {
                        fixed_point_complex::mul(ws.prod, coeff, ws.gPow[r][k], temps, nullptr);
                        fixed_point_complex::add(blk[k], blk[k], ws.prod);
                    }
                }
            }
        };

        const int topBlock = numBlocks - 1;
        const int topLimit = gZeroConst ? std::max(0, degOut - topBlock * s) : degOut;
        buildBlock(ws.acc, topBlock, topLimit);
        for (int k = topLimit + 1; k <= degOut; ++k) {
            ws.acc[k].zero();
        }

        const int gsStart = gZeroConst ? s : 0;
        for (int j = topBlock - 1; j >= 0; --j) {
            const int limitDeg = gZeroConst ? std::max(0, degOut - j * s) : degOut;
            mulSeriesMod(ws.nextAcc, ws.acc, 0, ws.gPow[s], gsStart, limitDeg, ws, temps);
            buildBlock(ws.blk, j, limitDeg);
            for (int k = 0; k <= limitDeg; ++k) {
                fixed_point_complex::add(ws.nextAcc[k], ws.nextAcc[k], ws.blk[k]);
            }
            for (int k = limitDeg + 1; k <= degOut; ++k) {
                ws.nextAcc[k].zero();
            }
            std::swap(ws.acc, ws.nextAcc);
        }

        for (int k = 0; k <= degOut; ++k) {
            if (dst[k].real.exp2div64 == exp2div64 && dst[k].imag.exp2div64 == exp2div64) {
                swapFpc(dst[k], ws.acc[k]);
            } else {
                dst[k] = ws.acc[k];
            }
        }
    }

} // namespace merutilm::rff2::series_compose

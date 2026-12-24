//
// Modified by GPT-6 on 2026-12-22, 2026-12-23
//

// RFF_Ultra J-PRO complex FFT square, GNU GPL v3. See NOTICE.
#include "JuliaFFT.hpp"

#if defined(__AVX512F__) && defined(__AVX512DQ__) && !defined(__FAST_MATH__)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <memory>
#include <numbers>

namespace merutilm::rff2::julia_fft {
    namespace {
        using V = __m512d;
        using I = __m512i;
        using Limb = mp_limb_t;
        using Wide = __int128;
        static_assert(sizeof(Limb) == 8);
        struct alignas(64) Z {
            V x, y;
        };
        inline Z add(Z a, Z b) { return {a.x + b.x, a.y + b.y}; }
        inline Z sub(Z a, Z b) { return {a.x - b.x, a.y - b.y}; }
        inline Z mul(Z a, Z b) { return {_mm512_fmsub_pd(a.x, b.x, a.y * b.y), _mm512_fmadd_pd(a.x, b.y, a.y * b.x)}; }
        inline Z inv(Z a, Z b) { return {_mm512_fmadd_pd(a.x, b.x, a.y * b.y), _mm512_fmsub_pd(a.y, b.x, a.x * b.y)}; }
        inline Z sq(Z a) { return {_mm512_fmsub_pd(a.x, a.x, a.y * a.y), (a.x + a.x) * a.y}; }
        inline Z rot(Z a) { return {a.y, -a.x}; }
        void twiddle(Z &w, int k, int i, int h) {
            const long double angle = -std::numbers::pi_v<long double> * i / h;
            w.x[k] = static_cast<double>(std::cos(angle));
            w.y[k] = static_cast<double>(std::sin(angle));
        }
        struct Roots {
            Z w[limit]{};
            Roots() {
                for (int h = 8; h <= 4 * limit; h *= 2)
                    for (int i = 0; i < h; i++)
                        twiddle(w[(h + i) / 8], i % 8, i, h);
            }
        };
        inline const Roots &roots() {
            static const Roots r;
            return r;
        }
        inline void down(Z &a, Z &b, Z w) {
            Z t = sub(a, b);
            a = add(a, b);
            b = mul(t, w);
        }
        inline void up(Z &a, Z &b, Z w) {
            Z t = inv(b, w);
            b = sub(a, t);
            a = add(a, t);
        }
        inline void plain(Z &a, Z &b) {
            Z t = sub(a, b);
            a = add(a, b);
            b = t;
        }
        template<bool back>
        inline void four(Z &a, Z &b, Z &c, Z &d) {
            if constexpr (back) {
                plain(a, b);
                plain(c, d);
                d = rot(rot(rot(d)));
                plain(a, c);
                plain(b, d);
            } else {
                plain(a, c);
                plain(b, d);
                d = rot(d);
                plain(a, b);
                plain(c, d);
            }
        }
        template<bool back>
        inline void eight(Z *a) {
            constexpr double q = 0x1.6a09e667f3bcdp-1;
            Z p{_mm512_set1_pd(q), _mm512_set1_pd(-q)}, m{p.y, p.y};
            if constexpr (back) {
                four<true>(a[0], a[1], a[2], a[3]);
                four<true>(a[4], a[5], a[6], a[7]);
                plain(a[0], a[4]);
                up(a[1], a[5], p);
                a[6] = rot(rot(rot(a[6])));
                plain(a[2], a[6]);
                up(a[3], a[7], m);
            } else {
                plain(a[0], a[4]);
                down(a[1], a[5], p);
                plain(a[2], a[6]);
                a[6] = rot(a[6]);
                down(a[3], a[7], m);
                four<false>(a[0], a[1], a[2], a[3]);
                four<false>(a[4], a[5], a[6], a[7]);
            }
        }
        inline void transpose(V &a, V &b, V &c, V &d, V &e, V &f, V &g, V &h) {
            V u0 = _mm512_unpacklo_pd(a, b), u1 = _mm512_unpackhi_pd(a, b), u2 = _mm512_unpacklo_pd(c, d),
              u3 = _mm512_unpackhi_pd(c, d);
            V u4 = _mm512_unpacklo_pd(e, f), u5 = _mm512_unpackhi_pd(e, f), u6 = _mm512_unpacklo_pd(g, h),
              u7 = _mm512_unpackhi_pd(g, h);
            V v0 = _mm512_shuffle_f64x2(u0, u2, 0x44), v1 = _mm512_shuffle_f64x2(u1, u3, 0x44);
            V v2 = _mm512_shuffle_f64x2(u0, u2, 0xee), v3 = _mm512_shuffle_f64x2(u1, u3, 0xee);
            V v4 = _mm512_shuffle_f64x2(u4, u6, 0x44), v5 = _mm512_shuffle_f64x2(u5, u7, 0x44);
            V v6 = _mm512_shuffle_f64x2(u4, u6, 0xee), v7 = _mm512_shuffle_f64x2(u5, u7, 0xee);
            a = _mm512_shuffle_f64x2(v0, v4, 0x88);
            b = _mm512_shuffle_f64x2(v1, v5, 0x88);
            c = _mm512_shuffle_f64x2(v0, v4, 0xdd);
            d = _mm512_shuffle_f64x2(v1, v5, 0xdd);
            e = _mm512_shuffle_f64x2(v2, v6, 0x88);
            f = _mm512_shuffle_f64x2(v3, v7, 0x88);
            g = _mm512_shuffle_f64x2(v2, v6, 0xdd);
            h = _mm512_shuffle_f64x2(v3, v7, 0xdd);
        }
        inline void flip(Z *a) {
            transpose(a[0].x, a[1].x, a[2].x, a[3].x, a[4].x, a[5].x, a[6].x, a[7].x);
            transpose(a[0].y, a[1].y, a[2].y, a[3].y, a[4].y, a[5].y, a[6].y, a[7].y);
        }
        inline void tiny(Z *a) {
            flip(a);
            eight<false>(a);
            for (int j = 0; j < 8; j++)
                a[j] = sq(a[j]);
            eight<true>(a);
            flip(a);
        }
        template<int M>
        inline void cycle(Z *a, const Z *w) {
            if constexpr (M == 8) {
                for (int j = 0; j < 4; j++)
                    down(a[j], a[j + 4], w[4 + j]);
                for (int j = 0; j < 8; j += 4)
                    for (int k = 0; k < 2; k++)
                        down(a[j + k], a[j + 2 + k], w[2 + k]);
                for (int j = 0; j < 8; j += 2)
                    down(a[j], a[j + 1], w[1]);
                tiny(a);
                for (int j = 0; j < 8; j += 2)
                    up(a[j], a[j + 1], w[1]);
                for (int j = 0; j < 8; j += 4)
                    for (int k = 0; k < 2; k++)
                        up(a[j + k], a[j + 2 + k], w[2 + k]);
                for (int j = 0; j < 4; j++)
                    up(a[j], a[j + 4], w[4 + j]);
            } else if constexpr (M == 16) {
                for (int j = 0; j < 8; j++)
                    down(a[j], a[j + 8], w[8 + j]);
                cycle<8>(a, w);
                cycle<8>(a + 8, w);
                for (int j = 0; j < 8; j++)
                    up(a[j], a[j + 8], w[8 + j]);
            } else {
                constexpr int k = M / 4;
                for (int j = 0; j < k; j++) {
                    down(a[j], a[j + 2 * k], w[2 * k + j]);
                    down(a[j + k], a[j + 3 * k], w[3 * k + j]);
                    down(a[j], a[j + k], w[k + j]);
                    down(a[j + 2 * k], a[j + 3 * k], w[k + j]);
                }
                for (int j = 0; j < M; j += k)
                    cycle<k>(a + j, w);
                for (int j = 0; j < k; j++) {
                    up(a[j], a[j + k], w[k + j]);
                    up(a[j + 2 * k], a[j + 3 * k], w[k + j]);
                    up(a[j], a[j + 2 * k], w[2 * k + j]);
                    up(a[j + k], a[j + 3 * k], w[3 * k + j]);
                }
            }
        }
        // Each signed 16-bit digit absorbs the previous unsigned digit's high bit.
        inline V decode(const Limb *x, int j) {
            auto lo = _mm_loadu_si128((const __m128i *) (x + 2 * j));
            auto prev = _mm_alignr_epi8(lo, _mm_cvtsi64_si128(j ? x[2 * j - 1] : 0), 14);
            prev = _mm_insert_epi16(prev, j ? int(x[2 * j - 1] >> 48) : 0, 0);
            auto a = _mm256_add_epi32(_mm256_cvtepi16_epi32(lo), _mm256_cvtepu16_epi32(_mm_srli_epi16(prev, 15)));
            return _mm512_cvtepi32_pd(a);
        }
        inline int64_t pack(Limb *dst, V x, int64_t carry) {
            I u = _mm512_cvtpd_epi64(x);
            for (int j = 0; j < 2; j++) {
                int t = j * 4;
                Wide v = Wide(u[t]) + carry + (Wide(u[t + 1]) << 16) + (Wide(u[t + 2]) << 32) + (Wide(u[t + 3]) << 48);
                dst[j] = Limb(v);
                carry = int64_t(v >> 64);
            }
            return carry;
        }
        // A transform of length 8M holds the linear square of up to 4(M-1)+1 digits.
        struct alignas(64) Scratch {
            Z a[limit];
            Limb x[limit], y[limit], outX[2 * limit], outY[2 * limit];
            double worst = 0;
            template<int M>
            void run(int n) {

                const Z *w = roots().w;
                std::fill(x + n, x + M, 0);
                std::fill(y + n, y + M, 0);
                for (int j = 0; j < M / 2; j++) {
                    a[j] = {decode(x, j), decode(y, j)};
                    a[j + M / 2] = mul(a[j], w[M / 2 + j]);
                }
                cycle<M / 2>(a, w);
                cycle<M / 2>(a + M / 2, w);
                for (int j = 0; j < M / 2; j++)
                    up(a[j], a[j + M / 2], w[M / 2 + j]);
                int64_t cr = 0, ci = 0;
                V scale = _mm512_set1_pd(1. / (8 * M));
                V err = _mm512_setzero_pd();
                for (int j = 0; j < M; j++) {
                    V h = a[j].x * scale, l = a[j].y * scale;
                    {
                        err = _mm512_max_pd(err, _mm512_abs_pd(h - _mm512_roundscale_pd(h, 0)));
                        err = _mm512_max_pd(err, _mm512_abs_pd(l - _mm512_roundscale_pd(l, 0)));
                    }
                    cr = pack(outX + 2 * j, h, cr);
                    ci = pack(outY + 2 * j, l, ci);
                }
                worst = std::max(worst, _mm512_reduce_max_pd(err));
                if ((cr != 0 && cr != -1) || ci)
                    worst = 1;
            }
        };
        template<int B>
        struct Tri {
            Z w1[B], w2[B];
            Tri() {
                for (int r = 1; r <= 2; r++)
                    for (int i = 0; i < 8 * B; i++)
                        twiddle((r == 1 ? w1 : w2)[i / 8], i % 8, r * i, 12 * B);
            }
        };
        inline Z times(Z a, double x) { return {a.x * x, a.y * x}; }
        template<int B>
        void mixed(Scratch &s, int n) {
            static_assert(B <= 2048);
            constexpr double q = 0x1.bb67ae8584caap-1;
            static const Tri<B> tri;
            const auto &w = roots().w;

            std::fill(s.x + n, s.x + 4 * B, 0);
            std::fill(s.y + n, s.y + 4 * B, 0);
            auto a = s.a;
            for (int j = 0; j < B; j++) {
                Z v{decode(s.x, j), decode(s.y, j)};
                Z b{decode(s.x, j + B), decode(s.y, j + B)};
                Z h = sub(v, times(b, .5)), t = times(rot(b), q);
                a[j] = add(v, b);
                a[j + B] = mul(add(h, t), tri.w1[j]);
                a[j + 2 * B] = mul(sub(h, t), tri.w2[j]);
            }
            for (int j = 0; j < 3 * B; j += B)
                cycle<B>(a + j, w);
            for (int j = 0; j < B; j++) {
                Z x = inv(a[j + B], tri.w1[j]), y = inv(a[j + 2 * B], tri.w2[j]);
                Z sum = add(x, y), t = times(rot(sub(x, y)), q);
                Z h = sub(a[j], times(sum, .5));
                a[j] = add(a[j], sum);
                a[j + B] = sub(h, t);
                a[j + 2 * B] = add(h, t);
            }
            int64_t cr = 0, ci = 0;
            V scale = _mm512_set1_pd(1. / (24 * B)), err = _mm512_setzero_pd();
            for (int j = 0; j < 3 * B; j++) {
                V h = a[j].x * scale, l = a[j].y * scale;
                {
                    err = _mm512_max_pd(err, _mm512_abs_pd(h - _mm512_roundscale_pd(h, 0)));
                    err = _mm512_max_pd(err, _mm512_abs_pd(l - _mm512_roundscale_pd(l, 0)));
                }
                cr = pack(s.outX + 2 * j, h, cr);
                ci = pack(s.outY + 2 * j, l, ci);
            }
            s.worst = std::max(s.worst, _mm512_reduce_max_pd(err));
            if ((cr != 0 && cr != -1) || ci)
                s.worst = 1;
        }

        using U = unsigned __int128;

        // Fold magnitudes modulo 2^64-1 before discarding any words.
        Limb fold(U a) {
            U t = Limb(a) + (a >> 64);
            Limb v = Limb(t) + Limb(t >> 64);
            return v == GMP_NUMB_MAX ? 0 : v;
        }
        Limb checksum(const Limb *x, int n) {
            U sum = 0;
            for (int j = 0; j < n; ++j)
                sum += x[j];
            return fold(sum);
        }
        bool transform(Scratch &s, int n) {
            s.worst = 0;
            if (n < 128)
                s.run<128>(n);
            else if (n < 192)
                mixed<64>(s, n);
            else if (n < 256)
                s.run<256>(n);
            else if (n < 384)
                mixed<128>(s, n);
            else if (n < 512)
                s.run<512>(n);
            else if (n < 768)
                mixed<256>(s, n);
            else if (n < 1024)
                s.run<1024>(n);
            else if (n < 1536)
                mixed<512>(s, n);
            else if (n < 2048)
                s.run<2048>(n);
            else if (n < 3072)
                mixed<1024>(s, n);
            else if (n < 4096)
                s.run<4096>(n);
            else if (n < 6144)
                mixed<2048>(s, n);
            else
                s.run<8192>(n);
            if (!(s.worst < 0.125))
                return false;
            const bool neg = s.outX[2 * n + 1] >> 63;
            if (s.outX[2 * n] != (neg ? GMP_NUMB_MAX : 0) || s.outX[2 * n + 1] != s.outX[2 * n] || s.outY[2 * n] > 1 ||
                s.outY[2 * n + 1] || (s.outY[0] & 1))
                return false;
            if (neg)
                mpn_neg(s.outX, s.outX, 2 * n);
            const U x = checksum(s.x, n), y = checksum(s.y, n);
            const Limb real = fold(U(fold(x * x)) + GMP_NUMB_MAX - fold(y * y));
            const Limb m = checksum(s.outX, 2 * n);
            return real == (neg ? fold(GMP_NUMB_MAX - m) : m) &&
                   checksum(s.outY, 2 * n + 1) == fold(2 * U(fold(x * y)));
        }

        Scratch *workspace() {
            static thread_local std::unique_ptr<Scratch> storage;
            if (!storage)
                storage.reset(new (std::nothrow) Scratch);
            return storage.get();
        }

        int length(const Limb *p, int n) {
            while (n && !p[n - 1])
                --n;
            return n;
        }

        bool nearest() { return (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST; }

        // Add the untruncated grid value to the parameter at the destination precision.
        void deliver(mpf_ptr dst, mpf_srcptr parameter, Limb *p, int count, mp_exp_t exponent, bool negative) {
            int n = length(p, count);
            if (!n) {
                mpf_set(dst, parameter);
                return;
            }
            __mpf_struct view{};
            view._mp_d = p;
            view._mp_prec = n + 1;
            view._mp_size = negative ? -n : n;
            view._mp_exp = exponent + n;
            mpf_add(dst, parameter, &view);
        }
    } // namespace

    bool fixed(Limb *x, int nx, Limb *y, int ny, int cut, Square &result) {
        const int n = std::max(nx, ny);
        if (nx <= 0 || ny <= 0 || n < 128 || n >= limit || cut <= 0 || cut > 2 * n || !nearest())
            return false;
        Scratch *ptr = workspace();
        if (!ptr)
            return false;
        auto &s = *ptr;
        std::copy_n(x, nx, s.x);
        std::copy_n(y, ny, s.y);
        std::fill(s.x + nx, s.x + n, 0);
        std::fill(s.y + ny, s.y + n, 0);
        if (!transform(s, n))
            return false;
        const int a = length(s.outX + cut, 2 * n - cut);
        result.lowReal = s.outX[cut - 1];
        // Recover the guard for XY, then implement twice the truncated product.
        result.lowImag = (s.outY[cut - 1] >> 1) | (s.outY[cut] << 63);
        s.outY[cut] &= ~Limb(1);
        const int b = length(s.outY + cut, 2 * n + 1 - cut);
        result.real = s.outX[2 * n + 1] ? -a : a;
        result.twiceImag = b;
        std::copy_n(s.outX + cut, a, x);
        std::copy_n(s.outY + cut, b, y);
        return true;
    }

    bool launch(mpf_ptr x, mpf_ptr y, mpf_srcptr r, mpf_srcptr i) {
        const int nx = std::abs(x->_mp_size), ny = std::abs(y->_mp_size);
        if (!nx || !ny || std::max(nx, ny) < 80 || std::max(nx, ny) >= limit || !nearest())
            return false;
        const int64_t a = x->_mp_exp, b = y->_mp_exp;
        if (a < -10000000 || b < -10000000 || a > 10000000 || b > 10000000)
            return false;
        const auto lo = std::min(a - nx, b - ny);
        const int n = std::max(a, b) - lo;
        if (n >= limit)
            return false;
        Scratch *ptr = workspace();
        if (!ptr)
            return false;
        auto &s = *ptr;
        auto load = [&](Limb *dst, mpf_srcptr v, int len) {
            const int pad = v->_mp_exp - len - lo;
            std::fill_n(dst, pad, 0);
            std::copy_n(v->_mp_d, len, dst + pad);
            std::fill(dst + pad + len, dst + n, 0);
        };
        load(s.x, x, nx);
        load(s.y, y, ny);
        if (!transform(s, n))
            return false;
        const bool negative = (x->_mp_size < 0) != (y->_mp_size < 0);
        deliver(x, r, s.outX, 2 * n, 2 * lo, s.outX[2 * n + 1] != 0);
        deliver(y, i, s.outY, 2 * n + 1, 2 * lo, negative);
        return true;
    }
} // namespace merutilm::rff2::julia_fft
#else
namespace merutilm::rff2::julia_fft {
    bool fixed(mp_limb_t *, int, mp_limb_t *, int, int, Square &) { return false; }
    bool launch(mpf_ptr, mpf_ptr, mpf_srcptr, mpf_srcptr) { return false; }
} // namespace merutilm::rff2::julia_fft
#endif

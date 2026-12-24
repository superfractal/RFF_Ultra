//
// Modified by GPT-6 on 2026-12-23, 2026-12-24
//

// J-PRO, RFF_Ultra, GNU GPL v3. See NOTICE.
namespace merutilm::rff2 {
    namespace {
        namespace jpro {
            using F = fixed_point_decimal;
            using Z = fixed_point_complex;
            using L = mp_limb_t;
            static_assert(sizeof(L) == 8);

            bool hasFFT() {
#ifdef RFF_JULIA_FFT
                return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                       __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
                return false;
#endif
            }

            bool same(const F &a, const F &b) {
                return a.exp2div64 == b.exp2div64 && a.size == b.size &&
                       (!a.size || mpn_cmp(a.data, b.data, std::abs(a.size)) == 0);
            }
            bool same(const Z &a, const Z &b) { return same(a.real, b.real) && same(a.imag, b.imag); }
            void project(F &f, const mpf_class &x, int n) {
                mpf_class a(x, x.get_prec());
                a <<= mp_bitcnt_t(64) * n;
                mpz_class v(a);
                auto size = mpz_size(v.get_mpz_t());
                f.set_exp2div64(-n, false);
                f.try_realloc_inc(size + 1, false);
                if (size)
                    mpn_copyi(f.data, mpz_limbs_read(v.get_mpz_t()), size);
                f.size = sgn(v) * int64_t(size);
            }

            constexpr int limbs = 10, parts = limbs + 2;
            constexpr L carryGuard = 32;
            constexpr int minFftLimbs = 128;
            using Temps = array<F, Z::TEMPS_COUNT>;
            struct Edge {
                L x[parts], y[parts], lr, li;
                int n, ax, ay, rx, ry, bx, by;
                size_t src, dst;

                L lowX, lowY;
                bool valid;
                JuliaProjection output;
            };

            inline void storeValue(L *p, const F &v) {
                if (v.size)
                    std::memcpy(p, v.data, std::abs(v.size) * sizeof(L));
            }
            inline void high(L *p, const F &v, int n) {
                int low = n - limbs - 1, k = std::abs(v.size) - low;
                if (k < parts)
                    std::memset(p, 0, sizeof(L) * parts);
                if (k > 0)
                    std::memcpy(p, v.data + low, sizeof(L) * k);
            }
            inline bool protectedLow(const F &v) {
                return std::abs(v.size) >= limbs + 6 && v.data[limbs] > 1 && v.data[limbs] < GMP_NUMB_MAX - 1;
            }

            // Track signed differences only while every more significant magnitude word is identical.
            struct Diff {
                L mag[limbs];
                bool neg;
            };
            struct Wide {
                L v[parts];
            };
            inline void neg(Wide &v) { mpn_neg(v.v, v.v, parts); }
            inline bool difference(const F &z, const L *p, int m, Diff &d) {
                if (z.size != m || std::abs(m) < limbs ||
                    std::memcmp(z.data + limbs, p + limbs, sizeof(L) * (std::abs(m) - limbs)))
                    return false;
                bool less = mpn_cmp(z.data, p, limbs) < 0;
                d.neg = less != (m < 0);
                mpn_sub_n(d.mag, less ? p : z.data, less ? z.data : p, limbs);
                return true;
            }
            inline Wide product(const L *x, int m, const Diff &a) {
                L r[parts + limbs];
                mpn_mul(r, x, parts, a.mag, limbs);
                Wide u;
                std::memcpy(u.v, r + limbs, sizeof(L) * parts);
                if (a.neg != (m < 0))
                    neg(u);
                return u;
            }
            // Reject a truncation decision within 32 guard units of either carry boundary.
            inline bool adjust(Wide &q, L guard, int sign) {
                if (sign < 0)
                    neg(q);
                mpn_add_1(q.v, q.v, parts, guard);
                return q.v[0] >= carryGuard && q.v[0] < GMP_NUMB_MAX - carryGuard;
            }

            inline void carryPrecision(Z &z, int n, bool preserve) {
                if (z.real.exp2div64 != -n) {
                    z.real.set_exp2div64(-n, preserve);
                    z.imag.set_exp2div64(-n, preserve);
                }
            }

            // Lowering precision rounds magnitudes toward zero before the next square.
            inline bool transport(Diff &d, int change, L discarded, int sign) {
                if (change == 1) {
                    if (d.mag[limbs - 1])
                        return false;
                    for (int i = limbs - 1; i > 0; --i)
                        d.mag[i] = d.mag[i - 1];
                    d.mag[0] = 0;
                } else if (change == -1) {
                    const L bottom = d.mag[0];
                    const bool subtract = d.neg != (sign < 0);
                    const bool round = subtract ? discarded < bottom : discarded + bottom < discarded;
                    for (int i = 0; i < limbs - 1; ++i)
                        d.mag[i] = d.mag[i + 1];
                    d.mag[limbs - 1] = 0;
                    if (round && mpn_add_1(d.mag, d.mag, limbs, 1))
                        return false;
                } else if (change)
                    return false;
                return true;
            }
            inline bool residual(Wide &q, int sign, Diff &d, bool twice) {
                q.v[0] = 0;
                if (sign < 0)
                    neg(q);
                if (twice)
                    mpn_lshift(q.v, q.v, parts, 1);
                d.neg = (q.v[parts - 1] >> 63);
                if (d.neg)
                    neg(q);
                if (q.v[parts - 1] || q.v[limbs] >> 61)
                    return false;
                std::memcpy(d.mag, q.v + 1, sizeof(L) * limbs);
                return true;
            }
            inline void put(F &v, const L *p, int m, Diff d) {
                int n = std::abs(m);
                v.try_realloc_inc(n + 1, false);
                const L *low = d.mag;
                if (d.neg != (m < 0))
                    mpn_sub(v.data, p, n, low, limbs);
                else
                    mpn_add(v.data, p, n, low, limbs);
                v.size = m;
            }

            bool fftSquare(Z &z, Edge *row, bool fft) {
                if (!fft || z.real.exp2div64 != z.imag.exp2div64 || z.real.exp2div64 >= 0 ||
                    z.real.exp2div64 <= -2 * julia_fft::limit)
                    return false;
                const int n = -z.real.exp2div64;
                const auto m = max(abs(z.real.size), abs(z.imag.size));
                if (m < minFftLimbs || m >= julia_fft::limit || m > n + 1 || 2 * m < n || !z.real.size || !z.imag.size)
                    return false;
                z.real.try_realloc_inc(2 * m - n + 2);
                z.imag.try_realloc_inc(2 * m - n + 2);
                const int sign = (z.real.size < 0) != (z.imag.size < 0) ? -1 : 1;
                julia_fft::Square result;
                if (!julia_fft::fixed(z.real.data, abs(z.real.size), z.imag.data, abs(z.imag.size), n, result))
                    return false;
                z.real.size = result.real;
                z.imag.size = sign * result.twiceImag;
                if (row) {
                    row->lr = result.lowReal;
                    row->li = result.lowImag;
                    row->rx = result.real;
                    // Reconstruct the length before doubling the truncated imaginary product.
                    const int k = result.twiceImag;
                    row->ry = sign * (k - (k && z.imag.data[k - 1] == 1));
                }
                return true;
            }

            struct FixedOrbit {
                const Z &center;
                const bool fft;
                Z z, c;
                Temps tmp{};
                int old;

                FixedOrbit(const Z &center, bool fft, const C &seed, int n) : center(center), fft(fft), old(n) {
                    project(z.real, seed.x, n);
                    project(z.imag, seed.y, n);
                }

                bool prepare(Edge &f, int n, bool first) {
                    f.n = n;
                    f.lowX = old > n && z.real.size ? z.real.data[0] : 0;
                    f.lowY = old > n && z.imag.size ? z.imag.data[0] : 0;
                    if (first || old != n) {
                        carryPrecision(z, n, true);
                        c = center;
                        carryPrecision(c, n, true);
                        for (auto &t : tmp)
                            t.set_exp2div64(-n, false);
                        old = n;
                    }
                    const int len = n + 1;
                    const int a = f.ax = z.real.size, b = f.ay = z.imag.size;
                    constexpr L componentLimit = 8;
                    return n >= 2 * limbs + 2 && abs(a) <= len && abs(b) <= len &&
                           (abs(a) < len || z.real.data[n] < componentLimit) &&
                           (abs(b) < len || z.imag.data[n] < componentLimit);
                }

                bool advance(Edge &f) {
                    const int n = f.n, len = n + 1;
                    high(f.x, z.real, n);
                    high(f.y, z.imag, n);
                    const bool transformed = fftSquare(z, &f, fft);
                    if (!transformed) {
                        Z::sqr(z, z, tmp, nullptr);
                        f.rx = z.real.size;
                        f.ry = tmp[2].size;
                    }
                    bool ok = abs(f.ax) > limbs && abs(f.ay) > limbs && abs(f.rx) > limbs + 1 && abs(f.ry) > limbs + 1;
                    // mul writes the untruncated magnitude into the reserved words below the grid.
                    if (ok && !transformed) {
                        f.lr = z.real.data[-1];
                        f.li = tmp[2].data[-1];
                    }
                    Z::add(z, z, c);
                    f.bx = z.real.size;
                    f.by = z.imag.size;
                    if (!ok || !protectedLow(z.real) || !protectedLow(z.imag) || abs(f.bx) > len || abs(f.by) > len)
                        return false;
                    z.real.export_with_lo<dex>(f.output.high.re, f.output.low.re);
                    z.imag.export_with_lo<dex>(f.output.high.im, f.output.low.im);
                    return true;
                }
            };

            struct Replay {
                Diff dx{}, dy{};
                int first = 0, held = 0;

                bool apply(int i, Z &z, int n, const Edge &f, const vector<L> &digits, const vector<int> &width,
                           JuliaProjection &out) {
                    if (!f.valid || n != f.n)
                        return false;
                    Diff a = dx, b = dy;
                    if (!held) {
                        if (!f.src)
                            return false;
                        auto p = digits.data() + f.src;
                        if (!difference(z.real, p, f.ax, a) || !difference(z.imag, p + n + 1, f.ay, b))
                            return false;
                        first = i;
                    } else {
                        if (f.src || i != first + held)
                            return false;
                        int shift = n - width[i - 1];
                        if (!transport(a, shift, f.lowX, f.ax) || !transport(b, shift, f.lowY, f.ay))
                            return false;
                    }
                    Wide r = product(f.x, f.ax, a), s = product(f.x, f.ax, b);
                    Wide h = product(f.y, f.ay, b), k = product(f.y, f.ay, a);
                    mpn_sub_n(r.v, r.v, h.v, parts);
                    mpn_lshift(r.v, r.v, parts, 1);
                    mpn_add_n(s.v, s.v, k.v, parts);
                    if (!adjust(r, f.lr, f.rx) || !adjust(s, f.li, f.ry) || !residual(r, f.rx, dx, false) ||
                        !residual(s, f.ry, dy, true))
                        return false;
                    ++held;
                    if (f.dst) {
                        carryPrecision(z, n, false);
                        auto p = digits.data() + f.dst;
                        put(z.real, p, f.bx, dx);
                        put(z.imag, p + n + 1, f.by, dy);
                        held = 0;
                    }
                    out = f.output;
                    return true;
                }

                void settle(Z &z, const Z &center, const vector<int> &width, bool fft) {
                    if (!held)
                        return;
                    Temps tmp{};
                    Z c;
                    for (int i = first; i < first + held; ++i) {
                        int n = width[i];
                        carryPrecision(z, n, true);
                        if (i == first || n != width[i - 1]) {
                            c = center;
                            carryPrecision(c, n, true);
                            for (auto &t : tmp)
                                t.set_exp2div64(-n, false);
                        }
                        if (!fftSquare(z, nullptr, fft))
                            Z::sqr(z, z, tmp, nullptr);
                        Z::add(z, z, c);
                    }
                    held = 0;
                }
            };
        }
    }
}

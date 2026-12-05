// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-28, 2026-12-02, 2026-12-04

#include <dd.glsl>
#include <math_constants.glsl>
#include <utils_dex.glsl>
#include <utils_srpc.glsl>

#ifndef UTILS_PERTURBATION_FP64_INCLUDE
#define UTILS_PERTURBATION_FP64_INCLUDE

#define BAILOUT_THRESHOLD_ITERATION_SMOOTHING_METHOD 64.0lf
const double LN2_DOUBLE = 0.6931471805599453094172321214581766lf;

// Matches MB2RenderSetup::offsetConversion using the host-computed exp10(logZoom) divisor.
DexComplex offset_conversion_dex(uvec2 pixel, uvec2 extent) {
    dvec2 buf_off = dvec2(pixel) - dvec2(extent) / 2.0;
    return dex_complex_div(dex_complex_div(dex_complex(buf_off), render_meta.divisor),
                           dex(render_meta.clarity_multiplier));
}

uint compress_fp64(UInt128 ref_iteration) {
    return srpc_compress(srpc_meta.ref_comp_offset, srpc_meta.ref_comp_count, ref_iteration);
}

// Full-range binary64 natural logarithm via frexp range reduction to [1/sqrt(2), sqrt(2)] and artanh series (GLSL 450 lacks log(double)).
double ln_double(double x) {
    int e = 0;
    double m = frexp(x, e);
    if (m < 0.7071067811865475244lf) {
        m *= 2.0lf;
        e -= 1;
    }
    double t = (m - 1.0lf) / (m + 1.0lf);
    double u = t * t;
    double p = t;
    double s = t;
    p *= u; s += p / 3.0lf;
    p *= u; s += p / 5.0lf;
    p *= u; s += p / 7.0lf;
    p *= u; s += p / 9.0lf;
    p *= u; s += p / 11.0lf;
    p *= u; s += p / 13.0lf;
    p *= u; s += p / 15.0lf;
    p *= u; s += p / 17.0lf;
    p *= u; s += p / 19.0lf;
    p *= u; s += p / 21.0lf;
    return 2.0lf * s + double(e) * LN2_DOUBLE;
}

// Smooth fractional iteration offset for bailout >= threshold using precomputed ln(|z|) to avoid |z|^2 overflow.
double get_exterior_smooth_offset_from_log_norm_double(double ln_curr_distance) {
    if (render_meta.smooth_iteration == 0u || !(ln_curr_distance > LN2_DOUBLE) || isinf(ln_curr_distance)) {
        return 0.0lf;
    }
    return 1.0lf - ln_double(ln_curr_distance / LN2_DOUBLE) / LN2_DOUBLE;
}

double get_exterior_double_value_iteration_ratio_double(double prev_distance, double curr_distance) {
    if (render_meta.smooth_iteration == 0u) {
        return 0.0lf;
    }
    double bailout = render_meta.bailout;
    if (bailout >= BAILOUT_THRESHOLD_ITERATION_SMOOTHING_METHOD) {
        return get_exterior_smooth_offset_from_log_norm_double(ln_double(curr_distance));
    }
    if (prev_distance == curr_distance) {
        return 0.0lf;
    }
    double ratio = clamp((bailout - prev_distance) / (curr_distance - prev_distance), 0.0lf, 1.0lf);
    return ln_double(bailout * ratio + 1.0lf) / ln_double(bailout + 1.0lf);
}

// 106-bit extended-exponent EFT double-word helpers mirroring dd_dex.hpp for AT cw/dz conversion.
struct DdDex {
    int64_t exponent;
    double hi;
    double lo;
};

struct DdDexComplex {
    DdDex re;
    DdDex im;
};

// Sentinel ref_iteration value indicating a pixel suspended in Stage-2 (106-bit DD) AT.
UInt128 u128_at_dd_sentinel() {
    return UInt128(0xFFFFFFFFFFFFFFFEul, 0xFFFFFFFFFFFFFFFFul);
}

// Promote FP64 AT to 106-bit EFT double-double when |dw/dcw|_inf / max(1, |w|_inf) exceeds 2^24.
const float AT_DRIFT_THRESH_FP32 = 16777216.0;
// Stop updating FP32 derivative once |w| >= 2^32 (at most 2 squarings left before 2^128 exit).
const double AT_FP32_DERIV_MAX_W2 = 1.8446744073709552e19lf;

void dd_dex_normalize(inout DdDex a) {
    if (a.hi == 0.0lf) {
        if (a.lo == 0.0lf) {
            a.exponent = 0L;
            return;
        }
        a.hi = a.lo;
        a.lo = 0.0lf;
    }
    dvec2 s = dd_two_sum(a.hi, a.lo);
    a.hi = s.x;
    a.lo = s.y;
    if (a.hi == 0.0lf) {
        a.exponent = 0L;
        a.lo = 0.0lf;
        return;
    }
    int e = 0;
    double m = frexp(a.hi, e);
    a.hi = m * 2.0lf;
    e -= 1;
    a.exponent += int64_t(e);
    a.lo = (e > 1074) ? 0.0lf : ldexp(a.lo, -e);
}

DdDex dd_dex_from_dex(Dex d) {
    DdDex r = DdDex(d.exponent, d.mantissa, 0.0lf);
    dd_dex_normalize(r);
    return r;
}

DdDex dd_dex_from_dex_lo(Dex d, double lo_val) {
    DdDex r = DdDex(d.exponent, d.mantissa, lo_val);
    dd_dex_normalize(r);
    return r;
}

DdDex dd_dex_from_dd(dvec2 v) {
    DdDex r = DdDex(0L, v.x, v.y);
    dd_dex_normalize(r);
    return r;
}

DdDex dd_dex_neg(DdDex a) {
    return DdDex(a.exponent, -a.hi, -a.lo);
}

dvec2 dd_dex_to_dd(DdDex a) {
    if (a.hi == 0.0lf || a.exponent < -1020L) {
        return dvec2(0.0lf);
    }
    int e = int(a.exponent);
    return dvec2(ldexp(a.hi, e), ldexp(a.lo, e));
}

Dex dd_dex_to_dex(DdDex a) {
    if (a.hi == 0.0lf) {
        return Dex(0L, 0.0lf);
    }
    Dex d = Dex(a.exponent, a.hi);
    dex_normalize(d);
    return d;
}

DdDex dd_dex_add(DdDex a, DdDex b) {
    if (a.hi == 0.0lf) return b;
    if (b.hi == 0.0lf) return a;
    DdDex big = a;
    DdDex sml = b;
    if (a.exponent < b.exponent) {
        big = b;
        sml = a;
    }
    int64_t diff = big.exponent - sml.exponent;
    if (diff > 112L) {
        return big;
    }
    int sh = -int(diff);
    double s_hi = ldexp(sml.hi, sh);
    double s_lo = ldexp(sml.lo, sh);
    dvec2 s = dd_two_sum(big.hi, s_hi);
    dvec2 t = dd_two_sum(big.lo, s_lo);
    precise double st = s.y + t.x;
    dvec2 c = dd_two_sum(s.x, st);
    precise double ct = c.y + t.y;
    dvec2 r = dd_two_sum(c.x, ct);
    DdDex out_val = DdDex(big.exponent, r.x, r.y);
    dd_dex_normalize(out_val);
    return out_val;
}

DdDex dd_dex_mul(DdDex a, DdDex b) {
    if (a.hi == 0.0lf || b.hi == 0.0lf) {
        return DdDex(0L, 0.0lf, 0.0lf);
    }
    dvec2 p = dd_two_prod(a.hi, b.hi);
    precise double c1 = a.hi * b.lo;
    precise double c2 = a.lo * b.hi;
    precise double cross = c1 + c2;
    precise double pe = p.y + cross;
    dvec2 r = dd_two_sum(p.x, pe);
    DdDex out_val = DdDex(a.exponent + b.exponent, r.x, r.y);
    dd_dex_normalize(out_val);
    return out_val;
}

DdDexComplex dd_dex_complex_from_dex(DexComplex z) {
    return DdDexComplex(dd_dex_from_dex(z.re), dd_dex_from_dex(z.im));
}

DdDexComplex dd_dex_complex_from_dex_lo(DexComplex z, DoubleComplex lo_val) {
    return DdDexComplex(dd_dex_from_dex_lo(z.re, lo_val.re), dd_dex_from_dex_lo(z.im, lo_val.im));
}

DdDexComplex dd_dex_complex_add(DdDexComplex a, DdDexComplex b) {
    return DdDexComplex(dd_dex_add(a.re, b.re), dd_dex_add(a.im, b.im));
}

DdDexComplex dd_dex_complex_mul(DdDexComplex a, DdDexComplex b) {
    DdDex re = dd_dex_add(dd_dex_mul(a.re, b.re), dd_dex_neg(dd_dex_mul(a.im, b.im)));
    DdDex im = dd_dex_add(dd_dex_mul(a.re, b.im), dd_dex_mul(a.im, b.re));
    return DdDexComplex(re, im);
}

// NaN-safe FP32 check for |dw/dcw|_inf > 2^24 * max(1, |w|_inf) (avoids GLSL max(NaN, x) ambiguity).
bool at_drift_exceeded(dvec2 w, vec2 d) {
    float limit = AT_DRIFT_THRESH_FP32 * max(1.0, max(abs(float(w.x)), abs(float(w.y))));
    return !(abs(d.x) <= limit && abs(d.y) <= limit);
}

// Single FP64 AT step with FP32 parameter derivative D_{k+1} = 2*w_k*D_k + 1 (zero FP64 derivative ALU overhead).
void at_step_fp64_deriv(inout dvec2 w, inout vec2 d, dvec2 cw) {
    double wx = w.x;
    double wy = w.y;
    float tx = float(wx) * 2.0;
    float ty = float(wy) * 2.0;
    d = vec2(fma(tx, d.x, fma(-ty, d.y, 1.0)), fma(tx, d.y, ty * d.x));
    w = dvec2(wx * wx - wy * wy + cw.x, 2.0lf * wx * wy + cw.y);
}

// Interleaved 2-way ILP FP64 AT step with FP32 derivative monitoring for two independent pixels.
#define AT_STEP_DUAL_FP64_DERIV(W0, D0, CW0, W1, D1, CW1) \
    do { \
        double _wx0 = (W0).x, _wy0 = (W0).y; \
        double _wx1 = (W1).x, _wy1 = (W1).y; \
        float _tx0 = float(_wx0) * 2.0, _ty0 = float(_wy0) * 2.0; \
        float _tx1 = float(_wx1) * 2.0, _ty1 = float(_wy1) * 2.0; \
        (D0) = vec2(fma(_tx0, (D0).x, fma(-_ty0, (D0).y, 1.0)), fma(_tx0, (D0).y, _ty0 * (D0).x)); \
        (D1) = vec2(fma(_tx1, (D1).x, fma(-_ty1, (D1).y, 1.0)), fma(_tx1, (D1).y, _ty1 * (D1).x)); \
        (W0) = dvec2(_wx0 * _wx0 - _wy0 * _wy0 + (CW0).x, 2.0lf * _wx0 * _wy0 + (CW0).y); \
        (W1) = dvec2(_wx1 * _wx1 - _wy1 * _wy1 + (CW1).x, 2.0lf * _wx1 * _wy1 + (CW1).y); \
    } while (false)

// Single-pixel FP64 AT loop with 8-step unrolled escape/drift checks and exact 1-step tail.
void at_run_single_fp64(inout dvec2 w, inout vec2 d, dvec2 cw, uint at_limit, double sqr_esc, double unroll_esc,
                        double safe_cw_unroll, bool skip_unroll, inout uint at_steps, out bool at_exited,
                        out bool at_promote_dd) {
    at_exited = false;
    at_promote_dd = false;
    if (!skip_unroll && abs(cw.x) + abs(cw.y) < safe_cw_unroll) {
        while (at_steps + 8u <= at_limit) {
            dvec2 w_save = w;
            vec2 d_save = d;
            at_step_fp64_deriv(w, d, cw);
            at_step_fp64_deriv(w, d, cw);
            at_step_fp64_deriv(w, d, cw);
            at_step_fp64_deriv(w, d, cw);
            at_step_fp64_deriv(w, d, cw);
            at_step_fp64_deriv(w, d, cw);
            at_step_fp64_deriv(w, d, cw);
            at_step_fp64_deriv(w, d, cw);
            double wn2 = norm2_double(w);
            if (!(wn2 <= unroll_esc)) {
                w = w_save;
                d = d_save;
                break;
            }
            if (at_drift_exceeded(w, d)) {
                at_promote_dd = true;
                return;
            }
            at_steps += 8u;
        }
    }
    while (at_steps < at_limit) {
        double nr = w.x * w.x - w.y * w.y + cw.x;
        double ni = 2.0lf * w.x * w.y + cw.y;
        double wn2 = nr * nr + ni * ni;
        if (!(wn2 <= sqr_esc)) {
            at_exited = true;
            return;
        }
        if (wn2 < AT_FP32_DERIV_MAX_W2) {
            float tx = float(w.x) * 2.0;
            float ty = float(w.y) * 2.0;
            vec2 dn = vec2(fma(tx, d.x, fma(-ty, d.y, 1.0)), fma(tx, d.y, ty * d.x));
            if (at_drift_exceeded(dvec2(nr, ni), dn)) {
                at_promote_dd = true;
                return;
            }
            d = dn;
        }
        w = dvec2(nr, ni);
        ++at_steps;
    }
}

// Dual-pixel 2-way ILP FP64 AT core; hands off escaped, drifted, or remaining pixels to tail/DD stage.
void at_run_dual_core_fp64(inout dvec2 w0, inout vec2 d0, dvec2 cw0, uint limit0, out uint steps0, out bool hit_esc0,
                           out bool promote_dd0,
                           inout dvec2 w1, inout vec2 d1, dvec2 cw1, uint limit1, out uint steps1, out bool hit_esc1,
                           out bool promote_dd1,
                           double unroll_esc, double safe_cw_unroll) {
    steps0 = 0u;
    steps1 = 0u;
    hit_esc0 = false;
    hit_esc1 = false;
    promote_dd0 = false;
    promote_dd1 = false;
    if (abs(cw0.x) + abs(cw0.y) < safe_cw_unroll && abs(cw1.x) + abs(cw1.y) < safe_cw_unroll) {
        uint dual_limit = min(limit0, limit1);
        uint dual_steps = 0u;
        while (dual_steps + 8u <= dual_limit) {
            dvec2 w0_save = w0;
            vec2 d0_save = d0;
            dvec2 w1_save = w1;
            vec2 d1_save = d1;
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            AT_STEP_DUAL_FP64_DERIV(w0, d0, cw0, w1, d1, cw1);
            double wn2_0 = norm2_double(w0);
            double wn2_1 = norm2_double(w1);
            bool esc0 = !(wn2_0 <= unroll_esc);
            bool esc1 = !(wn2_1 <= unroll_esc);
            bool drf0 = !esc0 && at_drift_exceeded(w0, d0);
            bool drf1 = !esc1 && at_drift_exceeded(w1, d1);
            if (esc0 || esc1 || drf0 || drf1) {
                if (esc0) {
                    w0 = w0_save;
                    d0 = d0_save;
                    steps0 = dual_steps;
                    hit_esc0 = true;
                } else if (drf0) {
                    steps0 = dual_steps;
                    promote_dd0 = true;
                } else {
                    steps0 = dual_steps + 8u;
                }
                if (esc1) {
                    w1 = w1_save;
                    d1 = d1_save;
                    steps1 = dual_steps;
                    hit_esc1 = true;
                } else if (drf1) {
                    steps1 = dual_steps;
                    promote_dd1 = true;
                } else {
                    steps1 = dual_steps + 8u;
                }
                return;
            }
            dual_steps += 8u;
        }
        steps0 = dual_steps;
        steps1 = dual_steps;
    }
}

// Single 106-bit EFT double-double AT step w = w^2 + cw sharing Dekker splits (each EFT sub-op in its own precise var).
void at_step_dd(inout dvec2 wr, inout dvec2 wi, dvec2 cwr, dvec2 cwi) {
    dvec2 sr = dd_split(wr.x);
    dvec2 si = dd_split(wi.x);
    precise double prr = wr.x * wr.x;
    precise double rr1 = sr.x * sr.x;
    precise double rr2 = rr1 - prr;
    precise double tr2 = 2.0lf * sr.x;
    precise double rr3 = tr2 * sr.y;
    precise double rr4 = rr2 + rr3;
    precise double rr5 = sr.y * sr.y;
    precise double rr6 = rr4 + rr5;
    precise double trw = 2.0lf * wr.x;
    precise double rr7 = trw * wr.y;
    precise double err = rr6 + rr7;
    dvec2 w2r = dd_quick_two_sum(prr, err);
    precise double pii = wi.x * wi.x;
    precise double ii1 = si.x * si.x;
    precise double ii2 = ii1 - pii;
    precise double ti2 = 2.0lf * si.x;
    precise double ii3 = ti2 * si.y;
    precise double ii4 = ii2 + ii3;
    precise double ii5 = si.y * si.y;
    precise double ii6 = ii4 + ii5;
    precise double tiw = 2.0lf * wi.x;
    precise double ii7 = tiw * wi.y;
    precise double eii = ii6 + ii7;
    dvec2 w2i = dd_quick_two_sum(pii, eii);
    precise double pri = wr.x * wi.x;
    precise double ri1 = sr.x * si.x;
    precise double ri2 = ri1 - pri;
    precise double ri3 = sr.x * si.y;
    precise double ri4 = ri2 + ri3;
    precise double ri5 = sr.y * si.x;
    precise double ri6 = ri4 + ri5;
    precise double ri7 = sr.y * si.y;
    precise double ri8 = ri6 + ri7;
    precise double ri9a = wr.x * wi.y;
    precise double ri9b = wr.y * wi.x;
    precise double ri9 = ri9a + ri9b;
    precise double eri = ri8 + ri9;
    dvec2 xy = dd_quick_two_sum(pri, eri);
    precise double xy2x = 2.0lf * xy.x;
    precise double xy2y = 2.0lf * xy.y;
    wr = dd_add_fast(dd_sub_fast(w2r, w2i), cwr);
    wi = dd_add_fast(dvec2(xy2x, xy2y), cwi);
}

// Stage-2 106-bit EFT double-double AT loop for chaotic-boundary orbits with 8-step rewind and exact tail.
void at_run_single_dd(inout dvec2 wr, inout dvec2 wi, dvec2 cwr, dvec2 cwi, uint at_limit, double sqr_esc,
                      double safe_cw_bound, inout uint at_steps, out bool at_exited) {
    at_exited = false;
    if (abs(cwr.x) + abs(cwi.x) < safe_cw_bound) {
        while (at_steps + 8u <= at_limit) {
            dvec2 wr_save = wr;
            dvec2 wi_save = wi;
            for (uint _u = 0u; _u < 8u; ++_u) {
                at_step_dd(wr, wi, cwr, cwi);
            }
            if (!(wr.x * wr.x + wi.x * wi.x <= sqr_esc)) {
                wr = wr_save;
                wi = wi_save;
                break;
            }
            at_steps += 8u;
        }
    }
    while (at_steps < at_limit) {
        dvec2 nr = wr;
        dvec2 ni = wi;
        at_step_dd(nr, ni, cwr, cwi);
        if (!(nr.x * nr.x + ni.x * ni.x <= sqr_esc)) {
            at_exited = true;
            return;
        }
        wr = nr;
        wi = ni;
        ++at_steps;
    }
}

#endif

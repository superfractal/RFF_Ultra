// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-28

#include <math_constants.glsl>
#include <utils_dex.glsl>
#include <utils_srpc.glsl>

#ifndef UTILS_PERTURBATION_FP64_INCLUDE
#define UTILS_PERTURBATION_FP64_INCLUDE

// Matches MB2RenderSetup::offsetConversion using the host-computed exp10(logZoom) divisor.
DexComplex offset_conversion_dex(uvec2 pixel, uvec2 extent) {
    dvec2 buf_off = dvec2(pixel) - dvec2(extent) / 2.0;
    return dex_complex_div(dex_complex_div(dex_complex(buf_off), render_meta.divisor),
                           dex(render_meta.clarity_multiplier));
}

uint compress_fp64(UInt128 ref_iteration) {
    return srpc_compress(srpc_meta.ref_comp_offset, srpc_meta.ref_comp_count, ref_iteration);
}

// Textbook artanh series for ln(x) on [1, 2] to full IEEE 754 binary64 precision (GLSL 450 lacks log(double)).
double ln_1_to_2_double(double x) {
    double t = (x - 1.0) / (x + 1.0);
    double u = t * t;
    double p = t;
    double s = t;
    p *= u; s += p / 3.0;
    p *= u; s += p / 5.0;
    p *= u; s += p / 7.0;
    p *= u; s += p / 9.0;
    p *= u; s += p / 11.0;
    p *= u; s += p / 13.0;
    p *= u; s += p / 15.0;
    p *= u; s += p / 17.0;
    p *= u; s += p / 19.0;
    p *= u; s += p / 21.0;
    p *= u; s += p / 23.0;
    p *= u; s += p / 25.0;
    p *= u; s += p / 27.0;
    p *= u; s += p / 29.0;
    return 2.0 * s;
}

double apply_decimalize_double(double ratio) {
    switch (render_meta.decimalize_iteration_method) {
        case DIM_NONE: {
            ratio = 0.0;
            break;
        }
        case DIM_LINEAR: {
            break;
        }
        case DIM_SQUARE_ROOT: {
            ratio = sqrt(ratio);
            break;
        }
        case DIM_LOG: {
            ratio = ln_1_to_2_double(clamp(ratio, 0.0, 1.0) + 1.0) / double(LN2);
            break;
        }
        case DIM_LOGLOG: {
            double r1 = ln_1_to_2_double(clamp(ratio, 0.0, 1.0) + 1.0) / double(LN2);
            ratio = ln_1_to_2_double(clamp(r1, 0.0, 1.0) + 1.0) / double(LN2);
            break;
        }
        default: break;
    }
    return ratio;
}

double get_exterior_double_value_iteration_ratio_double(double prev_distance, double curr_distance) {
    if (prev_distance == curr_distance) {
        return 0.0;
    }
    double ratio = clamp((render_meta.bailout - prev_distance) / (curr_distance - prev_distance), 0.0, 1.0);
    return apply_decimalize_double(ratio);
}

// Single FP64 AT step matching w = w^2 + cw.
dvec2 at_step_fp64(dvec2 w, dvec2 cw) {
    return dvec2(w.x * w.x - w.y * w.y + cw.x, 2.0 * w.x * w.y + cw.y);
}

// Interleaved 2-way ILP FP64 AT step for two independent pixels.
#define AT_STEP_DUAL_FP64(W0, CW0, W1, CW1) \
    do { \
        double _x0 = (W0).x * (W0).x; \
        double _y0 = (W0).y * (W0).y; \
        double _t0 = 2.0 * (W0).x; \
        double _x1 = (W1).x * (W1).x; \
        double _y1 = (W1).y * (W1).y; \
        double _t1 = 2.0 * (W1).x; \
        (W0) = dvec2(_x0 - _y0 + (CW0).x, _t0 * (W0).y + (CW0).y); \
        (W1) = dvec2(_x1 - _y1 + (CW1).x, _t1 * (W1).y + (CW1).y); \
    } while (false)

// Single-pixel FP64 AT loop with 8-step unrolled escape checks and exact 1-step tail/rewind.
void at_run_single_fp64(inout dvec2 w, dvec2 cw, uint at_limit, double sqr_esc, double safe_cw_bound,
                        bool skip_unroll, inout uint at_steps, out bool at_exited) {
    at_exited = false;
    if (!skip_unroll && abs(cw.x) + abs(cw.y) < safe_cw_bound) {
        while (at_steps + 8u <= at_limit) {
            dvec2 w_save = w;
            w = at_step_fp64(w, cw);
            w = at_step_fp64(w, cw);
            w = at_step_fp64(w, cw);
            w = at_step_fp64(w, cw);
            w = at_step_fp64(w, cw);
            w = at_step_fp64(w, cw);
            w = at_step_fp64(w, cw);
            w = at_step_fp64(w, cw);
            if (!(norm2_double(w) <= sqr_esc)) {
                w = w_save;
                break;
            }
            at_steps += 8u;
        }
    }
    while (at_steps < at_limit) {
        dvec2 wn = at_step_fp64(w, cw);
        if (!(norm2_double(wn) <= sqr_esc)) {
            at_exited = true;
            return;
        }
        w = wn;
        ++at_steps;
    }
}

// Dual-pixel 2-way ILP FP64 AT core; hands off any escaped or remaining pixel to the single-pixel tail.
void at_run_dual_core_fp64(inout dvec2 w0, dvec2 cw0, uint limit0, out uint steps0, out bool hit_esc0,
                           inout dvec2 w1, dvec2 cw1, uint limit1, out uint steps1, out bool hit_esc1,
                           double sqr_esc, double safe_cw_bound) {
    steps0 = 0u;
    steps1 = 0u;
    hit_esc0 = false;
    hit_esc1 = false;
    if (abs(cw0.x) + abs(cw0.y) < safe_cw_bound && abs(cw1.x) + abs(cw1.y) < safe_cw_bound) {
        uint dual_limit = min(limit0, limit1);
        uint dual_steps = 0u;
        while (dual_steps + 8u <= dual_limit) {
            dvec2 w0_save = w0;
            dvec2 w1_save = w1;
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP64(w0, cw0, w1, cw1);
            bool esc0 = !(norm2_double(w0) <= sqr_esc);
            bool esc1 = !(norm2_double(w1) <= sqr_esc);
            if (esc0 || esc1) {
                if (esc0) {
                    w0 = w0_save;
                    steps0 = dual_steps;
                    hit_esc0 = true;
                } else {
                    steps0 = dual_steps + 8u;
                }
                if (esc1) {
                    w1 = w1_save;
                    steps1 = dual_steps;
                    hit_esc1 = true;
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

#endif

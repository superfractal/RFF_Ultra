// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-28, 2026-12-04

#include <utils_complex.glsl>
#include <utils_srpc.glsl>

#ifndef UTILS_PERTURBATION_INCLUDE
#define UTILS_PERTURBATION_INCLUDE

#define BAILOUT_THRESHOLD_ITERATION_SMOOTHING_METHOD 64.0


FexComplex offset_conversion(uvec2 pixel, uvec2 extent) {
    // Use host-computed exp10(logZoom) divisor to match FP64 and prevent float log_zoom quantization.
    return fex_complex_div(fex_complex((vec2(pixel) - vec2(extent) / 2) / render_meta.clarity_multiplier), render_meta.divisor);
}


uint compress(UInt128 ref_iteration) {
    return srpc_compress(srpc_meta.ref_comp_offset, srpc_meta.ref_comp_count, ref_iteration);
}


// Smooth fractional iteration offset for bailout >= threshold using precomputed ln(|z|) to avoid |z|^2 overflow.
float get_exterior_smooth_offset_from_log_norm(float ln_curr_distance) {
    if (render_meta.smooth_iteration == 0u || !(ln_curr_distance > LN2) || isinf(ln_curr_distance)) {
        return 0.0;
    }
    return 1.0 - log(ln_curr_distance / LN2) / LN2;
}

float get_exterior_double_value_iteration_ratio(float prev_distance, float curr_distance) {
    // prevIterDistance = p
    // currIterDistance = c
    // bailout = b
    //
    // a = b - p (p < b)
    // b = c - b (c > b)
    // 0 dec 1 decimal value
    // a : b ratio
    // ratio = a / (a + b) = (b - p) / (c - p)

    if (render_meta.smooth_iteration == 0u) {
        return 0.0;
    }
    float bailout = render_meta.bailout;
    if (bailout >= BAILOUT_THRESHOLD_ITERATION_SMOOTHING_METHOD) {
        return get_exterior_smooth_offset_from_log_norm(log(curr_distance));
    }
    if (prev_distance == curr_distance) {
        return 0.0;
    }
    float ratio = clamp((bailout - prev_distance) / (curr_distance - prev_distance), 0.0, 1.0);
    return log(bailout * ratio + 1.0) / log(bailout + 1.0);
}

// Single FP32 AT step matching w = w^2 + cw.
vec2 at_step_fp32(vec2 w, vec2 cw) {
    return vec2(w.x * w.x - w.y * w.y + cw.x, 2.0 * w.x * w.y + cw.y);
}

// Interleaved 2-way ILP FP32 AT step for two independent pixels.
#define AT_STEP_DUAL_FP32(W0, CW0, W1, CW1) \
    do { \
        float _x0 = (W0).x * (W0).x; \
        float _y0 = (W0).y * (W0).y; \
        float _t0 = 2.0 * (W0).x; \
        float _x1 = (W1).x * (W1).x; \
        float _y1 = (W1).y * (W1).y; \
        float _t1 = 2.0 * (W1).x; \
        (W0) = vec2(_x0 - _y0 + (CW0).x, _t0 * (W0).y + (CW0).y); \
        (W1) = vec2(_x1 - _y1 + (CW1).x, _t1 * (W1).y + (CW1).y); \
    } while (false)

// Single-pixel FP32 AT loop with 8-step unrolled escape checks and exact 1-step tail/rewind.
void at_run_single_fp32(inout vec2 w, vec2 cw, uint at_limit, float sqr_esc, float safe_cw_bound,
                        bool skip_unroll, inout uint at_steps, out bool at_exited) {
    at_exited = false;
    if (!skip_unroll && abs(cw.x) + abs(cw.y) < safe_cw_bound) {
        while (at_steps + 8u <= at_limit) {
            vec2 w_save = w;
            w = at_step_fp32(w, cw);
            w = at_step_fp32(w, cw);
            w = at_step_fp32(w, cw);
            w = at_step_fp32(w, cw);
            w = at_step_fp32(w, cw);
            w = at_step_fp32(w, cw);
            w = at_step_fp32(w, cw);
            w = at_step_fp32(w, cw);
            if (!(norm2(w) <= sqr_esc)) {
                w = w_save;
                break;
            }
            at_steps += 8u;
        }
    }
    while (at_steps < at_limit) {
        vec2 wn = at_step_fp32(w, cw);
        if (!(norm2(wn) <= sqr_esc)) {
            at_exited = true;
            return;
        }
        w = wn;
        ++at_steps;
    }
}

// Dual-pixel 2-way ILP FP32 AT core; hands off any escaped or remaining pixel to the single-pixel tail.
void at_run_dual_core_fp32(inout vec2 w0, vec2 cw0, uint limit0, out uint steps0, out bool hit_esc0,
                           inout vec2 w1, vec2 cw1, uint limit1, out uint steps1, out bool hit_esc1,
                           float sqr_esc, float safe_cw_bound) {
    steps0 = 0u;
    steps1 = 0u;
    hit_esc0 = false;
    hit_esc1 = false;
    if (abs(cw0.x) + abs(cw0.y) < safe_cw_bound && abs(cw1.x) + abs(cw1.y) < safe_cw_bound) {
        uint dual_limit = min(limit0, limit1);
        uint dual_steps = 0u;
        while (dual_steps + 8u <= dual_limit) {
            vec2 w0_save = w0;
            vec2 w1_save = w1;
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            AT_STEP_DUAL_FP32(w0, cw0, w1, cw1);
            bool esc0 = !(norm2(w0) <= sqr_esc);
            bool esc1 = !(norm2(w1) <= sqr_esc);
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
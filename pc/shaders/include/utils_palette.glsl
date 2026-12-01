// Modified by Gemini 4 Neon on 2026-11-27
#include <desc_time.glsl>
#include <desc_iteration.glsl>
#include <desc_palette.glsl>
#include <enums.glsl>
#include <dd.glsl>

#ifndef UTILS_PALETTE_INCLUDE
#define UTILS_PALETTE_INCLUDE

vec4 palette_get_color(dvec2 iteration) {

    if (dd_is_zero(iteration) || dd_ge(iteration, iteration_info_settings.max_value)) {
        return palette_settings.interior;
    }

    switch (palette_settings.coloring) {
        case ICM_LINEAR:
            break;
        case ICM_SQUARE_ROOT:
            iteration = dd_sqrt(iteration);
            break;
        case ICM_LOG:
            iteration = dd_log(iteration);
            break;
    }

    switch (palette_settings.single_coloring) {
        case SICM_NONE:
            iteration = dd_floor(iteration);
            break;
        case SICM_NORMAL:
            break;
        case SICM_REVERSED: {
            double frac = dd_fract(iteration);
            iteration = dd_add_d(iteration, 1.0lf - 2.0lf * frac);
            break;
        }
    }

    double interval = double(palette_settings.interval);
    double iter_phase = dd_fract(dd_div_d(iteration, interval));
    double timed_offset_ratio = palette_settings.offset - (time_settings.time * double(palette_settings.animation_speed) / interval);
    double palette_offset_ratio = mod(iter_phase + timed_offset_ratio, 1.0lf);
    if (palette_offset_ratio < 0.0lf) {
        palette_offset_ratio += 1.0lf;
    }
    double palette_offset = palette_offset_ratio * double(palette_settings.size);
    float palette_offset_decimal = float(mod(palette_offset, 1.0lf));

    uint cpl = uint(palette_offset) % palette_settings.size;
    uint npl = (cpl + 1u) % palette_settings.size;

    vec4 cc = palette_settings.palette[cpl];
    vec4 nc = palette_settings.palette[npl];

    return cc * (1.0 - palette_offset_decimal) + nc * (palette_offset_decimal);
}

#endif
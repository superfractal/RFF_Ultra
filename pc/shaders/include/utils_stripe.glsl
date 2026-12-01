// Modified by Gemini 4 Neon on 2026-11-27
#include <common.glsl>
#include <desc_stripe.glsl>
#include <desc_time.glsl>
#include <dd.glsl>

#ifndef UTILS_STRIPE_INCLUDE
#define UTILS_STRIPE_INCLUDE

float stripe_get_multiplier(dvec2 iteration){

    if(stripe_settings.type == ST_NONE) return 1;

    switch (stripe_settings.coloring) {
        case ICM_LINEAR:
            break;
        case ICM_SQUARE_ROOT:
            iteration = dd_sqrt(iteration);
            break;
        case ICM_LOG:
            iteration = dd_log(iteration);
            break;
    }

    dvec2 iter_curr = dd_sub(iteration, dvec2(double(stripe_settings.offset) + double(stripe_settings.animation_speed) * time_settings.time, 0.0lf));
    float black;
    float rat1 = float(dd_fract(dd_div_d(iter_curr, double(stripe_settings.first_interval))));
    float rat2 = float(dd_fract(dd_div_d(iter_curr, double(stripe_settings.second_interval))));

    switch (stripe_settings.type) {
        case ST_SINGLE_DIRECTION: {
                                   black = rat1 * rat2;
                                   break;
                               }
        case ST_SMOOTH: {
                                   black = pow((sin(rat1 * DOUBLE_PI) + 1) * (sin(rat2 * DOUBLE_PI) + 1) / 4, 2);
                                   break;
                               }
        case ST_SMOOTH_SQUARED: {
                                   black = pow((sin(rat1 * DOUBLE_PI) + 1) * (sin(rat2 * DOUBLE_PI) + 1) / 4, 4);
                                   break;
                               }
    }
    return 1 - black * stripe_settings.opacity;
}

#endif
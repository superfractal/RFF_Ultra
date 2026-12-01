// Modified by Gemini 4 Neon on 2026-11-27
#include <desc_iteration.glsl>
#include <dd.glsl>

#ifndef UTILS_ITERATION_INCLUDE
#define UTILS_ITERATION_INCLUDE



uint get_iteration_index(ivec2 iter_coord, ivec2 offset) {
    iter_coord.y = int(iteration_info_settings.extent.y) - iter_coord.y - 1;
    iter_coord += offset;
    iter_coord = clamp(iter_coord.xy, ivec2(0), ivec2(iteration_info_settings.extent.xy) - ivec2(1));
    return iter_coord.y * iteration_info_settings.extent.x + iter_coord.x;
}

uint get_iteration_index(ivec2 iter_coord) {
    return get_iteration_index(iter_coord, ivec2(0));
}

dvec2 get_iteration(ivec2 iter_coord, ivec2 offset){
    return iteration_settings.iterations[get_iteration_index(iter_coord, offset)];
}

dvec2 get_iteration_interpolated(vec2 iter_coord) {
    ivec2 it = ivec2(iter_coord);
    vec2 itd = fract(iter_coord);
    dvec2 it_max = iteration_info_settings.max_value;
    dvec2 it_max2 = dd_mul_d(it_max, 2.0lf);
    dvec2 it00 = get_iteration(it, ivec2(0, 0));
    dvec2 it01 = get_iteration(it, ivec2(0, 1));
    dvec2 it10 = get_iteration(it, ivec2(1, 0));
    dvec2 it11 = get_iteration(it, ivec2(1, 1));

    it00 = dd_le(it_max, it00) ? it_max2 : it00;
    it01 = dd_le(it_max, it01) ? it_max2 : it01;
    it10 = dd_le(it_max, it10) ? it_max2 : it10;
    it11 = dd_le(it_max, it11) ? it_max2 : it11;

    double wx = double(itd.x);
    double wy = double(itd.y);
    dvec2 it0 = dd_add(dd_mul_d(it00, 1.0lf - wx), dd_mul_d(it10, wx));
    dvec2 it1 = dd_add(dd_mul_d(it01, 1.0lf - wx), dd_mul_d(it11, wx));
    return dd_min(it_max, dd_add(dd_mul_d(it0, wy), dd_mul_d(it1, 1.0lf - wy)));
}

dvec2 get_iteration(ivec2 iter_coord) {
    return iteration_settings.iterations[get_iteration_index(iter_coord, ivec2(0))];
}


#endif
#version 450
// Modified by Gemini 4 Neon on 2026-11-27
#include <common.glsl>

// define descriptors
#define DESC_ITERATION 0
#define DESC_PALETTE 1
#define DESC_TIME 2
#define DESC_FRACTAL_SURFACE 6

// include descriptors
#include <desc_iteration.glsl>
#include <desc_palette.glsl>
#include <desc_time.glsl>
#include <desc_fractal_surface.glsl>

// include utilities
#include <utils_iteration.glsl>
#include <utils_palette.glsl>


layout (set = 3, binding = 0) uniform CameraUBO {
    mat4 model;
    mat4 view;
    mat4 proj;
} camera_settings;

layout (set = 4, binding = 0) uniform Fractal3DUBO {
    float base_iteration;
    float depth_divisor;
    float rotation_rad;
} fractal_3d_settings;

layout (location = 0) in vec3 inPosition;
layout (location = 1) in vec3 inColor;
layout (location = 2) in vec2 inTexcoord;

layout (location = 0) out vec3 fragColor;
layout (location = 1) out vec2 fragTexcoord;
layout (location = 2) out vec3 fragNormal;
layout (location = 3) out float fragIterationHi;
layout (location = 4) out float fragIterationLo;


void main() {
    uint w = iteration_info_settings.extent.x;
    uint h = iteration_info_settings.extent.y;
    uint x = gl_VertexIndex % w;
    uint y = gl_VertexIndex / w;

    ivec2 iter_coord = ivec2(x, h - y - 1);

    dvec2 iteration = iteration_settings.iterations[gl_VertexIndex];

    float nx = float(x) / w * 2 - 1;
    float ny = float(y) / h * 2 - 1;
    dvec2 rel_iter = dd_add_d(iteration, -double(fractal_3d_settings.base_iteration));
    float nz = 1 - float(rel_iter.x + rel_iter.y) / fractal_3d_settings.depth_divisor;

    nx *= float(w) / h;

    uint leftIndex = (x > 0) ? gl_VertexIndex - 1 : gl_VertexIndex;
    uint rightIndex = (x + 1 < w) ? gl_VertexIndex + 1 : gl_VertexIndex;
    uint topIndex = (y > 0) ? gl_VertexIndex - w : gl_VertexIndex;
    uint bottomIndex = (y + 1 < h) ? gl_VertexIndex + w : gl_VertexIndex;

    dvec2 ld = get_iteration(iter_coord, ivec2(-1, -1));
    dvec2 d = get_iteration(iter_coord, ivec2(0, -1));
    dvec2 rd = get_iteration(iter_coord, ivec2(1, -1));
    dvec2 l = get_iteration(iter_coord, ivec2(-1, 0));
    dvec2 r = get_iteration(iter_coord, ivec2(1, 0));
    dvec2 lu = get_iteration(iter_coord, ivec2(-1, 1));
    dvec2 u = get_iteration(iter_coord, ivec2(0, 1));
    dvec2 ru = get_iteration(iter_coord, ivec2(1, 1));

    vec4 world_position = vec4(nx, ny, nz, 1.0);
    float multiplier = float(w) / 1280;

    gl_Position = camera_settings.proj * camera_settings.view * camera_settings.model * world_position;

    float depth = -surface_settings.depth;
    dvec2 left = dd_add(dd_add(ld, dd_mul_d(l, 2.0lf)), lu);
    dvec2 right = dd_add(dd_add(rd, dd_mul_d(r, 2.0lf)), ru);
    dvec2 top = dd_add(dd_add(lu, dd_mul_d(u, 2.0lf)), ru);
    dvec2 bottom = dd_add(dd_add(ld, dd_mul_d(d, 2.0lf)), rd);
    dvec2 lr = dd_sub(left, right);
    dvec2 bt = dd_sub(bottom, top);

    fragIterationHi = float(iteration.x);
    fragIterationLo = float((iteration.x - double(fragIterationHi)) + iteration.y);

    fragNormal = normalize(vec3((lr.x + lr.y) * depth * multiplier, (bt.x + bt.y) * depth * multiplier, 1.0));
    fragColor = palette_get_color(iteration).rgb;
    fragTexcoord = inTexcoord;
}
// Modified by Gemini 4 Neon on 2026-11-27
#ifndef DESC_ITERATION_INCLUDE
#define DESC_ITERATION_INCLUDE

#ifndef DESC_ITERATION_BUFFER_ACCESS
#define DESC_ITERATION_BUFFER_ACCESS readonly
#endif

layout (std140, set = DESC_ITERATION, binding = 0) uniform IterUBO {
    uvec2 extent;
    dvec2 max_value;
} iteration_info_settings;

layout (std430, set = DESC_ITERATION, binding = 1) DESC_ITERATION_BUFFER_ACCESS buffer IterSSBO {
    dvec2 iterations[];
} iteration_settings;

#endif
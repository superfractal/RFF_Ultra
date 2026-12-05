// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-28, 2026-12-04
#include <fex.glsl>
#include <mpa.glsl>
#include <uint128.glsl>

#ifndef DESC_RENDER_META_INCLUDE
#define DESC_RENDER_META_INCLUDE

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

struct BatchStagingData {
    UInt128 iteration;
    UInt128 ref_iteration;
    vec2 dz;
    float distance2;
};

struct InteriorHistoryData {
    vec2 pdz[8];
    uint count;
    uint _pad;
};


layout (std430, set = DESC_RENDER_META, binding = 0) readonly buffer RenderMeta {
    UInt128 max_iteration;
    UInt128 max_ref_iteration;
    float log_zoom;
    float bailout;
    float clarity_multiplier;
    uint smooth_iteration;
    uint interior_detect_enabled;
    Fex divisor;
    float interior_radius;
    vec2 offset;
    vec2 orbit[];
} render_meta;

layout (set = DESC_RENDER_META, binding = 1) uniform MPTableInfo {
    uint64_t len;
    uint selection_method;
} mp_table_info;

layout (std430, set = DESC_RENDER_META, binding = 2) readonly buffer MPTableData {
    PA[] table;
} mp_table_data;

layout (std430, set = DESC_RENDER_META, binding = 3) readonly buffer MPMapperMeta {
    MPIndexMapper[] mapper;
} mp_mapper_meta;


layout (set = DESC_RENDER_META, binding = 4) uniform BatchInfo{
    uint batch_size;
} batch_info;

layout (std430, set = DESC_RENDER_META, binding = 5) buffer BatchData{
    BatchStagingData[] staging_values;
} batch_data;

layout (std430, set = DESC_RENDER_META, binding = 6) buffer InteriorHistory {
    InteriorHistoryData[] data;
} interior_history;

layout (std430, set = DESC_RENDER_META, binding = 7) readonly buffer SrpcMeta {
    uint ref_comp_count;
    uint mpa_comp_count;
    uint mpa_level_count;
    uint ref_comp_offset;
    uint mpa_comp_offset;
    uint mpa_period_offset;
    uint mpa_sic_offset;
    uint _pad;
    UInt128 data[];
} srpc_meta;

layout (std430, set = DESC_RENDER_META, binding = 8) readonly buffer ATMeta {
    UInt128 step_length;
    FexComplex c_coeff;
    FexComplex inv_z_coeff;
    FexComplex ref_c;
    Fex threshold_c;
    float sqr_escape_radius;
    uint enabled;
} at_meta;

struct TileSAHeader {
    uint enabled;
    uint degree;
    uint tiles_x;
    uint tiles_y;
    float eps;
    uint max_steps;
    uint _pad0;
    uint _pad1;
};

struct TileSAEntry {
    uint64_t skip_iter;
    uint64_t skip_ref_iter;
    vec2 dz_mid;
    Fex scale_s;
    vec2 tb[12];
};

layout (std430, set = DESC_RENDER_META, binding = 9) buffer TileSAMeta {
    TileSAHeader header;
    TileSAEntry entries[];
} tile_sa;

#endif
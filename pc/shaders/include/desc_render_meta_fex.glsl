//
// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-28, 2026-12-04
// Modified by GPT-6 on 2026-12-24
//

#include <fex.glsl>
#include <mpa.glsl>
#include <uint128.glsl>

#ifndef DESC_RENDER_META_FEX_INCLUDE
#define DESC_RENDER_META_FEX_INCLUDE

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

struct FexBatchStagingData {
    UInt128 iteration;
    UInt128 ref_iteration;
    FexComplex dz;
    float distance2;
};

struct FexInteriorHistoryData {
    FexComplex pdz[8];
    uint count;
    uint _pad;
};

layout (std430, set = DESC_RENDER_META, binding = 0) readonly buffer FexRenderMeta {
    UInt128 max_iteration;
    UInt128 max_ref_iteration;
    float log_zoom;
    float bailout;
    float clarity_multiplier;
    uint smooth_iteration;
    uint interior_detect_enabled;
    Fex divisor;
    Fex bailout_fex;
    Fex interior_radius;
    FexComplex offset;
    FexComplex orbit[];
} render_meta;


layout (set = DESC_RENDER_META, binding = 1) uniform MPTableInfo {
    uint64_t len;
    uint selection_method;
} mp_table_info;

layout (std430, set = DESC_RENDER_META, binding = 2) readonly buffer MPTableData {
    FexPA[] table;
} mp_table_data;

layout (std430, set = DESC_RENDER_META, binding = 3) readonly buffer FexMPMapperMeta {
    MPIndexMapper[] mapper;
} mp_mapper_meta;


layout (set = DESC_RENDER_META, binding = 4) uniform FexBatchInfo{
    uint batch_size;
} batch_info;

layout (std430, set = DESC_RENDER_META, binding = 5) buffer FexBatchData{
    FexBatchStagingData[] staging_values;
} batch_data;

layout (std430, set = DESC_RENDER_META, binding = 6) buffer FexInteriorHistory {
    FexInteriorHistoryData[] data;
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

#endif
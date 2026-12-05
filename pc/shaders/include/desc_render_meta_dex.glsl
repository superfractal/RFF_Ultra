// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-27, 2026-12-02, 2026-12-04
#include <dex.glsl>
#include <mpa.glsl>
#include <uint128.glsl>

#ifndef DESC_RENDER_META_DEX_INCLUDE
#define DESC_RENDER_META_DEX_INCLUDE

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

struct DexBatchStagingData {
    UInt128 iteration;
    UInt128 ref_iteration;
    DexComplex dz;
    double distance2;
    double at_aux_re;
    double at_aux_im;
};

struct DexInteriorHistoryData {
    DexComplex pdz[8];
    uint count;
    uint _pad;
};

layout (std430, set = DESC_RENDER_META, binding = 0) readonly buffer DexRenderMeta {
    UInt128 max_iteration;
    UInt128 max_ref_iteration;
    double log_zoom;
    double bailout;
    double clarity_multiplier;
    uint smooth_iteration;
    uint interior_detect_enabled;
    Dex divisor;
    Dex interior_radius;
    DexComplex offset;
    DexComplex orbit[];
} render_meta;

layout (set = DESC_RENDER_META, binding = 1) uniform MPTableInfo {
    uint64_t len;
    uint selection_method;
} mp_table_info;

layout (std430, set = DESC_RENDER_META, binding = 2) readonly buffer MPTableData {
    DexPA[] table;
} mp_table_data;

layout (std430, set = DESC_RENDER_META, binding = 3) readonly buffer DexMPMapperMeta {
    MPIndexMapper[] mapper;
} mp_mapper_meta;

layout (set = DESC_RENDER_META, binding = 4) uniform DexBatchInfo {
    uint batch_size;
} batch_info;

layout (std430, set = DESC_RENDER_META, binding = 5) buffer DexBatchData {
    DexBatchStagingData[] staging_values;
} batch_data;

layout (std430, set = DESC_RENDER_META, binding = 6) buffer DexInteriorHistory {
    DexInteriorHistoryData[] data;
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
    DexComplex c_coeff;
    DexComplex inv_z_coeff;
    DexComplex ref_c;
    Dex threshold_c;
    double sqr_escape_radius;
    uint enabled;
    uint _pad;
    DoubleComplex c_coeff_lo;
    DoubleComplex inv_z_coeff_lo;
    DoubleComplex ref_c_lo;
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

struct DexTileSAEntry {
    uint64_t skip_iter;
    uint64_t skip_ref_iter;
    DexComplex dz_mid;
    Dex scale_s;
    DoubleComplex tb[12];
};

layout (std430, set = DESC_RENDER_META, binding = 9) buffer TileSAMeta {
    TileSAHeader header;
    DexTileSAEntry entries[];
} tile_sa;

#endif

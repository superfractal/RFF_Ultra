// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-27

#ifndef UTILS_SRPC_INCLUDE
#define UTILS_SRPC_INCLUDE

layout (constant_id = 1) const uint use_srpc = 0;

// Maps an uncompressed 128-bit index to its SRPC compressed index, matching SRPCUtils::compress.
uint srpc_compress(uint base, uint count, UInt128 idx) {
    if (use_srpc == 0u || count == 0u) {
        return uint(idx.lo);
    }
    UInt128 first_start = srpc_meta.data[base];
    if (u128_lt(idx, first_start)) {
        return uint(idx.lo);
    }
    uint last_off = base + (count - 1u) * 3u;
    if (u128_gt(idx, srpc_meta.data[last_off + 1u])) {
        return uint(u128_sub(idx, srpc_meta.data[last_off + 2u]).lo);
    }
    UInt128 rebased = idx;
    uint hi = count;
    while (hi > 0u) {
        if (u128_lt(rebased, first_start)) {
            return uint(rebased.lo);
        }
        uint lo = 0u;
        uint r = hi;
        while (lo + 1u < r) {
            uint mid = (lo + r) >> 1u;
            if (u128_le(srpc_meta.data[base + mid * 3u], rebased)) {
                lo = mid;
            } else {
                r = mid;
            }
        }
        uint off = base + lo * 3u;
        UInt128 u_start = srpc_meta.data[off];
        UInt128 u_end = srpc_meta.data[off + 1u];
        if (u128_le(rebased, u_end)) {
            rebased = u128_sub(rebased, u128_sub_u64(u_start, 1ul));
            hi = lo;
        } else {
            return uint(u128_sub(rebased, srpc_meta.data[off + 2u]).lo);
        }
    }
    return uint(rebased.lo);
}

// Inverse 128-bit period decomposition matching MPAIndexMapperUtils::iterationToPulledTableIndexMapper.
bool srpc_iteration_to_pulled(UInt128 iteration, out UInt128 pulled, out uint levels) {
    uint level_count = srpc_meta.mpa_level_count;
    if (u128_is_zero(iteration) || level_count == 0u) {
        return false;
    }
    if (u128_eq(iteration, u128_one())) {
        pulled = u128_zero();
        levels = level_count;
        return true;
    }
    uint p_off = srpc_meta.mpa_period_offset;
    uint s_off = srpc_meta.mpa_sic_offset;
    UInt128 min_period = srpc_meta.data[p_off];
    UInt128 index = u128_zero();
    uint lv = 0u;
    UInt128 remainder = iteration;
    UInt128 max_skip = u128_max_val();
    for (uint i = level_count; i > 0u; --i) {
        UInt128 period = srpc_meta.data[p_off + i - 1u];
        if (u128_ge(remainder, period)) {
            UInt128 next_rem;
            UInt128 quotient = u128_divmod(remainder, period, next_rem);
            UInt128 qp = u128_sub(remainder, next_rem);
            remainder = next_rem;
            max_skip = u128_min(period, u128_sub(max_skip, qp));
            if (u128_is_zero(remainder) || u128_lt(max_skip, min_period)) {
                return false;
            }
            if (u128_eq(max_skip, period) && u128_eq(remainder, u128_one())) {
                ++lv;
            }
            index = u128_add(index, u128_mul(quotient, srpc_meta.data[s_off + i - 1u]));
        } else {
            max_skip = u128_min(period, max_skip);
            if (u128_lt(max_skip, min_period)) {
                return false;
            }
            if (u128_eq(max_skip, period) && u128_eq(remainder, u128_one())) {
                ++lv;
            }
        }
    }
    if (!u128_eq(remainder, u128_one()) || u128_lt(max_skip, min_period)) {
        return false;
    }
    pulled = index;
    levels = lv;
    return true;
}

// Resolves MPA table base offset and valid level count for uncompressed or SRPC-compressed tables.
bool srpc_get_mpa_mapper(UInt128 ref_iteration, out uint base, out uint levels) {
    if (use_srpc == 0u || srpc_meta.mpa_comp_count == 0u) {
        MPIndexMapper mapper = mp_mapper_meta.mapper[uint(ref_iteration.lo)];
        if (mapper.mapped == UINT64_MAX || mapper.levels == 0ul) {
            return false;
        }
        base = uint(mapper.mapped);
        levels = uint(mapper.levels);
        return true;
    }
    UInt128 pulled;
    if (!srpc_iteration_to_pulled(ref_iteration, pulled, levels)) {
        return false;
    }
    uint comp_pulled = srpc_compress(srpc_meta.mpa_comp_offset, srpc_meta.mpa_comp_count, pulled);
    uint64_t mapped = mp_mapper_meta.mapper[comp_pulled].mapped;
    if (mapped == UINT64_MAX || levels == 0u) {
        return false;
    }
    base = uint(mapped);
    return true;
}

#endif

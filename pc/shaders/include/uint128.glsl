//
// Created by Gemini 4 Neon on 2026-11-27.
//

#ifndef UINT128_INCLUDE
#define UINT128_INCLUDE

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require
#include <dd.glsl>

struct UInt128 {
    uint64_t lo;
    uint64_t hi;
};

UInt128 u128_zero() {
    return UInt128(0ul, 0ul);
}

UInt128 u128_one() {
    return UInt128(1ul, 0ul);
}

UInt128 u128_max_val() {
    return UInt128(0xFFFFFFFFFFFFFFFFul, 0xFFFFFFFFFFFFFFFFul);
}

UInt128 u128_from_u64(uint64_t v) {
    return UInt128(v, 0ul);
}

bool u128_is_zero(UInt128 a) {
    return a.lo == 0ul && a.hi == 0ul;
}

bool u128_eq(UInt128 a, UInt128 b) {
    return a.lo == b.lo && a.hi == b.hi;
}

bool u128_ne(UInt128 a, UInt128 b) {
    return a.lo != b.lo || a.hi != b.hi;
}

bool u128_lt(UInt128 a, UInt128 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

bool u128_le(UInt128 a, UInt128 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo <= b.lo);
}

bool u128_gt(UInt128 a, UInt128 b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

bool u128_ge(UInt128 a, UInt128 b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

UInt128 u128_min(UInt128 a, UInt128 b) {
    return u128_le(a, b) ? a : b;
}

// Saturating 128 + 64 bit addition so iteration counters never wrap around UINT128_MAX.
UInt128 u128_add_u64(UInt128 a, uint64_t b) {
    uint64_t lo = a.lo + b;
    uint64_t carry = (lo < a.lo) ? 1ul : 0ul;
    uint64_t hi = a.hi + carry;
    if (hi < a.hi) {
        return u128_max_val();
    }
    return UInt128(lo, hi);
}

// Saturating 128 + 128 bit addition.
UInt128 u128_add(UInt128 a, UInt128 b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t carry = (lo < a.lo) ? 1ul : 0ul;
    uint64_t hi1 = a.hi + b.hi;
    bool ov1 = hi1 < a.hi;
    uint64_t hi2 = hi1 + carry;
    bool ov2 = hi2 < hi1;
    if (ov1 || ov2) {
        return u128_max_val();
    }
    return UInt128(lo, hi2);
}

UInt128 u128_sub(UInt128 a, UInt128 b) {
    uint64_t lo = a.lo - b.lo;
    uint64_t borrow = (a.lo < b.lo) ? 1ul : 0ul;
    uint64_t hi = a.hi - b.hi - borrow;
    return UInt128(lo, hi);
}

UInt128 u128_sub_u64(UInt128 a, uint64_t b) {
    uint64_t lo = a.lo - b;
    uint64_t borrow = (a.lo < b) ? 1ul : 0ul;
    return UInt128(lo, a.hi - borrow);
}

// Exact 32x64 -> 128 bit product.
UInt128 u128_mul_u32_u64(uint a, uint64_t b) {
    uint64_t a64 = uint64_t(a);
    uint64_t b0 = b & 0xFFFFFFFFul;
    uint64_t b1 = b >> 32;
    uint64_t p0 = a64 * b0;
    uint64_t p1 = a64 * b1;
    uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFul);
    uint64_t lo = (p0 & 0xFFFFFFFFul) | (mid << 32);
    uint64_t hi = (p1 >> 32) + (mid >> 32);
    return UInt128(lo, hi);
}

// Saturating 32x128 -> 128 bit product for AT step counts.
UInt128 u128_mul_u32_u128_sat(uint a, UInt128 b) {
    UInt128 lo_p = u128_mul_u32_u64(a, b.lo);
    if (b.hi == 0ul) {
        return lo_p;
    }
    UInt128 hi_p = u128_mul_u32_u64(a, b.hi);
    if (hi_p.hi != 0ul) {
        return u128_max_val();
    }
    uint64_t hi = lo_p.hi + hi_p.lo;
    if (hi < lo_p.hi) {
        return u128_max_val();
    }
    return UInt128(lo_p.lo, hi);
}

// Exact 64x64 -> 128 bit product using 32-bit limbs.
UInt128 u128_mul_u64(uint64_t a, uint64_t b) {
    uint64_t a0 = a & 0xFFFFFFFFul;
    uint64_t a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFul;
    uint64_t b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFul) + (p10 & 0xFFFFFFFFul);
    uint64_t lo = (p00 & 0xFFFFFFFFul) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return UInt128(lo, hi);
}

// Low 128 bits of 128x128 product for SRPC index decomposition.
UInt128 u128_mul(UInt128 a, UInt128 b) {
    UInt128 r = u128_mul_u64(a.lo, b.lo);
    r.hi += a.lo * b.hi + a.hi * b.lo;
    return r;
}

int u128_msb(UInt128 v) {
    if (v.hi != 0ul) {
        uint h1 = uint(v.hi >> 32);
        return (h1 != 0u) ? (96 + findMSB(h1)) : (64 + findMSB(uint(v.hi)));
    }
    if (v.lo != 0ul) {
        uint l1 = uint(v.lo >> 32);
        return (l1 != 0u) ? (32 + findMSB(l1)) : findMSB(uint(v.lo));
    }
    return -1;
}

UInt128 u128_shl(UInt128 v, int s) {
    if (s <= 0) {
        return v;
    }
    if (s >= 128) {
        return u128_zero();
    }
    if (s >= 64) {
        return UInt128(0ul, v.lo << uint(s - 64));
    }
    return UInt128(v.lo << uint(s), (v.hi << uint(s)) | (v.lo >> uint(64 - s)));
}

UInt128 u128_shr(UInt128 v, int s) {
    if (s <= 0) {
        return v;
    }
    if (s >= 128) {
        return u128_zero();
    }
    if (s >= 64) {
        return UInt128(v.hi >> uint(s - 64), 0ul);
    }
    return UInt128((v.lo >> uint(s)) | (v.hi << uint(64 - s)), v.hi >> uint(s));
}

// Exact 128 / 128 division with 32/64-bit fast path and MSB-bounded shift-subtract loop.
UInt128 u128_divmod(UInt128 num, UInt128 den, out UInt128 rem) {
    if (u128_is_zero(den)) {
        rem = u128_zero();
        return u128_max_val();
    }
    if (u128_lt(num, den)) {
        rem = num;
        return u128_zero();
    }
    if (num.hi == 0ul && den.hi == 0ul) {
        uint64_t q = (num.lo <= 0xFFFFFFFFul)
                ? uint64_t(uint(num.lo) / uint(den.lo))
                : (num.lo / den.lo);
        rem = u128_from_u64(num.lo - q * den.lo);
        return u128_from_u64(q);
    }
    int shift = u128_msb(num) - u128_msb(den);
    UInt128 d = u128_shl(den, shift);
    UInt128 r = num;
    UInt128 q = u128_zero();
    for (int b = shift; b >= 0; --b) {
        if (u128_ge(r, d)) {
            r = u128_sub(r, d);
            if (b >= 64) {
                q.hi |= (1ul << uint(b - 64));
            } else {
                q.lo |= (1ul << uint(b));
            }
        }
        d = u128_shr(d, 1);
    }
    rem = r;
    return q;
}

// Exact 128 / 128 -> 64 bit quotient saturated to UINT64_MAX for AT remaining step counts.
uint64_t u128_div_u128_sat64(UInt128 num, UInt128 den) {
    if (u128_is_zero(den)) {
        return 0xFFFFFFFFFFFFFFFFul;
    }
    UInt128 rem;
    UInt128 q = u128_divmod(num, den, rem);
    return (q.hi != 0ul) ? 0xFFFFFFFFFFFFFFFFul : q.lo;
}

// Exact 4-limb conversion matching C++ itt::IterDD::fromU128 bit-for-bit.
dvec2 u128_to_dd(UInt128 v) {
    dvec2 r = dd_two_sum(
            double(uint(v.hi >> 32)) * 79228162514264337593543950336.0lf,
            double(uint(v.hi & 0xFFFFFFFFul)) * 18446744073709551616.0lf);
    r = dd_add_d(r, double(uint(v.lo >> 32)) * 4294967296.0lf);
    r = dd_add_d(r, double(uint(v.lo & 0xFFFFFFFFul)));
    return r;
}

dvec2 u128_to_dd_frac(UInt128 v, double frac) {
    return dd_add_d(u128_to_dd(v), frac);
}

#endif

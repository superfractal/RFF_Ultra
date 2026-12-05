// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-28, 2026-12-04

#include <dex.glsl>

#ifndef UTILS_DEX_INCLUDE
#define UTILS_DEX_INCLUDE

// High 32 bits of IEEE 754 binary64 (unpackDouble2x32().y) hold sign, 11-bit exponent, and top 20 mantissa bits.
#define DEX_EXP_MASK_HI 0x7ff00000U
#define DEX_SGN_MANTISSA_MASK_HI 0x800fffffU
#define DEX_NORMALIZED_EXP_BITS_HI 0x3fe00000U
#define DEX_NORMALIZED_EXP_SUB 0x03feL
#define DEX_NORMALIZE_CONSTANT_MAX 1e75
#define DEX_NORMALIZE_CONSTANT_MIN 1e-75
#define DEX_MANTISSA_HI_BITS 20

double ldexp_neg_double(double mantissa, int64_t exponent) {
    if (exponent == 0L) return mantissa;
    if (exponent < -2048L) return 0.0;
    uvec2 bits = unpackDouble2x32(mantissa);
    int cur_exp = int((bits.y & DEX_EXP_MASK_HI) >> DEX_MANTISSA_HI_BITS);
    int f_shift = cur_exp + int(exponent);
    if (f_shift <= 0) return 0.0;
    bits.y = (bits.y & DEX_SGN_MANTISSA_MASK_HI) | (uint(f_shift) << DEX_MANTISSA_HI_BITS);
    return packDouble2x32(bits);
}

Dex dex_neg(Dex a) {
    return Dex(a.exponent, -a.mantissa);
}

Dex dex_abs(Dex a) {
    return Dex(a.exponent, abs(a.mantissa));
}

Dex dex_add(Dex a, Dex b) {
    if (b.mantissa == 0.0) return a;
    if (a.mantissa == 0.0) return b;
    int64_t d_exp2 = a.exponent - b.exponent;
    return Dex(max(a.exponent, b.exponent),
               (d_exp2 >= 0L ? a.mantissa : ldexp_neg_double(a.mantissa, d_exp2)) +
               (d_exp2 <= 0L ? b.mantissa : ldexp_neg_double(b.mantissa, -d_exp2)));
}

Dex dex_sub(Dex a, Dex b) {
    if (b.mantissa == 0.0) return a;
    if (a.mantissa == 0.0) return dex_neg(b);
    int64_t d_exp2 = a.exponent - b.exponent;
    return Dex(max(a.exponent, b.exponent),
               (d_exp2 >= 0L ? a.mantissa : ldexp_neg_double(a.mantissa, d_exp2)) -
               (d_exp2 <= 0L ? b.mantissa : ldexp_neg_double(b.mantissa, -d_exp2)));
}

Dex dex_mul(Dex a, double b) {
    return Dex(a.exponent, a.mantissa * b);
}

Dex dex_mul(Dex a, Dex b) {
    return Dex(a.exponent + b.exponent, a.mantissa * b.mantissa);
}

Dex dex_sqr(Dex a) {
    return Dex(a.exponent * 2L, a.mantissa * a.mantissa);
}

Dex dex_div(Dex a, Dex b) {
    return Dex(a.exponent - b.exponent, a.mantissa / b.mantissa);
}

void dex_normalize(inout Dex a) {
    if (a.mantissa == 0.0) {
        a.exponent = 0L;
        return;
    }
    uvec2 bits = unpackDouble2x32(a.mantissa);
    if ((bits.y & DEX_EXP_MASK_HI) == 0u) {
        // Rescale nonzero subnormal mantissa into normal range before extracting exponent bits.
        a.mantissa *= 9007199254740992.0lf;
        a.exponent -= 53L;
        bits = unpackDouble2x32(a.mantissa);
    }
    int64_t exp_part = int64_t((bits.y & DEX_EXP_MASK_HI) >> DEX_MANTISSA_HI_BITS) - DEX_NORMALIZED_EXP_SUB;
    bits.y = (bits.y & DEX_SGN_MANTISSA_MASK_HI) | DEX_NORMALIZED_EXP_BITS_HI;
    a.mantissa = packDouble2x32(bits);
    a.exponent += exp_part;
}

void dex_try_normalize(inout Dex a) {
    double mts = abs(a.mantissa);
    if (mts > DEX_NORMALIZE_CONSTANT_MAX || mts < DEX_NORMALIZE_CONSTANT_MIN) {
        dex_normalize(a);
    }
}

double dex_cast(Dex a) {
    if (a.mantissa == 0.0lf) return 0.0lf;
    // Normalize first and clamp exponent into GLSL ldexp valid range with FP64 saturation constants.
    dex_normalize(a);
    if (a.exponent < -1074L) return 0.0lf;
    if (a.exponent > 1024L) return a.mantissa > 0.0lf ? 1.0e308lf : -1.0e308lf;
    if (a.exponent < -1021L) {
        return ldexp(a.mantissa, int(a.exponent + 53L)) * 1.1102230246251565e-16lf;
    }
    if (a.exponent == 1024L) {
        return ldexp(a.mantissa, 1023) * 2.0lf;
    }
    return ldexp(a.mantissa, int(a.exponent));
}

bool dex_lt(Dex a, Dex b) {
    Dex v = dex_sub(a, b);
    return v.mantissa < 0.0;
}

bool dex_gt(Dex a, Dex b) {
    Dex v = dex_sub(a, b);
    return v.mantissa > 0.0;
}

bool dex_le(Dex a, Dex b) {
    Dex v = dex_sub(a, b);
    return v.mantissa <= 0.0;
}

Dex dex_max(Dex a, Dex b) {
    return dex_gt(a, b) ? a : b;
}

DexComplex dex_complex_div(DexComplex a, Dex b) {
    return DexComplex(dex_div(a.re, b), dex_div(a.im, b));
}

DexComplex dex_complex_add(DexComplex a, DexComplex b) {
    return DexComplex(dex_add(a.re, b.re), dex_add(a.im, b.im));
}

DexComplex dex_complex_sub(DexComplex a, DexComplex b) {
    return DexComplex(dex_sub(a.re, b.re), dex_sub(a.im, b.im));
}

DexComplex dex_complex_mul(DexComplex a, double b) {
    return DexComplex(dex_mul(a.re, b), dex_mul(a.im, b));
}

DexComplex dex_complex_mul(DexComplex a, DexComplex b) {
    return DexComplex(
        dex_sub(dex_mul(a.re, b.re), dex_mul(a.im, b.im)),
        dex_add(dex_mul(a.re, b.im), dex_mul(a.im, b.re))
    );
}

void dex_complex_try_normalize(inout DexComplex a) {
    dex_try_normalize(a.re);
    dex_try_normalize(a.im);
}

dvec2 dex_complex_cast(DexComplex a) {
    return dvec2(dex_cast(a.re), dex_cast(a.im));
}

Dex max_dex(DexComplex v) {
    return dex_max(dex_abs(v.re), dex_abs(v.im));
}

double max_double(dvec2 v) {
    return max(abs(v.x), abs(v.y));
}

double norm2_double(dvec2 a) {
    return a.x * a.x + a.y * a.y;
}

#endif

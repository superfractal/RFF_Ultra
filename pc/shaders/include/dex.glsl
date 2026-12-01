// Modified by Gemini 4 Neon on 2026-11-23

#ifndef DEX_INCLUDE
#define DEX_INCLUDE

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

struct DoubleComplex {
    double re;
    double im;
};

struct Dex {
    int64_t exponent;
    double mantissa;
};

struct DexComplex {
    Dex re;
    Dex im;
};

Dex dex(double a) {
    return Dex(0L, a);
}

DexComplex dex_complex(dvec2 a) {
    return DexComplex(dex(a.x), dex(a.y));
}

#endif

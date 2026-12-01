// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-27
#include <fex.glsl>
#include <dex.glsl>
#include <uint128.glsl>

#ifndef MPA_INCLUDE
#define MPA_INCLUDE

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

struct DoublePA {
    UInt128 skip;
    double anr;
    double ani;
    double bnr;
    double bni;
    double radius;
};

struct PA {
    UInt128 skip;
    vec2 an;
    vec2 bn;
    float radius;
    float _padd; // Explicitly pad the struct to 40 bytes for array stride
};

struct FexPA {
    UInt128 skip;
    FexComplex an;
    FexComplex bn;
    Fex radius;
};

struct DexPA {
    UInt128 skip;
    DexComplex an;
    DexComplex bn;
    Dex radius;
};

struct MPIndexMapper {
    uint64_t mapped;
    uint64_t levels;
};


#endif
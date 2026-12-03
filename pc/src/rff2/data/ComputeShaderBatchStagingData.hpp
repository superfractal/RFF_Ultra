//
// Created by Merutilm on 8/27/26.
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-27, 2026-12-02
//

#pragma once
#include <cstdint>
#include <type_traits>
#include "../calc/complex.hpp"
#include "../calc/iteration_types.hpp"
namespace merutilm::rff2 {

    template<Number Num>
    struct ComputeShaderBatchStagingData {
        using DistanceType = std::conditional_t<std::is_same_v<Num, double> || std::is_same_v<Num, dex>, double, float>;

        itt::GpuUInt128 iteration{};
        itt::GpuUInt128 refIteration{};
        complex<Num> dz = {Num(0), Num(0)};
        DistanceType distance2 = 0;
    };

    // FP64 kernels additionally stage AT derivative D (Stage 1) or 106-bit w_lo tail (Stage 2).
    template<>
    struct ComputeShaderBatchStagingData<double> {
        itt::GpuUInt128 iteration{};
        itt::GpuUInt128 refIteration{};
        complex<double> dz = {0.0, 0.0};
        double distance2 = 0.0;
        double atAuxRe = 0.0;
        double atAuxIm = 0.0;
    };

    template<>
    struct ComputeShaderBatchStagingData<dex> {
        itt::GpuUInt128 iteration{};
        itt::GpuUInt128 refIteration{};
        complex<dex> dz = {dex(0), dex(0)};
        double distance2 = 0.0;
        double atAuxRe = 0.0;
        double atAuxIm = 0.0;
    };

    static_assert(sizeof(ComputeShaderBatchStagingData<float>) == 48);
    static_assert(sizeof(ComputeShaderBatchStagingData<fex>) == 56);
    static_assert(sizeof(ComputeShaderBatchStagingData<double>) == 72);
    static_assert(sizeof(ComputeShaderBatchStagingData<dex>) == 88);
}
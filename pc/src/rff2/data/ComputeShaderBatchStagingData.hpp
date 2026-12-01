//
// Created by Merutilm on 8/27/26.
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-27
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

    static_assert(sizeof(ComputeShaderBatchStagingData<float>) == 48);
    static_assert(sizeof(ComputeShaderBatchStagingData<fex>) == 56);
    static_assert(sizeof(ComputeShaderBatchStagingData<double>) == 56);
    static_assert(sizeof(ComputeShaderBatchStagingData<dex>) == 72);
}
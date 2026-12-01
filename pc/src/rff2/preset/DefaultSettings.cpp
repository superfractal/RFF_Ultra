//
// Created by Merutilm on 2025-08-08.
// Modified by Opus 5.5 on 2026-11-23
// Modified by Gemini 4 Neon on 2026-11-25, 2026-11-26, 2026-11-28
//

// Moved from RFF2::genDefaultSettings so the GUI and RFF-headless share the same defaults.
#include "DefaultSettings.hpp"

#include <thread>

#include "../mb/Perturbator.h"
#include "calc/approx/ClcApproxPresets.hpp"
#include "calc/compress/ClcCompressPresets.hpp"
#include "calc/sync/ClcSyncPresets.hpp"
#include "render/compute/RndComputePresets.hpp"
#include "render/display/RndDisplayPresets.hpp"
#include "shader/bloom/ShdBloomPresets.hpp"
#include "shader/color/ShdColorPresets.hpp"
#include "shader/fog/ShdFogPresets.hpp"
#include "shader/palette/ShdPalettePresets.hpp"
#include "shader/stripe/ShdStripePresets.hpp"
#include "shader/surface/ShdSurfacePresets.hpp"

namespace merutilm::rff2 {
    Settings DefaultSettings::generate() {
#ifndef NDEBUG
        return Settings{
                .file = {.autoSaveBackup = true},
                .fractal =
                        FractalSettings{.general = {.bailout = 2.1f, .logZoom = 2, .threads = 1},
                                        .reference =
                                                {
                                                        .center = fixed_point_complex("-0.85", "0",
                                                                                      Perturbator::logZoomToExp10(2)),
                                                        .useParallelRefCalculation = false,
                                                        .sync = ClcSyncPresets::Fast().genRefSync(),
                                                        .compression = {
                                                            .minCompressSize = 1000,
                                                            .compressionThresholdPower = 6
                                                        },
                                                        .reuse = false,
                                                        .useFixedPrecision = false,
                                                        .partitionSize = 512,
                                                        .fixedPrecisionNeg = 1,
                                                        .useReturnMapSkip = false,
                                                        .returnMapMaxDegree = 10,
                                                },
                                        .sa = {.use = false,
                                               .appliedTermsCount = 8,
                                               .validatedTermsCount = 1,
                                               .epsilonPower = -5,
                                               .useTileSa = false,
                                               .tileSaDegree = 8,
                                               .tileSaEpsilonPower = -5.0f},
                                        .mpa = ClcApproxPresets::UltraFast().genMPA(),
                                        .perturb = {.maxIteration = 300,
                                                    .decimalizeIterationMethod = FrtDecimalizeIterationMethod::LOG_LOG,
                                                    .autoMaxIteration = true,
                                                    .interiorDetectRadiusPower = 7,
                                                    .autoIterationMultiplier = 100,
                                                    .absoluteIterationMode = false,
                                                    .autoExtendMaxIteration = false,
                                                    .autoExtendEscapePercent = 0.05f,
                                                    .autoExtendMaxSteps = 12}},
                .render = {.display = RndDisplayPresets::Low().genDisplay(),
                           .computeShader = RndComputePresets::None().genComputeShader()},
                .shader = {.palette = ShdPalettePresets::Classic1().genPalette(),
                           .stripe = ShdStripePresets::Disabled().genStripe(),
                           .surface = ShdSurfacePresets::Disabled().genSurface(),
                           .color = ShdColorPresets::Disabled().genColor(),
                           .fog = ShdFogPresets::Disabled().genFog(),
                           .bloom = ShdBloomPresets::Disabled().genBloom(),
                           .noiseReduction = {true, 2, 0.1f},
                           .fractal3D = {false, 85, 0, 1, 0, 10.f}},
                .video = {.data = {.defaultZoomIncrement = 2, .isStatic = false},
                          .animation = {.overZoom = 2, .showText = true, .mps = 1},
                          .exportation = {.fps = 60, .bitrate = 9000}},
                .explore = {.autoMoveCursorToCenter = false,
                            .locator = {.burst = false},
                            .periodPredictor = {}}};
#else
        return Settings{
                .file = {.autoSaveBackup = true},
                .fractal =
                        FractalSettings{.general = {.bailout = 2.1f,
                                                    .logZoom = 2,
                                                    .threads = std::thread::hardware_concurrency() - 1},
                                        .reference =
                                                {
                                                        .center = fixed_point_complex("-0.85", "0",
                                                                                      Perturbator::logZoomToExp10(2)),
                                                        .useParallelRefCalculation = false,
                                                        .sync = ClcSyncPresets::Fast().genRefSync(),
                                                        .compression = ClcCompressPresets::None().genRefComp(),
                                                        .reuse = false,
                                                        .useFixedPrecision = false,
                                                        .partitionSize = 512,
                                                        .fixedPrecisionNeg = 1,
                                                        .useReturnMapSkip = false,
                                                        .returnMapMaxDegree = 10,
                                                },
                                        .sa = {.use = false,
                                               .appliedTermsCount = 8,
                                               .validatedTermsCount = 1,
                                               .epsilonPower = -5,
                                               .useTileSa = false,
                                               .tileSaDegree = 8,
                                               .tileSaEpsilonPower = -5.0f},
                                        .mpa = ClcApproxPresets::UltraFast().genMPA(),
                                        .perturb = {.maxIteration = 300,
                                                    .decimalizeIterationMethod = FrtDecimalizeIterationMethod::LOG_LOG,
                                                    .autoMaxIteration = true,
                                                    .interiorDetectRadiusPower = 7,
                                                    .autoIterationMultiplier = 100,
                                                    .absoluteIterationMode = false,
                                                    .autoExtendMaxIteration = false,
                                                    .autoExtendEscapePercent = 0.05f,
                                                    .autoExtendMaxSteps = 12}},
                .render = {.display = RndDisplayPresets::High().genDisplay(),
                           .computeShader = RndComputePresets::None().genComputeShader()},
                .shader = {.palette = ShdPalettePresets::Classic1().genPalette(),
                           .stripe = ShdStripePresets::Disabled().genStripe(),
                           .surface = ShdSurfacePresets::Disabled().genSurface(),
                           .color = ShdColorPresets::Disabled().genColor(),
                           .fog = ShdFogPresets::Disabled().genFog(),
                           .bloom = ShdBloomPresets::Disabled().genBloom(),
                           .noiseReduction = {.use = true, .similarCountThreshold = 2, .differenceThreshold = 0.1f},
                           .fractal3D = {.use = false,
                                         .altitude = 85,
                                         .rotation = 0,
                                         .distance = 1,
                                         .baseIteration = 0,
                                         .depthDivisor = 10.f}

                },
                .video = {.data = {.defaultZoomIncrement = 2, .isStatic = false},
                          .animation = {.overZoom = 2, .showText = true, .mps = 1},
                          .exportation = {.fps = 60, .bitrate = 9000}},
                .explore = {.autoMoveCursorToCenter = false,
                            .locator = {.burst = false},
                            .periodPredictor = {}}};
#endif
    }
} // namespace merutilm::rff2

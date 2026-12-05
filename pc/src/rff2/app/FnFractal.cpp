//
// Created by Merutilm on 2025-05-14.
// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-25, 2026-11-26, 2026-11-27, 2026-11-28, 2026-12-04
//

#include "FnFractal.hpp"

#include "../mb/Perturbator.h"
#include "../util/ImGuiUtils.hpp"
#include "../util/Utilities.h"
#include "FnExplore.hpp"
#include "RFF2.hpp"
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"

namespace merutilm::rff2 {

    void FnFractal::reference(RFF2 &app) {

        auto &frt = app.getSettings().fractal;

        static bool mpfInit = false;
        static mpf_t t;
        if (!mpfInit) {
            mpf_init(t);
            mpfInit = true;
        }

        static std::string real = frt.reference.center.real.to_string();
        static std::string imag = frt.reference.center.imag.to_string();
        static double logZoom = frt.general.logZoom;
        static std::string realCache = real;
        static std::string imagCache = imag;
        static double logZoomCache = logZoom;
        static bool locationChanged = false;

        ImGuiUtils::BeginSettings("Reference");

        ImGui::InputText("Real", &realCache);
        if (ImGui::IsItemDeactivatedAfterEdit()) {


            if (mpf_set_str(t, realCache.data(), 10) == 0) {
                mpf_abs(t, t);
                if (mpf_cmp_d(t, Constants::Fractal::MAX_LOC_LEN) < 0) {
                    real = realCache;
                    locationChanged = true;
                } else {
                    realCache = real;
                }
            } else {
                realCache = real;
            }
        }
        ImGuiUtils::HelpMarker("Sets the real part of center.");

        ImGui::InputText("Imag", &imagCache);
        if (ImGui::IsItemDeactivatedAfterEdit()) {

            if (mpf_set_str(t, imagCache.data(), 10) == 0) {
                mpf_abs(t, t);
                if (mpf_cmp_d(t, Constants::Fractal::MAX_LOC_LEN) < 0) {
                    imag = imagCache;
                    locationChanged = true;
                } else {
                    imagCache = imag;
                }
            } else {
                imagCache = imag;
            }
        }
        ImGuiUtils::HelpMarker("Sets the imaginary part of center.");


        if (ImGui::InputDouble("Log Zoom", &logZoomCache)) {
            logZoom = std::max(logZoomCache, Constants::Fractal::ZOOM_MIN);
            locationChanged = true;
        }
        ImGuiUtils::HelpMarker("Sets the log scale of zoom.");

        if (ImGui::Button("Load Current Location", ImVec2(-FLT_MIN, 0))) {
            real = frt.reference.center.real.to_string();
            imag = frt.reference.center.imag.to_string();
            logZoom = frt.general.logZoom;
            realCache = real;
            imagCache = imag;
            logZoomCache = logZoom;
            locationChanged = false;
        }
        if (ImGui::Button("Apply Location Changes", ImVec2(-FLT_MIN, 0))) {
            const int64_t exp10 = Perturbator::getExp10WithSettings(frt.reference, logZoom);
            if (locationChanged) {
                frt.reference.center = fixed_point_complex(real, imag, exp10);
                frt.general.logZoom = logZoom;
                app.getRequests().requestRecompute();
                locationChanged = false;
            }
        }
        ImGui::Checkbox("Reuse Reference", &frt.reference.reuse);
        ImGuiUtils::HelpMarker("Sets the reuse reference method.");

        ImGui::Checkbox("Use Fixed Precision", &frt.reference.useFixedPrecision);
        if (frt.reference.useFixedPrecision &&
            ImGui::InputScalar("Fixed Precision", ImGuiDataType_S64, &frt.reference.fixedPrecisionNeg)) {
            frt.reference.fixedPrecisionNeg = std::max(static_cast<int64_t>(1), frt.reference.fixedPrecisionNeg);
        }
        if (ImGui::InputScalar("Reference Partition Size", ImGuiDataType_U32,
                          &frt.reference.partitionSize)) {
            frt.reference.partitionSize = std::max(frt.reference.partitionSize, static_cast<uint32_t>(128));
        }
        ImGuiUtils::HelpMarker("the interval between checkpoints, stored with arbitrary precision, used to find a nucleus that matches the current period.");
        ImGui::InputScalar("Minimum Reference Compressor Unit's Size", ImGuiDataType_U32,
                           &frt.reference.compression.minCompressSize);
        ImGuiUtils::HelpMarker(
                "When compressing references, sets the minimum amount of references to compress at one time.\n"
                "Reference compression slows down the calculation but frees up memory space.\n"
                "If enabled, Generating MP-Approximation Table also use compression and acceleration if possible.\n"
                "Depending on the reference orbit, memory usage may the same or decrease compared to when it is "
                "unused.\n"
                "set 0 to disable.");


        ImGui::InputScalar("Reference Compression Threshold", ImGuiDataType_U8,
                           &frt.reference.compression.compressionThresholdPower);
        ImGuiUtils::HelpMarker(
                "When compressing references, sets the negative exponents of ten of minimum error to be considered "
                "equal.\n"
                "Reference compression slows down the calculation but frees up memory space.\n"
                "If enabled, Generating MP-Approximation Table also use compression and acceleration if possible.\n"
                "Depending on the reference orbit, memory usage may the same or decrease compared to when it is "
                "unused.\n"
                "set 0 to disable.");

        if (ImGui::InputScalar("Reference Synchronization Interval", ImGuiDataType_U32,
                               &frt.reference.sync.referenceSynchronizationInterval)) {
            frt.reference.sync.referenceSynchronizationInterval =
                    std::max(frt.reference.sync.referenceSynchronizationInterval, 1u);
        }
        ImGuiUtils::HelpMarker(
                "Sets the synchronization interval between the reference array\n"
                "and arbitrary-precision operation when calculating references. When the value is small,\n"
                "it guarantees high quality but is slow because the synchronization happens every iterations.\n"
                "when the value is high, resulting lower quality but is faster. single-precision reference "
                "synchronization interval is divided by 4.  set 1 to fully sync.");

        ImGui::InputScalar("Reference Synchronization Radius", ImGuiDataType_U8,
                           &frt.reference.sync.referenceSynchronizationRadiusPower);
        ImGuiUtils::HelpMarker(
                "If only the Reference Synchronization Interval is set,\n"
                "when the periodic point is reached and it is not a multiple of its value,\n"
                "the calculation will be resulted so weird due to significant mismatch with\n"
                "arbitrary-precision operations caused by precision loss. This setting determines within the "
                "radius : \n"
                "10^(-value) from the origin to be considered the periodic point.\n"
                "set 0 to fully sync.");

        ImGui::Checkbox("Parallel reference calculation", &frt.reference.useParallelRefCalculation);
        ImGuiUtils::HelpMarker("Sets whether or not the reference calculation should be parallel.\n"
                               "It is effective for deep-zoom.");

        ImGui::Checkbox("Use Return-Map Series Skip", &frt.reference.useReturnMapSkip);
        ImGuiUtils::HelpMarker(
                "Accelerates reference orbit calculation on deep nested-period locations by jumping across\n"
                "repeated periodic cycles with a high-precision return-map Taylor polynomial.\n"
                "Automatically falls back to standard iteration whenever error bounds are not met.");
        if (!frt.reference.useReturnMapSkip)
            ImGui::BeginDisabled();
        if (ImGui::InputScalar("Return-Map Max Degree", ImGuiDataType_U8, &frt.reference.returnMapMaxDegree)) {
            frt.reference.returnMapMaxDegree = std::clamp(frt.reference.returnMapMaxDegree,
                                                          FrtReferenceSettings::MIN_RETURN_MAP_DEGREE,
                                                          FrtReferenceSettings::MAX_RETURN_MAP_DEGREE);
        }
        ImGuiUtils::HelpMarker("Maximum polynomial degree for Return-Map Series Skip (2 to 96, default: 10).");
        if (!frt.reference.useReturnMapSkip)
            ImGui::EndDisabled();
        ImGuiUtils::EndSettings();
    }
    void FnFractal::iterations(RFF2 &app) {

        ImGuiUtils::BeginSettings("Iterations");

        auto &calc = app.getSettings().fractal;
        static std::string maxIterStr;
        maxIterStr = itt::u128tostr(calc.perturb.maxIteration);
        if (ImGui::InputText("Max Iteration", &maxIterStr)) {
            calc.perturb.maxIteration = itt::strtou128(maxIterStr);
        }


        ImGuiUtils::HelpMarker("Set maximum iteration. It is disabled when Auto iteration is enabled.");


        ImGui::InputScalar("Auto Iteration Multiplier", ImGuiDataType_U16, &calc.perturb.autoIterationMultiplier);
        ImGuiUtils::HelpMarker("Set auto iteration multiplier. It is disabled when Auto iteration is disabled.");

        ImGui::Checkbox("Auto-Extend Max Iteration (GPU)", &calc.perturb.autoExtendMaxIteration);
        ImGuiUtils::HelpMarker(
                "Automatically doubles Max Iteration on the GPU when pixels are still actively escaping\n"
                "near the current iteration limit (useful when zooming in with Reuse Reference or into dense spirals).");
        if (!calc.perturb.autoExtendMaxIteration)
            ImGui::BeginDisabled();
        if (ImGui::InputFloat("Auto-Extend Escape Threshold (%)", &calc.perturb.autoExtendEscapePercent, 0.01f, 0.1f,
                              "%.4f")) {
            calc.perturb.autoExtendEscapePercent = std::clamp(calc.perturb.autoExtendEscapePercent, 0.0001f, 50.0f);
        }
        ImGuiUtils::HelpMarker(
                "Minimum percentage of frame pixels escaping in the top 25% of iterations required to trigger\n"
                "another 2x extension (smaller extends further; larger stops earlier).");
        if (ImGui::InputScalar("Auto-Extend Max Doublings", ImGuiDataType_U16, &calc.perturb.autoExtendMaxSteps)) {
            calc.perturb.autoExtendMaxSteps =
                    std::clamp<uint16_t>(calc.perturb.autoExtendMaxSteps, 1u, 30u);
        }
        ImGuiUtils::HelpMarker("Maximum number of 2x extensions per frame (1 to 30, default: 12 = up to 4096x).");
        if (!calc.perturb.autoExtendMaxIteration)
            ImGui::EndDisabled();

        if (ImGui::InputDouble("Set Bailout", &calc.general.bailout, 0.0, 0.0, "%.10g")) {
            calc.general.bailout = std::clamp(calc.general.bailout, Constants::Fractal::BAILOUT_MIN,
                                              Constants::Fractal::BAILOUT_MAX);
        }
        ImGuiUtils::HelpMarker("Sets the bailout radius (2.001 to 1e300).");


        ImGui::InputScalar("Interior Detection Threshold", ImGuiDataType_U8, &calc.perturb.interiorDetectRadiusPower);
        ImGuiUtils::HelpMarker("Set the interior detection threshold. It calculates the distance between the "
                               "previous and current z at the periodic point.\n"
                               "if the distance is smaller than \"10^-value\", this pixel is set to interior and "
                               "all subsequent iterations are skipped. Set 0 to disable it.");

        ImGui::Checkbox("Smooth Iteration", &calc.perturb.smoothIteration);
        ImGuiUtils::HelpMarker("Sets smooth iterations.");
        ImGuiUtils::EndSettings();
    }
    void FnFractal::sa(RFF2 &app) {

        ImGuiUtils::BeginSettings("Series Approximation");

        auto &[use, appliedTermsCount, validatedTermsCount, epsilonPower, useTileSa, tileSaDegree, tileSaEpsilonPower] =
                app.getSettings().fractal.sa;
        ImGui::Checkbox("Use", &use);

        if (!use)
            ImGui::BeginDisabled();

        if (ImGui::InputScalar("Applied Terms", ImGuiDataType_U16, &appliedTermsCount)) {
            appliedTermsCount = std::clamp(appliedTermsCount, static_cast<uint16_t>(1), static_cast<uint16_t>(1024));
        }
        ImGuiUtils::HelpMarker("Set the number of terms to approximate the orbit in the first iteration.");


        if (ImGui::InputScalar("Validated Terms Count", ImGuiDataType_U16, &validatedTermsCount)) {
            validatedTermsCount =
                    std::clamp(validatedTermsCount, static_cast<uint16_t>(1), static_cast<uint16_t>(1024));
        }
        ImGuiUtils::HelpMarker(
                "Set the number of terms for the escape condition when generating the series approximation.");

        ImGui::InputFloat("Precision Level", &epsilonPower);
        ImGuiUtils::HelpMarker("Useful for glitch reduction. if this value is small,\n"
                               "The fractal will be rendered glitch-less but slow,\n"
                               "and is large, It will be fast, but maybe shown visible glitches.");

        FnExplore::regenerateApprox(app);

        if (!use)
            ImGui::EndDisabled();

        ImGui::Separator();
        ImGui::Checkbox("Use GPU Tile-Local SA", &useTileSa);
        ImGuiUtils::HelpMarker(
                "Computes a per-16x16-tile unit-scaled Series Approximation with 4-corner probe validation on the GPU\n"
                "to skip shared exterior and interior iterations across smooth valleys and spirals.");

        if (!useTileSa)
            ImGui::BeginDisabled();
        if (ImGui::InputScalar("Tile SA Degree", ImGuiDataType_U8, &tileSaDegree)) {
            tileSaDegree = std::clamp(tileSaDegree, static_cast<uint8_t>(4), static_cast<uint8_t>(12));
        }
        ImGuiUtils::HelpMarker("Polynomial degree per 16x16 tile (4 to 12, default: 8).");

        if (ImGui::InputFloat("Tile SA Precision Level", &tileSaEpsilonPower)) {
            tileSaEpsilonPower = std::clamp(tileSaEpsilonPower, -12.f, -2.f);
        }
        ImGuiUtils::HelpMarker("Relative 4-corner validation tolerance 10^value (-12 to -2, default: -5).\n"
                               "More negative values are stricter; less negative values skip further.");
        if (!useTileSa)
            ImGui::EndDisabled();

        ImGuiUtils::EndSettings();
    }
    void FnFractal::mpa(RFF2 &app) {

        ImGuiUtils::BeginSettings("MP-Approximation");
        auto &[minSkipReference, maxMultiplierBetweenLevel, epsilonPower, useAt] =
                app.getSettings().fractal.mpa;

        if (ImGui::InputScalar("Min Skip Reference", ImGuiDataType_U16, &minSkipReference)) {
            minSkipReference = std::max(minSkipReference, static_cast<uint16_t>(4));
        }
        ImGuiUtils::HelpMarker("Set minimum skipping reference iteration when creating a table.");

        if (ImGui::InputScalar("Max Multiplier Between Level", ImGuiDataType_U8, &maxMultiplierBetweenLevel)) {
            maxMultiplierBetweenLevel = std::max(maxMultiplierBetweenLevel, static_cast<uint8_t>(2));
        }
        ImGuiUtils::HelpMarker(
                "Set maximum multiplier between adjacent skipping levels.\n"
                "This means the maximum multiplier of two adjacent periods for the new period that inserts between "
                "them,\n"
                "So the multiplier between the two periods may in the worst case be the square of this.");

        if (ImGui::InputFloat("Precision Level", &epsilonPower)) {
            epsilonPower = std::clamp(epsilonPower, -15.f, -1.f);
        }
        ImGuiUtils::HelpMarker(
                "Set the precision level based on powers of ten (epsilon).\n"
                "Useful for glitch reduction. you can set this value -15 to -1. if this value is small (-15),\n"
                "The fractal will be rendered glitch-less but slow,\n"
                "and is large (-1), It will be fast, but maybe shown visible glitches.");

        ImGui::Checkbox("Use Approximation Transform (AT)", &useAt);
        ImGuiUtils::HelpMarker(
                "Skips periodic cycles near minibrots via a quadratic return map (w_{i+1} = w_i^2 + c_w)\n"
                "without reference-orbit or table lookups. Adapted from FractalShark\n"
                "(https://github.com/mattsaccount364/FractalShark, GPL-3.0).");

        FnExplore::regenerateApprox(app);
        ImGuiUtils::EndSettings();
    }

    void FnFractal::automaticIterations(RFF2 &app) {
        ImGui::Checkbox("Auto Iterations", &app.getSettings().fractal.perturb.autoMaxIteration);
    }
    void FnFractal::absoluteIterationMode(RFF2 &app) {
        ImGui::Checkbox("Absolute Iteration Mode", &app.getSettings().fractal.perturb.absoluteIterationMode);
    }


} // namespace merutilm::rff2

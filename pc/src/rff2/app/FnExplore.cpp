//
// Created by Merutilm on 2025-05-16.
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-26, 2026-11-28
// Modified by GPT-6 on 2026-12-18, 2026-12-19, 2026-12-21, 2026-12-23, 2026-12-24
//

#include "FnExplore.hpp"

#include <algorithm>
#include <cmath>
#include <format>

#include <cassert>
#include "../util/ImGuiUtils.hpp"
#include "../util/Utilities.h"

#include "../mb/MB2Locator.hpp"

namespace merutilm::rff2 {


    void FnExplore::recompute(RFF2 &app) {
        const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * .5f;
        if (ImGui::Button("Recompute", {half, 0})) {
            return app.getRequests().requestRecompute();
        }
    }
    void FnExplore::regenerateApprox(RFF2 &app) {
        if (ImGui::Button("Regenerate Approximation", ImVec2(-FLT_MIN, 0))) {
            return app.getRequests().requestRecompute(RecomputeMode::APPROX);
        }
    }
    void FnExplore::reset(RFF2 &app) {

        if (ImGui::Button("Reset", ImVec2(-FLT_MIN, 0))) {
            app.getRequests().requestDefaultSettings();
            app.getRequests().requestResize(app.rootWindowContext->getSwapchain().getSwapchainExtent());

            app.getRequests().requestShader();
            app.getRequests().requestRecompute();
        }
    }
    void FnExplore::cancelRender(RFF2 &app) {
        if (ImGui::Button("Cancel", ImVec2(-FLT_MIN, 0))) {
            app.getState().cancel();
        }
    }
    void FnExplore::moveCursorToCenter(RFF2 &app) {
        if (ImGui::Checkbox("Auto Move Cursor To Center", &app.getSettings().explore.autoMoveCursorToCenter) &&
            app.getSettings().explore.autoMoveCursorToCenter) {
            app.moveCursorToCenter();
        }
    }

    void FnExplore::reuseReference(RFF2 &app) {
        auto &frt = app.getSettings().fractal;
        ImGui::Checkbox("Reuse Reference", &frt.reference.reuse);
    }

    void FnExplore::moveToCenter(RFF2 &app) {
        const MB2RenderDataBase *renderData = app.getCurrentRenderData();
        auto &frt = app.getSettings().fractal;
        const bool disable = !renderData || !renderData->getReference();
        if (disable)
            ImGui::BeginDisabled();
        if (!frt.reference.reuse && ImGui::Button("Move To Center", ImVec2(-FLT_MIN, 0))) {
            assert(renderData->getReference());
            const int64_t exp10 = Perturbator::getExp10WithSettings(frt.reference, renderData->getReference()->logZoom);
            const fixed_point_complex off = MB2Locator::calcCenterOffset(*renderData->getReference());
            fixed_point_complex center = frt.reference.center.create_variant(exp10);
            fixed_point_complex::add(center, center, off);
            frt.reference.center = std::move(center);
            app.getRequests().requestRecompute();
        }
        if (disable)
            ImGui::EndDisabled();
    }


    void FnExplore::goToOriginalReference(RFF2 &app) {

        MB2RenderDataBase *renderData = app.getCurrentRenderData();

        auto &frt = app.getSettings().fractal;

        const bool disable = !renderData || !renderData->getReference();
        if (disable)
            ImGui::BeginDisabled();
        if (frt.reference.reuse && ImGui::Button("Go to Original Reference", ImVec2(-FLT_MIN, 0))) {
            assert(renderData->getReference());
            const double startTime = app.rootWindowContext->getWindow()->getTime();
            frt.reference.center = renderData->getReference()->center;
            frt.general.logZoom = renderData->getReference()->logZoom;

            if (renderData->translate(frt.general.logZoom, renderData->getReference()->dcMax,
                                      app.getSettings().fractal.perturb, frt.reference.center,
                                      app.getFnSeriesApprox(startTime)) == RFFResult::SUCCESS) {
                app.getRequests().requestRecompute();
            } else {
                vkh::logger::log_err("Please do not try to use incomplete Reference.");
            }
        }
        if (disable)
            ImGui::EndDisabled();
    }

    void FnExplore::locateCenteredReference(RFF2 &app) {

        auto data = app.getCurrentRenderData();
        Settings &settings = app.getSettings();

        const bool disable = !data || !data->getReference();
        if (disable)
            ImGui::BeginDisabled();

        if (!settings.fractal.reference.reuse && ImGui::Button("Locate Centered Reference", ImVec2(-FLT_MIN, 0))) {
            ParallelRenderState &state = app.getState();

            auto options = settings.explore.locator;
            options.fastEstimate = false;
            state.createThread([&app, data, &settings, options] {
                const double startTime = app.rootWindowContext->getWindow()->getTime();

                MB2Locator locator(app.getState(), *data, options, app.getFnFindingMBCenter(startTime));
                const std::optional<MB2LocateResult> result = locator.locate();
                if (result == std::nullopt)
                    return;

                FractalSettings frt = settings.fractal;
                frt.reference.center = result->center;
                frt.general.logZoom = result->logZoom;
                const dex dcMax = app.calcDcMax(frt.general.logZoom, settings.render.display.clarityMultiplier);
                const int64_t refExp10 = Perturbator::getExp10WithSettings(frt.reference, frt.general.logZoom);
                if (app.createAppropriateRenderData(settings.render.computeShader.use,
                                                    settings.render.computeShader.useFp64, frt.general.logZoom,
                                                    startTime, frt, dcMax, refExp10,
                                                    data->getReference()->length()) == RFFResult::SUCCESS) {

                    settings.fractal.reference.reuse = true;
                    app.getRequests().requestRecompute();
                }
            });
        }
        if (disable)
            ImGui::EndDisabled();
    }

    void FnExplore::locateMinibrot(RFF2 &app) {

        Settings &settings = app.getSettings();
        const MB2RenderDataBase *data = app.getCurrentRenderData();
        if (!settings.fractal.reference.reuse && ImGuiUtils::SectionHeader("Minibrot")) {

            auto &explore = settings.explore;
            auto &options = explore.locator;
            ImGui::Checkbox("Fast estimate", &options.fastEstimate);
            ImGuiUtils::HelpMarker("Reuse the displayed orbit to estimate the center and zoom.\n"
                                   "Search within 30% of the view width and height from the center.\n"
                                   "A nearby minibrot can have a different period.\n"
                                   "If the first correction is out of range, the search can extend the orbit without a step limit.\n"
                                   "Refining that period with STMS may take several seconds or longer.\n"
                                   "Unsupported views and failed checks use the standard locator.");
            ImGui::Checkbox(options.fastEstimate ? "Burst-locate (fallback)###Burst-locate" : "Burst-locate###Burst-locate",
                            &options.burst);
            ImGuiUtils::HelpMarker("It significantly increases locate speed at the expense of stability.");

            ImGui::Checkbox("Custom Locate Zoom", &explore.useLocateZoomFactor);
            ImGuiUtils::HelpMarker("Keep the located center and choose how far to zoom.\n"
                                   "1.0 keeps the current Log Zoom. 2.0 uses the full minibrot zoom.\n"
                                   "1.5 stops halfway. From Log Zoom 100 to 200, it stops at 150.\n"
                                   "Use the slider or type a value from 1.0 to 2.0 below it.");
            if (explore.useLocateZoomFactor) {
                constexpr double start = 1.0, end = 2.0;
                ImGui::SetNextItemWidth(-FLT_MIN);
                ImGui::SliderScalar("##LocateZoom", ImGuiDataType_Double, &explore.locateZoomFactor, &start, &end,
                                    "Zoom position  %.3f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.0f);
                if (ImGui::InputDouble("##LocateZoomValue", &explore.locateZoomFactor, 0., 0., "%.12g"))
                    explore.locateZoomFactor = std::clamp(explore.locateZoomFactor, start, end);
                ImGui::SameLine();
                ImGui::Text("%.1f%% to minibrot", (explore.locateZoomFactor - start) * 100.);
            }

            ImGui::BeginDisabled(!data || !data->getReference());
            if (ImGui::Button("Locate Minibrot", ImVec2(-FLT_MIN, 0))) {

                app.getState().cancel();
                const double startZoom = settings.fractal.general.logZoom;
                const double progress = explore.useLocateZoomFactor ? explore.locateZoomFactor - 1.0 : 1.0;
                const double clarity = settings.render.display.clarityMultiplier;
                const double viewWidth = app.calcIterationBufferWidth(settings) / clarity;
                const double viewHeight = app.calcIterationBufferHeight(settings) / clarity;
                app.getState().createThread([&app, data, &settings, options, viewWidth, viewHeight, startZoom, progress] {
                    const auto ref = data->getReference();

                    if (ref == nullptr) {
                        vkh::logger::log_err("Please wait until the calculation is complete.");
                        return;
                    }

                    const double startTime = app.rootWindowContext->getWindow()->getTime();

                    MB2Locator locator(app.getState(), *data, options, app.getFnFindingMBCenter(startTime));
                    const std::optional<MB2LocateResult> result = locator.locate(viewWidth, viewHeight);

                    if (!result || app.getState().interruptRequested()) {
                        vkh::logger::log("Locate Minibrot Cancelled.");
                        return;
                    }

                    settings.fractal.reference.center = result->center;
                    settings.fractal.general.logZoom = progress == 1.0 ? result->logZoom
                                                                      : std::lerp(startZoom, result->logZoom, progress);
                    app.getRequests().requestRecompute();
                });
            }
            ImGui::EndDisabled();
        }
    }

    void FnExplore::advancedPrecision(RFF2 &app) {
        auto &options = app.getSettings().explore.locator;
        auto input = [](const char *label, int &digits, const char *help) {
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.f);
            if (ImGui::InputInt(label, &digits, 1, 32))
                digits = std::clamp(digits, 0, ExpLocatorSettings::MAX_EXTRA_DIGITS);
            ImGuiUtils::HelpMarker(help);
        };

        ImGui::TextDisabled("Extra decimal digits (0-%d)", ExpLocatorSettings::MAX_EXTRA_DIGITS);
        input("AOML", options.aomlExtraDigits,
              "Refine the center returned by Fast estimate. Long periods can take longer.\n"
              "The standard locator keeps its usual precision.");
        input("JGMN", options.jgmnExtraDigits,
              "Increase precision for the initial center, Next fold and minibrot searches.\n"
              "Set this before opening Julia Navigator.");
        input("J-PRO", options.jproExtraDigits,
              "Increase precision for predicting parallel reference intervals.\n"
              "Set this before opening Julia Navigator. Requires a J-PRO plan.");
        if (ImGui::Button("Reset extra digits", ImVec2(-FLT_MIN, 0)))
            options.aomlExtraDigits = options.jgmnExtraDigits = options.jproExtraDigits = 0;
    }

    void FnExplore::periodPredictor(RFF2 &app) {
        ImGui::PushID("Minibrot Period Predictor");

        auto &pred = app.getSettings().explore.periodPredictor;
        const MB2RenderDataBase *data = app.getCurrentRenderData();
        const bool hasRef = data != nullptr && data->getReference() != nullptr;

        ImGui::Checkbox("Predict On Reuse-Ref Zoom", &pred.autoPredictOnReuseZoom);
        ImGuiUtils::HelpMarker(
                "Automatically predicts the minibrot period in the current view when zooming or panning\n"
                "with Reuse Reference enabled, using perturbation ball arithmetic.");

        ImGui::Checkbox("Use MPA Acceleration", &pred.useMpaAcceleration);
        ImGuiUtils::HelpMarker(
                "Accelerates ball-method period prediction using the existing MP-Approximation table.");

        ImGui::Checkbox("Auto Update Max Iteration", &pred.autoUpdateMaxIteration);
        ImGuiUtils::HelpMarker(
                "When Reuse Reference and Auto Iterations are enabled, adjusts Max Iteration\n"
                "(raising on zoom-in or lowering on zoom-out) based on the predicted period.");

        ImGui::Checkbox("Refine Center & Zoom (Newton)", &pred.refineWithNewton);
        ImGuiUtils::HelpMarker(
                "Refines the predicted minibrot center and scale via perturbation Newton-Raphson.");

        ImGui::Checkbox("Right-Click Predict Feature", &pred.rightClickPredict);
        ImGuiUtils::HelpMarker(
                "Right-click on the fractal view to predict the minibrot period around the clicked point.");

        if (ImGui::InputFloat("Search Radius Scale", &pred.searchRadiusScale, 0.1f, 1.0f, "%.2f")) {
            pred.searchRadiusScale = std::clamp(pred.searchRadiusScale, 0.01f, 100.0f);
        }
        ImGuiUtils::HelpMarker(
                "Search disk radius as a multiple of the current view radius (dcMax).\n"
                "Smaller values target deeper features near the center; larger values search wider.");

        ImGui::InputScalar("Max Search Period", ImGuiDataType_U64, &pred.maxSearchPeriod);
        ImGuiUtils::HelpMarker(
                "Maximum period to search.\n"
                "Set 0 for Auto: max(Max Iteration, 64 * Reference Period, 10,000,000).");

        ImGui::InputScalar("Auto Predict Time Limit (ms)", ImGuiDataType_U32, &pred.autoPredictTimeLimitMs);
        ImGuiUtils::HelpMarker(
                "Time limit in milliseconds for automatic prediction during Reuse-Ref zoom (0 = unlimited).\n"
                "Manual Predict button and Right-Click always run without a time limit.");

        if (!hasRef)
            ImGui::BeginDisabled();
        if (ImGui::Button("Predict Minibrot Period", ImVec2(-FLT_MIN, 0))) {
            app.predictPeriodAtViewCenterAsync();
        }
        if (!hasRef)
            ImGui::EndDisabled();

        const MB2PeriodPredictionResult res = app.getPeriodPrediction();
        switch (res.status) {
            using enum MB2PeriodPredictionStatus;
            case IDLE:
                ImGui::TextDisabled("Status : Idle");
                break;
            case RUNNING:
                ImGui::TextUnformatted("Status : Predicting...");
                break;
            case FOUND:
                ImGui::Text("Predicted Period : %s", Utilities::formatThousands(res.period).c_str());
                if (res.hasZoomEstimate) {
                    ImGui::Text("Estimated Log Zoom : %.2f", res.estimatedLogZoom);
                }
                ImGui::Text("Time : %.2f ms (%llu steps, %llu MPA skips)", res.elapsedMs,
                            static_cast<unsigned long long>(res.stepsTaken),
                            static_cast<unsigned long long>(res.mpaSkips));
                if (pred.refineWithNewton) {
                    ImGui::Text("Newton : %s (%u iters)", res.newtonConverged ? "Converged" : "Approximate",
                                res.newtonIterations);
                }
                break;
            case ESCAPED:
                ImGui::Text("Status : Escaped (%.2f ms, %llu steps)", res.elapsedMs,
                            static_cast<unsigned long long>(res.stepsTaken));
                break;
            case MAX_PERIOD_REACHED:
                ImGui::Text("Status : Max period reached (%s, %.2f ms)",
                            Utilities::formatThousands(res.searchedMaxPeriod).c_str(), res.elapsedMs);
                break;
            case TIMED_OUT:
                ImGui::Text("Status : Auto limit reached at %s (%.0f ms)",
                            Utilities::formatThousands(res.reachedPeriod).c_str(), res.elapsedMs);
                break;
            case CANCELLED:
                ImGui::TextDisabled("Status : Cancelled");
                break;
            case NO_REFERENCE:
                ImGui::TextDisabled("Status : No reference available");
                break;
        }

        const bool canApplyCenter = hasRef && res.status == MB2PeriodPredictionStatus::FOUND && res.hasCenterEstimate;
        if (!canApplyCenter)
            ImGui::BeginDisabled();
        if (ImGui::Button("Move To Predicted Center", ImVec2(-FLT_MIN, 0))) {
            app.applyPredictedMinibrot(false);
        }
        if (!canApplyCenter)
            ImGui::EndDisabled();

        const bool canApplyZoom = canApplyCenter && res.hasZoomEstimate;
        if (!canApplyZoom)
            ImGui::BeginDisabled();
        if (ImGui::Button("Zoom To Predicted Minibrot", ImVec2(-FLT_MIN, 0))) {
            app.applyPredictedMinibrot(true);
        }
        if (!canApplyZoom)
            ImGui::EndDisabled();

        ImGui::PopID();
    }

} // namespace merutilm::rff2

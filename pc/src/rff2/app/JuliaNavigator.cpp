//
// Modified by GPT-6 on 2026-12-21, 2026-12-23, 2026-12-24
//

// SPDX-License-Identifier: GPL-3.0-only
#include "../mb/JuliaNavigator.hpp"
#include "../mb/JuliaReference.hpp"
#include "../io/RFFLocationBinary.hpp"
#include "../util/ImGuiUtils.hpp"
#include "FnExplore.hpp"
#include "IOUtilities.h"
#include "imgui_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <future>
#include <utility>

namespace merutilm::rff2 {
    namespace {
        using Page = JuliaNavigator::Page;
        using Point = JuliaNavigator::Point;
        constexpr int resolution = 480;

        struct JuliaView {
            Page page;
            Point mid{};
            double span = page ? page->overviewSpan() : 0.;
            std::vector<float> pixels;
            std::optional<size_t> fromSite;
            std::shared_ptr<const JuliaPreview> projection;

            const JuliaPreview &pattern() const { return projection ? *projection : *page; }
        };

        struct JuliaDestination {
            JuliaLocation location;
            std::optional<double> fold;
            bool initial = false;
            double transferZoom = location.zoom;
            std::string branch;

            double logZoom(double position) const {
                return fold ? std::lerp(*fold, location.zoom, position - 1.) : transferZoom;
            }
        };

        struct JuliaUpdate {
            JuliaView view;
            std::optional<JuliaDestination> center;
        };

        // Original preview palette for Julia Navigator, RFF_Ultra, GPL-3.0. See NOTICE.
        ImU32 juliaColor(float n) {
            constexpr float at[] = {0, .6f, 2, 4, 7, 10, 15, 22, 33, 50, 69, 70};
            constexpr int rgb[][3] = {{7, 14, 30},    {12, 25, 49},    {19, 46, 77},    {31, 87, 130},
                                      {39, 150, 172}, {110, 212, 194}, {244, 231, 171}, {255, 162, 96},
                                      {202, 79, 89},  {119, 76, 164},  {219, 200, 249}, {6, 9, 24}};
            int i = 1;
            while (i < 11 && n > at[i])
                ++i;
            float f = (n - at[i - 1]) / (at[i] - at[i - 1]);
            auto channel = [&](int c) { return int(std::lerp(float(rgb[i - 1][c]), float(rgb[i][c]), f)); };
            return IM_COL32(channel(0), channel(1), channel(2), 255);
        }

        struct JuliaPanel {
            struct Zoom {
                Point mid;
                double span;
            };

            struct MainView {
                fixed_point_complex center;
                double logZoom;

                static bool same(const fixed_point_decimal &a, const fixed_point_decimal &b) {
                    if (!a.size || !b.size)
                        return a.size == b.size;
                    const auto na = std::abs(a.size), nb = std::abs(b.size);
                    if ((a.size < 0) != (b.size < 0) || a.exp2div64 + na != b.exp2div64 + nb)
                        return false;
                    const auto n = std::min(na, nb);
                    return mpn_cmp(a.data + (na - n), b.data + (nb - n), n) == 0 &&
                           (na == n || mpn_zero_p(a.data, na - n)) && (nb == n || mpn_zero_p(b.data, nb - n));
                }

                bool matches(const FractalSettings &f) const {
                    return logZoom == f.general.logZoom && same(center.real, f.reference.center.real) &&
                           same(center.imag, f.reference.center.imag);
                }
            };

            ImTextureData stageTexture, previewTexture;
            ImVec2 lastWindowSize{}, lastDisplaySize{};
            std::optional<MainView> paused;
            std::vector<JuliaView> history;
            std::optional<JuliaView> peek;
            size_t stage = 0;
            std::future<JuliaUpdate> task;
            std::chrono::steady_clock::time_point progressAt{};
            std::optional<Zoom> zoomTarget;
            std::optional<JuliaDestination> destination;
            double zoomPosition = 2.;
            bool useJuliaPlan = true;
            bool useJuliaFFT = false;
            std::optional<Point> click;
            std::optional<size_t> chosen;
            std::string status;
            bool markers = true;
            bool cancelled = false;

            bool busy() const { return task.valid() && !zoomTarget; }

            void resetSelection() {
                peek.reset();
                chosen.reset();
                click.reset();
                destination.reset();
                status.clear();
            }

            void clearHistory() {
                paused.reset();
                history.clear();
                stage = 0;
                resetSelection();
            }

            void upload(const JuliaView &view) {
                auto &texture = view.projection ? previewTexture : stageTexture;
                if (!texture.Pixels) {
                    texture.Create(ImTextureFormat_RGBA32, resolution, resolution);
                    texture.UseColors = true;
                    ImGui::RegisterUserTexture(&texture);
                }
                const auto &image = view.pixels;
                std::transform(image.begin(), image.end(), static_cast<ImU32 *>(texture.GetPixels()), juliaColor);
                ImTextureDataQueueUpload(&texture, 0, 0, resolution, resolution);
            }

            void show(size_t index) {
                stage = index;
                resetSelection();
                upload(history[stage]);
            }

            template<class Work>
            void launch(RFF2 &app, std::string message, Work work) {
                constexpr auto progressDelay = std::chrono::milliseconds(250);
                progressAt = std::chrono::steady_clock::now() + progressDelay;
                cancelled = false;
                status = std::move(message);
                auto &state = app.getState();
                std::packaged_task<JuliaUpdate()> job([work = std::move(work), &state] {
                    auto stop = state.stopToken();
                    JuliaUpdate result = work(stop);
                    auto &v = result.view;
                    if (v.page)
                        v.pixels = v.pattern().preview(resolution, v.mid, v.span, stop);
                    if (stop.stop_requested())
                        throw std::runtime_error("Cancelled");
                    return result;
                });
                task = job.get_future();
                state.createThread([job = std::move(job)]() mutable { job(); });
            }

            void poll(RFF2 &app) {
                if (!task.valid() || task.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                    return;
                const auto target = std::exchange(zoomTarget, std::nullopt);
                try {
                    auto result = task.get();
                    if (cancelled) {
                        status = "Cancelled";
                    } else if (target) {
                        auto &view = peek ? *peek : history[stage];
                        view = std::move(result.view);
                        if (!peek)
                            resetSelection();
                        upload(view);
                        zoom(app, target->mid, target->span);
                    } else if (result.center) {
                        destination = std::move(result.center);
                        status = "Minibrot center ready";
                    } else if (result.view.projection) {
                        if (result.view.fromSite != chosen)
                            click.reset();
                        chosen = result.view.fromSite;
                        peek = std::move(result.view);
                        status.clear();
                        upload(*peek);
                    } else {
                        if (!history.empty()) {
                            result.view.fromSite = chosen;
                            history.resize(stage + 1);
                        }
                        history.push_back(std::move(result.view));
                        show(history.size() - 1);
                    }
                } catch (const std::bad_alloc &) {
                    status = "Not enough memory for this period.";
                } catch (const std::exception &err) {
                    status = cancelled ? "Cancelled" : std::string("Could not compute this view. ") + err.what();
                }
            }

            void zoom(RFF2 &app, Point mid, double span) {
                const auto &v = peek ? *peek : history[stage];
                // Accumulate wheel input while the current preview renders.
                if (!zoomTarget && v.mid == mid && v.span == span)
                    return;
                zoomTarget = Zoom{mid, span};
                if (task.valid())
                    return;
                JuliaView next{v.page, mid, span, {}, v.fromSite, v.projection};
                launch(app, {}, [next = std::move(next)](auto) {
                    return JuliaUpdate{next};
                });
            }

            void previewNext(RFF2 &app, size_t site) {
                launch(app, "Previewing next fold...", [page = history[stage].page, site](auto stop) {
                    auto pattern = page->previewNext(site, stop);
                    return JuliaUpdate{{page, {}, pattern->overviewSpan(), {}, site, std::move(pattern)}};
                });
            }

            void locateBranch(RFF2 &app, Page page, size_t site) {
                const bool outgoing = page == history[stage].page;
                launch(app, "Locating minibrot center...", [page = std::move(page), site, outgoing](auto stop) {
                    const auto &target = page->sites().at(site);
                    JuliaDestination dest{page->locate(site, stop), target.zoom};
                    if (outgoing)
                        dest.branch = target.branch;
                    return JuliaUpdate{{}, std::move(dest)};
                });
            }

            void locateStage(RFF2 &app) {
                const auto &v = history[stage];
                if (stage == 0) {
                    const double start = app.getSettings().fractal.general.logZoom;
                    launch(app, "Reading initial minibrot center...", [page = v.page, start](auto) {
                        auto loc = page->initialMinibrot();
                        const double base = std::min(start, loc.zoom);
                        return JuliaUpdate{{}, JuliaDestination{std::move(loc), base, true}};
                    });
                    return;
                }
                // Continuation uses fewer digits, so refine the incoming branch at full locate precision.
                const auto &parent = history[stage - 1].page;
                if (!v.fromSite || *v.fromSite >= parent->sites().size() ||
                    parent->sites()[*v.fromSite].period != v.page->period()) {
                    status = "Missing stage history. Reopen this stage from the previous fold.";
                    return;
                }
                locateBranch(app, parent, *v.fromSite);
            }

            void drawImage(RFF2 &app, float size, bool preview, bool paired) {
                const auto &v = preview ? *peek : history[stage];
                auto &texture = preview ? previewTexture : stageTexture;
                const auto &sites = v.page->sites();
                const auto pos = ImGui::GetCursorScreenPos();
                const ImVec2 end{pos.x + size, pos.y + size};
                const bool readOnly = paired && !preview;
                if (readOnly)
                    ImGui::Dummy({size, size});
                else
                    ImGui::InvisibleButton("##JuliaPreview", {size, size},
                                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
                auto *draw = ImGui::GetWindowDrawList();
                draw->AddImage(texture.GetTexRef(), pos, end);
                draw->PushClipRect(pos, end, true);
                auto ring = [&](Point p, float radius, ImU32 color) {
                    Point delta = (p - v.mid) * (size / v.span);
                    ImVec2 pixel(pos.x + size * .5f + float(delta.real()), pos.y + size * .5f + float(delta.imag()));
                    draw->AddCircle(pixel, radius, IM_COL32(8, 16, 30, 245), 20, 4);
                    draw->AddCircle(pixel, radius, color, 20, 2);
                };
                if (!readOnly && !busy() && !destination && ImGui::IsItemHovered()) {
                    ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
                    const auto &io = ImGui::GetIO();
                    const auto [mid, span] = zoomTarget.value_or(Zoom{v.mid, v.span});
                    const auto cursor =
                            mid + Point(io.MousePos.x - pos.x - size * .5, io.MousePos.y - pos.y - size * .5) *
                                          (span / size);
                    if (ImGui::IsMouseClicked(ImGuiMouseButton_Right))
                        zoom(app, {}, v.pattern().overviewSpan());
                    else if (io.MouseWheel != 0) {
                        const double nextSpan = std::max(.01, span * (io.MouseWheel > 0 ? .6 : 1. / .6));
                        if (nextSpan != span)
                            zoom(app, cursor + (mid - cursor) * (nextSpan / span), nextSpan);
                    } else if (!preview && !zoomTarget && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                        resetSelection();
                        click = cursor;
                        double nearest = 12.;
                        for (size_t i = 0; i < sites.size(); ++i) {
                            double distance = std::abs(sites[i].point - cursor) * size / v.span;
                            if (distance < nearest) {
                                nearest = distance;
                                chosen = i;
                            }
                        }
                    }
                }
                if (markers && !peek)
                    for (const auto &s: sites)
                        ring(s.point, 3.5f, IM_COL32(101, 246, 215, 255));
                if (click && !peek)
                    ring(*click, 9, IM_COL32_WHITE);
                if (chosen && !preview && (!paired || markers))
                    ring(sites[*chosen].point, 5, IM_COL32(255, 185, 64, 255));
                if (paired) {
                    const auto label = preview ? std::format("Preview   /   Stage {}", stage + 2)
                                               : std::format("Stage {}   /   Period {}", stage + 1, v.page->period());
                    const auto text = ImGui::CalcTextSize(label.c_str());
                    draw->AddRectFilled(pos, {pos.x + text.x + 12, pos.y + text.y + 6}, IM_COL32(15, 18, 23, 216));
                    draw->AddText({pos.x + 6, pos.y + 3}, ImGui::GetColorU32(ImGuiCol_Text), label.c_str());
                }
                draw->PopClipRect();
            }

            void transfer(Point point, double span, const char *message, const std::string &branch = {}) {
                try {
                    destination = JuliaDestination{history[stage].page->transfer(point, span), {}};
                    destination->branch = branch;
                    status = message;
                } catch (const std::exception &e) {
                    status = e.what();
                }
            }

            void stageList() {
                auto stageLabel = [&](size_t i) {
                    return std::format("Stage {}   /   Period {}", i + 1, history[i].page->period());
                };
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::BeginCombo("##Stage", stageLabel(stage).c_str())) {
                    for (size_t i = 0; i < history.size(); ++i) {
                        if (ImGui::Selectable(stageLabel(i).c_str(), i == stage) && i != stage)
                            show(i);
                        if (i == stage)
                            ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
            }

            void select(RFF2 &app, float size) {
                if (!peek)
                    stageList();
                else
                    ImGui::Text("Preview   /   Stage %zu", stage + 2);
                const auto &v = history[stage];
                const auto &sites = v.page->sites();
                const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * .5f;
                if (ImGui::Button("Fit all", {half, 0}))
                    zoom(app, {}, (peek ? *peek : v).pattern().overviewSpan());
                ImGui::SameLine();
                if (ImGui::Button("Local", {-FLT_MIN, 0}))
                    zoom(app, {}, 3.);
                if (!peek) {
                    ImGui::Checkbox("Show targets", &markers);
                    ImGui::TextWrapped("Scroll to zoom. Right-click to fit all.");
                } else {
                    ImGui::TextWrapped("Approximate pattern. Scroll on the preview to zoom.");
                }
                if (!peek && ImGuiUtils::SectionHeader("Current stage")) {
                    if (ImGui::Button("Locate stage minibrot", {-FLT_MIN, 0}))
                        locateStage(app);
                    ImGui::SetItemTooltip("Locate the center of this stage without choosing a branch.");
                    if (ImGui::Button("Transfer stage", {half, 0}))
                        transfer({}, v.span, "Stage center ready");
                    ImGui::SetItemTooltip("Use this stage's center at the preview zoom. No branch selection needed.");
                    ImGui::SameLine();
                    ImGui::BeginDisabled(!click);
                    if (ImGui::Button("Transfer click", {-FLT_MIN, 0}))
                        transfer(*click, v.span, "Clicked point ready");
                    ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                        ImGui::SetTooltip("Click anywhere in the image to select a point.");
                }
                if (!ImGuiUtils::SectionHeader(peek ? "Branch" : "Next fold"))
                    return;
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::BeginCombo("##Branch", chosen ? sites[*chosen].branch.c_str() : "Choose branch")) {
                    for (size_t i = 0; i < sites.size(); ++i) {
                        const auto &s = sites[i];
                        auto title = std::format("{}    e{:.2f}", s.branch, s.zoom);
                        if (ImGui::Selectable(title.c_str(), chosen == i)) {
                            if (peek) {
                                if (chosen != i)
                                    previewNext(app, i);
                            } else {
                                resetSelection();
                                chosen = i;
                            }
                        }
                        if (chosen == i)
                            ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                if (chosen) {
                    const auto &s = sites[*chosen];
                    ImGui::TextWrapped("Period %d    /    e%.3f", s.period, s.zoom);
                    if (click && !peek)
                        ImGui::SetItemTooltip("Distance %.2f px", std::abs(*click - s.point) * size / v.span);
                } else {
                    ImGui::TextWrapped("Select a target or choose a branch.");
                }
                ImGui::BeginDisabled(!chosen);
                if (peek) {
                    if (ImGui::Button("Back to targets", {-FLT_MIN, 0})) {
                        peek.reset();
                        status.clear();
                    }
                } else {
                    if (ImGui::Button("Preview next fold", {-FLT_MIN, 0}))
                        previewNext(app, *chosen);
                    ImGui::SetItemTooltip("Compare the next pattern without computing its center.");
                    if (ImGui::Button("Transfer target", {-FLT_MIN, 0})) {
                        const auto &s = sites[*chosen];
                        transfer(s.point, 3. * std::abs(s.point), "Target fold ready", s.branch);
                    }
                }
                if (ImGui::Button("Locate target minibrot", {-FLT_MIN, 0}))
                    locateBranch(app, v.page, *chosen);
                ImGui::EndDisabled();
                ImGui::Separator();
                ImGui::BeginDisabled(stage == 0);
                if (ImGui::Button("Previous fold", {half, 0}))
                    show(stage - 1);
                ImGui::EndDisabled();
                ImGui::SameLine();
                ImGui::BeginDisabled(!chosen);
                if (ImGui::Button("Next fold##advance", {-FLT_MIN, 0})) {
                    if (stage + 1 < history.size() && history[stage + 1].fromSite == chosen)
                        show(stage + 1);
                    else
                        launch(app, "Correcting branch...", [page = v.page, site = *chosen](auto stop) {
                            return JuliaUpdate{{page->advance(site, stop)}};
                        });
                }
                ImGui::EndDisabled();
            }

            void finish(RFF2 &app) {
                const auto &loc = destination->location;
                auto &f = app.getSettings().fractal;
                const auto iterations = std::max(f.perturb.maxIteration, itt::ptb(loc.period) * 16);
                if (!destination->branch.empty())
                    ImGui::Text("Branch %s   /   Period %d", destination->branch.c_str(), loc.period);
                else
                    ImGui::Text("Stage %zu   /   Period %d", stage + 1, loc.period);
                ImGui::Separator();
                if (destination->fold) {
                    constexpr double start = 1., end = 2.;
                    ImGui::Text("%s           e%.4f", destination->initial ? "Start" : "Fold", *destination->fold);
                    ImGui::Text("Minibrot   e%.4f", loc.zoom);
                    ImGui::Spacing();
                    ImGui::TextUnformatted("Custom Locate Zoom");
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    ImGui::SliderScalar("##JuliaZoom", ImGuiDataType_Double, &zoomPosition, &start, &end,
                                        "Zoom position  %.3f", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 6.f);
                    if (ImGui::InputDouble("##JuliaZoomValue", &zoomPosition, 0., 0., "%.12g"))
                        zoomPosition = std::clamp(zoomPosition, start, end);
                    ImGui::SameLine();
                    ImGui::Text("%.1f%% to minibrot", (zoomPosition - 1.) * 100.);
                    const float width = (ImGui::GetContentRegionAvail().x - 2 * ImGui::GetStyle().ItemSpacing.x) / 3;
                    if (ImGui::Button(destination->initial ? "Start" : "Fold", {width, 0}))
                        zoomPosition = 1.;
                    ImGui::SameLine();
                    if (ImGui::Button("Halfway", {width, 0}))
                        zoomPosition = 1.5;
                    ImGui::SameLine();
                    if (ImGui::Button("Minibrot", {-FLT_MIN, 0}))
                        zoomPosition = 2.;
                    ImGui::TextWrapped("Only the zoom changes. The corrected center stays fixed.");
                } else if (loc.zoom > 0.) {
                    ImGui::Text("Transfer zoom   e%.4f", loc.zoom);
                    constexpr double minZoom = 0.;
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    ImGui::SliderScalar("##TransferZoom", ImGuiDataType_Double, &destination->transferZoom,
                                        &minZoom, &loc.zoom, "Log Zoom  %.4f", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 8.f);
                    if (ImGui::InputDouble("##TransferZoomValue", &destination->transferZoom, 0., 0., "%.12g"))
                        destination->transferZoom = std::clamp(destination->transferZoom, minZoom, loc.zoom);
                    ImGui::SameLine();
                    if (ImGui::Button("Reset zoom", {-FLT_MIN, 0}))
                        destination->transferZoom = loc.zoom;
                }
                const double targetZoom = destination->logZoom(zoomPosition);
                ImGui::Separator();
                ImGui::Text("Log Zoom %.6f", targetZoom);
                const bool canUsePlan = loc.plan && targetZoom == loc.zoom && !f.reference.useReturnMapSkip &&
                                        !f.reference.useFixedPrecision && f.general.threads >= 3;
                if (canUsePlan)
                    ImGui::Checkbox("J-PRO parallel reference", &useJuliaPlan);
                if (canUsePlan && useJuliaPlan) {
                    const bool available = loc.plan->supportsFFT();
                    ImGui::BeginDisabled(!available);
                    ImGui::Checkbox("J-PRO FFT (experimental)", &useJuliaFFT);
                    ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                        ImGui::SetTooltip("%s", available ? "Use AVX-512 for eligible squares. Failed checks use GMP."
                                                         : "Requires an FFT build and AVX-512F/DQ with AVX2 and FMA.");
                }
                if (ImGui::Button("Go to location", {-FLT_MIN, 0})) {
                    const auto precision = Perturbator::getExp10WithSettings(f.reference, loc.zoom);
                    f.reference.center = fixed_point_complex(loc.real, loc.imag, precision);
                    f.reference.reuse = false;
                    f.reference.juliaPlan = canUsePlan && useJuliaPlan ? loc.plan : nullptr;
                    if (f.reference.juliaPlan)
                        f.reference.juliaPlan->enableFFT(useJuliaFFT);
                    f.general.logZoom = targetZoom;
                    f.perturb.maxIteration = iterations;
                    app.getRequests().requestRecompute();
                    clearHistory();
                    ImGui::CloseCurrentPopup();
                    return;
                }
                if (ImGui::Button("Save location (.rfl)", {-FLT_MIN, 0})) {
                    const auto path = IOUtilities::ioFileDialog(Constants::File::DESC_LOCATION, IOUtilities::SAVE_FILE,
                                                                Constants::File::EXT_LOCATION);
                    if (path)
                        RFFBinary::exportFile(RFFLocationBinary(targetZoom, loc.real, loc.imag, iterations), *path);
                }
                if (ImGui::Button("Back to preview", {-FLT_MIN, 0})) {
                    destination.reset();
                    status.clear();
                }
            }

            void drawProgress(RFF2 &app) {
                ImGui::BeginDisabled(cancelled);
                if (ImGui::Button("Cancel")) {
                    cancelled = true;
                    app.getState().interrupt();
                    status = "Cancelling...";
                }
                ImGui::EndDisabled();
                ImGui::SameLine();
                auto pos = ImGui::GetCursorScreenPos();
                const float width = ImGui::GetContentRegionAvail().x;
                pos.y += ImGui::GetStyle().FramePadding.y;
                const ImVec2 end{pos.x + width, pos.y + ImGui::GetTextLineHeight()};
                ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), pos, end, end.x, status.c_str(), nullptr, nullptr);
                ImGui::Dummy({width, ImGui::GetFrameHeight()});
            }

            void draw(RFF2 &app, float size, bool paired) {
                const bool progress = busy() && std::chrono::steady_clock::now() >= progressAt;
                if (!history.empty()) {
                    if (paired) {
                        drawImage(app, size, false, true);
                        ImGui::SameLine();
                    }
                    drawImage(app, size, peek.has_value(), paired);
                    ImGui::SameLine();
                }
                const bool reviewing = destination.has_value();
                ImGui::BeginGroup();
                const float gap = ImGui::GetFrameHeight() * .75f;
                const float footer = gap + 2 * ImGui::GetStyle().ItemSpacing.y + 1.f + ImGui::GetFrameHeight();
                ImGui::BeginChild(reviewing ? "##JuliaDestination" : peek ? "##JuliaFoldPreview" : "##JuliaControls",
                                  {0, -footer}, ImGuiChildFlags_None,
                                  task.valid() ? ImGuiWindowFlags_NoInputs : ImGuiWindowFlags_None);
                ImGui::PushTextWrapPos(0.f);
                if (!history.empty() && !reviewing)
                    select(app, size);
                if (!busy() && !status.empty())
                    ImGui::TextWrapped("%s", status.c_str());
                if (reviewing)
                    finish(app);
                ImGui::PopTextWrapPos();
                ImGui::EndChild();
                ImGui::SetCursorPosY(ImGui::GetCursorPosY() + gap);
                ImGui::Separator();
                if (progress) {
                    drawProgress(app);
                } else {
                    ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, 1.f);
                    ImGui::BeginDisabled(task.valid());
                    if (ImGui::Button("Close", {-FLT_MIN, 0})) {
                        const auto &f = app.getSettings().fractal;
                        if (!history.empty())
                            paused.emplace(f.reference.center, f.general.logZoom);
                        ImGui::CloseCurrentPopup();
                    }
                    if (!history.empty())
                        ImGui::SetItemTooltip("Resume this stage until you move or zoom the main view.");
                    ImGui::EndDisabled();
                    ImGui::PopStyleVar();
                }
                ImGui::EndGroup();
            }
        };

        JuliaPanel &juliaPanel() {
            static JuliaPanel panel;
            return panel;
        }
    } // namespace

    void FnExplore::discardMovedJuliaView(RFF2 &app) {
        auto &panel = juliaPanel();
        if (panel.paused && !panel.paused->matches(app.getSettings().fractal))
            panel.clearHistory();
    }

    void FnExplore::juliaNavigator(RFF2 &app) {
        auto &panel = juliaPanel();
        constexpr auto title = "Julia Navigator";
        const bool computing = app.isComputing();
        ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, 1.f);
        ImGui::BeginDisabled(computing);
        bool start = false;
        if (panel.paused) {
            if (ImGui::Button(std::format("Resume stage {}", panel.stage + 1).c_str(), {-FLT_MIN, 0})) {
                panel.paused.reset();
                ImGui::OpenPopup(title);
            }
            ImGui::SetItemTooltip("Continue with the saved branches, preview and precision settings.");
            if (ImGui::Button("Start over", {-FLT_MIN, 0}))
                ImGui::OpenPopup("##RestartJulia");
            if (ImGui::BeginPopup("##RestartJulia")) {
                ImGui::TextUnformatted("Discard the saved stages?");
                if (ImGui::Button("Start from stage 1")) {
                    start = true;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::SameLine();
                if (ImGui::Button("Cancel"))
                    ImGui::CloseCurrentPopup();
                ImGui::EndPopup();
            }
        } else {
            start = ImGui::Button("Open current view", {-FLT_MIN, 0});
            ImGui::SetItemTooltip("Julia Navigator (experimental) uses the displayed reference orbit.\n"
                                  "Disable Return Map and reference compression if needed.\n"
                                  "Long periods can require several GiB of memory.\n"
                                  "Go to location turns off Reuse Reference and starts a fresh render.");
        }
        if (start) {
            app.getState().cancel();
            const auto *data = app.getCurrentRenderData();
            const auto *ref = data ? data->getReference() : nullptr;
            panel.clearHistory();
            const auto &explore = app.getSettings().explore;
            panel.zoomPosition = explore.useLocateZoomFactor ? std::clamp(explore.locateZoomFactor, 1., 2.) : 2.;
            const auto threads = app.getSettings().fractal.general.threads;
            panel.launch(app, "Finding the initial center...", [ref, threads, options = explore.locator](auto stop) {
                if (!ref)
                    throw std::runtime_error("Render a periodic view first");
                return JuliaUpdate{{JuliaNavigator::start(*ref, threads, stop, options)}};
            });
            ImGui::OpenPopup(title);
        }
        ImGui::EndDisabled();
        ImGui::PopStyleVar();
        if (computing && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Wait for the current render to finish.");
        if (!ImGui::IsPopupOpen(title))
            return;
        panel.poll(app);
        const auto display = ImGui::GetIO().DisplaySize;
        const bool paired = panel.peek && display.x >= 950.f;
        const float limit = paired ? (display.x - 318.f) * .5f : display.x - 310.f;
        const float size = std::floor(std::clamp(std::min(display.y - 110.f, limit), 180.f, 560.f));
        const float width = paired ? 2 * size + 294.f : size + 286.f;
        const float availableHeight = std::max(1.f, display.y - 36.f);
        const ImVec2 windowSize{std::min(display.x, width), std::min(availableHeight, std::max(546.f, size + 42.f))};
        const bool resized = windowSize.x != panel.lastWindowSize.x || windowSize.y != panel.lastWindowSize.y ||
                             display.x != panel.lastDisplaySize.x || display.y != panel.lastDisplaySize.y;
        ImGui::SetNextWindowPos({display.x * .5f, availableHeight * .5f},
                                resized ? ImGuiCond_Always : ImGuiCond_Appearing, {.5f, .5f});
        ImGui::SetNextWindowSize(windowSize);
        panel.lastWindowSize = windowSize;
        panel.lastDisplaySize = display;
        if (ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_NoResize)) {
            panel.draw(app, size, paired);
            ImGui::EndPopup();
        }
    }
} // namespace merutilm::rff2

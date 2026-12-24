//
// Modified by GPT-6 on 2026-12-18, 2026-12-19, 2026-12-21, 2026-12-23, 2026-12-24
//

#include "MB2Locator.hpp"
#include "JuliaNavigator.hpp"
#include "JuliaReference.hpp"
#include "JuliaFFT.hpp"
#include <condition_variable>
#include <cstring>
#include <mutex>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <future>
#include <gmpxx.h>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace merutilm::rff2 {
    namespace {
        using namespace std;
        using F = mpf_class;
        bool finiteScalar(double v) { return (bit_cast<uint64_t>(v) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL; }

        struct SearchWindow {
            double halfWidth, halfHeight, x, y, linearLimit;
            SearchWindow(double w, double h) :
                halfWidth(w / 2), halfHeight(h / 2), x(w * .30), y(h * .30), linearLimit(5. * max(x, y)) {}
        };

        int replayOrder(double target) { return clamp(2 * int(ceil((target + 24) / 8)), 56, 128); }

        struct WaitForExtension {};

        // Give each method its usual first choices before considering the rest of its candidates.
        struct SearchPass {
            bool first = true;
            bool pending = false;
            bool defer(bool condition) {
                if (first && condition) {
                    pending = true;
                    return true;
                }
                return false;
            }
        };

        struct C;
        bool containsShift(const SearchWindow &window, const C &shift, double level);

    } // namespace
} // namespace merutilm::rff2

// Later stages use the private numerical types and solvers from the preceding stages.
#include "locator/OrbitInterpolation.inl"

#include "locator/ResidualSolver.inl"

#include "locator/CheckpointSolver.inl"

#include "locator/LocalCorrection.inl"

#include "locator/NearbyPeriods.inl"

namespace merutilm::rff2 {
    namespace {
        MB2LocateResult makeLocateResult(const C &center, const double logZoom, const itt::ref period) {
            const auto exp10 = Perturbator::logZoomToExp10(logZoom);
            return {.center = fixed_point_complex(decimal(center.x), decimal(center.y), exp10),
                    .logZoom = logZoom, .estimatedPeriod = period};
        }
    }
}

#include "locator/StreamingOrbit.inl"

#include "locator/JuliaFixedPoint.inl"
#include "locator/JuliaReference.inl"
#include "locator/JuliaCycle.inl"
#include "locator/JuliaNavigator.inl"

namespace merutilm::rff2 {
    namespace {
        constexpr unsigned maxLocatorLanes = 16;
        constexpr double deepZoom = 600., directZoomLimit = 265., maxDirectGain = 18.;
        constexpr int minJumpPeriod = 32000, maxFollowPeriod = 500000, longOrbitPeriod = 4000000;

        enum class Strategy { Direct, Interpolated, Recovery };

        struct PeriodSearch {
            const MB2ReferenceBase &reference;
            const SearchWindow &window;
            const stop_token stop;
            const int lanes;
            const double zoom = reference.logZoom;
            const itt::ref p = reference.longestPeriod();

            static F component(const dex &v) { return scaled(v.get_mantissa(), v.get_exp2()); }

            const MB2Reference<double> &nativeReference() const {
                const auto *view = dynamic_cast<const MB2Reference<double> *>(&reference);
                if (!view)
                    throw runtime_error("not native");
                return *view;
            }

            optional<MB2LocateResult> followCheckpoints(const fixed_point_complex &off, double level) const {
                Candidate result;
                if (auto v = dynamic_cast<const MB2Reference<double> *>(&reference))
                    result = followParts(*v, off, lanes, stop, level);
                else if (auto w = dynamic_cast<const MB2Reference<dex> *>(&reference))
                    result = followParts(*w, off, lanes, stop, level);
                else
                    throw runtime_error("reference type");
                return makeLocateResult(result.center, result.zoom, p);
            }

            optional<MB2LocateResult> direct(const fixed_point_complex &off, C gain, double goal,
                                              Strategy strategy, bool canDelay) const {
                const bool rescue = strategy == Strategy::Recovery;
                merutilm::rff2::complex<dex> net = merutilm::rff2::complex<dex>::ONE;
                for (size_t j = 1; j < reference.checkpoints.size(); j++)
                    net = (net * reference.checkpoints[j].fzgAn).try_normalized_value();
                C a{component(net.re), component(net.im)};
                double ratio = lognorm(gain) - lognorm(a);
                double level = lg(a * gain) + 2;
                double frontier = 0;
                for (const auto &q: reference.fpgFrontier)
                    if (q.period < p)
                        frontier = min(frontier, q.log10Tau);
                double room = zoom + frontier - log10(double(p)) - 4;

                bool jumpRange = zoom < directZoomLimit && level - zoom <= 24 && (level - zoom <= maxDirectGain || room > 6);
                if (rescue && !jumpRange) {
                    if (!(level - zoom > 10 && level - zoom <= 60 && room >= 12 &&
                          level <= -numeric_limits<double>::min_exponent10 - 32))
                        return nullopt;
                    auto result = settle(nativeReference(), lanes, stop, level, room);
                    return makeLocateResult(result.center, result.zoom, p);
                }
                if (p >= minJumpPeriod && jumpRange && (rescue || level - zoom <= maxDirectGain) && (p <= 5000000 || level - zoom > 10)) {
                    auto result = jumpParts(nativeReference(), off, lanes, stop, level, ratio);
                    return makeLocateResult(result.center, result.zoom, p);
                }
                if (p <= maxFollowPeriod && level - zoom <= 19)
                    return followCheckpoints(off, level);
                if (level - zoom > maxDirectGain || (level - zoom > 12 && room <= 4) || zoom > directZoomLimit)
                    throw runtime_error("precision limit");
                C predicted;
                auto pair = denseDeriv(nativeReference(), int(p), lanes, stop, level, predicted);
                a = pair.first;
                gain = pair.second;
                level = lg(a * gain) + 2;
                if (level >= 20 && finiteScalar(level) && level - zoom <= maxDirectGain) {
                    workBits = mp_bitcnt_t(ceil((max(level, zoom) + 48) / LB));
                    if ((lognorm(predicted) + zoom > 3.0 || !finiteScalar(level)))
                        throw runtime_error("view limit");
                    if (level - zoom > 12)
                        predicted = predicted - patchResidual(reference, lanes, stop, a, gain, level);
                    C ans = fromFixed(reference.center) + predicted;
                    return makeLocateResult(ans, level, p);
                }
                return interpolated(gain, goal, canDelay);
            }

            void checkExtension(const Input &r) const {
                const auto *deep = dynamic_cast<const MB2Reference<dex> *>(&reference);
                if (!deep || !deep->getCompressor().empty() || deep->getCompressedArray().size() < p)
                    return;
                using V = merutilm::rff2::complex<dex>;
                auto &values = deep->getCompressedArray();
                C shift = realC(0) - r.z / r.d;
                auto distance = [&](const F &v) { return pow(10., lg(v) + zoom); };
                double px = distance(shift.x), py = distance(shift.y);
                double gap = max(px - window.x, py - window.y);
                constexpr double minGap = .01, maxGap = 1e5;
                if (!(gap > minGap && gap < maxGap))
                    return;
                double exponent = -zoom / LB;
                dex radius{int64_t(floor(exponent)),
                           (hypot(window.x, window.y) + .5) * exp2(exponent - floor(exponent))};
                constexpr double roundoffFactor = 1.00000000001, margin = 1.01;
                V deriv = V::ONE;
                dex bound = dex::ZERO;
                dex tailError = dex::ZERO;
                V quadratic{};
                for (int k = 1; k < int(p); k++) {
                    if ((k & 4095) == 0)
                        checkStop(stop);
                    auto u = values[k];
                    auto amp = (u + u).norm();
                    auto size = deriv.norm() * radius;
                    dex total = size + bound;
                    auto linear = (deriv * V{radius, dex::ZERO}).try_normalized_value();
                    auto rest = quadratic.norm() + tailError;
                    rest.normalize();
                    tailError = (amp * tailError + rest * (size * 2. + rest)) * roundoffFactor;
                    tailError.normalize();
                    quadratic = ((u + u) * quadratic + linear * linear).try_normalized_value();
                    total.normalize();
                    bound = (amp * bound + total * total) * roundoffFactor;
                    bound.normalize();
                    if (!finiteScalar(bound.get_mantissa()) || bound > dex{2.})
                        return;
                    deriv = (deriv * (u + u) + V::ONE).try_normalized_value();
                }
                auto scale = reference.fpgBn.norm();
                auto rel = (deriv - reference.fpgBn).norm();
                auto q = quadratic.norm() + tailError;
                q.normalize();
                double first = rff_math::log10(bound) - rff_math::log10(scale) + zoom;
                double second = rff_math::log10(q) - rff_math::log10(scale) + zoom;
                double miss = pow(10., max(-100., min(first, second)));

                if (miss > 0 && finiteScalar(miss) && miss < maxGap) {
                    double cap = hypot(window.x, window.y) + .5;
                    for (int pass = 0; pass < 3; pass++) {
                        double uncertainty = miss * margin + .001;
                        double next = hypot(min(window.x + .000001, px + uncertainty),
                                            min(window.y + .000001, py + uncertainty));
                        if (next >= cap)
                            break;
                        miss *= (next / cap) * (next / cap);
                        cap = next;
                    }
                }
                if (rel < scale * 1e-7 && finiteScalar(miss) && gap > miss * margin + minGap)
                    throw WaitForExtension{};

            }

            optional<MB2LocateResult> interpolated(const C &gain, double goal, bool canDelay) const {
                // Keep the standard locator when the estimated gain leaves too few digits for the scale check.
                if (!(goal >= zoom + 3 && goal <= 2 * zoom + 48))
                    return nullopt;
                workBits = mp_bitcnt_t(ceil((goal + 52) / LB));
                auto read = [](const fixed_point_complex &v) {
                    return C{F(v.real.to_string(), workBits, 10), F(v.imag.to_string(), workBits, 10)};
                };
                Input r{zoom,          goal, int(p), read(reference.center), read(reference.checkpoints.back().z),
                        reduced(gain), {},   stop};
                for (auto k: reference.period) {
                    if (k < 1 || k > p || (!r.periods.empty() && int(k) <= r.periods.back()))
                        return nullopt;
                    r.periods.push_back(int(k));
                }
                if (canDelay && zoom > deepZoom && p >= 10000)
                    checkExtension(r);
                auto result = estimate(reference, r, lanes, 2.0);
                checkStop(stop);
                auto shift = result.center - r.c;
                if (lg(shift) > rff_math::log10(reference.dcMax))
                    return nullopt;
                return makeLocateResult(result.center, result.zoom, p);
            }

            // Try the displayed period first. A distant seed can be deferred if the error bound clears the search window.
            optional<MB2LocateResult> predict(Strategy strategy, bool canDelay) const {
                const bool useDirect = strategy != Strategy::Interpolated;
                if (zoom < 20 || p < 128 || (zoom > deepZoom && useDirect) ||
                    (reference.period.size() < 2 && zoom <= deepZoom) ||
                    reference.fpgBn.is_zero() || reference.checkpoints.back().refIteration != p)
                    return nullopt;
                try {
                    checkStop(stop);
                    const auto off = MB2Locator::calcCenterOffset(reference);
                    if (reference.dcMax < static_cast<complex<dex>>(off).max())
                        return nullopt;
                    const auto &d = reference.fpgBn;
                    workBits = 192;
                    const C gain{component(d.re), component(d.im)};
                    const double goal = 2 * lognorm(gain) + 3;
                    if (useDirect && reference.checkpoints.size() > 1 && !reference.fpgFrontier.empty())
                        return direct(off, gain, goal, strategy, canDelay);
                    return interpolated(gain, goal, canDelay);
                } catch (const std::exception &) {
                    return nullopt;
                }
            }
        };

        bool validSearch(const MB2ReferenceBase &reference, double viewWidth, double viewHeight) {
            const auto p = reference.longestPeriod();
            // Interpolation uses signed bit offsets for up to twice the input depth plus guard digits.
            if (!p || !finiteScalar(reference.logZoom) || reference.logZoom < 4 ||
                (2 * reference.logZoom + 160.) / LB > numeric_limits<int>::max() ||
                !finiteScalar(viewWidth) || !finiteScalar(viewHeight) || viewWidth < 1 || viewHeight < 1 ||
                viewWidth > numeric_limits<int>::max() || viewHeight > numeric_limits<int>::max() ||
                reference.checkpoints.size() < 2 || reference.checkpoints.back().refIteration != p)
                return false;
            return true;
        }

        bool containsShift(const SearchWindow &window, const C &shift, double level) {
            const unsigned long whole = static_cast<unsigned long>(level);
            mpz_class scale;
            mpz_ui_pow_ui(scale.get_mpz_t(), 10, whole);
            double fraction = pow(10., level - double(whole));
            auto distance = [&](const F &a) {
                F scaled(abs(a) * scale, 192);
                return scaled.get_d() * fraction;
            };
            return distance(shift.x) <= window.x + 1e-9 && distance(shift.y) <= window.y + 1e-9;
        }

        bool inWindow(const MB2ReferenceBase &reference, const SearchWindow &window,
                      const optional<MB2LocateResult> &result) {
            if (!result || !finiteScalar(result->logZoom) || result->logZoom < reference.logZoom)
                return false;
            workBits = mp_bitcnt_t(ceil((reference.logZoom + 80) / LB));
            return containsShift(window, fromFixed(result->center) - fromFixed(reference.center), reference.logZoom);
        }

        bool refineEstimate(const MB2ReferenceBase &reference, const SearchWindow &window, MB2LocateResult &result,
                            int extraDigits, stop_token stop) {
            const int extra = clamp(extraDigits, 0, ExpLocatorSettings::MAX_EXTRA_DIGITS);
            if (!extra)
                return true;
            try {
                const auto exp10 = Perturbator::logZoomToExp10(result.logZoom) - extra;
                JuliaPrecision precision(-double(exp10) + 80);
                const C point = refineCenter(fromFixed(result.center), result.estimatedPeriod, result.logZoom,
                                             -double(exp10) + 2, stop);
                if (!containsShift(window, point - fromFixed(reference.center), reference.logZoom))
                    return false;
                result.center = fixed_point_complex(decimal(point.x), decimal(point.y), exp10);
                return true;
            } catch (const std::exception &error) {
                if (!stop.stop_requested())
                    vkh::logger::log("Fast center refinement failed: {}", error.what());
                return false;
            }
        }

        template<class Orbit>
        optional<MB2LocateResult> locateNear(const Orbit &reference, const ParallelRenderState &state, unsigned threads,
                                             const SearchWindow &window) {
            const auto token = state.stopToken();
            const int lanes = clamp(threads, 1u, maxLocatorLanes);
            const auto p = reference.longestPeriod();
            // Reserve at most 512 MiB for the five dense double arrays used by readLevels and IndexMap.
            constexpr size_t maxIndexedPeriod = (512ULL << 20) / (5 * sizeof(double));
            if (p > maxIndexedPeriod) {
                if (reference.fpgBn.is_zero())
                    return nullopt;
                auto result = streamCenter(reference, p, reference.checkpoints.back().z, reference.fpgBn, window, lanes, token);
                if (inWindow(reference, window, result))
                    return result;
                return nullopt;
            }
            auto attempt = [&](auto &&solve) -> optional<MB2LocateResult> {
                if (token.stop_requested())
                    return nullopt;
                try {
                    auto result = solve();
                    checkStop(token);
                    if (!finiteScalar(result.zoom) || result.zoom < reference.logZoom ||
                        result.zoom > 2 * reference.logZoom + 80)
                        return nullopt;
                    const auto period = result.period ? itt::ref(result.period) : p;
                    return makeLocateResult(result.center, result.zoom, period);
                } catch (const std::exception &) {
                    return nullopt;
                }
            };
            const PeriodSearch search{reference, window, token, lanes};
            auto primary = [&](bool canDelay) -> optional<MB2LocateResult> {
                const bool ready = !reference.fpgBn.is_zero() && reference.checkpoints.size() >= 2 &&
                                   reference.checkpoints.back().refIteration == p;
                if (!ready)
                    return nullopt;
                if (reference.checkpoints.size() == 2 && p <= 512) {
                    auto found = attempt([&] {
                        auto off = MB2Locator::calcCenterOffset(reference);
                        if (reference.dcMax < static_cast<complex<dex>>(off).max())
                            throw runtime_error("outside reference");
                        return singleSpan(reference, off, int(p), token);
                    });
                    if (found)
                        return found;
                } else {
                    for (auto strategy: {Strategy::Direct, Strategy::Interpolated, Strategy::Recovery}) {
                        checkStop(token);
                        auto found = search.predict(strategy, canDelay);
                        if (found)
                            return found;
                    }
                }
                return attempt([&] { return recoverFrame(reference, lanes, token, window); });
            };
            bool deferred = false;
            optional<MB2LocateResult> best;
            try {
                best = primary(true);
            } catch (const WaitForExtension &) {
                deferred = true;
            }
            if (inWindow(reference, window, best))
                return best;
            SearchPass pass;
            for (;;) {
                // For long orbits try the compressed scan before replaying each inverse branch.
                if (!pass.defer(p > longOrbitPeriod)) {
                    best = attempt([&] { return extraPeriod(reference, lanes, token, window, pass); });
                    if (inWindow(reference, window, best))
                        return best;
                }
                for (bool predict: {true, false}) {
                    if (pass.defer(!predict && p > longOrbitPeriod))
                        break;
                    best = attempt([&] { return follow(reference, lanes, token, predict, window, pass); });
                    if (inWindow(reference, window, best))
                        return best;
                }
                best = attempt([&] { return probeGrid(reference, token, window, pass); });
                if (inWindow(reference, window, best))
                    return best;
                if (!pass.first || !pass.pending || token.stop_requested())
                    break;
                pass.first = false;
            }
            if (deferred) {
                best = primary(false);
                if (inWindow(reference, window, best))
                    return best;
            }
            return nullopt;
        }
    } // namespace

    std::optional<MB2LocateResult> MB2Locator::locateExtended(double viewWidth, double viewHeight) {
        if (!validSearch(reference, viewWidth, viewHeight) || reference.fpgBn.is_zero())
            return std::nullopt;

        // Resume FPG at half radius, keeping the displayed orbit and its original precision intact.
        const SearchWindow window(viewWidth, viewHeight);
        const auto exp = Perturbator::logZoomToExp10(reference.logZoom);
        auto z = checkpoints.back().z.create_variant(exp);
        const auto c = reference.center.create_variant(exp);
        auto temps = fixed_point_complex::create_temps(exp);
        auto a = complex<dex>::ONE;
        auto b = reference.fpgBn;
        const auto p = reference.longestPeriod();
        for (itt::ref i = 0;; ++i) {
            if (state.interruptRequested())
                return std::nullopt;
            const auto value = static_cast<complex<dex>>(z).try_normalized_value();
            auto r2 = value.norm_sqr();
            r2.normalize();
            if (!finiteScalar(r2.get_mantissa()) || r2 > dex(4.0))
                return std::nullopt;
            const auto twice = (value * dex(2.)).try_normalized_value();
            const auto nextB = (b * twice + dex::ONE).try_normalized_value();
            auto radius = nextB.max() * reference.dcMax * dex(.5);
            radius.normalize();
            if (!finiteScalar(radius.get_mantissa()) || !finiteScalar(nextB.max().get_mantissa()))
                return std::nullopt;
            if (radius > r2) {
                // The stopping test uses B(n+1), but the Newton correction needs B(n).
                if (i == 0 || !finiteScalar(b.max().get_mantissa()) || b.norm_sqr() <= rff_math::exp10(exp))
                    return std::nullopt;
                fixed_point_complex dc(0., 0., exp);
                calcCenterOffset(dc, z, fixed_point_complex(b, exp), temps);
                workBits = mp_bitcnt_t(ceil((reference.logZoom + 80) / LB));
                if (reference.dcMax < static_cast<complex<dex>>(dc).max() ||
                    !containsShift(window, fromFixed(dc), reference.logZoom))
                    return std::nullopt;
                if (i > reference.refSettings.partitionSize || p + i > std::numeric_limits<int>::max()) {
                    auto fast = streamCenter(reference, p + i, z, b, window, std::clamp(threads, 1u, maxLocatorLanes), state.stopToken());
                    if (state.interruptRequested())
                        return std::nullopt;
                    if (inWindow(reference, window, fast) &&
                        refineEstimate(reference, window, *fast, locSettings.aomlExtraDigits, state.stopToken()))
                        return fast;
                }
                checkpoints.emplace_back(z, p + i, a);
                vkh::logger::log("Fast search extended the orbit by {} steps. Refining period {} with STMS.",
                                 itt::u128tostr(i), itt::u128tostr(p + i));
                auto result = refine(std::move(dc));
                if (state.interruptRequested() || !inWindow(reference, window, result))
                    return std::nullopt;
                result->estimatedPeriod = p + i;
                if (!refineEstimate(reference, window, *result, locSettings.aomlExtraDigits, state.stopToken()))
                    return std::nullopt;
                return result;
            }
            if (p + i == std::numeric_limits<itt::ref>::max())
                break;
            if (p + i - checkpoints.back().refIteration >= reference.refSettings.partitionSize) {
                checkpoints.emplace_back(z, p + i, a);
                a = complex<dex>::ONE;
            }
            a = (a * twice).try_normalized_value();
            b = nextB;
            fixed_point_complex::sqr(z, z, temps);
            fixed_point_complex::add(z, z, c);
        }
        return std::nullopt;
    }

    std::optional<MB2LocateResult> MB2Locator::estimateCenter(double viewWidth, double viewHeight) {
        if (!validSearch(reference, viewWidth, viewHeight))
            return std::nullopt;
        const SearchWindow window(viewWidth, viewHeight);
        try {
            checkStop(state.stopToken());
            fnLocatingMB2W(Perturbator::logZoomToExp10(reference.logZoom), 0, 1);
            std::optional<MB2LocateResult> result;
            if (auto ref = dynamic_cast<const MB2Reference<double> *>(&reference))
                result = locateNear(*ref, state, threads, window);
            else if (auto ref = dynamic_cast<const MB2Reference<dex> *>(&reference))
                result = locateNear(*ref, state, threads, window);
            checkStop(state.stopToken());
            if (result && !refineEstimate(reference, window, *result, locSettings.aomlExtraDigits, state.stopToken()))
                return std::nullopt;
            if (result)
                fnLocatingMB2W(Perturbator::logZoomToExp10(result->logZoom), 1, 1);
            return result;
        } catch (const std::exception &e) {
            if (!state.interruptRequested())
                vkh::logger::log("Fast estimate failed: {}", e.what());
            return std::nullopt;
        }
    }
} // namespace merutilm::rff2

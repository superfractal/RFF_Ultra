//
// Modified by GPT-6 on 2026-12-21, 2026-12-23, 2026-12-24
//

// RFF_Ultra Julia-guided minibrot navigation, GPL-3.0. See NOTICE.
namespace merutilm::rff2 {
    namespace {
        using Z = JuliaNavigator::Point;

        struct JuliaPrecision {
            mp_bitcnt_t previous = workBits;
            explicit JuliaPrecision(double digits) {
                if (!finiteScalar(digits) || digits < 0 || (digits + 512) / LB > numeric_limits<int>::max())
                    throw runtime_error("Julia precision out of range");
                workBits = mp_bitcnt_t(ceil(digits / LB));
            }
            ~JuliaPrecision() { workBits = previous; }
        };

        bool validPoint(Z v) { return finiteScalar(v.real()) && finiteScalar(v.imag()); }
        Z narrow(const C &z) { return {z.x.get_d(), z.y.get_d()}; }
        C wide(Z z) { return {F(z.real(), workBits), F(z.imag(), workBits)}; }

        F magnitude(const C &z) {
            F m = z.x * z.x + z.y * z.y;
            mpf_sqrt(m.get_mpf_t(), m.get_mpf_t());
            return m;
        }

        Z phaseOf(const C &z) {
            const F r = magnitude(z);
            if (r == 0)
                throw runtime_error("Singular Julia direction");
            return narrow({z.x / r, z.y / r});
        }

        C principal(const C &z) {
            F m = (magnitude(z) + abs(z.x)) / 2;
            if (m == 0)
                throw runtime_error("Singular Julia root");
            mpf_sqrt(m.get_mpf_t(), m.get_mpf_t());
            if (z.x >= 0)
                return {m, z.y / (2 * m)};
            if (z.y < 0)
                m = -m;
            return {z.y / (2 * m), m};
        }

        struct JuliaTerm {
            int index;
            Z b;
        };

        struct JuliaBase {
            vector<double> levels;
            vector<int> periods;
            vector<JuliaTerm> terms;
            vector<Z> previewTerms, directions;
            Z parameter, end, origin, gain;
            double anchorZoom = 0.;
            int lanes;
            int extraDigits = 0;
            int referenceDigits = 0;
            JuliaAnchor anchor = JuliaAnchor::General;
        };

        struct JuliaLayer {
            int previous;
            string word;
            double logW;
            Z q, factor, direction;
            size_t alignedDepth;
        };

        struct JuliaMark {
            JuliaLayer layer;
            C w;
        };

        struct JuliaPull {
            Z q, gain;
            double margin;
        };

        constexpr double inverseTolerance = 1.e-5;

        bool sensitiveBranch(Z factor) {
            // Try a better conditioned inverse if amplification consumes half the round-trip digits.
            return abs(factor) > 1. / sqrt(inverseTolerance);
        }

        struct JuliaTail {
            array<Z, 3> values{};
            Z slope{1, 0};
        };

        struct JuliaBranch {
            static constexpr int window = 20;
            const Input &request;
            Z first{};
            array<Z, window + 2> last{};

            void observe(int i, const C &z) {
                if (i != request.firstReturn && i < request.tailStart)
                    return;
                const Z direction = z.x == 0 && z.y == 0 ? Z{} : phaseOf(small(z));
                if (i == request.firstReturn)
                    first = direction;
                else
                    last.at(i - request.tailStart) = direction;
            }

            // The nearest coordinate axis preserves a sign even across the square-root cut.
            static bool agrees(Z expected, Z actual) {
                return abs(expected.real()) >= abs(expected.imag()) ? expected.real() * actual.real() > 0.
                                                                    : expected.imag() * actual.imag() > 0.;
            }

            bool follows(const vector<Z> &directions) const {
                for (int i = request.tailStart; i < 2 * request.firstReturn; ++i)
                    if (!agrees(directions[i], last[i - request.tailStart]))
                        return false;
                return true;
            }

            bool matches(const JuliaLayer &layer, const JuliaTail &tail) const {
                if ((first * conj(layer.direction)).real() <= 0.)
                    return false;
                const int start = 2 * request.firstReturn - request.tailStart;
                for (size_t j = 0; j < layer.word.size(); ++j)
                    if (!agrees(tail.values[j], last[start + j]))
                        return false;
                return true;
            }
        };

        struct JuliaOrbit {
            C z, input, derivative;

            template<typename Index>
            JuliaOrbit(const C &parameter, Index period, stop_token stop, JuliaBranch *branch = nullptr)
                : z(parameter), input(realC(1)), derivative(realC(1)) {
                const C one = realC(1);
                for (Index i = 1; i < period; ++i) {
                    if (!(i % 128))
                        checkStop(stop);
                    if (abs(z.x) > 4 || abs(z.y) > 4)
                        throw runtime_error("Julia correction escaped");
                    if (branch)
                        branch->observe(int(i), z);
                    input = two(z) * input;
                    derivative = two(z) * derivative + one;
                    z = square(z) + parameter;
                }
                if (lognorm(derivative) < -1.e9)
                    throw runtime_error("Singular Julia derivative");
            }
        };

        // Refine the selected root on the full orbit without changing the search window or period.
        C refineCenter(const C &seed, itt::ref period, double zoom, double digits, stop_token stop,
                       pair<C, C> *factors = nullptr) {
            JuliaPrecision precision(digits + 80);
            C point = reduced(seed);
            for (int pass = 0; pass < 24; ++pass) {
                checkStop(stop);
                // The reported zoom includes two decimal digits for framing the minibrot.
                if (lognorm(point - seed) + zoom >= 2.)
                    throw runtime_error("Center refinement left the selected minibrot");
                const JuliaOrbit orbit(point, period, stop);
                const C correction = orbit.z / orbit.derivative;
                if (lognorm(correction) < -digits) {
                    const double measured = lg(orbit.input * small(orbit.derivative)) + 2;
                    if (!finiteScalar(measured) || abs(measured - zoom) > .1)
                        throw runtime_error("Center refinement changed the minibrot scale");
                    if (factors)
                        *factors = {small(orbit.input), small(orbit.derivative)};
                    return point;
                }
                point = point - correction;
            }
            throw runtime_error("Center refinement did not converge");
        }

        struct JuliaMap final : JuliaPreview {
            shared_ptr<const JuliaBase> base;
            vector<JuliaLayer> layers;
            double radius = 0., overview = 0.;
            Z previewScale;
            JuliaMap(shared_ptr<const JuliaBase> source, vector<JuliaLayer> path) :
                base(std::move(source)), layers(std::move(path)) {}

            JuliaTail tail(const string &word, Z end, const JuliaTail *anchor = nullptr) const {
                JuliaTail t;
                for (int i = int(word.size()) - 1; i >= 0; --i) {
                    end = sqrt(end - base->parameter);
                    if (anchor) {
                        // Across the square-root cut, continue from the root chosen at the layer center.
                        const Z ref = anchor->values[i];
                        const double dot = (end * conj(ref)).real();
                        if (abs(dot) <= 1.e-10 * abs(end) * abs(ref))
                            throw runtime_error("Ambiguous Julia inverse");
                        if (dot < 0)
                            end = -end;
                    } else if (word[i] == '-')
                        end = -end;
                    t.values[i] = end;
                    t.slope *= 2. * end;
                }
                return t;
            }

            // In the normalized perturbation coordinate the inverse step solves y + b*y*y = next.
            JuliaPull pull(size_t depth, Z target, size_t alignedDepth, vector<double> *logs = nullptr, int offset = 0,
                           vector<Z> *directions = nullptr) const {
                if (!depth) {
                    if (logs)
                        copy(base->levels.begin() + 1, base->levels.end(), logs->begin() + offset + 1);
                    if (directions)
                        copy(base->directions.begin() + 1, base->directions.end(), directions->begin() + offset + 1);
                    Z zero = -base->end, y = target - base->end, gain{1, 0};
                    double margin = 1;
                    for (auto [i, b]: base->terms) {
                        Z r = sqrt(1. + 4. * b * zero);
                        Z v = sqrt(1. + 4. * b * y);
                        double dot = (v * conj(r)).real();
                        if (dot < 0)
                            v = -v;
                        if (!validPoint(v) || abs(v) == 0 || abs(r) == 0 || abs(1. + v) == 0)
                            throw runtime_error("Singular inverse branch");
                        margin = min({margin, abs(r), abs(v), abs(dot) / (abs(r) * abs(v))});
                        if (logs)
                            (*logs)[offset + i] += log10(abs(v));
                        if (directions)
                            (*directions)[offset + i] *= v / abs(v);
                        gain *= v;
                        y = 2. * y / (1. + v);
                        zero = 2. * zero / (1. + r);
                    }
                    return {(y - base->origin) * base->gain, gain / base->gain, margin};
                }
                const auto &l = layers[depth - 1];
                const auto anchor = alignedDepth ? tail(l.word, {}) : JuliaTail{};
                const auto t = tail(l.word, target, alignedDepth ? &anchor : nullptr);
                const int mid = offset + l.previous;
                if (logs)
                    pull(depth - 1, {}, 0, logs, offset, directions);
                const size_t innerDepth = alignedDepth > 1 ? alignedDepth - 1 : l.alignedDepth;
                const auto inner = pull(depth - 1, t.values[0], innerDepth, logs, mid, directions);
                // The principal ratio picks the root pointing toward the previously chosen w.
                const Z ratio = sqrt(inner.q / l.q);
                if (!validPoint(ratio) || abs(ratio) == 0)
                    throw runtime_error("Unstable Julia return");
                if (logs) {
                    (*logs)[mid] = l.logW + log10(abs(ratio));
                    for (size_t j = 0; j < l.word.size(); ++j)
                        (*logs)[mid + l.previous + j] = log10(abs(t.values[j]));
                }
                if (directions) {
                    (*directions)[mid] = l.direction * ratio / abs(ratio);
                    for (size_t j = 0; j < l.word.size(); ++j)
                        (*directions)[mid + l.previous + j] = t.values[j] / abs(t.values[j]);
                }
                return {(ratio - 1.) * l.factor, 2. * ratio * l.q * inner.gain * t.slope / l.factor,
                        min(inner.margin, ratio.real() / abs(ratio))};
            }

            Z forward(Z x) const {
                for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
                    Z ratio = 1. + x / it->factor;
                    x = it->q * ratio * ratio;
                }
                Z y = x / base->gain + base->origin;
                for (const auto b: base->previewTerms)
                    y += b * y * y;
                y += base->end;
                for (const auto &l: layers)
                    for (size_t i = 0; i < l.word.size(); ++i)
                        y = y * y + base->parameter;
                return y;
            }

            template<class Visitor>
            void branches(const stop_token &stop, Visitor visit) const {
                for (int k = 1; k <= 3; ++k) {
                    for (int mask = 0; mask < (1 << k); ++mask) {
                        checkStop(stop);
                        string word(k, '+');
                        for (int j = 0; j < k; ++j)
                            if (mask & (1 << (k - 1 - j)))
                                word[j] = '-';
                        const auto t = tail(word, {});
                        Z bestQ{}, bestFactor{};
                        size_t bestDepth = 0;
                        for (size_t aligned = 0; aligned <= layers.size(); ++aligned) {
                            JuliaPull p;
                            try {
                                p = pull(layers.size(), t.values[0], aligned);
                            } catch (const runtime_error &) {
                                continue;
                            }
                            const Z factor = 2. * p.q * p.gain * t.slope;
                            if (!validPoint(factor) || abs(factor) == 0 || p.margin <= 1.e-10)
                                continue;
                            // A relative rounding error in the selected root is amplified by this factor.
                            if (abs(factor) * numeric_limits<double>::epsilon() > inverseTolerance)
                                continue;
                            const Z test = forward(p.q);
                            // Compare nonnegative IEEE magnitudes as bits so fast-math cannot accept a NaN residual.
                            const volatile uint64_t error = bit_cast<uint64_t>(abs(test - t.values[0]));
                            if (error > bit_cast<uint64_t>(inverseTolerance))
                                continue;
                            if (abs(bestFactor) == 0 || abs(factor) < abs(bestFactor)) {
                                bestQ = p.q;
                                bestFactor = factor;
                                bestDepth = aligned;
                            }
                            if (!sensitiveBranch(factor))
                                break;
                        }
                        if (abs(bestFactor) > 0)
                            visit(word, bestQ, bestFactor, bestDepth);
                    }
                }
            }

            void frame(Z scale, double maxQ, double parentRadius, stop_token stop) {
                if (!validPoint(scale) || !finiteScalar(abs(scale)) || abs(scale) == 0.)
                    throw runtime_error("Invalid Julia preview scale");
                previewScale = scale;
                radius = max(maxQ, 2. * abs(previewScale));
                if (!layers.empty()) {
                    // Both inverse branches of x_parent = q * (1 + x / factor)^2 lie inside this disk.
                    const auto &l = layers.back();
                    radius = max(radius, abs(l.factor) * (1. + sqrt(parentRadius / abs(l.q))));
                }
                overview = framePreview(stop);
            }

            double overviewSpan() const override { return overview; }

            double framePreview(stop_token stop) const {
                const double span = 2.25 * sqrt(radius / abs(previewScale));
                if (!finiteScalar(span) || span < 3.)
                    return 3.;
                // Sample a wider field once so fine filaments cannot drive unbounded zoom-out.
                constexpr int size = 96;
                const auto samples = preview(size, {}, 2. * span, stop);
                array<int, size / 2> rings{};
                int total = 0;
                for (int i = 0; i < size * size; ++i) {
                    if (samples[i] <= 2 || samples[i] >= 70)
                        continue;
                    const int x = abs(2 * (i % size) + 1 - size);
                    const int y = abs(2 * (i / size) + 1 - size);
                    ++rings[max(x, y) / 2];
                    ++total;
                }
                // Include 98% of the sampled detail with a margin, always keeping the branch disk.
                int outside = 0;
                for (int i = size / 2 - 1; i >= 0; --i) {
                    outside += rings[i];
                    if (outside > total / 50)
                        return max(span, 2.25 * span * (i + 1) / (size / 2));
                }
                return span;
            }

            vector<float> preview(int size, Point mid, double span, stop_token stop) const override {
                if (size < 1 || size > 4096 || !validPoint(mid) || !finiteScalar(span) || span <= 0)
                    throw runtime_error("Invalid preview size");
                vector<float> pixels(size_t(size) * size);
                auto rows = [&](int first, int stride) {
                    for (int j = first; j < size; j += stride) {
                        checkStop(stop);
                        for (int i = 0; i < size; ++i) {
                            const Z v = mid + Z(i + .5 - size * .5, j + .5 - size * .5) * (span / size);
                            Z z = forward(previewScale * v * v);
                            float count = 70;
                            for (int k = 0; k < 70; ++k) {
                                const double r = norm(z);
                                if (!finiteScalar(r)) {
                                    count = 0;
                                    break;
                                }
                                if (r > 4.) {
                                    count = float(max(.2, k + 1. - log2(.5 * log2(r))));
                                    break;
                                }
                                z = z * z + base->parameter;
                            }
                            pixels[size_t(j) * size + i] = count;
                        }
                    }
                };
                vector<future<void>> jobs;
                for (int i = 1; i < base->lanes; ++i)
                    jobs.push_back(launchWorker([&, i] { rows(i, base->lanes); }));
                rows(0, base->lanes);
                for (auto &job: jobs)
                    job.get();
                return pixels;
            }
        };

        class JuliaPage final : public JuliaNavigator {
            JuliaMap map;
            C center, a, d;
            F unit;
            vector<JuliaSite> choices;
            vector<JuliaMark> marks;

            struct Correction {
                C origin, input, parameter;
                double zoom, logGainCorrection;
                Z directionCorrection;
                unique_ptr<jpro::Search> search{};
            };

            static constexpr int maxLocalPeriod = 1024;
            static constexpr double maxLocalScale = 300;
            static constexpr int maxShortFold = 512, maxCheckPeriod = 4096;
            static constexpr int locateMargin = 112, foldMargin = 80, centerMargin = 32, workMargin = 65;
            static constexpr double centerTolerance = .5, derivativeTolerance = .02;
            static constexpr int residualMargin = 12;

            enum class CorrectionTarget { NextFold, Minibrot };
            enum class CorrectionMethod { Standard, MatchReturn };

            struct BranchSelection {
                const JuliaPage &page;
                const JuliaMark &mark;
                const JuliaSite &choice;
                const C &guess;

                bool separated(const C &point) const {
                    const double distance = lognorm(point - guess);
                    for (const auto &other : page.marks) {
                        if (&other == &mark)
                            continue;
                        const C alt = reduced(page.center) + reduced(other.w) / reduced(page.d);
                        if (distance >= lognorm(point - alt) + log10(.9))
                            return false;
                    }
                    return true;
                }

                void validateBranch(const JuliaBranch &branch, const vector<Z> &directions) const {
                    if (!branch.follows(directions))
                        throw runtime_error("Julia inverse path differs from the selected branch");
                    // Equal-length words differ at an opposite pair of roots or at the first return.
                    for (const auto &other : page.marks) {
                        const auto &layer = other.layer;
                        if (layer.word.size() != mark.layer.word.size())
                            continue;
                        if (branch.matches(layer, page.map.tail(layer.word, {})) != (&other == &mark))
                            throw runtime_error("Cannot identify the selected Julia branch");
                    }
                }

                void validateNearest(const C &root) const {
                    const Z actual = narrow((root - reduced(page.center)) * reduced(page.d) / C{page.unit, 0});
                    for (const auto &other : page.choices)
                        if (&other != &choice && abs(actual - other.point) <= abs(actual - choice.point))
                            throw runtime_error("Ambiguous Julia branch");
                }
            };

            // Match the forward orbit at P to the selected preimage of zero at the same parameter.
            static pair<C, C> matchReturn(const Input &r, const vector<Z> &directions, double logShift) {
                const C one = realC(1);
                C point = r.c;
                for (int step = 0; step < 12; ++step) {
                    checkStop(r.stop);
                    C u{}, du{}, gain = one;
                    for (int i = r.p - 1; i >= r.firstReturn; --i) {
                        if (!(i % 128))
                            checkStop(r.stop);
                        u = principal(u - point);
                        const double dot = (phaseOf(u) * conj(directions[i])).real();
                        if (!finiteScalar(dot) || abs(dot) <= sqrt(.5))
                            throw runtime_error("Ambiguous Julia return");
                        if (dot < 0)
                            u = realC(-1) * u;
                        // Differentiating u[i]^2 + c = u[i+1] gives the inverse parameter derivative.
                        du = (du - one) / two(u);
                        gain = gain * two(u);
                    }
                    JuliaOrbit forward(point, r.firstReturn, r.stop);
                    const C slope = forward.derivative - du;
                    const C delta = (forward.z - u) / slope;
                    if (lognorm(delta) < -r.goal + 8)
                        return {point, slope * gain};
                    point = point - delta;
                    if (lognorm(point - r.c) >= logShift - 1)
                        throw runtime_error("Julia return left the selected neighborhood");
                }
                throw runtime_error("Julia return did not converge");
            }

            struct SiteSolver {
                const BranchSelection &selection;
                Input &r;
                CorrectionTarget target;
                double baseGoal;
                bool prepare;
                int referenceDigits;
                const JuliaPage &page = selection.page;
                const JuliaSite &choice = selection.choice;
                const stop_token &stop = r.stop;
                const double goal = r.goal;
                const int bits = int(ceil((r.zoom + 2) / LB));
                JuliaBranch branch{r};
                vector<double> logs = vector<double>(r.p);
                vector<Z> directions = vector<Z>(r.p);
                vector<int> exponents{};
                long double predictedLogGain = 0;
                Z predicted{1, 0};
                C localGuess = selection.guess, localSlope = r.d;
                static constexpr double unbounded = 1.e20;
                double guard = unbounded;

                void predictGain() {
                    const auto &layer = selection.mark.layer;
                    page.map.pull(page.map.layers.size(), {}, 0, &logs, 0, &directions);
                    const auto t = page.map.tail(layer.word, {});
                    logs[r.firstReturn] = layer.logW;
                    page.map.pull(page.map.layers.size(), t.values[0], layer.alignedDepth, &logs, r.firstReturn, &directions);
                    for (size_t i = 0; i < layer.word.size(); ++i)
                        logs[2 * r.firstReturn + i] = log10(abs(t.values[i]));
                    // The initial-value derivative is the product of 2*z[i] from i = 1 through p - 1.
                    directions[r.firstReturn] = layer.direction;
                    for (size_t j = 0; j < layer.word.size(); ++j)
                        directions[2 * r.firstReturn + j] = t.values[j] / abs(t.values[j]);
                    if (prepare)
                        exponents.resize(r.p);
                    long double binary = 0;
                    for (int i = 1; i < r.p; ++i) {
                        if (!(i % 4096))
                            checkStop(r.stop);
                        predictedLogGain += static_cast<long double>(logs[i]) + LB;
                        predicted *= directions[i];
                        if (!validPoint(predicted) || abs(predicted) == 0 || !finiteScalar(logs[i]))
                            throw runtime_error("Invalid Julia gain");
                        predicted /= abs(predicted);
                        if (prepare) {
                            long double add = static_cast<long double>(logs[i]) / LB;
                            const auto nearest = round(add);
                            if (abs(add - nearest) <= 8 * numeric_limits<double>::epsilon() * max(1.L, abs(add)))
                                add = nearest;
                            binary += 1 + add;
                            const auto m = max(abs(predicted.real()), abs(predicted.imag()));
                            if (abs(binary) > numeric_limits<int>::max() - 2)
                                throw runtime_error("Julia gain outside exponent range");
                            exponents[i] = int(floor(binary + log2(static_cast<long double>(m))));
                        }
                    }
                }

                void validateBranch(double zoom) const {
                    if (!finiteScalar(zoom) || zoom < choice.zoom ||
                        (target == CorrectionTarget::Minibrot && zoom + 2 > baseGoal - residualMargin))
                        throw runtime_error("Julia branch failed its zoom check");
                    selection.validateBranch(branch, directions);
                }

                void validate(const C &root, const C &derivative, double zoom) const {
                    if (lognorm(root - selection.guess) >= guard ||
                        (guard < unbounded / 10 && !selection.separated(root)) ||
                        lognorm(root - localGuess) + choice.zoom > log10(centerTolerance) ||
                        lognorm(derivative / localSlope - realC(1)) > log10(derivativeTolerance))
                        throw runtime_error("Julia branch failed its center or derivative check");
                    selection.validateNearest(root);
                    validateBranch(zoom);
                }

                Correction orbitResult(C point, const JuliaOrbit &orbit, double zoom) const {
                    const double adjustment = target == CorrectionTarget::Minibrot
                                                  ? 0. : lognorm(orbit.input) - double(predictedLogGain);
                    return {std::move(point), small(orbit.input), small(orbit.derivative), zoom, adjustment,
                            phaseOf(orbit.input) / predicted};
                }

                Correction solveReturn() {
                    auto [point, expected] = matchReturn(r, directions, 2 - choice.zoom);
                    JuliaOrbit orbit(point, r.p, stop, &branch);
                    if (lognorm(orbit.z) - lognorm(orbit.derivative) >= -goal + residualMargin ||
                        lognorm(orbit.derivative / expected - realC(1)) >= -12)
                        throw runtime_error("Julia return failed its forward check");
                    const double zoom = lg(orbit.input * small(orbit.derivative)) + 2;
                    validateBranch(zoom);
                    return orbitResult(std::move(point), orbit, zoom);
                }

                void refineLocalGuess() {
                    // At small periods the parameter shift can be significant during the second return.
                    if (r.firstReturn > maxLocalPeriod || r.zoom > maxLocalScale)
                        return;

                    const C c0 = reduced(page.center), w = reduced(selection.mark.w), h0 = w / reduced(page.d);
                    const C one = realC(1);
                    C z = c0, b = one, e = realC(0);
                    for (int i = 1; i < r.firstReturn; ++i) {
                        e = square(b) + two(z) * e;
                        b = two(z) * b + one;
                        z = square(z) + c0;
                    }
                    const C anchorResidual = z;
                    C ax = one, ac = one, u = w;
                    constexpr int maxSteps = 6;
                    for (int j = 0; j < maxSteps; ++j) {
                        checkStop(r.stop);
                        z = c0 + square(u);
                        ax = ac = one;
                        for (int i = 1; i < r.p - r.firstReturn; ++i) {
                            if (abs(z.x) > 4 || abs(z.y) > 4)
                                break;
                            ax = two(z) * ax;
                            ac = two(z) * ac + one;
                            z = square(z) + c0;
                        }
                        if (j + 1 == maxSteps || lognorm(z) < -25 || lognorm(ax) <= -3 || lognorm(u) < -100)
                            break;
                        C next = u - z / (two(u) * ax);
                        if (lognorm(next / w - one) >= -1)
                            break;
                        u = next;
                    }
                    if (lognorm(z) < -7 && lognorm(anchorResidual) < -5 && lognorm(ax) > -3 && lognorm(b) > 0) {
                        const C linear = u / b;
                        const C lifted = u - (ac / ax) * linear / two(u);
                        const C h = (lifted - e * square(linear) - anchorResidual) / b;
                        const C corrected = ac + ax * two(lifted) * (b + two(e) * h);
                        double radius = lognorm(h0) - 1, samePeriod = radius;
                        for (size_t k = 0; k < page.marks.size(); ++k) {
                            if (&page.marks[k] == &selection.mark)
                                continue;
                            double bound = lognorm((w - reduced(page.marks[k].w)) / b) + log10(.45);
                            radius = min(radius, bound);
                            if (page.choices[k].period == choice.period)
                                samePeriod = min(samePeriod, bound);
                        }
                        if (lognorm(h - h0) >= radius && lognorm(h - h0) < samePeriod && selection.separated(c0 + h))
                            radius = samePeriod;
                        if (lognorm(h - h0) < radius && lognorm(corrected / localSlope - one) < -1) {
                            localGuess = c0 + h;
                            localSlope = corrected;
                            guard = radius;
                        }
                    }
                }

                C inverseSeed() const {
                    // Pull zero back to the first return at the parent center, following the selected branch.
                    const C c0 = reduced(page.center);
                    C u{};
                    for (int i = r.p - 1; i >= r.firstReturn; --i) {
                        if (!(i % 128))
                            checkStop(stop);
                        u = principal(u - c0);
                        const double dot = (phaseOf(u) * conj(directions[i])).real();
                        if (!finiteScalar(dot) || abs(dot) <= 1.e-10)
                            throw runtime_error("Ambiguous Julia inverse");
                        if (dot < 0)
                            u = realC(-1) * u;
                    }
                    return c0 + u / reduced(page.d);
                }

                optional<C> fitProfile(Family &family, vector<Probe> &retained, C &answer) {
                    const Cloud engine{r, 300, 24. + referenceDigits, .4, .6, page.map.base->lanes};
                    family.stop = stop;
                    for (int attempt = 0; ; ++attempt) {
                        try {
                            answer = solveProfile(nullptr, engine, logs, bits, r.c, family, prepare ? &retained : nullptr);
                            break;
                        } catch (const runtime_error &error) {
                            if (string_view(error.what()) == "no-plan")
                                return attempt ? r.c : localGuess;
                            if (attempt || string_view(error.what()) != "inverse failed")
                                throw;
                            checkStop(stop);
                            r.c = inverseSeed();
                            if (lognorm(r.c - selection.guess) + choice.zoom > log10(centerTolerance) ||
                                !selection.separated(r.c))
                                throw;
                            if (!prepare)
                                return r.c;
                            // Rebuild the interpolation at the new seed to preserve the J-PRO plan.
                            family = Family{};
                            family.stop = stop;
                            retained.clear();
                        }
                    }
                    // On short folds finish the interpolated center against the actual orbit before reusing it.
                    if (target == CorrectionTarget::NextFold && r.p <= maxShortFold)
                        return answer;
                    // After repeated folds the interpolation residual can underestimate the error at the minibrot scale.
                    if (!prepare && r.firstReturn <= maxCheckPeriod && r.zoom <= maxLocalScale) {
                        const JuliaOrbit orbit(answer, r.p, stop);
                        const double zoom = lg(orbit.input * small(orbit.derivative)) + 2;
                        if (lognorm(orbit.z) - lognorm(orbit.derivative) >= -zoom - residualMargin)
                            return answer;
                    }
                    return nullopt;
                }

                Correction solveDirect(C point) {
                    const int limit = max(9, 3 + int(ceil(log2(max(2., r.goal - r.zoom)))));
                    for (int step = 0; step < limit; ++step) {
                        JuliaOrbit orbit(point, r.p, stop, &branch);
                        if (lognorm(orbit.z) - lognorm(orbit.derivative) < -goal + residualMargin) {
                            const double zoom = lg(orbit.input * small(orbit.derivative)) + 2;
                            validate(point, orbit.derivative, zoom);
                            return orbitResult(std::move(point), orbit, zoom);
                        }
                        point = point - orbit.z / orbit.derivative;
                    }
                    throw runtime_error("Direct Julia correction did not converge");
                }

                Correction solveProfileRoot(Family family, vector<Probe> &retained, C answer) {
                    C input;
                    auto u = enlarge(answer - r.c, bits);
                    vector<jpro::Seed> seeds;
                    int position = 1;
                    family.observe = [&](int step, const C &value) {
                        if (!step) {
                            seeds.clear();
                            position = max(1, family.pivot);
                        }
                        branch.observe(position, value);
                        if (prepare && (seeds.empty() || position - seeds.back().index >= jpro::spacing(r.p)))
                            seeds.push_back({position, value});
                        const auto &move = family.steps[step];
                        position += move.use < 0 ? 1 : family.family[move.use].length;
                    };
                    C residual = family.eval(answer, u, &input);
                    constexpr int derivativeBits = 115;
                    const int hbits = bits + derivativeBits;
                    const C h{F(1) >> hbits, 0};
                    auto observer = std::exchange(family.observe, {});
                    C derivative = enlarge(family.eval(answer + h, u + enlarge(h, bits)) - residual, hbits);
                    family.observe = std::move(observer);
                    constexpr int maxCorrections = 6;
                    for (int j = 0; j <= maxCorrections; ++j) {
                        checkStop(stop);
                        const double err = lognorm(residual) - lognorm(derivative);
                        if (err < -goal + residualMargin) {
                            const double zoom = lg(input * small(derivative)) + 2;
                            validate(answer, derivative, zoom);
                            const C inputSlope = small(input);
                            const double adjustment = target == CorrectionTarget::Minibrot
                                                          ? 0. : lognorm(inputSlope) - double(predictedLogGain);
                            unique_ptr<jpro::Search> search;
                            if (prepare)
                                search = make_unique<jpro::Search>(jpro::Search{
                                        answer, r.c, bits, workBits, goal + referenceDigits, std::move(logs), std::move(exponents),
                                        std::move(retained), std::move(seeds)});
                            return {answer, inputSlope, small(derivative), zoom, adjustment,
                                    phaseOf(inputSlope) / predicted, std::move(search)};
                        }
                        if (j == maxCorrections)
                            break;
                        const C prior = answer, before = residual;
                        answer = answer - residual / derivative;
                        residual = family.eval(answer, enlarge(answer - r.c, bits), &input);
                        if (!j && err > -goal + 48 && lognorm(residual) < lognorm(before) - 10) {
                            C secant = (residual - before) / (answer - prior);
                            if (lognorm(secant - derivative) < lognorm(derivative) - 15)
                                derivative = secant;
                        }
                    }
                    throw runtime_error("Julia correction did not converge");
                }

                Correction solve(CorrectionMethod method) {
                    if (method == CorrectionMethod::MatchReturn && (prepare || r.zoom > maxLocalScale))
                        throw runtime_error("Julia correction failed outside the direct solver range");
                    predictGain();
                    if (method == CorrectionMethod::MatchReturn)
                        return solveReturn();
                    refineLocalGuess();
                    Family family;
                    vector<Probe> retained;
                    C answer;
                    auto directSeed = fitProfile(family, retained, answer);
                    if (!directSeed)
                        return solveProfileRoot(std::move(family), retained, std::move(answer));
                    if (page.map.layers.empty()) {
                        try {
                            if (auto seed = cycleFoldSeed(r, r.firstReturn, *directSeed, localSlope, page.map.base->anchor))
                                return solveDirect(std::move(*seed));
                        } catch (const runtime_error &) {
                            checkStop(stop);
                        }
                    }
                    return solveDirect(std::move(*directSeed));
                }
            };

            Correction correct(size_t site, CorrectionTarget target, const stop_token &stop) const {
                try {
                    return correctSite(site, target, CorrectionMethod::Standard, stop);
                } catch (const runtime_error &) {
                    checkStop(stop);
                    if (period() > maxLocalPeriod)
                        throw;
                    return correctSite(site, target, CorrectionMethod::MatchReturn, stop);
                }
            }

            Correction correctSite(size_t site, CorrectionTarget target, CorrectionMethod method,
                                   const stop_token &stop) const {
                checkStop(stop);
                JuliaPrecision local(80);
                const bool full = target == CorrectionTarget::Minibrot;
                const auto &mark = marks.at(site);
                const auto &choice = choices.at(site);
                const C slope = d * wide(mark.layer.factor) / mark.w;
                const double scale = lognorm(slope);
                // A page can transfer its center at the minibrot scale even when its preview is much wider.
                const double centerDigits = ceil(2. * scale);
                const double baseGoal = full ? centerDigits + locateMargin
                                             : max(ceil(1.5 * scale) + foldMargin, centerDigits + centerMargin);
                if (!finiteScalar(scale) || scale <= 0 || choice.zoom + 24 > baseGoal)
                    throw runtime_error("Insufficient scale separation");
                const bool prepare = full && jpro::eligible(map.base->lanes, choice.period, baseGoal);
                const double goal = baseGoal + map.base->extraDigits;
                const int referenceDigits = prepare ? map.base->referenceDigits : 0;
                JuliaPrecision precision(goal + workMargin + referenceDigits);
                const C guess = reduced(center) + reduced(mark.w) / reduced(d);
                Input r{scale, goal, choice.period, guess, {}, slope, map.base->periods, stop};
                r.firstReturn = period();
                r.tailStart = max(period() + 1, 2 * period() - JuliaBranch::window + 1);
                for (const auto &l: map.layers)
                    r.periods.push_back(2 * l.previous + int(l.word.size()));
                r.periods.push_back(r.p);
                const BranchSelection selection{*this, mark, choice, guess};
                SiteSolver solver{selection, r, target, baseGoal, prepare, referenceDigits};
                return solver.solve(method);
            }

        public:
            JuliaPage(shared_ptr<const JuliaBase> source, vector<JuliaLayer> path, C origin, C input, C parameter,
                      const stop_token &stop, double parentRadius = 0) :
                map(std::move(source), std::move(path)), center(std::move(origin)), a(std::move(input)),
                d(std::move(parameter)), unit(0, 256) {
                JuliaPrecision local(80);
                const int parent = period();
                if (2LL * parent + 3 > numeric_limits<int>::max())
                    throw runtime_error("Period exceeds the locator integer range");
                double maxQ = 0.;
                map.branches(stop, [&](const string &word, Z q, Z factor, size_t aligned) {
                    const C root = principal(wide(q) / a);
                    if (choices.empty())
                        unit = magnitude(root);
                    for (int sign: {1, -1}) {
                        C w = realC(sign) * root;
                        const Z v = narrow(w / C{unit, 0});
                        if (!validPoint(v))
                            continue;
                        choices.push_back({v, 2 * parent + int(word.size()), 2 - lognorm(w / d),
                                           (sign == 1 ? "+" : "-") + word});
                        marks.push_back({{parent, word, lognorm(w), q, factor, phaseOf(w), aligned}, w});
                        maxQ = max(maxQ, abs(q));
                    }
                });
                if (choices.empty())
                    throw runtime_error("No stable branches for this view");
                map.frame(narrow(a * C{unit * unit, 0}), maxQ, parentRadius, stop);
            }

            int period() const override {
                return map.layers.empty() ? map.base->periods.back()
                                          : 2 * map.layers.back().previous + int(map.layers.back().word.size());
            }
            const vector<JuliaSite> &sites() const override { return choices; }
            double overviewSpan() const override { return map.overviewSpan(); }

            vector<float> preview(int size, Point mid, double span, stop_token stop) const override {
                return map.preview(size, mid, span, stop);
            }

            shared_ptr<const JuliaPreview> previewNext(size_t site, stop_token stop) const override {
                checkStop(stop);
                const auto &layer = marks.at(site).layer;
                auto next = make_shared<JuliaMap>(map.base, map.layers);
                next->layers.push_back(layer);
                // The next input derivative is approximately a * factor / w. Only its phase survives normalization.
                const Z direction = (map.previewScale / abs(map.previewScale)) *
                                    (layer.factor / abs(layer.factor)) / layer.direction;
                double firstQ = 0., maxQ = 0.;
                next->branches(stop, [&](const string &, Z q, Z, size_t) {
                    if (firstQ == 0.)
                        firstQ = abs(q);
                    maxQ = max(maxQ, abs(q));
                });
                // The pattern still exists when there are no stable targets for a further fold.
                next->frame(direction * (firstQ > 0. ? firstQ : 1.), maxQ, map.radius, stop);
                return next;
            }

            Page advance(size_t site, stop_token stop) const override {
                auto result = correct(site, CorrectionTarget::NextFold, stop);
                auto path = map.layers;
                path.push_back(marks.at(site).layer);
                // Calibrate only the stored profile so later folds do not duplicate the gain error.
                path.back().logW += result.logGainCorrection;
                path.back().direction *= result.directionCorrection;
                return make_shared<JuliaPage>(map.base, std::move(path), std::move(result.origin), std::move(result.input),
                                              std::move(result.parameter), stop, map.radius);
            }

            JuliaLocation initialMinibrot() const override {
                if (!map.layers.empty())
                    throw runtime_error("Only the first stage has a solved anchor");
                return {decimal(center.x), decimal(center.y), map.base->anchorZoom, period()};
            }

            JuliaLocation locate(size_t site, stop_token stop) const override {
                auto result = correct(site, CorrectionTarget::Minibrot, stop);
                JuliaLocation loc{decimal(result.origin.x), decimal(result.origin.y), result.zoom, choices.at(site).period};
                if (result.search)
                    loc.plan = make_shared<jpro::Plan>(std::move(result.search), loc);
                return loc;
            }

            JuliaLocation transfer(Point v, double span) const override {
                if (!validPoint(v) || !finiteScalar(span) || span <= 0)
                    throw runtime_error("Invalid Julia coordinate");
                JuliaPrecision local(80);
                const double zoom = 2 - lognorm(C{unit, 0} / d) + log10(3. / span);
                JuliaPrecision precision(zoom + 80);
                if (zoom + 20 > center.x.get_prec() * LB || zoom + 20 > center.y.get_prec() * LB)
                    throw runtime_error("Insufficient center precision");
                if (v == Point{})
                    return {decimal(center.x), decimal(center.y), zoom, period()};
                const C target = reduced(center) + wide(v) * C{unit, 0} / reduced(d);
                return {decimal(target.x), decimal(target.y), zoom, period()};
            }
        };

        // A long cycle can have large intermediate coefficients even when its center is well conditioned.
        Candidate directJuliaAnchor(const Input &r, const Candidate *seed = nullptr) {
            JuliaPrecision precision(r.goal + 80);
            C point = seed ? reduced(seed->center) : reduced(r.c) - reduced(r.z) / r.d;
            const int guardDigits = r.p <= 1024 && r.zoom <= 300 ? 12 : 4;
            for (int pass = 0; pass < 24; ++pass) {
                checkStop(r.stop);
                if (lognorm(point - r.c) > -r.zoom + 6)
                    break;
                if (seed && lognorm(point - seed->center) > -seed->zoom - 2)
                    break;
                JuliaOrbit orbit(point, r.p, r.stop);
                if (abs(lognorm(orbit.derivative) - lognorm(r.d)) > 2)
                    break;
                const C correction = orbit.z / orbit.derivative;
                const double zoom = lg(orbit.input * orbit.derivative) + 2;
                if (lognorm(correction) < -max(r.goal, zoom) - guardDigits && zoom > r.zoom - 2 && zoom < r.goal + 8) {
                    if (seed && pass == 0)
                        return *seed;
                    r.recordFactors(orbit.input, orbit.derivative);
                    return {std::move(point), zoom};
                }
                point = point - correction;
            }
            throw runtime_error("Julia anchor did not converge");
        }

        template<Number Num>
        Candidate solveJuliaAnchor(const MB2Reference<Num> &ref, Input &r, JuliaBase &base,
                                   vector<complex<dex>> &extra) {
            const bool imaginaryUnit = r.c.x == 0 && abs(r.c.y) == 1;
            const double maxGoal = min(r.goal + 12, 2 * r.zoom + 48);
            const double radius = rff_math::log10(ref.dcMax);
            // Extend only the navigator's local orbit, keeping the displayed reference and search radius intact.
            auto extend = [&](Input &orbit) {
                checkStop(orbit.stop);
                auto component = [](const F &v) {
                    mp_exp_t e = 0;
                    const double m = mpf_get_d_2exp(&e, v.get_mpf_t());
                    return dex{int64_t(e), m};
                };
                if (extra.empty())
                    base.levels = readLevels(ref, orbit);
                extra.emplace_back(component(orbit.z.x), component(orbit.z.y));
                base.levels.push_back(lognorm(orbit.z));
                orbit.d = two(orbit.z) * orbit.d + realC(1);
                orbit.z = square(orbit.z) + orbit.c;
                orbit.goal = 2 * lognorm(orbit.d) + 3;
                orbit.periods.back() = ++orbit.p;
            };
            // If the first predicted center is outside the view, look for an in-view return before period doubling.
            if (!imaginaryUnit && r.p <= 512 && r.zoom <= 300 && lognorm(r.z) - lognorm(r.d) > radius) {
                Input next = r;
                while (next.p + 1 < 2 * r.p && lognorm(next.z) > -1.e9 && lognorm(next.z) <= 1.) {
                    extend(next);
                    if (next.goal > maxGoal)
                        break;
                    if (next.goal < r.zoom + 3 || lognorm(next.z) - lognorm(next.d) > radius)
                        continue;
                    try {
                        auto candidate = directJuliaAnchor(next);
                        if (lognorm(candidate.center - r.c) <= radius) {
                            r = std::move(next);
                            return candidate;
                        }
                    } catch (const runtime_error &) {
                        checkStop(r.stop);
                    }
                }
                extra.clear();
                base.levels.clear();
                r.recordFactors({}, {});
            }
            if (r.goal < r.zoom + 3)
                throw runtime_error("Choose a deeper view near a minibrot");
            auto canExtend = [&] {
                if (base.anchor == JuliaAnchor::RealTip || r.p == numeric_limits<int>::max() || extra.size() >= 6)
                    return false;
                return !extra.empty() || imaginaryUnit ||
                       (r.zoom > 600 && r.p >= 256 && findJuliaCycle(r.c, 96, 32, .7 * r.zoom, r.stop).period);
            };
            for (;;) {
                checkStop(r.stop);
                try {
                    JuliaPrecision precision(r.goal + 52);
                    Candidate a;
                    try {
                        if (extra.empty()) {
                            a = estimate(ref, r, base.lanes, 2.);
                            if (r.p <= 512 && r.zoom <= 300)
                                a = directJuliaAnchor(r, &a);
                        } else if (r.zoom <= 600 || r.p < 256)
                            a = directJuliaAnchor(r);
                        else
                            a = reuse(ref, r, base.lanes, 2., base.levels);
                    } catch (const CycleGrowthError &) {
                        if (!canExtend())
                            throw;
                        a = directJuliaAnchor(r);
                    }
                    if (lg(a.center - r.c) <= radius)
                        return a;
                } catch (const runtime_error &) {
                    checkStop(r.stop);
                    if (!canExtend())
                        throw;
                }
                if (!canExtend() || lognorm(r.z) < -1.e9 || lognorm(r.z) > 1.)
                    throw runtime_error("No usable minibrot in the current view");
                extend(r);
                if (!(r.goal >= r.zoom + 3 && r.goal <= maxGoal))
                    throw runtime_error("Julia anchor outside scale range");
                r.recordFactors({}, {});
            }
        }

        template<Number Num>
        JuliaNavigator::Page juliaAnchor(const MB2Reference<Num> &ref, unsigned threads, stop_token stop,
                                         const ExpLocatorSettings &options) {
            checkStop(stop);
            if (ref.period.empty() || !ref.getReturnMapDerivs().empty() || !ref.getCompressor().empty())
                throw runtime_error("Recompute without Return Map or reference compression");
            const auto p = ref.longestPeriod();
            const auto &values = ref.getCompressedArray();
            if (p < 2 || p > itt::ref(numeric_limits<int>::max()) || values.size() < p || ref.checkpoints.size() < 2 ||
                ref.checkpoints.back().refIteration != p || ref.fpgBn.is_zero())
                throw runtime_error("A complete periodic reference is required");
            JuliaPrecision local(80);
            auto component = [](dex v) { return scaled(v.get_mantissa(), v.get_exp2()); };
            C d{component(ref.fpgBn.re), component(ref.fpgBn.im)};
            const bool tip = ref.logZoom > 600 && p >= 256 && ref.period.size() == 1 &&
                             ref.center.imag.size == 0 && ref.center.real.compare(-2) == 0 &&
                             ref.refSettings.center.imag.size == 0 && ref.refSettings.center.real.compare(-2) == 0;
            // At the tip the nearest center has |D_p| * (c + 2) approaching pi^2 / 4. Check the solved point below.
            const double pi = acos(-1.);
            const bool extend = tip && p < itt::ref(numeric_limits<int>::max()) && values.size() > p &&
                                lognorm(d) + rff_math::log10(ref.dcMax) < log10(pi * pi / 4.);
            if (extend)
                d = two(two(d)) + realC(1);
            const double goal = 2 * lognorm(d) + 3;
            if (!(goal >= ref.logZoom && goal <= 2 * ref.logZoom + 48))
                throw runtime_error("Choose a deeper view near a minibrot");
            JuliaPrecision precision(goal + 52);
            Input input{ref.logZoom, goal, int(p), fromFixed(ref.center),
                        tip ? realC(2) : fromFixed(ref.checkpoints.back().z), d, {}, stop};
            for (auto k: ref.period) {
                if (k < 1 || k > p || (!input.periods.empty() && int(k) <= input.periods.back()))
                    throw runtime_error("Invalid period order");
                input.periods.push_back(int(k));
            }
            if (extend)
                input.periods.back() = ++input.p;
            pair<C, C> factors;
            input.factors = &factors;
            auto base = make_shared<JuliaBase>();
            base->extraDigits = clamp(options.jgmnExtraDigits, 0, ExpLocatorSettings::MAX_EXTRA_DIGITS);
            base->referenceDigits = clamp(options.jproExtraDigits, 0, ExpLocatorSettings::MAX_EXTRA_DIGITS);
            base->anchor = tip ? JuliaAnchor::RealTip : JuliaAnchor::General;
            base->lanes = int(clamp(threads, 1u, 16u));
            const int original = input.p;
            vector<complex<dex>> extra;
            auto anchor = solveJuliaAnchor(ref, input, *base, extra);
            if (base->extraDigits) {
                const double digits = max(input.goal, anchor.zoom) + 12 + base->extraDigits;
                anchor.center = refineCenter(anchor.center, input.p, anchor.zoom, digits, stop, &factors);
                if (lg(anchor.center - input.c) > rff_math::log10(ref.dcMax))
                    throw runtime_error("Refined Julia center outside the view");
            }
            if (lg(factors.first) < -1.e9 || lg(factors.second) < -1.e9)
                throw runtime_error("No usable minibrot in the current view");
            base->parameter = narrow(anchor.center);
            base->anchorZoom = anchor.zoom;
            base->end = narrow(input.z);
            base->periods = input.periods;
            if (extra.empty())
                base->levels = readLevels(ref, input);
            base->directions.resize(input.p);
            Z u{1, 0};
            int64_t exponent = 0;
            for (int i = input.p - 1; i > 0; --i) {
                if (!(i % 1024))
                    checkStop(stop);
                auto v = i < original ? static_cast<complex<dex>>(values.at(i)) : extra.at(i - original);
                // The coefficient cutoff needs the full binary exponent, including any scale left in the mantissa.
                v.re.normalize();
                v.im.normalize();
                const auto e = v.re.is_zero() ? v.im.get_exp2()
                               : v.im.is_zero() ? v.re.get_exp2()
                                                : max(v.re.get_exp2(), v.im.get_exp2());
                auto extract = [e](dex x) {
                    return x.get_mantissa() == 0 ? 0.
                                                 : ldexp(x.get_mantissa(), int(max<int64_t>(-1000, x.get_exp2() - e)));
                };
                const Z axis{2 * extract(v.re), 2 * extract(v.im)};
                if (norm(axis) == 0)
                    throw runtime_error("Singular critical orbit");
                base->directions[i] = axis / abs(axis);
                u /= axis;
                int shift = 0;
                frexp(max(abs(u.real()), abs(u.imag())), &shift);
                u *= ldexp(1., -shift);
                exponent += shift - e;
                if (exponent - e > 1000)
                    throw runtime_error("Unstable Julia scale");
                if (exponent - e >= -160)
                    base->terms.push_back({i, (u / axis) * ldexp(1., int(exponent - e))});
            }
            base->origin = -base->end;
            base->gain = 1.;
            for (auto [i, b]: base->terms) {
                if (norm(b) > 1.e-34)
                    base->previewTerms.push_back(b);
                const Z root = sqrt(1. + 4. * b * base->origin);
                base->origin = 2. * base->origin / (1. + root);
                base->gain *= root;
            }
            reverse(base->previewTerms.begin(), base->previewTerms.end());
            if (!validPoint(base->gain) || abs(base->gain) == 0)
                throw runtime_error("Cannot normalize Julia inverse");
            return make_shared<JuliaPage>(base, vector<JuliaLayer>{}, std::move(anchor.center), small(factors.first),
                                          small(factors.second), stop);
        }
    } // namespace

    JuliaNavigator::Page JuliaNavigator::start(const MB2ReferenceBase &ref, unsigned threads, std::stop_token stop,
                                               const ExpLocatorSettings &options) {
        if (auto deep = dynamic_cast<const MB2Reference<dex> *>(&ref))
            return juliaAnchor(*deep, threads, stop, options);
        if (auto normal = dynamic_cast<const MB2Reference<double> *>(&ref))
            return juliaAnchor(*normal, threads, stop, options);
        throw std::runtime_error("Use a double or extended-exponent reference");
    }
} // namespace merutilm::rff2

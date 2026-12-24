//
// Modified by GPT-6 on 2026-12-19
//

namespace merutilm::rff2 {
    namespace {
        template<Number Num>
        // Rank inverse images of zero before resolving the selected branches at full precision.
        Candidate extraPeriod(const MB2Reference<Num> &ref, int lanes, stop_token token, const SearchWindow &window,
                              SearchPass &pass) {
            using V = merutilm::rff2::complex<dex>;
            using U = std::complex<double>;
            auto &cuts = ref.checkpoints;
            auto &values = ref.getCompressedArray();
            const int p = int(ref.longestPeriod());
            const double z = ref.logZoom;
            if (p <= 0 || z < 5 || !ref.getCompressor().empty() ||
                int(values.size()) < p || cuts.size() < 2 || cuts.back().refIteration != itt::ref(p))
                throw runtime_error("data");
            auto convert = [](const V &v) {
                return C{scaled(v.re.get_mantissa(), v.re.get_exp2()), scaled(v.im.get_mantissa(), v.im.get_exp2())};
            };
            auto signedPx = [&](const F &f) { return (f < 0 ? -1. : 1.) * pow(10., lg(f) + z); };
            auto ratio = [&](const C &u) {
                return max(abs(signedPx(u.x)) / window.halfWidth, abs(signedPx(u.y)) / window.halfHeight);
            };
            auto divide = [](const V &t, const V &d) {
                return (t * V{d.re, -d.im} / d.norm_sqr()).try_normalized_value();
            };
            workBits = 192;
            auto anchors = restoreCuts(ref);
            V last = anchors.empty() ? static_cast<V>(cuts.back().z)
                                     : V{dex(anchors.back().x.get_d()), dex(anchors.back().y.get_d())};
            V center = static_cast<V>(ref.center);
            C cc = convert(center);
            U c(cc.x.get_d(), cc.y.get_d());

            struct Branch {
                U value, slope, product;
            };
            vector<Branch> tree{{U{}, U{}, U{1., 0.}}};
            vector<V> moves(cuts.size());
            vector<double> levels;
            struct Trial {
                double score;
                V delta, goal, slope;
                int depth;
                double gap, distance;
            };
            vector<Trial> trials;
            if (z < 24)
                throw runtime_error("coarse zoom");
            V net = V::ONE;
            for (size_t j = 1; j < cuts.size(); j++)
                net = (net * cuts[j].fzgAn).try_normalized_value();
            auto unit = [&](const V &v) {
                auto a = convert(v);
                auto f = [&](const F &x) { return (x < 0 ? -1. : 1.) * pow(10., lg(x) - z); };
                return U{f(a.x), f(a.y)};
            };
            V matchedB = ref.fpgBn;
            auto terminal = convert(last);
            if (norm(U{terminal.x.get_d(), terminal.y.get_d()}) >= 4.) {
                V ap = V::ONE, bp = V::ONE;
                for (int j = 1; j < p; j++) {
                    if (!(j & 4095))
                        checkStop(token);
                    auto at = static_cast<V>(values[j]);
                    ap = (ap * (at + at)).try_normalized_value();
                    bp = (bp * (at + at) + V::ONE).try_normalized_value();
                }
                auto agree = [&](V a, V b) {
                    auto u = unit(a), v = unit(b);
                    return abs(u - v) < 1e-7 * abs(v);
                };
                if (agree(net, ap * (last + last)) && agree(matchedB, bp * (last + last) + V::ONE)) {

                    net = divide(net, last + last);
                    matchedB = divide(matchedB - V::ONE, last + last);
                }
            }
            U A = unit(net), B = unit(matchedB);
            if (!(abs(A) > 1e-20 && abs(A) < 1e6 && abs(B) > 1e-20 && abs(B) < 1e6))
                throw runtime_error("gain");
            auto approx = [&](const V &v) {
                auto a = convert(v);
                return U{a.x.get_d(), a.y.get_d()};
            };
            U end = approx(last);
            vector<U> trail;
            for (int j = p - 1; j >= 1 && trail.size() < 80; --j)
                trail.push_back(approx(static_cast<V>(values[j])));
            vector<double> bound(trail.size() + 1, 0.);
            for (int j = int(trail.size()) - 1; j >= 0; --j) {
                double r = abs(trail[j]);
                bound[j] = (r < 1e-14 ? 0. : (1. / (r * r) + bound[j + 1] / (2. * r)) * 1.000000000001);
            }
            struct Envelope {
                U center;
                double radius, least, most;
            };
            // Propagate bounds on the displaced orbit to discard whole inverse subtrees.
            vector<Envelope> region;

            {
                double r = std::hypot(window.x, window.y) * 1.040001 * abs(B), low = 1., high = 1.;
                size_t n = 0;
                for (auto a: trail) {
                    if (norm(a) < 1e-28)
                        break;
                    r /= (2. * abs(a));
                    ++n;
                }
                while (n > 0) {
                    double a = abs(trail[--n]);
                    low *= max(0., 1. - r / a);
                    high *= 1. + r / a;
                    r *= 2. * a + r;
                }
                double cap = (window.linearLimit + .001) * abs(B);
                r = finiteScalar(r) ? min(cap, r * 1.000001 + 1e-12) : cap;
                if (!finiteScalar(low) || !finiteScalar(high)) {
                    low = 0;
                    high = 1e100;
                }
                U site = end;
                region.push_back({site, r, low * .99999, high * 1.00001});
                for (int t = 1; t <= 16; t++) {
                    const auto b = region.back();
                    const double size = abs(site);
                    double lo = b.least * 2. * max(0., size - b.radius), hi = b.most * 2. * (size + b.radius);
                    r = b.radius * (2. * size + b.radius) * 1.0000001 + 1e-11;
                    site = site * site + c;
                    if (!finiteScalar(r) || r > 1e6 || !finiteScalar(hi))
                        break;
                    region.push_back({site, r, lo * .99999, hi * 1.00001});
                }
            }
            double cutoff[12];
            fill_n(cutoff, 12, 1e100);
            for (int step = 1; step <= 16; step++) {
                checkStop(token);
                vector<Branch> leaves;
                leaves.reserve(tree.size() * 2);
                double best = 1e20;
                double weight = std::exp2(step * .5);
                double logLimit = min(40., max(1e-8, cutoff[11] / weight + 1e-9));
                double hi = 0.01 * pow(10., logLimit), lo = 0.0001 / hi;
                size_t visited = 0;
                for (auto &root: tree) {
                    if ((++visited & 1023) == 0)
                        checkStop(token);
                    U u = std::sqrt(root.value - c);
                    for (auto w: {u, -u}) {
                        if (abs(w) < 1e-14)
                            continue;
                        U slope = (root.slope - 1.) / (2. * w);
                        U prod = root.product * (2. * w);
                        if (step < 16) {
                            const int remain = 16 - step;
                            bool possible = remain >= int(region.size());
                            for (int j = remain; !possible && j > 0; --j) {
                                const auto &b = region[j];
                                if (norm(w - b.center) > b.radius * b.radius)
                                    continue;
                                if (cutoff[11] < 38 * weight) {
                                    const double size = abs(A * B) * norm(prod);
                                    if (size * b.least * b.least > 1.415 * hi || size * b.most * b.most < .999 * lo)
                                        continue;
                                }
                                possible = true;
                            }
                            if (possible)
                                leaves.push_back({w, slope, prod});
                        }

                        U h = w - end, linear = h / B, change = 1.;
                        if (abs(linear) > window.linearLimit)
                            continue;
                        if (norm(h) > region[0].radius * region[0].radius)
                            continue;
                        size_t j = 0;
                        bool skip = false;
                        U base = A * B * prod * prod;
                        for (auto a: trail) {
                            if ((j & 1) == 0 && bound[j] > 0.) {
                                double delta2 = norm(h) * bound[j] * bound[j];
                                if (delta2 < .25) {
                                    double eta = std::sqrt(delta2);
                                    double rel = eta / (1. - eta) + 1e-9;
                                    U cur = base * change * change;
                                    double size = max(abs(cur.real()), abs(cur.imag()));
                                    double err = (abs(cur.real()) + abs(cur.imag())) * rel;
                                    if (size + err < lo || size - err > hi ||
                                        abs(linear.real()) >
                                                window.x * 1.04 + (abs(linear.real()) + abs(linear.imag())) * rel ||
                                        abs(linear.imag()) >
                                                window.y * 1.04 + (abs(linear.real()) + abs(linear.imag())) * rel) {
                                        skip = true;
                                        break;
                                    }
                                }
                            }
                            ++j;
                            if (norm(a) < 1e-28)
                                break;
                            U s = std::sqrt(1. + h / (a * a));
                            U m = 2. / (1. + s);
                            change *= s;
                            linear *= m;
                            h = h * m / (2. * a);
                            if (norm(h) < 1e-23)
                                break;
                        }
                        if (skip) {
                            continue;
                        }
                        double dist = max(abs(linear.real()) / window.x, abs(linear.imag()) / window.y);
                        if (!(dist <= 1.04))
                            continue;
                        U gain = prod * change;
                        U mag = A * B * gain * gain;
                        double gap = log10(max(abs(mag.real()), abs(mag.imag()))) + 2;
                        if (!finiteScalar(gap))
                            continue;
                        best = min(best, abs(gap));
                        double order = (abs(gap) + 1e-10) * std::exp2(step * .5);
                        if (order < cutoff[11]) {
                            int i = 11;
                            while (i && cutoff[i - 1] > order) {
                                cutoff[i] = cutoff[i - 1];
                                --i;
                            }
                            cutoff[i] = order;
                        }
                        V key{dex(w.real()), dex(w.imag())};
                        V deriv{dex(slope.real()), dex(slope.imag())};
                        V d = divide(key - last, matchedB - deriv);
                        if (abs(w - end) > 1e-25) {
                            U corr = linear * B / (w - end);
                            d = (d * V{dex(corr.real()), dex(corr.imag())}).try_normalized_value();
                        }
                        trials.push_back({order, d, key, deriv, step, gap, dist});
                    }
                }
                tree.swap(leaves);
                if (best < 1e-9)
                    break;
            }

            sort(trials.begin(), trials.end(),
                 [](const auto &a, const auto &b) { return a.score < b.score; });

            {
                for (size_t candidate = 0; candidate < trials.size(); candidate++) {
                    if (pass.defer(candidate >= 12))
                        break;
                    checkStop(token);
                    int extra = trials[candidate].depth;

                    auto dc = trials[candidate].delta;
                    auto target = trials[candidate].goal;
                    auto wprime = trials[candidate].slope;
                    workBits = 192;
                    for (int round = 0; round < 9; round++) {
                        V h = dc, b = V::ONE;
                        int k = 1;
                        bool escape = false;
                        for (int i = 1; i < p; i++) {
                            if ((i & 4095) == 0)
                                checkStop(token);
                            if (k < int(cuts.size()) && cuts[k].refIteration == itt::ref(i))
                                moves[k++] = h;
                            auto a = static_cast<V>(values[i]);
                            auto t = a + h;
                            b = (b * (t + t) + V::ONE).try_normalized_value();
                            h = (h * (a + t) + dc).try_normalized_value();
                            if (tooLargeForProbe(h.re, 24) || tooLargeForProbe(h.im, 24)) {
                                escape = true;
                                break;
                            }
                        }
                        if (escape)
                            break;
                        moves.back() = h;
                        V t = last + h;
                        if ((b - wprime).is_zero())
                            break;
                        auto shift = divide(t - target - wprime * dc, b - wprime);
                        if (!shift.is_zero() && lognorm(convert(shift)) + z >= -6 && round < 7) {
                            dc = (dc - shift).try_normalized_value();
                            if (!(ratio(convert(dc)) < 2))
                                break;
                            continue;
                        }
                        vector<double> tailLogs;
                        for (int i = 0; i < extra; i++) {
                            if (t.is_zero() || tooLargeForProbe(t.re, 20) || tooLargeForProbe(t.im, 20)) {
                                escape = true;
                                break;
                            }
                            tailLogs.push_back(lognorm(convert(t)));
                            b = (b * (t + t) + V::ONE).try_normalized_value();
                            t = (t * t + center + dc).try_normalized_value();
                        }
                        if (escape || b.is_zero())
                            break;
                        auto corr = divide(t, b);
                        auto here = convert(dc);
                        if (corr.is_zero() || lognorm(convert(corr)) + z < -6) {
                            if (!(ratio(here) <= 0.600001))
                                break;
                            double goal = 2 * lognorm(convert(b)) + 3;
                            if (goal < z - 1 || goal > 2 * z + 60)
                                break;
                            workBits = mp_bitcnt_t(ceil((max(goal, z) + 64) / LB));
                            Input r{z, goal, p, fromFixed(ref.center), {}, convert(b), {}, token};
                            if (levels.empty())
                                levels = readLevels(ref, r);
                            auto logs = levels;
                            logs.insert(logs.end(), tailLogs.begin(), tailLogs.end());
                            r.p += extra;
                            vector<C> seed;
                            for (auto &m: moves)
                                seed.push_back(convert(m));
                            seed.push_back(C{});
                            seed.push_back(reduced(here));

                            try {
                                auto ans = reuse(ref, r, lanes, 2., logs, &seed, anchors.empty() ? nullptr : &anchors);
                                auto shift = ans.center - r.c;
                                if (ratio(shift) <= 0.600000000002 && finiteScalar(ans.zoom)) {
                                    ans.period = r.p;
                                    return ans;
                                }
                            } catch (const std::exception &ex) {
                            }
                            break;
                        }
                        dc = (dc - corr).try_normalized_value();
                        if (!(ratio(convert(dc)) < 2))
                            break;
                    }
                }
            }
            throw runtime_error("no candidate");
        }

        template<Number Num>
        // Continue the displayed trajectory when a short inverse branch did not yield a nearby root.
        Candidate follow(const MB2Reference<Num> &ref, int lanes, stop_token token, bool predict,
                         const SearchWindow &window, SearchPass &pass) {
            using V = merutilm::rff2::complex<dex>;
            const auto &cuts = ref.checkpoints;
            const int p = int(ref.longestPeriod());
            const double Z = ref.logZoom;
            if (p <= 0 || Z < 4 || cuts.size() < 2 || cuts.back().refIteration != itt::ref(p) || !ref.getCompressor().empty())
                throw runtime_error("data");
            auto convert = [](const V &v) {
                return C{scaled(v.re.get_mantissa(), v.re.get_exp2()), scaled(v.im.get_mantissa(), v.im.get_exp2())};
            };
            auto signedPx = [&](const F &f) { return (f < 0 ? -1. : 1.) * pow(10., lg(f) + Z); };
            auto ratio = [&](const C &u) { return max(abs(signedPx(u.x)) / window.x, abs(signedPx(u.y)) / window.y); };
            auto old = restoreCuts(ref);
            workBits = mp_bitcnt_t(ceil((Z + 60) / LB));
            C center = fromFixed(ref.center);
            C z = old.empty() ? fromFixed(cuts.back().z) : old.back();
            C b = small(convert(ref.fpgBn));
            auto precision = workBits;
            Mini op(160);
            const auto &values = ref.getCompressedArray();
            if (values.size() < size_t(p))
                throw runtime_error("short orbit");
            auto scalar = [](const F &f) {
                mp_exp_t e = 0;
                double m = mpf_get_d_2exp(&e, f.get_mpf_t());
                return dex{int64_t(e), m};
            };
            auto toV = [&](const C &x) { return V{scalar(x.x), scalar(x.y)}; };
            if (predict && Z >= 24 && Z <= 600 && p >= 50000) {
                workBits = mp_bitcnt_t(ceil((2 * Z + 100) / LB));
                V net = V::ONE;
                for (size_t k = 1; k < cuts.size(); k++)
                    net = (net * cuts[k].fzgAn).try_normalized_value();
                double beta = lognorm(b) - lognorm(convert(net));

                Input scan{Z, 2 * Z + 12, 3 * p, fromFixed(ref.center), {}, {}, {}, token};
                for (auto k: ref.period)
                    if (k > 0 && k <= itt::ref(p))
                        scan.periods.push_back(int(k));
                Cloud probe{scan, 56, 24, .50, 1.5, min(4, lanes)};
                Counters stats;
                Tape tape;
                struct Option {
                    int period;
                    double rank, px, gain;
                };
                vector<Option> options;
                const int horizon = 12 * p;
                scan.p = horizon;
                try {
                    probe.eval(scan.c, scan.goal + probe.pad, stats, tape, [&](int i, double A, double l, const C &) {
                        if (pass.defer(i < p && stats.products > 360000))
                            throw runtime_error("defer scan");
                        if (i < p)
                            return;
                        double px = l - A - beta + Z, gap = 2 * A + beta + 2 - 2 * Z;
                        if (px < 2.45 && gap < 4 && gap > -Z + 2 && l < 0.1) {
                            options.push_back({i, px + .23 * abs(gap), px, A + beta});
                        }
                        if (A - l + beta > Z + 18 || pass.defer(stats.products > 360000 || options.size() > 4096))
                            throw runtime_error("enough");
                    });
                } catch (const runtime_error &e) {
                    checkStop(token);
                }

                sort(options.begin(), options.end(),
                     [](const Option &a, const Option &b) { return (a.rank) < (b.rank); });
                for (size_t j = 0; j < options.size(); ++j) {
                    if (pass.defer(j >= 4))
                        break;
                    checkStop(token);

                    try {
                        const auto &item = options[j];
                        scan.p = item.period;
                        scan.d = C{scaled(1., int(round(item.gain / LB))), 0};
                        int bits = int(ceil((Z + clamp(-item.px, 0., 10.) + 2.) / LB));
                        Family f;
                        f.stop = token;
                        C root, origin = scan.c;
                        try {
                            root = interpolate(probe, bits, scan.c, f, lanes);
                        } catch (const runtime_error &ex) {
                            checkStop(token);
                            if (string(ex.what()) != "no convergence")
                                throw;
                            C step{F(1) >> (bits + 70), 0};
                            C h, base, trial;
                            double previous = 1.e20;
                            array<double, 10> history;
                            history.fill(previous);
                            for (size_t round = 0;; ++round) {
                                checkStop(token);
                                C v = f.eval(scan.c + h, enlarge(h, bits));
                                if (round && lognorm(v) > max(0., previous + 1.)) {
                                    for (int halves = 0; halves < 8 && lognorm(v) > previous; halves++) {
                                        trial = C{trial.x >> 1, trial.y >> 1};
                                        h = base - trial;
                                        v = f.eval(scan.c + h, enlarge(h, bits));
                                    }
                                    if (lognorm(v) > previous)
                                        throw runtime_error("no residual decrease");
                                }
                                previous = lognorm(v);
                                auto &prior = history[round % history.size()];
                                if (!finiteScalar(previous) || previous >= prior)
                                    throw runtime_error("stalled correction");
                                prior = previous;
                                C u = f.eval(scan.c + h + step, enlarge(h + step, bits));
                                C d = enlarge(u - v, bits + 70);
                                if (!finiteScalar(lognorm(d)) || lognorm(d) < Z * .5)
                                    throw runtime_error("weak correction");
                                C update = v / d;
                                base = h;
                                trial = update;
                                h = h - update;
                                double off = lognorm(update) + Z;

                                if (!finiteScalar(off) || ratio(h) > 1.5)
                                    throw runtime_error("step outside");
                                if (off < -10) {
                                    scan.d = d;
                                    origin = scan.c + h;
                                    Family rebuild;
                                    rebuild.stop = token;
                                    root = interpolate(probe, bits, origin, rebuild, lanes, true);
                                    f = std::move(rebuild);
                                    break;
                                }
                            }
                        }
                        C measured;
                        auto ans = verify(scan, f, root, origin, bits, 2., &measured);
                        Tape fresh;
                        Counters counter;
                        auto residue = probe.eval(ans.center, scan.goal + probe.pad, counter, fresh);
                        double err = lognorm(residue) - lognorm(measured) + ans.zoom;
                        auto diff = ans.center - scan.c;

                        while (err >= -2 && 2 * err < ans.zoom - Z - 12 && ratio(diff) <= 1.) {
                            const double initial = err;
                            ans.center = ans.center - residue / measured;
                            Tape check;
                            Counters extra;
                            const auto y = probe.eval(ans.center, scan.goal + probe.pad, extra, check);
                            residue = y;
                            err = lognorm(y) - lognorm(measured) + ans.zoom;
                            if (!finiteScalar(err) || err >= initial)
                                throw runtime_error("noncontracting correction");
                            diff = ans.center - scan.c;
                        }
                        if (err < -2 && ratio(diff) <= 1.000000000002 && finiteScalar(ans.zoom)) {
                            ans.period = scan.p;
                            return ans;
                        }
                    } catch (const runtime_error &e) {
                        checkStop(token);
                    }
                }
                workBits = precision;
            }
            if (predict && Z >= 24 && p >= 10000 && lognorm(z) < -20 && lognorm(b) < .87 * Z) {
                V last = toV(z), gain = toV(b);
                auto level = [](const V &v) { return rff_math::log10(v.max()); };
                auto divide = [](const V &t, const V &d) {
                    return (t * V{d.re, -d.im} / d.norm_sqr()).try_normalized_value();
                };
                struct Plan {
                    int length;
                    double cost;
                    V dc;
                };
                vector<Plan> plan;
                vector<double> labels{lognorm(z)};
                vector<int> extraEnds;
                vector<C> extraAnchors;
                auto traverse = [&](int stop, V dc, bool scout) {
                    V a = last, d = gain;
                    if (!scout) {
                        if (Z > 600 || level(gain) + level(dc) < level(last) - 6) {
                            a = (last + gain * dc).try_normalized_value();
                        } else {
                            V delta = dc;
                            d = V::ONE;
                            for (int k = 1; k < p; k++) {
                                if ((k & 8191) == 0)
                                    checkStop(token);
                                auto base = static_cast<V>(values[k]);
                                auto t = (base + delta).try_normalized_value();
                                d = (d * (t + t) + V::ONE).try_normalized_value();
                                delta = (delta * (base + t) + dc).try_normalized_value();
                                if (tooLargeForProbe(delta.re, 24) || tooLargeForProbe(delta.im, 24))
                                    throw runtime_error("early escape");
                            }
                            a = (last + delta).try_normalized_value();
                        }
                    }
                    V h = (a * a + dc).try_normalized_value(), slope = ((a + a) * d + V::ONE).try_normalized_value();
                    int k = 1, cut = 1;
                    for (int i = 1; i <= stop; ++i) {
                        if (!(i % 8192)) {
                            checkStop(token);
                        }
                        auto base = k == p ? last : static_cast<V>(values[k]);
                        V t = (base + h).try_normalized_value();
                        if (tooLargeForProbe(t.re, 24) || tooLargeForProbe(t.im, 24)) {
                            if (scout) {
                                break;
                            }
                            throw runtime_error("suffix escape");
                        }
                        if (!scout && i == stop)
                            return pair{t, slope};
                        if (scout) {
                            double m = level(t), g = level(slope);
                            if (Z > 600) {
                                labels.push_back(.5 * rff_math::log10(t.norm_sqr()));
                                if (i == k && cut < int(cuts.size()) && cuts[cut].refIteration == itt::ref(i)) {
                                    extraEnds.push_back(p + i);
                                    extraAnchors.push_back(fromFixed(cuts[cut].z) + convert(h));
                                    ++cut;
                                }
                            }
                            if (m - g + Z < 2.75 && m < .3 && g < Z + 1.5 && 2 * g > Z && !slope.is_zero()) {
                                V guess = divide(V{} - t, slope);
                                if (ratio(convert(guess)) < 1.1)
                                    plan.push_back({i, m - g + Z + .22 * abs(2 * g + 2 - 2 * Z), guess});
                            }
                            if (pass.defer(plan.size() > 4096) || m - g + Z < -22)
                                break;
                        }
                        slope = (slope * (t + t) + V::ONE).try_normalized_value();
                        if (k == p || t.max() < h.max()) {
                            k = 1;
                            h = (t * t + dc).try_normalized_value();
                        } else {
                            ++k;
                            h = (h * (base + t) + dc).try_normalized_value();
                        }
                    }
                    return pair{V{}, V{}};
                };
                try {
                    traverse(12 * p, V{}, true);
                    sort(plan.begin(), plan.end(),
                         [&](const Plan &a, const Plan &b) { return Z > 600 ? a.length < b.length : a.cost < b.cost; });

                    for (size_t j = 0; j < plan.size(); ++j) {
                        if (pass.defer(j >= 16))
                            break;
                        checkStop(token);
                        const auto &option = plan[j];
                        int len = option.length;

                        V dc = option.dc;

                        try {
                            for (int round = 0; round < 10; ++round) {
                                auto [v, d] = traverse(len, dc, false);
                                if (d.is_zero()) {
                                    break;
                                }
                                V step = divide(v, d);
                                dc = (dc - step).try_normalized_value();

                                if (ratio(convert(dc)) > 1.02) {
                                    if (round == 0 && Z > 600) {
                                        dc = option.dc * V{dex(.25), dex(0.)};
                                        continue;
                                    }
                                    break;
                                }
                                if (level(step) + Z > -4 &&
                                    !(Z <= 600 && level(step) + Z < -1.5 && ratio(convert(dc)) < .01))
                                    continue;
                                double L = 2 * level(d) + 5;
                                if (L > Z * 2 + 32 || L < Z)
                                    break;
                                if (Z <= 600)
                                    L = max(L, 2 * Z + 8);

                                workBits = mp_bitcnt_t(ceil((L + 80) / LB));
                                Input r{Z, L, p, fromFixed(ref.center), convert(v), convert(d), {}, token};
                                for (auto k: ref.period)
                                    if (k > 0 && k <= itt::ref(p))
                                        r.periods.push_back(int(k));
                                C pivot = r.c + convert(dc);
                                Family f;
                                f.stop = token;
                                int bits = int(ceil((Z + 3) / LB));
                                C root, measured;
                                if (Z > 600) {
                                    auto logs = readLevels(ref, r);
                                    r.p = p + len;
                                    logs.insert(logs.end(), labels.begin(), labels.begin() + len);
                                    r.periods.push_back(r.p);
                                    r.extraEnds = &extraEnds;
                                    r.extraAnchors = &extraAnchors;
                                    const Cloud engine{r, 300, 18, .4, .6, lanes};
                                    root = residualSolve(ref, engine, logs, bits, pivot, f);
                                } else {
                                    r.p = p + len;
                                    Cloud probe{r, replayOrder(r.goal), 24, .50, 1.5, min(4, lanes), true};
                                    root = interpolate(probe, bits, pivot, f, lanes, true);
                                }
                                auto ans = verify(r, f, root, pivot, bits, 2., &measured);
                                if (Z <= 600) {
                                    Tape fresh;
                                    Counters counter;
                                    Cloud probe{r, replayOrder(r.goal), 24, .50, 1.5, min(4, lanes), true};
                                    auto residual = probe.eval(ans.center, L + probe.pad, counter, fresh);
                                    double err = lognorm(residual) - lognorm(measured) + ans.zoom;

                                    if (err >= -6) {
                                        if (2 * err > ans.zoom - Z - 12)
                                            break;
                                        ans.center = ans.center - residual / measured;
                                        Tape fresh2;
                                        Counters other;
                                        auto y2 = probe.eval(ans.center, L + probe.pad, other, fresh2);

                                        if (lognorm(y2) - lognorm(measured) + ans.zoom >= -6)
                                            break;
                                    }
                                }
                                auto diff = ans.center - r.c;
                                if (ratio(diff) <= 1.000000000002 && finiteScalar(ans.zoom)) {
                                    ans.period = r.p;
                                    return ans;
                                }
                                break;
                            }
                        } catch (const runtime_error &e) {
                            checkStop(token);
                        }
                        workBits = precision;
                    }
                } catch (const runtime_error &e) {
                    checkStop(token);
                }
                workBits = precision;
            }
            vector<V> tailValues;
            vector<C> anchors;
            vector<int> ends;
            vector<double> tailLogs;
            vector<double> head;
            // This predictive pass precedes the open-ended FPG continuation in locateExtended.
            int candidates = 0;
            for (int j = 1; j <= 8 * p; j++) {
                if ((j & 511) == 1) {
                    checkStop(token);
                    if (j > 1) {
                        anchors.push_back(z);
                        ends.push_back(p + j - 1);
                    }
                }
                double growth = lognorm(z);
                if (growth > 1 || growth < -1e8)
                    break;
                tailLogs.push_back(growth);
                tailValues.push_back(toV(z));
                op.update(b, z, nullptr, 1);
                z = square(z) + center;
                if (lg(z) > 1)
                    break;
                if (lg(z) - lg(b) + Z > 3)
                    continue;
                if (lg(b) < -1e8)
                    break;
                C move = small(z) / b;
                double score = ratio(move);
                if (!(score < 1.08))
                    continue;
                double goal = 2 * lognorm(b) + 3;
                if (goal < Z - 1 || goal > 2 * Z + 50)
                    continue;
                if (pass.defer(++candidates > (predict ? 9 : 4)))
                    break;
                vector<C> warm;
                if (predict) {
                    bool refined = false;
                    V dc = toV(C{} - move), exitZ = toV(z);
                    vector<V> trial(cuts.size() + ends.size());
                    for (int round = 0; round < 10; round++) {
                        V h = dc, deriv = V::ONE;
                        int k = 1;
                        bool escaped = false;
                        for (int i = 1; i < p + j; i++) {
                            if ((i & 8191) == 0)
                                checkStop(token);
                            if (k < int(trial.size())) {
                                int stop = k < int(cuts.size()) ? int(cuts[k].refIteration) : ends[k - cuts.size()];
                                if (stop == i)
                                    trial[k++] = h;
                            }
                            V base = i < p ? static_cast<V>(values[i]) : tailValues[i - p];
                            auto t = base + h;
                            deriv = (deriv * (t + t) + V::ONE).try_normalized_value();
                            h = (h * (base + t) + dc).try_normalized_value();
                            if (tooLargeForProbe(h.re, 24) || tooLargeForProbe(h.im, 24)) {
                                escaped = true;
                                break;
                            }
                        }
                        if (escaped || deriv.is_zero() || k != int(trial.size()))
                            break;
                        auto corr = ((exitZ + h) * V{deriv.re, -deriv.im} / deriv.norm_sqr()).try_normalized_value();
                        if (corr.is_zero() || lognorm(convert(corr)) + Z < -6) {
                            if (ratio(convert(dc)) > 1.000001)
                                break;
                            for (auto &v: trial)
                                warm.push_back(convert(v));
                            warm.push_back(convert(h));
                            warm.push_back(convert(dc));
                            goal = 2 * lognorm(convert(deriv)) + 3;
                            if (goal < Z - 1 || goal > 2 * Z + 50)
                                break;
                            refined = true;

                            break;
                        }
                        dc = (dc - corr).try_normalized_value();
                        if (ratio(convert(dc)) > 2.5)
                            break;
                    }
                    if (!refined)
                        continue;
                } else
                    warm.resize(cuts.size() + ends.size() + 2);
                workBits = mp_bitcnt_t(ceil((max(goal, Z) + 64) / LB));
                Input r{Z, goal, p, fromFixed(ref.center), reduced(z), reduced(b), {}, token};
                if (head.empty())
                    head = readLevels(ref, r);
                auto logs = head;
                logs.insert(logs.end(), tailLogs.begin(), tailLogs.end());
                r.extraEnds = &ends;
                r.extraAnchors = &anchors;
                r.p = p + j;
                vector<C> seed = std::move(warm);
                vector<C> starts;
                for (size_t k = 0; k < cuts.size(); k++)
                    starts.push_back(old.empty() ? fromFixed(cuts[k].z) : old[k]);
                for (auto &a: anchors)
                    starts.push_back(reduced(a));
                try {
                    auto fastExtend = [&]() -> Candidate {
                        if (predict && Z > 600 && r.goal > Z + 10) {
                            try {
                                for (auto k: ref.period)
                                    if (k > 0 && k <= itt::ref(p))
                                        r.periods.push_back(int(k));
                                r.periods.push_back(r.p);
                                const Cloud engine{r, 300, 18, .4, .6, lanes};
                                const C offset = seed.back();
                                int bits = int(ceil((max(Z - 3., -lognorm(offset)) + 2) / LB));
                                C pivot = r.c + offset;
                                Family f;
                                f.stop = r.stop;

                                C result = residualSolve(ref, engine, logs, bits, pivot, f);
                                auto out = verify(r, f, result, pivot, bits, 2.);
                                if (ratio(out.center - r.c) <= 1 && finiteScalar(out.zoom))
                                    return out;
                            } catch (const runtime_error &e) {
                                checkStop(token);
                            }
                            workBits = mp_bitcnt_t(ceil((max(goal, Z) + 64) / LB));
                        }
                        return reuse(ref, r, lanes, 2., logs, &seed, &starts, &ends);
                    };
                    auto ans = fastExtend();
                    auto diff = ans.center - r.c;
                    if (ratio(diff) <= 1 && finiteScalar(ans.zoom)) {
                        ans.period = r.p;
                        return ans;
                    }

                } catch (const std::exception &e) {
                }
                workBits = precision;
            }

            throw runtime_error("no suffix");
        }

    } // namespace
} // namespace merutilm::rff2

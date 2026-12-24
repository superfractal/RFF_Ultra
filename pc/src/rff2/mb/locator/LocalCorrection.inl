//
// Modified by GPT-6 on 2026-12-19
//

namespace merutilm::rff2 {
    namespace {
#ifdef __clang__

#pragma clang fp reassociate(off) contract(off)
#endif

        struct DualWord {
            double h, l;
            DualWord(double x = 0.) : h(x), l(0.) {}
            DualWord(double x, double y) {
                auto r = dd_eft::twoSum(x, y);
                h = r.hi;
                l = r.lo;
            }
            friend DualWord operator+(DualWord a, DualWord b) {
                auto t = dd_eft::twoSum(a.h, b.h);
                return {t.hi, t.lo + (a.l + b.l)};
            }
            friend DualWord operator-(DualWord a, DualWord b) {
                auto t = dd_eft::twoSum(a.h, -b.h);
                return {t.hi, t.lo + (a.l - b.l)};
            }
            friend DualWord operator*(DualWord a, DualWord b) {
                auto t = dd_eft::twoProd(a.h, b.h);
                return {t.hi, t.lo + (a.l * b.h + a.h * b.l)};
            }
        };
        struct Plain {
            DualWord re, im;
            double norm_sqr() const { return re.h * re.h + im.h * im.h; }
            double norm() const { return sqrt(norm_sqr()); }
            friend Plain operator+(Plain a, Plain b) { return {a.re + b.re, a.im + b.im}; }
            friend Plain operator-(Plain a, Plain b) { return {a.re - b.re, a.im - b.im}; }
            friend Plain operator*(Plain a, Plain b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
            friend Plain operator*(Plain a, DualWord x) { return {a.re * x, a.im * x}; }
            friend Plain operator*(Plain a, double x) { return {{a.re.h * x, a.re.l * x}, {a.im.h * x, a.im.l * x}}; }
            Plain &operator+=(Plain a) { return *this = *this + a; }
        };
        // Search a bounded neighborhood when a short orbit offers no usable inverse branch.
        Candidate probeGrid(const MB2ReferenceBase &ref, stop_token token, const SearchWindow &window, SearchPass &pass) {
            double Z = ref.logZoom;
            int p = int(ref.longestPeriod());
            if (p <= 0 || p > 4096 || Z < 4 || Z > 240)
                throw runtime_error("grid limit");
            workBits = mp_bitcnt_t(ceil((2 * Z + 96) / LB));
            C origin = fromFixed(ref.center);
            F pixel(pow(10., -Z), workBits);
            auto inside = [&](const C &a, double limit) {
                return abs(a.x) <= pixel * (window.x * limit) && abs(a.y) <= pixel * (window.y * limit);
            };
            struct Hint {
                int period;
                C delta;
                double merit;
            };
            vector<Hint> hints;
            Buffer w;
            Mini op(workBits);
            for (int stage = 0; stage < 2; stage++) {
                hints.clear();
                if (stage == 1) {
                    if (Z > 24 || p > 256)
                        break;
                    struct Cell {
                        int x, y, w, h;
                    };
                    vector<Cell> cells{{0, 0, int(ceil(window.x)), int(ceil(window.y))}};
                    for (size_t k = 0; k < cells.size(); k++) {
                        if (pass.defer(k >= 1500 || hints.size() >= 1024))
                            break;
                        if ((k & 15) == 0)
                            checkStop(token);
                        auto [x, y, sx, sy] = cells[k];
                        C off{pixel * x, pixel * y};
                        C c = origin + off, z = c, d = blank(workBits);
                        d.x = 1;
                        double unit = pow(10., -Z), r = hypot(sx, sy) * unit, e = r;
                        bool refine = false;
                        for (int i = 2; i <= 4 * p + 96; i++) {
                            double mag = hypot(z.x.get_d(), z.y.get_d());
                            if (mag > 2.0000001 + e) {
                                break;
                            }
                            if (mag > 8 || e > 2) {
                                refine = true;
                                break;
                            }
                            e = (e * (2 * mag + e) + r) * 1.00000001;
                            op.update(d, z, nullptr, 1);
                            w.raw(z, c);
                            if (i <= p || hypot(z.x.get_d(), z.y.get_d()) > e || (d.x == 0 && d.y == 0))
                                continue;
                            auto delta = z / d;
                            auto predicted = off - delta;
                            if (inside(predicted, 1.01) && abs(delta.x) <= pixel * (2 * sx) &&
                                abs(delta.y) <= pixel * (2 * sy)) {
                                hints.push_back({i, predicted, lg(delta)});
                            }
                        }
                        if (refine && sy >= 2) {
                            int u = sx / 2, v = sy / 2;
                            for (int a: {-1, 1})
                                for (int b: {-1, 1})
                                    cells.push_back({x + a * u, y + b * v, sx - u, sy - v});
                        }
                    }

                } else {
                    for (int ix: {0, 2, -2, 3, -3})
                        for (int iy: {0, 2, -2, 3, -3}) {
                            C off{pixel * (ix * window.x / 3.), pixel * (iy * window.y / 3.)};
                            C c = origin + off, z = c, d = blank(workBits);
                            d.x = 1;
                            for (int i = 2; i <= 4 * p + 64; i++) {
                                if ((i & 127) == 0) {
                                    checkStop(token);
                                }
                                if (lg(z) > 1)
                                    break;
                                op.update(d, z, nullptr, 1);
                                w.raw(z, c);
                                if (i <= p || lg(z) > -1 || (d.x == 0 && d.y == 0))
                                    continue;
                                auto step = z / d;
                                auto predicted = off - step;
                                if (inside(predicted, 1.25) && inside(step, 1.0))
                                    hints.push_back({i, predicted, lg(step)});
                            }
                        }
                }
                sort(hints.begin(), hints.end(), [](const Hint &a, const Hint &b) {
                    return a.period == b.period ? a.merit < b.merit : a.period < b.period;
                });
                for (size_t j = 0; j < hints.size(); ++j) {
                    if (pass.defer(j >= (stage ? 96u : 24u)))
                        break;
                    const auto &q = hints[j];
                    C c = origin + q.delta;
                    double previous = numeric_limits<double>::max();
                    for (;;) {
                        checkStop(token);
                        C z = c, d = blank(workBits), a = blank(workBits);
                        d.x = 1;
                        a.x = 1;
                        bool escape = false;
                        for (int i = 1; i < q.period; i++) {
                            if (lg(z) > 1 || lg(z) < -Z - 20) {
                                escape = true;
                                break;
                            }
                            op.update(a, z);
                            op.update(d, z, nullptr, 1);
                            w.raw(z, c);
                        }
                        if (escape || (d.x == 0 && d.y == 0))
                            break;
                        auto shift = z / d;
                        c = c - shift;
                        if (!inside(c - origin, 1.25))
                            break;
                        double L = lg(a * d) + 2;
                        if (!finiteScalar(L) || L < Z || L > 2 * Z + 48)
                            break;
                        const double error = lg(shift) + L;
                        if (error < -12 && inside(c - origin, 1.))
                            return {c, L, q.period};
                        if (!finiteScalar(error) || error >= previous)
                            break;
                        previous = error;
                    }
                }
            }
            throw runtime_error("no grid candidate");
        }

        Candidate singleSpan(const MB2ReferenceBase &ref, const fixed_point_complex &offset, int p, stop_token stop) {
            workBits = mp_bitcnt_t(ceil((2 * ref.logZoom + 64) / LB));
            C start = fromFixed(ref.center);
            C delta = fromFixed(offset), c = start + delta;
            array<double, 10> hist{};
            hist.fill(1.e6);
            Buffer w;
            Mini update(workBits);
            for (size_t round = 0;; round++) {
                checkStop(stop);
                double step = lg(delta);
                if (round && (step > hist[(round - 1) % 10] + 10 || (round >= 9 && step >= hist[(round + 1) % 10] - 1)))
                    throw runtime_error("single history");
                hist[round % 10] = step;
                C z = c, d = blank(workBits), amplitude = blank(workBits);
                d.x = 1;
                amplitude.x = 1;
                for (int i = 1; i < p; i++) {
                    if (lg(z) > 3)
                        throw runtime_error("escape");
                    update.update(amplitude, z);
                    update.update(d, z, nullptr, 1);
                    w.raw(z, c);
                }
                if ((d.x == 0 && d.y == 0) || (amplitude.x == 0 && amplitude.y == 0))
                    throw runtime_error("singular");
                delta = (C{} - z) / d;
                double L = lg(amplitude * d) + 2;
                if (!finiteScalar(L) || L < 0 || L > 2 * ref.logZoom + 32)
                    throw runtime_error("single scale");
                c = c + delta;
                if (lg(delta) <= 2 - L) {

                    return {c, L};
                }
            }
        }
        Candidate settle(const MB2Reference<double> &ref, int lanes, stop_token token, double target, double room) {
            const auto &hi = ref.getCompressedArray();
            const auto &low = ref.getCompressedArrayLo();
            const auto &cuts = ref.checkpoints;
            int n = int(cuts.size()) - 1;
            if (low.size() != hi.size() || hi.size() < size_t(ref.longestPeriod()) || !ref.getCompressor().empty())
                throw runtime_error("packed data");
            workBits = mp_bitcnt_t(ceil((target + 42) / LB));
            auto cv = [](Plain z) {
                for (auto x: {z.re.h, z.re.l, z.im.h, z.im.l})
                    if (!finiteScalar(x))
                        throw runtime_error("range");
                return C{F(z.re.h, workBits) + F(z.re.l, workBits), F(z.im.h, workBits) + F(z.im.l, workBits)};
            };
            auto small = [](const C &v) {
                auto word = [](const F &x) {
                    double y = x.get_d();
                    F t = x - y;
                    return DualWord{y, t.get_d()};
                };
                return Plain{word(v.x), word(v.y)};
            };
            struct Entry {
                Plain a, b, response, err, t;
                double floor = 0;
                C seed;
            };
            vector<Entry> blocks(n + 1);
            ChainWorkers team(lanes);
            team.run(n, [&](int lo, int high, Buffer &) {
                for (int k = lo; k < high; k++) {
                    checkStop(token);
                    Plain a{1., 0.}, b{};
                    double floor = 1;
                    for (int i = int(cuts[k].refIteration); i < int(cuts[k + 1].refIteration); i++) {
                        if (!i) {
                            b.re = 1.;
                            continue;
                        }
                        Plain z{{hi[i].re, low[i].re}, {hi[i].im, low[i].im}};
                        z = z * 2.;
                        a = a * z;
                        b = b * z;
                        b.re = b.re + 1.;
                        floor = min(floor, a.norm_sqr());
                    }
                    if (!(floor > 0))
                        throw runtime_error("underflow");
                    blocks[k].a = a;
                    blocks[k].b = b;
                    blocks[k].floor = 0.5 * log10(floor);
                }
            });
            Plain gain{1., 0.}, slope{};
            for (int k = 0; k < n; k++) {
                auto &q = blocks[k];
                q.floor += .5 * log10(gain.norm_sqr());
                gain = gain * q.a;
                slope = slope * q.a + q.b;
                blocks[k + 1].response = slope;
            }
            auto d = cv(slope);
            if (d.x == 0 && d.y == 0)
                throw runtime_error("zero slope");
            double L = lg(cv(gain) * d) + 2;
            if (!(abs(L - target) < 1e-4))
                throw runtime_error("scale mismatch");
            C h = (C{} - fromFixed(cuts.back().z)) / d;
            if (lg(h) + ref.logZoom > 4)
                throw runtime_error("initial offset");
            C center = fromFixed(ref.center) + h;

            double prevError = 1e10;
            for (int round = 0; round < 5; round++) {
                team.run(n, [&](int lo, int high, Buffer &) {
                    for (int k = lo; k < high; k++) {
                        auto &b = blocks[k];
                        if (!round)
                            b.seed = fromFixed(cuts[k].z) + cv(b.response) * h;
                        else
                            b.seed = b.seed + cv(b.t) + cv(b.response) * h;
                    }
                });
                atomic<int> cursor{0};
                team.run(n, [&](int, int, Buffer &) {
                    auto prev = workBits;
                    for (;;) {
                        int k = cursor.fetch_add(1);
                        if (k >= n)
                            break;
                        checkStop(token);
                        auto &b = blocks[k];
                        workBits = mp_bitcnt_t(ceil((max(40., L - b.floor) + 24) / LB));
                        C z = reduced(b.seed), c = reduced(center);
                        Buffer w;
                        for (int i = int(cuts[k].refIteration); i < int(cuts[k + 1].refIteration); i++)
                            w.raw(z, c);
                        b.err = small(z - blocks[k + 1].seed);
                    }
                    workBits = prev;
                });
                Plain t{};
                for (int k = 0; k < n; k++) {
                    t = t * blocks[k].a + blocks[k].err;
                    blocks[k + 1].t = t;
                }
                h = (C{} - cv(t)) / d;
                double pix = lg(h) + L;

                if (pix < -1)
                    return {center, L};
                if (pix > L - ref.logZoom + 2)
                    throw runtime_error("step size");
                center = center + h;
                if (round && pix < min(room - 4., 16.) && 2 * pix - prevError < -1)
                    return {center, L};
                if (round && pix >= prevError - 1)
                    throw runtime_error("slow contraction");
                prevError = pix;
            }
            throw runtime_error("recheck failed");
        }
        Candidate jumpParts(const MB2Reference<double> &ref, const fixed_point_complex &offset, int lanes,
                            stop_token token, double target, double ratio) {
            using V = complex_dd_dex;
            const auto &hi = ref.getCompressedArray();
            const auto &low = ref.getCompressedArrayLo();
            const auto &cuts = ref.checkpoints;
            if (low.size() != hi.size() || hi.size() < size_t(ref.longestPeriod()) || !ref.getCompressor().empty())
                throw runtime_error("packed data");
            int p = int(ref.longestPeriod());
            struct Interval {
                int len;
                double cap;
                array<double, 5> smaller{};
                array<Plain, 17> left{}, right{}, quad{};
            };
            vector<Interval> list;
            constexpr int degree = 16;

            int limit = p / 20;
            int upto = 0;
            for (auto k: ref.period)
                if (k <= itt::ref(limit))
                    upto = int(k);
            const double large = 0x1p-40;
            auto read = [&](int i) { return Plain{{hi[i].re, low[i].re}, {hi[i].im, low[i].im}}; };
            DualWord weights[17];
            for (int j = 1; j <= 16; j++) {
                double d = large / j;
                weights[j] = {d, fma(-d, double(j), large) / j};
            }

            bool correct = 2 * ref.logZoom - target < 30;
            {
                Interval g{};
                g.left[0] = {1., 0.};
                g.right[0] = {1., 0.};
                double peak = 0;
                for (int i = 1; i < upto; i++) {
                    Plain v = read(i);
                    peak = max(peak, g.left[0].norm() / v.norm());
                    if (peak * large > 1e8 || !finiteScalar(peak))
                        break;
                    for (int k = degree - 1; k >= 0; k--) {
                        Plain a = g.left[k] * v, b = g.right[k] * v, c{};
                        if (correct)
                            c = (g.quad[k] * v) * 2. + g.right[0] * g.right[k];
                        for (int j = 1; j <= k; j++) {
                            Plain u = g.left[j - 1] * weights[j];
                            a += u * g.left[k - j];
                            b += u * g.right[k - j];
                            if (correct)
                                c += (u * g.quad[k - j]) * 2. + g.right[j] * g.right[k - j];
                        }
                        g.left[k] = a * 2.;
                        g.right[k] = b * 2.;
                        if (correct)
                            g.quad[k] = c;
                    }
                    g.right[0].re = g.right[0].re + 1.;
                    if (i < 7)
                        continue;
                    bool proper = binary_search(ref.period.begin(), ref.period.end(), itt::ref(i + 1));
                    if (!proper)
                        continue;
                    g.len = i + 1;
                    double goal = max(15., target - ref.logZoom + 10.);

                    double root = 0.;
                    for (int k = max(1, degree - 3); k < degree; k++) {
                        double top = max(g.left[k].norm(), g.right[k].norm());
                        double bottom = max(g.left[0].norm(), g.right[0].norm());
                        root = max(root, pow(top / bottom, 1. / k) / large);
                    }
                    g.cap = pow(10., -goal / degree) / max(root, peak * .25);
                    for (int d = 0; d < 5; d++) {
                        int order = 3 + 2 * d;
                        double bound = max(root, peak * .25);
                        double den = max(g.left[0].norm(), g.right[0].norm());
                        for (int k = order; k < degree; k++)
                            bound = max(bound, pow(max(g.left[k].norm(), g.right[k].norm()) / den, 1. / k) / large);
                        g.smaller[d] = pow(10., -(goal + 2.) / order) / bound;
                    }
                    if (!finiteScalar(g.cap) || !(g.cap > 0))
                        break;
                    while (list.size() && list.back().cap <= g.cap)
                        list.pop_back();

                    list.push_back(g);
                }
            }
            double floor = list.empty() ? 0 : list.front().cap;

            auto unpack = [](V z) {
                complex<double> h, l;
                z.toComplexWithLo(h, l);
                return Plain{{h.re, l.re}, {h.im, l.im}};
            };
            auto pack = [](Plain z) {
                for (auto x: {z.re.h, z.re.l, z.im.h, z.im.l})
                    if (!finiteScalar(x))
                        throw runtime_error("partition range");
                return V::fromComplexWithLo(complex<double>{z.re.h, z.im.h}, complex<double>{z.re.l, z.im.l});
            };
            int n = int(cuts.size()) - 1;
            V move = V::fromFpc(offset), last = V::fromFpc(cuts.back().z);
            struct Block {
                V start, end, a, b, t, u, residual;
            };
            vector<Block> blocks(n + 1);
            ChainWorkers team(min(lanes, n));
            auto scalar = [](dd_dex v) {
                if (!finiteScalar(v.hi) || !finiteScalar(v.lo))
                    throw runtime_error("exponent");
                F f = scaled(v.hi, v.exp2);
                f += scaled(v.lo, v.exp2);
                return f;
            };
            auto cv = [&](V v) { return C{scalar(v.re), scalar(v.im)}; };
            if (target - ref.logZoom > 10) {
                vector<int> todo;
                if (n > 128 && target < 240 && abs(ratio) < 10) {
                    double budget = 1.;
                    vector<pair<double, int>> weight(n);
                    vector<complex<double>> starts(n);
                    double x = 1., y = 0.;
                    for (int k = 0; k < n; k++) {
                        starts[k] = {x, y};
                        const auto u = cuts[k + 1].fzgAn;
                        double a = ldexp(u.re.get_mantissa(), u.re.get_exp2()),
                               b = ldexp(u.im.get_mantissa(), u.im.get_exp2());
                        double tmp = x * a - y * b;
                        y = x * b + y * a;
                        x = tmp;
                        if (!finiteScalar(x) || !finiteScalar(y) || max(abs(x), abs(y)) > 1e260)
                            throw runtime_error("weight overflow");
                    }
                    const double scale = 16 * pow(10., target - ratio);
                    const int digits = -Perturbator::getExp10WithSettings(ref.refSettings, ref.logZoom);
                    array<double, 1024> ulps{};
                    for (int j = -128; j < 896; j++) {
                        int d = max(1, digits - int(j * LB));
                        ulps[j + 128] = ldexp(1., 64 * int(fixed_point_decimal::exp10_to_exp2div64(-d)));
                    }
                    team.run(n, [&](int lo, int high, Buffer &) {
                        for (int k = lo; k < high; k++) {
                            checkStop(token);
                            double a = starts[k].re, b = starts[k].im;
                            double error = 0;
                            int begin = int(cuts[k].refIteration), end = int(cuts[k + 1].refIteration);
                            for (int j = begin; j < end; j++) {
                                if (j > begin) {
                                    double u = 2 * hi[j].re, v = 2 * hi[j].im;
                                    double tmp = a * u - b * v;
                                    b = a * v + b * u;
                                    a = tmp;
                                }
                                double m = max(abs(a), abs(b));
                                if (!finiteScalar(m) || m < 1.e-35 || m > 1.e260) {
                                    error = 1.e280;
                                    break;
                                }
                                int e = int((bit_cast<uint64_t>(m * 1.000001) >> 52) & 2047) - 1023;
                                error += ulps.at(e + 128) / m;
                            }
                            double cost = error >= 1.e275 ? 1.e290 : scale * error;
                            weight[k] = {finiteScalar(cost) ? cost : 1.e290, k};
                        }
                    });
                    sort(weight.begin(), weight.end());
                    double used = 0;
                    for (auto [cost, k]: weight) {
                        if (used + cost <= budget) {
                            used += cost;
                            continue;
                        }
                        todo.push_back(k);
                    }
                    sort(todo.begin(), todo.end());

                } else
                    for (int k = 0; k < n; k++)
                        todo.push_back(k);
                if (!todo.empty())
                    team.run(int(todo.size()), [&](int lo, int high, Buffer &) {
                        auto prior = workBits;
                        workBits = mp_bitcnt_t(ceil((target + 32) / LB));
                        C c = fromFixed(ref.center);
                        Buffer w;
                        auto word = [](const F &x) {
                            double y = x.get_d();
                            F t = x - y;
                            return DualWord{y, t.get_d()};
                        };
                        for (int slot = lo; slot < high; slot++) {
                            int k = todo[slot];
                            checkStop(token);
                            C z = fromFixed(cuts[k].z);
                            for (int i = int(cuts[k].refIteration); i < int(cuts[k + 1].refIteration); i++)
                                w.raw(z, c);
                            C r = z - fromFixed(cuts[k + 1].z);
                            blocks[k].residual = pack(Plain{word(r.x), word(r.y)});
                        }
                        workBits = prior;
                    });
            }
            for (int round = 0; round < 18; round++) {
                team.run(n, [&](int lo, int hiEnd, Buffer &) {
                    for (int k = lo; k < hiEnd; k++) {
                        checkStop(token);
                        int begin = int(cuts[k].refIteration), end = int(cuts[k + 1].refIteration);
                        Plain h = unpack(blocks[k].start), a{1., 0.}, b{}, dh = unpack(move);
                        for (int i = begin; i < end;) {
                            if (!i) {
                                h = dh;
                                b = {1., 0.};
                                ++i;
                                continue;
                            }
                            auto z = read(i), w = z + h;
                            double size = max(z.norm_sqr(), w.norm_sqr());
                            a = a * (w * 2.);
                            b = b * (w * 2.);
                            auto diff = h * (z + w);
                            int use = -1;
                            if (size < floor)
                                for (int t = int(list.size()) - 1; t >= 0; t--) {
                                    auto &g = list[t];
                                    if (size < g.cap && i + g.len <= end && dh.norm() * 64 < g.cap) {
                                        use = t;
                                        break;
                                    }
                                }
                            if (use < 0) {
                                h = diff + dh;
                                b.re = b.re + 1.;
                                ++i;
                            } else {
                                auto &g = list[use];
                                Plain x = (z * z) * (1. / large), y = (w * w) * (1. / large);
                                Plain left{}, right{}, sec{}, u{}, quad{}, mixed{};
                                int order = degree;
                                for (int l = 0; l < 5; l++)
                                    if (size < g.smaller[l]) {
                                        order = 3 + l * 2;
                                        break;
                                    }
                                for (int t = order - 1; t >= 0; t--) {
                                    left = left * y + g.left[t];
                                    if (correct) {
                                        quad = quad * y + g.quad[t];
                                        if (t)
                                            mixed = mixed * y + g.right[t] * double(t);
                                    }
                                    right = right * y + g.right[t];
                                    u = u * x + (g.left[t] * weights[t + 1]) * (1. / large);
                                    sec = sec * y + u;
                                }
                                if (correct)
                                    left += mixed * (1. / large) * dh;
                                a = a * left;
                                b = b * left + right;
                                h = diff * sec + dh * right;
                                if (correct) {
                                    h += dh * dh * quad;
                                    b += (dh * quad) * 2.;
                                }
                                i += g.len;
                            }
                        }
                        blocks[k].a = pack(a);
                        blocks[k].b = pack(b);
                        blocks[k].end = pack(h) + blocks[k].residual;
                    }
                });
                V amp = V::ONE, t = V::ZERO, u = V::ZERO;
                for (int k = 0; k < n; k++) {
                    auto &q = blocks[k];
                    amp = amp * q.a;
                    t = q.a * t + (q.end - blocks[k + 1].start);
                    u = q.a * u + q.b;
                    blocks[k + 1].t = t;
                    blocks[k + 1].u = u;
                }
                if (u.isZero() || amp.isZero())
                    throw runtime_error("derivative");
                V dc = -(last + blocks[n].start + t) * u.reciprocal();
                double L = lg(cv(amp * u)) + 2;
                move = move + dc;
                double size = lg(cv(dc));

                if (!(L >= 15 && L - ref.logZoom < 25 && L - ref.logZoom > -12 && lg(cv(move)) + ref.logZoom < 5))
                    throw runtime_error("partition scale");
                if (size <= 2 - L) {

                    workBits = mp_bitcnt_t(ceil((max(L, ref.logZoom) + 48) / LB));
                    return {fromFixed(ref.center) + cv(move), L};
                }
                for (int k = 1; k <= n; k++) {
                    auto &q = blocks[k];
                    q.start = q.start + q.t + dc * q.u;
                }
            }
            throw runtime_error("partition limit");
        }
        template<Number Num>
        Candidate followParts(const MB2Reference<Num> &ref, const fixed_point_complex &offset, int lanes,
                              stop_token token, double target) {
            using V = complex_dd_dex;
            const auto &hi = ref.getCompressedArray();
            const auto &low = ref.getCompressedArrayLo();
            const auto &cuts = ref.checkpoints;
            if (low.size() != hi.size() || hi.size() < size_t(ref.longestPeriod()) || !ref.getCompressor().empty())
                throw runtime_error("packed data");
            int n = int(cuts.size()) - 1;
            V move = V::fromFpc(offset), last = V::fromFpc(cuts.back().z);
            struct Block {
                V start, end, a, b, t, u, residual;
            };
            vector<Block> blocks(n + 1);
            ChainWorkers team(min(lanes, n));
            auto scalar = [](dd_dex v) {
                if (!finiteScalar(v.hi) || !finiteScalar(v.lo))
                    throw runtime_error("exponent");
                F f = scaled(v.hi, v.exp2);
                f += scaled(v.lo, v.exp2);
                return f;
            };
            auto cv = [&](V v) { return C{scalar(v.re), scalar(v.im)}; };
            if (target - ref.logZoom > 10) {
                vector<double> growth(n + 1);
                auto net = complex<dex>::ONE;
                for (int k = 0; k < n; k++) {
                    double level = k ? rff_math::log10(net.max()) : 0;
                    growth[k] = level;
                    for (int i = int(cuts[k].refIteration) + 1; i < int(cuts[k + 1].refIteration); i++) {
                        auto z = static_cast<complex<dex>>(hi[i]);
                        if (z.is_zero())
                            throw runtime_error("critical point");
                        level += LB + .5 * rff_math::log10(z.re * z.re + z.im * z.im);
                        growth[k] = min(growth[k], level);
                    }
                    net = (net * cuts[k + 1].fzgAn).try_normalized_value();
                }
                atomic<int> cursor{0};
                auto value = [](const F &x) {
                    mp_exp_t e;
                    double f = mpf_get_d_2exp(&e, x.get_mpf_t());
                    dd_dex a{e, f, 0.};
                    a.normalize();
                    return a;
                };
                team.run(n, [&](int, int, Buffer &) {
                    auto prev = workBits;
                    for (;;) {
                        int k = cursor.fetch_add(1);
                        if (k >= n)
                            break;
                        checkStop(token);
                        double level = growth[k];
                        workBits = mp_bitcnt_t(ceil((max(40., target - level) + 32) / LB));
                        C c = fromFixed(ref.center);
                        C z = fromFixed(cuts[k].z);
                        Buffer w;
                        for (int i = int(cuts[k].refIteration); i < int(cuts[k + 1].refIteration); i++)
                            w.raw(z, c);
                        auto r = z - fromFixed(cuts[k + 1].z);
                        blocks[k].residual = {value(r.x), value(r.y)};
                    }
                    workBits = prev;
                });
            }
            for (int round = 0; round < 10; round++) {
                team.run(n, [&](int lo, int hiEnd, Buffer &) {
                    for (int k = lo; k < hiEnd; k++) {
                        checkStop(token);
                        int begin = int(cuts[k].refIteration), end = int(cuts[k + 1].refIteration);
                        V h = blocks[k].start, a = V::ONE, b = V::ZERO;
                        for (int i = begin; i < end; i++) {
                            if (!i) {
                                h = move;
                                b = V::ONE;
                                continue;
                            }
                            V z = V::fromComplexWithLo(hi[i], low[i]);
                            V t = z + h;
                            a = a * t.mul2();
                            b = b * t.mul2() + V::ONE;
                            h = h * (z + t) + move;
                            if (h.re.exp2 > 2048 || h.im.exp2 > 2048)
                                throw runtime_error("escape");
                        }
                        blocks[k].a = a;
                        blocks[k].b = b;
                        blocks[k].end = h + blocks[k].residual;
                    }
                });
                V amp = V::ONE, t = V::ZERO, u = V::ZERO;
                for (int k = 0; k < n; k++) {
                    auto &q = blocks[k];
                    amp = amp * q.a;
                    t = q.a * t + (q.end - blocks[k + 1].start);
                    u = q.a * u + q.b;
                    blocks[k + 1].t = t;
                    blocks[k + 1].u = u;
                }
                if (u.isZero() || amp.isZero())
                    throw runtime_error("derivative");
                V dc = -(last + blocks[n].start + t) * u.reciprocal();
                double L = lg(cv(amp * u)) + 2;
                move = move + dc;
                double size = lg(cv(dc));

                if (!(L >= 15 && L - ref.logZoom < 20 && L - ref.logZoom > -12 && lg(cv(move)) + ref.logZoom < 5))
                    throw runtime_error("partition scale");
                if (size <= 2 - L) {
                    workBits = mp_bitcnt_t(ceil((max(L, ref.logZoom) + 48) / LB));
                    return {fromFixed(ref.center) + cv(move), L};
                }
                for (int k = 1; k <= n; k++) {
                    auto &q = blocks[k];
                    q.start = q.start + q.t + dc * q.u;
                }
            }
            throw runtime_error("partition limit");
        }
        C patchResidual(const MB2ReferenceBase &ref, int width, stop_token token, const C &a, const C &b, double L) {
            const auto &cuts = ref.checkpoints;
            const int n = int(cuts.size()) - 1;
            C c = fromFixed(ref.center);
            const auto previous = workBits;
            workBits = mp_bitcnt_t(ceil((L + 27) / LB));
            struct Task {
                int k;
                double x, y;
            };
            vector<Task> queue;
            queue.reserve(n);
            double x = 1., y = 0., u = 0., v = 0.;
            const double ratio = lognorm(b) - lognorm(a);
            int exp = -Perturbator::logZoomToExp10(ref.logZoom);
            double start = 0;
            vector<double> edges;
            for (int k = 0; k * 64 * LB <= exp + 20; k++)
                edges.push_back(exp - int(floor((64 * k + 1) * LB)));
            for (int i = 0; i < n; i++) {
                auto amp = cuts[i + 1].fzgAn;
                auto f = ldexp(amp.re.get_mantissa(), amp.re.get_exp2()),
                     g = ldexp(amp.im.get_mantissa(), amp.im.get_exp2());
                double tmp = x * f - y * g;
                y = x * g + y * f;
                x = tmp;
                double norm = x * x + y * y;
                if (!finiteScalar(norm) || norm <= 0)
                    throw runtime_error("gain range");
                double end = .5 * log10(norm);
                double lo = min(start, end) - 3, high = max(start, end) + 3;
                double prec = 1e9;
                for (size_t k = 1; k < edges.size(); k++) {
                    double t = max(edges[k], lo);
                    if (t <= high && t <= edges[k - 1])
                        prec = min(prec, t + k * 64 * LB + ratio);
                }
                if (n <= 1024 || prec <= L + 2)
                    queue.push_back({i, x / norm, y / norm});
                start = end;
            }
            int m = int(queue.size());
            vector<array<double, 2>> samples(m);
            ChainWorkers team(width);
            team.run(m, [&](int lo, int hi, Buffer &w) {
                for (int j = lo; j < hi; j++) {
                    checkStop(token);
                    auto [i, xx, yy] = queue[j];
                    C z = fromFixed(cuts[i].z);
                    for (int k = int(cuts[i].refIteration); k < int(cuts[i + 1].refIteration); k++)
                        w.raw(z, c);
                    C end = fromFixed(cuts[i + 1].z);
                    C err = z - end;
                    if (i + 1 < n)
                        err = err * two(end);
                    double r = err.x.get_d(), s = err.y.get_d();
                    samples[j] = {r * xx + s * yy, s * xx - r * yy};
                }
            });
            workBits = previous;
            for (auto [r, s]: samples) {
                u += r;
                v += s;
            }

            if (!finiteScalar(u) || !finiteScalar(v))
                throw runtime_error("range");
            return (C{F(u, 192), F(v, 192)} * a) / b;
        }
        pair<C, C> denseDeriv(const MB2Reference<double> &ref, int p, int width, stop_token token, double target,
                              C &correction) {
            auto &hi = ref.getCompressedArray();
            auto &lo = ref.getCompressedArrayLo();
            if (lo.size() != hi.size() || hi.size() < size_t(p) || !ref.getCompressor().empty())
                throw runtime_error("packed data");
            struct Interval {
                int len;
                double cap;
                array<Plain, 17> left{}, right{};
            };
            vector<Interval> list;
            constexpr int degree = 16;

            int limit = p / 20;
            int upto = 0;
            for (auto k: ref.period)
                if (k <= itt::ref(limit))
                    upto = int(k);
            const double large = 0x1p-40;
            auto read = [&](int i) { return Plain{{hi[i].re, lo[i].re}, {hi[i].im, lo[i].im}}; };
            DualWord weights[17];
            for (int j = 1; j <= 16; j++) {
                double d = large / j;
                weights[j] = {d, fma(-d, double(j), large) / j};
            }

            {
                Interval g{};
                g.left[0] = {1., 0.};
                g.right[0] = {1., 0.};
                double peak = 0;
                for (int i = 1; i < upto; i++) {
                    Plain v = read(i);
                    peak = max(peak, g.left[0].norm() / v.norm());
                    if (peak * large > 1e8 || !finiteScalar(peak))
                        break;
                    for (int k = degree - 1; k >= 0; k--) {
                        Plain a = g.left[k] * v, b = g.right[k] * v;
                        for (int j = 1; j <= k; j++) {
                            Plain u = g.left[j - 1] * weights[j];
                            a += u * g.left[k - j];
                            b += u * g.right[k - j];
                        }
                        g.left[k] = a * 2.;
                        g.right[k] = b * 2.;
                    }
                    g.right[0].re = g.right[0].re + 1.;
                    if (i < 7)
                        continue;
                    bool proper = binary_search(ref.period.begin(), ref.period.end(), itt::ref(i + 1));
                    if (!proper)
                        continue;
                    g.len = i + 1;
                    double goal = max(15., target - ref.logZoom + 10.);
                    double root = 0.;
                    for (int k = max(1, degree - 3); k < degree; k++) {
                        double top = max(g.left[k].norm(), g.right[k].norm());
                        double bottom = max(g.left[0].norm(), g.right[0].norm());
                        root = max(root, pow(top / bottom, 1. / k) / large);
                    }
                    g.cap = pow(10., -goal / degree) / max(root, peak * .25);
                    if (!finiteScalar(g.cap) || !(g.cap > 0))
                        break;
                    while (list.size() && list.back().cap <= g.cap)
                        list.pop_back();

                    list.push_back(g);
                }
            }
            double floor = list.empty() ? 0 : list.front().cap;

            int blocks = width * 8;
            int len = (p - 1 + blocks - 1) / blocks;
            vector<pair<Plain, Plain>> result(blocks);
            ChainWorkers team(width);
            team.run(blocks, [&](int beg, int end, Buffer &) {
                for (int j = beg; j < end; j++) {
                    checkStop(token);
                    int first = 1 + j * len, last = min(p, first + len);
                    Plain a{1., 0.}, b{0., 0.};
                    for (int i = first; i < last;) {
                        auto v = read(i);
                        auto z = v * 2.;
                        a = a * z;
                        b = b * z;
                        b.re = b.re + 1.;
                        double size = v.norm_sqr();
                        if (size < floor) {
                            for (int t = int(list.size()) - 1; t >= 0; t--) {
                                auto &g = list[t];
                                if (size >= g.cap || i + g.len > last)
                                    continue;
                                auto x = (v * v) * (1. / large);
                                Plain left = g.left[degree - 1], right = g.right[degree - 1];
                                for (int k = degree - 2; k >= 0; k--) {
                                    left = left * x + g.left[k];
                                    right = right * x + g.right[k];
                                }
                                a = a * left;
                                b = (b * left + right) - left;
                                i += g.len - 1;
                                break;
                            }
                        }
                        ++i;
                    }
                    result[j] = {a, b};
                }
            });

            auto cv = [](Plain w) {
                for (double x: {w.re.h, w.re.l, w.im.h, w.im.l})
                    if (!finiteScalar(x))
                        throw runtime_error("bad product");
                return C{F(w.re.h, 192) + F(w.re.l, 192), F(w.im.h, 192) + F(w.im.l, 192)};
            };
            C a = reduced(realC(1)), b = a;
            C priorA = a, priorB = b;
            double L = lg(cv(result[0].first)) + 2;
            int begin = blocks;
            const double margin = log10(double(p)) - 1.5;
            for (auto &q: ref.fpgFrontier) {
                if (q.period >= itt::ref(p))
                    break;
                if (q.log10Tau + ref.logZoom < margin + max(11., target - ref.logZoom + 1.)) {
                    begin = min(begin, max(0, (int(q.period) - 1) / len));
                    break;
                }
            }
            for (int j = 0; j < blocks; j++) {
                auto &q = result[j];
                if (j == begin) {
                    priorA = a;
                    priorB = b;
                }
                C u = cv(q.first);
                if (u.x == 0 && u.y == 0)
                    throw runtime_error("underflow");
                a = u * a;
                b = u * b + cv(q.second);
            }
            C terminal = fromFixed(ref.checkpoints.back().z);
            if (b.x == 0 && b.y == 0)
                throw runtime_error("zero slope");
            correction = (realC(0) - terminal) / b;
            auto cvDex = [](const dex &u) { return scaled(u.get_mantissa(), u.get_exp2()); };
            C guess{cvDex(ref.fpgBn.re), cvDex(ref.fpgBn.im)};
            if (lognorm(b - guess) - lognorm(guess) > -1 || abs(lg(a * b) + 2 - target) > .1)
                throw runtime_error("derivative mismatch");
            const double move = lg(correction + terminal / guess) + lg(a * b) + 2;

            if (begin >= blocks || move < -1.)
                return {a, b};
            auto narrow = [](const F &f) {
                double u = f.get_d();
                F rest = f - u;
                return DualWord{u, rest.get_d()};
            };
            auto cv2 = [&](const C &w) { return Plain{narrow(w.x), narrow(w.y)}; };
            int first = 1 + len * begin;
            for (int round = 0; round < 6; round++) {
                Plain h = cv2(correction);
                Plain amp = cv2(priorA), sens = cv2(priorB), d = sens * h;
                int steps = 0;
                for (int i = first; i < p;) {
                    if ((steps++ & 1023) == 0)
                        checkStop(token);
                    auto v = read(i), moved = v + d;
                    auto z = moved * 2.;
                    amp = amp * z;
                    auto db = sens * z;
                    auto diff = d * (v + moved);
                    double size = max(v.norm_sqr(), moved.norm_sqr());
                    int use = -1;
                    if (size < floor) {
                        for (int t = int(list.size()) - 1; t >= 0; t--) {
                            auto &g = list[t];
                            if (size >= g.cap || i + g.len > p)
                                continue;
                            if (h.norm() * 64 >= g.cap)
                                continue;
                            use = t;
                            break;
                        }
                    }
                    if (use < 0) {
                        ++i;
                        d = diff + h;
                        sens = db;
                        sens.re = sens.re + 1.;
                        continue;
                    }
                    auto &g = list[use];
                    auto x = (v * v) * (1. / large), y = (moved * moved) * (1. / large);
                    Plain left{}, right{}, u{}, secant{};
                    for (int k = degree - 1; k >= 0; k--) {
                        left = left * y + g.left[k];
                        right = right * y + g.right[k];
                        u = u * x + (g.left[k] * weights[k + 1]) * (1. / large);
                        secant = secant * y + u;
                    }
                    amp = amp * left;
                    sens = db * left + right;
                    d = diff * secant + h * right;
                    i += g.len;
                }
                a = cv(amp);
                b = cv(sens);
                if ((b.x == 0 && b.y == 0) || abs(lognorm(b) - lognorm(guess)) > 2)
                    throw runtime_error("suffix mismatch");
                C step = (terminal + cv(d)) / b;
                if (lognorm(step) + ref.logZoom > 5)
                    throw runtime_error("unbounded correction");

                correction = correction - step;
                L = lg(a * b) + 2;
                if (lognorm(step) < -ref.logZoom - 7. && 2 * (lognorm(step) + ref.logZoom) + L - ref.logZoom < -1.)
                    return {a, b};
            }
            throw runtime_error("nonlinear tail");
        }
        bool tooLargeForProbe(const dex &x, int limit) {
            const auto m = x.get_mantissa();
            if (!finiteScalar(m))
                return true;
            if (m == 0 || x.get_exp2() < limit - 1024)
                return false;
            return x.get_exp2() > limit - std::ilogb(m) - 1;
        }

        template<Number Num>
        Candidate recoverFrame(const MB2Reference<Num> &ref, int lanes, stop_token token, const SearchWindow &window) {
            using V = complex<dex>;
            const auto &values = ref.getCompressedArray();
            const auto &cuts = ref.checkpoints;
            const int p = int(ref.longestPeriod());
            const double z = ref.logZoom;
            if (!ref.getCompressor().empty() || int(values.size()) < p || p <= 0 || cuts.size() < 2)
                throw runtime_error("data");
            auto convert = [](const V &v) {
                return C{scaled(v.re.get_mantissa(), v.re.get_exp2()), scaled(v.im.get_mantissa(), v.im.get_exp2())};
            };
            auto inside = [&](const C &v, double size) {
                return lg(v.x) + z <= log10(window.halfWidth * size) && lg(v.y) + z <= log10(window.halfHeight * size);
            };
            auto signedPx = [&](const F &f) { return (f < 0 ? -1. : 1.) * pow(10., lg(f) + z); };
            workBits = 192;
            V initial = static_cast<V>(MB2Locator::calcCenterOffset(ref));
            C init = convert(initial);
            if (!(ref.dcMax < initial.max()))
                throw runtime_error("normal route");
            double x = signedPx(init.x), y = signedPx(init.y);

            if (!finiteScalar(x) || !finiteScalar(y))
                throw runtime_error("initial range");
            auto d = convert(ref.fpgBn);
            double goal = 2 * lognorm(d) + 3;
            if (goal < z - 1 || goal > 2 * z + 50)
                throw runtime_error("goal");
            auto last = static_cast<V>(cuts.back().z);
            const double ratio = max(1., max(abs(x) / window.halfWidth, abs(y) / window.halfHeight));
            vector<V> moves(cuts.size());
            for (double factor: {.86, .48, 1., 0.}) {
                V dc = initial * dex(factor / ratio);
                for (int j = 0; j < 10; j++) {
                    V h = dc, b = V::ONE;
                    int k = 1;
                    bool escaped = false;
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
                            escaped = true;
                            break;
                        }
                    }
                    if (escaped || b.is_zero())
                        break;
                    moves.back() = h;
                    V step = ((last + h) * V{b.re, -b.im} / b.norm_sqr()).try_normalized_value();
                    auto here = convert(dc);
                    if (step.is_zero() || lg(convert(step)) + z < -6) {

                        if (!inside(here, 1.00001))
                            break;
                        workBits = mp_bitcnt_t(ceil((max(goal, z) + 64) / LB));
                        vector<C> seed;
                        for (auto &v: moves)
                            seed.push_back(reduced(convert(v)));
                        seed.push_back(reduced(here));
                        Input r{z, goal, p, fromFixed(ref.center), fromFixed(cuts.back().z), reduced(d), {}, token};
                        auto logs = readLevels(ref, r);
                        auto ans = reuse(ref, r, lanes, 2., logs, &seed);
                        auto shift = ans.center - r.c;

                        if (!inside(shift, 1.))
                            throw runtime_error("outside");
                        return ans;
                    }
                    dc = (dc - step).try_normalized_value();
                    if (!inside(convert(dc), 1.5))
                        break;
                }
            }
            throw runtime_error("no prediction");
        }
        template<Number Num>
        vector<C> restoreCuts(const MB2Reference<Num> &ref) {
            const auto &cuts = ref.checkpoints;
            auto &values = ref.getCompressedArray();
            bool mismatch = false;
            for (size_t j = 1; j + 1 < cuts.size(); ++j) {
                const auto at = cuts[j].refIteration;
                if (at >= values.size())
                    return {};
                if (cuts[j].z.real.size == 0 && cuts[j].z.imag.size == 0 && !values[at].is_zero()) {
                    mismatch = true;
                    break;
                }
            }
            if (!mismatch)
                return {};
            workBits = 64 * (max(abs(ref.center.real.size), abs(ref.center.imag.size)) + 3);
            auto center = fromFixed(ref.center);
            if (!mpf_integer_p(center.x.get_mpf_t()) || !mpf_integer_p(center.y.get_mpf_t()))
                throw runtime_error("nonintegral missing cut");
            if (abs(center.x) > 4 || abs(center.y) > 4)
                throw runtime_error("unbounded center");
            workBits = 192;
            using V = merutilm::rff2::complex<dex>;
            long cx = center.x.get_si(), cy = center.y.get_si(), x = 0, y = 0;
            vector<C> rebuilt;
            size_t j = 0;
            for (int i = 0; i <= int(ref.longestPeriod()); i++) {
                if (x * x + y * y > 64)
                    throw runtime_error("unbounded exact orbit");
                if (i < int(ref.longestPeriod())) {
                    auto diff = static_cast<V>(values[i]) - V{dex(double(x)), dex(double(y))};
                    if (!diff.is_zero())
                        throw runtime_error("reference mismatch");
                }
                if (j < cuts.size() && cuts[j].refIteration == itt::ref(i)) {
                    rebuilt.push_back({F(x, 192), F(y, 192)});
                    ++j;
                }
                long nx = x * x - y * y + cx;
                y = 2 * x * y + cy;
                x = nx;
            }
            if (j != cuts.size())
                throw runtime_error("missing index");

            return rebuilt;
        }

    } // namespace
} // namespace merutilm::rff2

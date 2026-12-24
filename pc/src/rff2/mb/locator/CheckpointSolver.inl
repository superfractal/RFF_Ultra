//
// Modified by GPT-6 on 2026-12-19, 2026-12-21, 2026-12-23
//

namespace merutilm::rff2 {
    namespace {
        C fromFixed(const fixed_point_complex &v) {
            auto cv = [](const fixed_point_decimal &x) {
                mpz_class z;
                mpz_import(z.get_mpz_t(), abs(x.size), -1, sizeof(mp_limb_t), 0, 0, x.data);
                if (x.size < 0)
                    z = -z;
                F out(z, workBits);
                if (x.exp2div64 > 0)
                    out <<= 64 * x.exp2div64;
                else
                    out >>= -64 * x.exp2div64;
                return out;
            };
            return {cv(v.real), cv(v.imag)};
        }
        C blank(int n) { return {F(0, n), F(0, n)}; }
        static long exponentOf(const F &x) {
            mp_exp_t e = 0;
            return mpf_get_d_2exp(&e, x.get_mpf_t()) == 0 ? -10000000L : long(e);
        }
        struct Graded {
            F u, v, w, t;
            Graded(int bits) : u(0, bits), v(0, bits), w(0, bits), t(0, bits) {}
            static void mul(F &result, const F &x, const F &y, long gap) {
                auto orig = result.get_prec();
                long bits = max(192L, long(orig) + 192L - gap);
                if (bits < long(orig))
                    mpf_set_prec_raw(result.get_mpf_t(), bits);
                mpf_mul(result.get_mpf_t(), x.get_mpf_t(), y.get_mpf_t());
                if (bits < long(orig))
                    mpf_set_prec_raw(result.get_mpf_t(), orig);
            }
            void sqr(C &r, const C &z, const C *plus = nullptr) {
                long gap = exponentOf(z.x) - exponentOf(z.y);
                mul(u, z.x, z.x, max(0L, -2 * gap));
                mul(v, z.y, z.y, max(0L, 2 * gap));
                mul(w, z.x, z.y, abs(gap));
                r.x = u - v;
                r.y = w * 2;
                if (plus) {
                    r.x += plus->x;
                    r.y += plus->y;
                }
            }
            void update(C &a, const C &z, const C *extra = nullptr) {
                long dx = exponentOf(a.x) - exponentOf(a.y), dy = exponentOf(z.x) - exponentOf(z.y);
                mul(u, a.x, z.x, max(0L, -dx) + max(0L, -dy));
                mul(v, a.y, z.y, max(0L, dx) + max(0L, dy));
                mul(w, a.x, z.y, max(0L, -dx) + max(0L, dy));
                mul(t, a.y, z.x, max(0L, dx) + max(0L, -dy));
                a.x = (u - v) * 2;
                a.y = (w + t) * 2;
                if (extra) {
                    a.x += extra->x;
                    a.y += extra->y;
                }
            }
        };
        struct Mini {
            F a, b, k, h;
            Mini(int n) : a(0, n), b(0, n), k(0, n), h(0, n) {}
            void update(C &x, const C &z, const C *add = nullptr, int plus = 0) {
                a = x.x + x.y;
                b = z.x + z.y;
                k = x.x * z.x;
                h = x.y * z.y;
                x.y = 2 * (a * b - k - h);
                x.x = 2 * (k - h) + plus;
                if (add) {
                    x.x += add->x;
                    x.y += add->y;
                }
            }
            void prod(C &r, const C &x, const C &z, bool dbl = false) {
                a = x.x + x.y;
                b = z.x + z.y;
                k = x.x * z.x;
                h = x.y * z.y;
                r.y = a * b - k - h;
                r.x = k - h;
                if (dbl) {
                    r.x *= 2;
                    r.y *= 2;
                }
            }
        };
        struct Part {
            C start, a, b, q, cross, qq, defect;
            array<C, 4> cubic;
            bool active = false;
            double begin, peak, floor;
            int l, h;
        };
        struct ShortMap {
            C a, b, q, r, s;
        };

        struct CycleGrowthError : runtime_error {
            CycleGrowthError() : runtime_error("cycle growth") {}
        };

        // Linearize the repelling cycle and exponentiate its scale for the skipped prefix.
        struct LocalSeries {
            C base, da, qa, scale, drift, t0, t1, t2, initial;
            int prec = 0;
            C trim(const C &a) const { return {F(a.x, prec), F(a.y, prec)}; }
            vector<C> coeff;
            int deg = 0;
            void prepare(const C &start, int q, int n, int m, double target, const vector<C> &pre, int s) {
                vector<C> orbit(q + 1);
                ShortMap w;
                {
                    prec = int(ceil((target * .5 + 87) / LB));
                    for (int i = 0; i <= q; i++)
                        orbit[i] = trim(pre[s + i]);
                    w.a = trim(realC(1));
                    w.b = w.q = w.r = w.s = trim(C{});
                    for (int i = 0; i < q; i++) {
                        auto a = two(orbit[i]);
                        w.q = a * w.q + square(w.a);
                        w.r = a * w.r + two(w.a * w.b);
                        w.s = a * w.s + square(w.b);
                        w.a = a * w.a;
                        w.b = a * w.b + realC(1);
                    }
                    auto defect = trim(pre[s + q] - start);
                    auto den = realC(1) - w.a;
                    auto shift = defect / den;
                    if (lognorm(shift) > -target * .5 + 36)
                        throw runtime_error("cycle defect");
                    base = C{} - (shift + w.q * square(shift) / den);
                    w.a = w.a + two(w.q * shift);
                    w.b = w.b + w.r * shift;
                }

                if (lognorm(w.a) < .04)
                    throw runtime_error("periodic base");

                auto den = realC(1) - w.a;
                da = w.b / den;
                qa = (w.q * square(da) + w.r * da + w.s) / den;
                drift = (two(w.q * da) + w.r) * realC(n) / w.a;
                {
                    base = trim(base);
                    da = trim(da);
                    qa = trim(qa);
                    drift = trim(drift);
                    w.a = trim(w.a);
                    for (auto &b: orbit)
                        b = trim(b);
                }
                scale = trim(realC(1));
                auto pow = w.a;
                for (int k = n; k > 0; k >>= 1) {
                    if (k & 1)
                        scale = scale * pow;
                    if (k > 1)
                        pow = square(pow);
                }
                deg = m;
                coeff.resize(m + 1);
                coeff[1] = realC(1);
                vector<vector<C>> f(q + 1, vector<C>(m + 1));
                f[0][1] = realC(1);
                for (auto &row: f)
                    for (auto &a: row)
                        a = trim(a);
                for (int i = 0; i < q; i++)
                    f[i + 1][1] = two(orbit[i] * f[i][1]);
                auto power = w.a;
                for (int j = 2; j <= m; j++) {
                    power = power * w.a;
                    int bits = prec;
                    {
                        auto gap = target * .5 - lognorm(scale) - 24;
                        bits = clamp(int(ceil((target * .5 + 85 - (j - 1) * gap) / LB)), 192, prec);
                    }
                    auto shrinkTo = [&](const C &a) { return C{F(a.x, bits), F(a.y, bits)}; };
                    for (int i = 0; i <= q; i++)
                        f[i][j] = shrinkTo(f[i][j]);
                    for (int i = 0; i < q; i++) {
                        C v = two(shrinkTo(orbit[i]) * f[i][j]);
                        for (int l = 1; 2 * l < j; l++)
                            v = v + two(shrinkTo(f[i][l]) * shrinkTo(f[i][j - l]));
                        if (j % 2 == 0)
                            v = v + square(shrinkTo(f[i][j / 2]));
                        f[i + 1][j] = std::move(v);
                    }
                    coeff[j] = shrinkTo(f[q][j] / shrinkTo(power - w.a));
                    for (int i = 0; i <= q; i++)
                        f[i][j] = f[i][j] + coeff[j] * shrinkTo(f[i][1]);
                    if (lognorm(coeff[j]) > 4 * j)
                        throw CycleGrowthError();
                }
                {
                    auto a = trim(realC(1)), d = a, b = trim(C{});
                    for (int i = 1; i < s; i++) {
                        C u = two(trim(pre[i]));
                        a = u * a;
                        b = u * b + square(d);
                        d = u * d + realC(1);
                    }
                    initial = small(a) * small(scale);
                    auto v = d - da, g = b - qa;
                    t0 = scale * (base - coeff[2] * square(base));
                    t1 = scale * (v - two(coeff[2] * base * v) + drift * base);
                    t2 = scale * (g - coeff[2] * square(v) + drift * v);
                }
            }
            void eval(const C &h, C &value, C &left, C &right, double target) const {
                {
                    auto h1 = trim(h), b = t2 * h1;
                    auto t = t0 + (t1 + b) * h1;
                    if ((deg + 1) * (lognorm(t) + 4) > lognorm(scale) - target - 8)
                        throw runtime_error("power radius");
                    C a = coeff[deg], d = trim(C{});
                    for (int j = deg - 1; j >= 1; j--) {
                        d = d * t + a;
                        a = a * t + coeff[j];
                    }
                    d = d * t + a;
                    C u = qa * h1;
                    value = reduced((da + u) * h1 - base + a * t);
                    left = small(d) * initial;
                    right = reduced(da + two(u) + d * (t1 + two(b)));
                    return;
                }
            }
        };
        // Shoot the remaining segments from the original checkpoints, including any extra iterations.
        Candidate reuse(const MB2ReferenceBase &ref, const Input &r, int lanes, double offset,
                        const vector<double> &logs, const vector<C> *seed = nullptr,
                        const vector<C> *restored = nullptr, const vector<int> *ends = nullptr) {
            auto &cuts = ref.checkpoints;
            int s = 0, q = 0, leaps = 0;
            LocalSeries jump;
            if (r.p < 1 || logs.size() < size_t(r.p) || cuts.empty())
                throw runtime_error("incomplete trajectory");
            constexpr int degree = 6;
            vector<C> prefix;
            vector<int> marks;
            vector<int> savedAt;
            if ((!seed || (!cuts.empty() && int(cuts.back().refIteration) < r.p)) && r.p >= 256 && r.zoom > 600) {
                for (int n = 2; n <= 96 && !q; n++) {
                    for (int m = 1; m < n; m++) {
                        if (abs(logs[n] - logs[m]) > 1e-9 || abs(logs[n + 1] - logs[m + 1]) > 1e-9)
                            continue;
                        if (prefix.empty())
                            prefix.push_back(C{});
                        while (int(prefix.size()) <= n)
                            prefix.push_back(square(prefix.back()) + r.c);
                        double gain = 0;
                        for (int k = m; k < n; k++)
                            gain += logs[k] + LB;
                        if (gain < .05 || lognorm(prefix[n] - prefix[m]) > -r.zoom + 80)
                            continue;
                        s = m;
                        q = n - m;
                        break;
                    }
                }
                if (q) {
                    constexpr int width = 256;
                    int stride = q * max(1, min(width, (r.p - s + lanes - 1) / lanes) / q);
                    marks.push_back(0);
                    {
                        double growth = 0;
                        for (int j = s; j < s + q; j++)
                            growth += logs[j] + LB;
                        const double guard = .5 * r.goal - (.5 * r.goal + 126) / degree - 12;
                        leaps = max(0, min((r.p - s - 1) / q, int(guard / growth)));
                        if (leaps * q < stride)
                            leaps = 0;
                    }
                    for (int k = s + leaps * q; k < r.p; k += stride)
                        marks.push_back(k);
                    marks.push_back(r.p);
                    if (leaps && !cuts.empty() &&
                        (cuts.back().refIteration == itt::ref(r.p) ||
                         (seed && int(cuts.back().refIteration) > s + leaps * q))) {
                        const auto endLeap = s + leaps * q;
                        marks = {0, endLeap};
                        savedAt = {-1, -1};
                        for (size_t i = 0; i < cuts.size(); i++) {
                            int at = int(cuts[i].refIteration);
                            if (at <= marks.back() || at > r.p)
                                continue;
                            marks.push_back(at);
                            savedAt.push_back(int(i));
                        }
                    }
                    if (seed) {
                        if (savedAt.empty()) {
                            q = 0;
                            leaps = 0;
                            marks.clear();
                        } else {
                            if (ends)
                                for (size_t i = 0; i < ends->size(); i++) {
                                    marks.push_back(ends->at(i));
                                    savedAt.push_back(int(cuts.size() + i));
                                }
                            if (marks.back() < r.p) {
                                marks.push_back(r.p);
                                savedAt.push_back(int(seed->size()) - 2);
                            }
                        }
                    }
                }
            }
            if (!q)
                for (auto &k: cuts)
                    marks.push_back(int(k.refIteration));
            if (!q && ends)
                marks.insert(marks.end(), ends->begin(), ends->end());
            if (!q && seed && marks.back() < r.p)
                marks.push_back(r.p);
            const int size = int(marks.size()) - 1;
            if (size < 1)
                throw runtime_error("empty checkpoints");
            vector<Part> v(size + 1);
            int at = 0;
            double grow = 0, peak = 0;
            const double target = r.goal + 12;
            // At -2 the cycle prefix is exact, even when an old reference stored zero checkpoints.
            const bool tip = !seed && !restored && q == 1 && s == 2 && r.c.x == -2 && r.c.y == 0;
            for (int k = 0; k <= size; k++) {
                auto &b = v[k];
                b.start = q ? (k == size ? r.z : prefix[k ? s : 0])
                            : (k == size && seed ? r.z
                               : restored        ? restored->at(k)
                                                 : fromFixed(cuts[k].z));
                if (!tip && !savedAt.empty() && k > 1 && k < size)
                    b.start = restored ? restored->at(savedAt[k]) : fromFixed(cuts.at(savedAt[k]).z);
                b.begin = grow;
                if (k == size)
                    break;
                b.l = marks[k];
                b.h = marks[k + 1];
                b.peak = b.floor = grow;
                if (b.l != at || b.h <= at || b.h > r.p)
                    throw runtime_error("bad checkpoint");
                for (int j = max(1, b.l); j < b.h; j++) {
                    b.peak = max(b.peak, grow - logs[j]);
                    grow += logs[j] + LB;
                    b.floor = min(b.floor, grow);
                }
                at = b.h;
                peak = max(peak, b.peak);
            }

            if (at != r.p || abs(grow - lognorm(r.d)) > 5)
                throw runtime_error("sensitivity");

            if (leaps)
                jump.prepare(prefix[s], q, leaps, degree, target, prefix, s);
            constexpr int ji = 0;
            struct Site {
                C anchor, origin, shift, update, deriv;
                int order = 1;
                double precision = 0, digits = 0;
                bool rebuild = true;
                // Translate a longer-period seed to the shortened list of boundaries.
            };
            vector<Site> pts(size + 1);
            C h{};
            if (seed) {
                if (!savedAt.empty()) {
                    h = seed->back();
                    C left, right;
                    jump.eval(h, pts[1].shift, left, right, target);
                    for (int k = 2; k <= size; k++)
                        pts[k].shift = seed->at(savedAt[k]);
                } else {
                    if (int(seed->size()) != size + 2)
                        throw runtime_error("initial partition size");
                    for (int j = 0; j <= size; j++)
                        pts[j].shift = (*seed)[j];
                    h = seed->back();
                }
            }
            bool prime = (!seed || !savedAt.empty() || cuts.back().refIteration == itt::ref(r.p)) &&
                         (!q || !savedAt.empty()) && r.zoom >= 600 && peak < r.zoom + 4 && target > r.zoom * 1.7 &&
                         target < r.zoom * 2.1 && size >= (!savedAt.empty() ? 2 : 4);
            if (prime)
                for (int j = 1; j < size; j++) {
                    double loss = v[j].peak - v[j + 1].begin;
                    if (v[j].peak >= (3 * r.zoom - target) * .5 - 48 && loss > 12) {

                        prime = false;
                        break;
                    }
                }
            vector<double> aim(size);
            if (prime) {
                int first = size;
                constexpr int order = 2;
                for (int j = 1; j < size; j++) {
                    auto &b = v[j];
                    aim[j] = min(r.zoom + b.floor - 14., (target + order * b.peak) / (order + 1.) + 16.);
                    if (aim[j] > r.zoom - 5)
                        first = min(j, first);
                }
                vector<double> cap(size);
                vector<C> base(size);
                pts[size].shift = C{} - v[size].start;
                double good = r.zoom - 5;
                int active = size;
                vector<double> prior(size);
                for (int pass = 0; pass < 24; pass++) {
                    const double edge = 2 * (r.zoom - 5) - (2 * good - peak + 28);
                    for (int i = first; i < active; i++)
                        if (v[i].peak >= edge) {
                            active = i;
                            break;
                        }
                    if (active == size && first < size)
                        active = size - 1;
                    vector<int> ids;
                    for (int j = active; j < size; j++) {
                        auto &b = v[j];
                        if (cap[j] >= aim[j])
                            continue;
                        prior[j] = cap[j] ? min(good, cap[j]) : r.zoom - 5;
                        cap[j] = min(aim[j], max(prior[j] + 16, 2 * prior[j] - b.peak - 5));
                        ids.push_back(j);
                    }
                    if (ids.empty()) {
                        if (active == first)
                            break;
                        good = target;
                        continue;
                    }
                    atomic<int> index{0};
                    auto shoot = [&]() {
                        for (;;) {
                            int id = index.fetch_add(1);
                            if (id >= int(ids.size()))
                                return;
                            checkStop(r.stop);
                            int k = ids[id];
                            auto &b = v[k];
                            auto bit = [](double d) { return int(ceil(max(42., d + 19) / LB)); };
                            const int n = bit(cap[k] - b.floor), m = bit(cap[k] - prior[k] + 8);
                            auto cv = [&](const C &x) { return C{F(x.x, n), F(x.y, n)}; };
                            base[k] = pts[k].shift;
                            C c = cv(r.c + h), z = cv(b.start + base[k]), a = blank(m);
                            a.x = 1;
                            Mini op(m);
                            F sx(0, n), sy(0, n), xy(0, n);
                            for (int j = b.l; j < b.h; j++) {
                                op.update(a, z);
                                sx = z.x + z.y;
                                sy = z.x - z.y;
                                xy = z.x * z.y;
                                z.x = sx * sy + c.x;
                                z.y = xy * 2 + c.y;
                                if ((j & 31) == 31 && lg(z) > 3)
                                    throw runtime_error("prepass escape");
                            }
                            b.a = std::move(a);
                            b.defect = reduced(z) - v[k + 1].start;
                        }
                    };
                    vector<future<void>> batch;
                    for (int i = 1; i < min(lanes, int(ids.size())); i++)
                        batch.push_back(launchWorker(shoot));
                    shoot();
                    for (auto &job: batch)
                        job.get();
                    double achieved = target;
                    for (int j = size - 1; j >= active; j--) {
                        auto &b = v[j];
                        if (lognorm(b.a) < -200)
                            throw runtime_error("prepass critical");
                        auto delta = (pts[j + 1].shift - b.defect) / b.a;
                        pts[j].shift = base[j] + delta;
                        if (cap[j] < aim[j])
                            achieved = min(achieved, min(cap[j], 2 * (b.begin - lognorm(delta)) - b.peak - 2));
                    }

                    good = max(good + 2, achieved);
                }
                for (int j = first; j < size; j++)
                    if (cap[j] < aim[j])
                        throw runtime_error("prepass limit");
            }
            double quality = r.zoom;
            // Rebuild only segments whose local expansion cannot cover the next precision level.
            for (int sweep = 0; sweep < 28; sweep++) {
                double level = prime ? target : min(target, max(r.zoom + 36, 4 * quality - 3 * peak + 36));
                vector<int> pending;
                for (int j = 0; j < size; j++) {
                    Site &t = pts[j];
                    if (j == ji && jump.deg)
                        continue;
                    if (!t.rebuild && t.digits >= level)
                        continue;
                    Part &b = v[j];
                    double attained =
                            sweep ? min(b.begin - lognorm(t.shift - t.anchor), b.floor - lognorm(h - t.origin))
                                  : r.zoom;
                    if (prime && !sweep)
                        attained = max(attained, aim[j] - 5);
                    t.precision = clamp(attained - 4., r.zoom - 6., target - 10.);
                    t.order = (target - 3 * t.precision + 2 * b.peak < -3 && target - 2 * t.precision + b.peak > -3)
                                      ? 2
                                      : 1;

                    t.digits = t.order == 2 || target - 2 * t.precision + b.peak < -3 ? target : level;
                    if (t.digits < target) {
                        double nextLevel = min(2 * t.precision - b.peak - 6, r.zoom + .25 * (target - r.zoom));

                        t.digits = clamp(nextLevel, level, target);
                    }
                    t.origin = h;
                    t.anchor = t.shift;
                    pending.push_back(j);
                }

                atomic<int> slot{0};

                auto build = [&]() {
                    for (;;) {
                        int id = slot.fetch_add(1);
                        if (id >= int(pending.size()))
                            return;
                        checkStop(r.stop);
                        int k = pending[id];
                        auto &b = v[k];
                        auto &t = pts[k];

                        auto pr = [&](double digits) { return int(ceil(max(46., digits + 22) / LB)); };
                        double prec = t.precision, target = t.digits;
                        double cp = prime ? min(prec, r.zoom - 6.) : prec;
                        int n = pr(target - b.floor);
                        int n1 = pr(target - prec), n2 = pr(target - cp - max(0., b.floor));
                        int n3 = pr(target - 2 * prec + b.peak);
                        int n4 = pr(target - prec - cp + b.peak - max(0., b.floor));
                        int n5 = pr(target - 2 * cp + b.peak - 2 * max(0., b.floor));
                        auto cv = [&](const C &x) { return C{F(x.x, n), F(x.y, n)}; };
                        C c = cv(r.c + t.origin);
                        C z = k ? cv(b.start + t.anchor) : c;
                        C a = blank(n1), d = blank(n2), q = blank(n3), r1 = blank(n4), s = blank(n5), term = blank(n3),
                          mix = blank(n4), tail = blank(n5);
                        a.x = 1;
                        if (!k)
                            d.x = 1;
                        Mini w1(n1), w2(n2), w3(n3), w4(n4), w5(n5);
                        bool cross = t.order == 2 && target - prec - cp + b.peak - b.floor + 8 > 0;
                        bool last = cross && target - 2 * cp + b.peak - 2 * b.floor + 8 > 0;
                        F sx(0, n), sy(0, n), xy(0, n);
                        Graded power(n), slope(n1), curve(n3);
                        for (int j = max(b.l, 1); j < b.h; j++) {
                            long diff = abs(exponentOf(z.x) - exponentOf(z.y));
                            bool split = diff > max(384, n / 3);
                            if (t.order == 2) {
                                if (diff > max(384, n3 / 4)) {
                                    curve.sqr(term, a);
                                    curve.update(q, z, &term);
                                } else {
                                    w3.prod(term, a, a);
                                    w3.update(q, z, &term);
                                }
                                if (cross) {
                                    w4.prod(mix, a, d, true);
                                    w4.update(r1, z, &mix);
                                }
                                if (last) {
                                    w5.prod(tail, d, d);
                                    w5.update(s, z, &tail);
                                }
                            }
                            if (diff > max(384, n1 / 4))
                                slope.update(a, z);
                            else
                                w1.update(a, z);
                            w2.update(d, z, nullptr, 1);
                            if (split)
                                power.sqr(z, z, &c);
                            else {
                                sx = z.x + z.y;
                                sy = z.x - z.y;
                                xy = z.x * z.y;
                                z.x = sx * sy + c.x;
                                z.y = xy * 2 + c.y;
                            }
                            if ((j & 31) == 31 && lg(z) > 3)
                                throw runtime_error("escape");
                        }
                        if (lg(z) > 1)
                            throw runtime_error("unbounded");
                        b.a = std::move(a);
                        b.b = std::move(d);
                        b.q = std::move(q);
                        b.cross = std::move(r1);
                        b.qq = std::move(s);
                        b.defect = reduced(z) - v[k + 1].start;
                    }
                };
                vector<future<void>> jobs;
                for (int i = 1; i < min(lanes, int(pending.size())); i++)
                    jobs.push_back(launchWorker(build));
                build();
                for (auto &job: jobs)
                    job.get();
                auto full = workBits;
                if (!jump.deg)
                    workBits = min(full, mp_bitcnt_t(ceil((level - r.zoom + 64) / LB)));
                C a = realC(1);
                for (int k = 0; k < size; k++) {
                    auto &b = v[k];
                    auto &t = pts[k];
                    auto &u = pts[k + 1];
                    auto dx = reduced(t.shift - t.anchor), dc = reduced(h - t.origin);
                    C left = reduced(b.a), right = reduced(b.b);
                    C value = reduced(b.defect);
                    if (k == ji && jump.deg) {
                        jump.eval(h, value, left, right, target);
                    } else if (t.order == 2) {
                        C q = dx * reduced(b.q), m = dx * reduced(b.cross), s = dc * reduced(b.qq);
                        value = value + dx * (left + q) + dc * (right + m + s);
                        left = left + two(q) + dc * reduced(b.cross);
                        right = right + m + two(s);
                    } else
                        value = value + dx * left + dc * right;
                    u.update = value + left * reduced(t.update) - reduced(u.shift);
                    u.deriv = left * reduced(t.deriv) + right;
                    a = small(a * small(left));
                }
                workBits = full;
                C d = pts.back().deriv;
                C y = v.back().start + pts.back().shift + pts.back().update;
                if (abs(lognorm(d) - lognorm(r.d)) > 2)
                    throw runtime_error("unstable derivative");
                C delta = C{} - y / d;
                double zoom = lg(a * small(d)) + offset;
                h = h + delta;
                if (lognorm(h) > -r.zoom + 6)
                    throw runtime_error("wrong basin");
                quality = max(quality, min(-lognorm(delta), level - 10));
                double next = min(target, max(r.zoom + 36, 4 * quality - 3 * peak + 36));
                int stale = 0;
                for (int k = 0; k <= size; k++) {
                    auto &t = pts[k];
                    auto &b = v[k];
                    t.shift = t.shift + t.update + t.deriv * delta;
                    if (k == size || (k == ji && jump.deg))
                        continue;
                    double acc = min(b.begin - lognorm(t.shift - t.anchor), b.floor - lognorm(h - t.origin));
                    t.rebuild = (acc < t.precision - 6 || next - (t.order + 1) * acc + t.order * b.peak >= -1);
                    stale += t.rebuild;
                    if (acc < r.zoom - 12)
                        throw runtime_error("large displacement");
                }

                if (level == target && stale == 0 && lognorm(delta) < -zoom - 2) {
                    if (!(zoom > r.zoom - 2 && zoom < r.goal + 8))
                        throw runtime_error("scale");

                    r.recordFactors(a, d);
                    return {r.c + h, zoom};
                }
            }
            throw runtime_error("reuse failed");
        }
        Candidate pieces(const MB2ReferenceBase &ref, const Input &r, int lanes, double offset,
                         const vector<double> &logs) {
            auto &cuts = ref.checkpoints;
            const int size = int(cuts.size()) - 1;
            if (size < 1)
                throw runtime_error("empty checkpoints");
            vector<Part> v(size + 1);
            int at = 0;
            double grow = 0, peak = 0;
            const double target = r.goal + 12;
            for (int k = 0; k <= size; k++) {
                auto &b = v[k];
                b.start = fromFixed(cuts[k].z);
                b.begin = grow;
                if (k == size)
                    break;
                b.l = int(cuts[k].refIteration);
                b.h = int(cuts[k + 1].refIteration);
                b.peak = b.floor = grow;
                if (b.l != at || b.h <= at || b.h > r.p)
                    throw runtime_error("bad checkpoint");
                for (int j = max(1, b.l); j < b.h; j++) {
                    b.peak = max(b.peak, grow - logs[j]);
                    grow += logs[j] + LB;
                    b.floor = min(b.floor, grow);
                }
                at = b.h;
                peak = max(peak, b.peak);
            }

            if (target - 4 * r.zoom + 3 * peak >= -2)
                throw runtime_error("degree above three");
            if (at != r.p || abs(grow - lognorm(r.d)) > 5)
                throw runtime_error("sensitivity");

            atomic<int> slot{0};
            auto build = [&]() {
                for (;;) {
                    int k = slot.fetch_add(1);
                    if (k >= size)
                        return;
                    checkStop(r.stop);
                    auto &b = v[k];
                    auto pr = [&](double digits) { return int(ceil(max(48., digits + 20) / LB)); };
                    int n0 = pr(target - b.floor);
                    int n1 = pr(target - r.zoom);
                    int n2 = pr(target - r.zoom - max(0., b.floor));
                    int n3 = pr(target - 2 * r.zoom + b.peak);
                    int n4 = pr(target - 2 * r.zoom + b.peak - max(0., b.floor));
                    int n5 = pr(target - 2 * r.zoom + b.peak - 2 * max(0., b.floor));

                    auto convert = [&](const C &c) { return C{F(c.x, n0), F(c.y, n0)}; };
                    C z = convert(k ? b.start : r.c), c = convert(r.c);
                    C a = blank(n1), d = blank(n2), q = blank(n3), cross = blank(n4), qq = blank(n5);
                    a.x = 1;
                    if (k == 0)
                        d.x = 1;
                    Mini w1(n1), w2(n2), w3(n3), w4(n4), w5(n5);
                    C s3 = blank(n3), s4 = blank(n4), s5 = blank(n5);
                    const bool qa = target - 2 * r.zoom + b.peak + 12 > 0;
                    const bool qb = target - 2 * r.zoom + b.peak - b.floor + 12 > 0;
                    const bool qc = target - 2 * r.zoom + b.peak - 2 * b.floor + 12 > 0;
                    int order = -1;
                    double rem = target - 3 * r.zoom + 2 * b.peak;
                    int n6 = pr(rem);
                    while (order < 3 && rem - (order + 1) * max(0., b.floor) + 12 > 0)
                        order++;
                    Mini w6(n6);
                    C left = blank(n6), right = blank(n6);
                    b.active = order >= 0;
                    for (int i = 0; i <= order; i++)
                        b.cubic[i] = blank(n6);
                    F sx(0, n0), sy(0, n0), xy(0, n0);
                    for (int j = max(b.l, 1); j < b.h; ++j) {
                        if (order >= 0) {
                            w6.prod(left, a, q, true);
                            w6.update(b.cubic[0], z, &left);
                            if (order >= 1) {
                                w6.prod(left, a, cross, true);
                                w6.prod(right, d, q, true);
                                left.x += right.x;
                                left.y += right.y;
                                w6.update(b.cubic[1], z, &left);
                            }
                            if (order >= 2) {
                                w6.prod(left, a, qq, true);
                                w6.prod(right, d, cross, true);
                                left.x += right.x;
                                left.y += right.y;
                                w6.update(b.cubic[2], z, &left);
                            }
                            if (order >= 3) {
                                w6.prod(left, d, qq, true);
                                w6.update(b.cubic[3], z, &left);
                            }
                        }
                        if (qa) {
                            w3.prod(s3, a, a);
                            w3.update(q, z, &s3);
                        }
                        if (qb) {
                            w4.prod(s4, a, d, true);
                            w4.update(cross, z, &s4);
                        }
                        if (qc) {
                            w5.prod(s5, d, d);
                            w5.update(qq, z, &s5);
                        }
                        w1.update(a, z);
                        w2.update(d, z, nullptr, 1);
                        sx = z.x + z.y;
                        sy = z.x - z.y;
                        xy = z.x * z.y;
                        z.x = sx * sy + c.x;
                        z.y = xy * 2 + c.y;
                    }
                    if (lognorm(z) > 1)
                        throw runtime_error("escape");
                    b.a = std::move(a);
                    b.b = std::move(d);
                    b.q = std::move(q);
                    b.cross = std::move(cross);
                    b.qq = std::move(qq);
                    b.defect = reduced(z) - v[k + 1].start;
                }
            };
            vector<future<void>> jobs;
            for (int i = 1; i < min(lanes, size); ++i)
                jobs.push_back(launchWorker(build));
            build();
            for (auto &job: jobs)
                job.get();

            C h{}, final;
            double zoom = 0;
            for (int j = 0; j < 9; j++) {
                C e{}, d{}, a = realC(1);
                for (int k = 0; k < size; k++) {
                    auto &b = v[k];
                    if (k && lognorm(e) > b.begin - r.zoom + 8)
                        throw runtime_error("large shift");
                    auto z = reduced(b.a), c = reduced(b.b);
                    auto ee = e * reduced(b.q), eh = e * reduced(b.cross), hh = h * reduced(b.qq);
                    C partial = z + two(ee) + h * reduced(b.cross);
                    C third{};
                    if (b.active) {
                        C E = square(e), M = e * h, H = square(h);
                        C u = reduced(b.cubic[0]), v = reduced(b.cubic[1]), w = reduced(b.cubic[2]),
                          t = reduced(b.cubic[3]);
                        partial = partial + realC(3) * u * E + two(v * M) + w * H;
                        c = c + v * E + two(w * M) + realC(3) * t * H;
                        third = e * (u * E + v * M + w * H) + t * H * h;
                    }
                    a = small(a * small(partial));
                    d = partial * d + c + eh + two(hh);
                    e = b.defect + e * (z + ee) + h * (reduced(b.b) + eh + hh) + third;
                }
                C y = v.back().start + e;
                zoom = lg(a * small(d)) + offset;
                if (!(zoom > r.zoom - 2 && zoom <= r.goal + 8) || abs(lognorm(d) - lognorm(r.d)) > 2)
                    throw runtime_error("unstable scale");

                if (lognorm(y) - lognorm(d) < -zoom - 2) {
                    r.recordFactors(a, d);
                    return {r.c + h, zoom};
                }
                h = h - y / d;
                if (lognorm(h) > -r.zoom + 5)
                    throw runtime_error("wrong root");
            }
            throw runtime_error("pieces failed");
        }

        Candidate estimate(const MB2ReferenceBase &ref, Input &r, int lanes, double offset) {
            C h0 = C{} - r.z / r.d;
            if (lognorm(h0) < -r.goal || lognorm(h0) > -r.zoom + 5)
                throw runtime_error("initial step");
            int bits = int(ceil((-lognorm(h0) + 2) / LB));
            C center = r.c + h0;
            Family f;
            f.stop = r.stop;
            C answer;
            if (r.zoom > 600) {
                const Cloud engine{r, 300, 18, 0.4, 0.6, lanes};
                vector<double> logs;
                if (auto deep = dynamic_cast<const MB2Reference<dex> *>(&ref))
                    logs = readLevels(*deep, r);
                else if (auto shallow = dynamic_cast<const MB2Reference<double> *>(&ref))
                    logs = readLevels(*shallow, r);
                else
                    throw runtime_error("reference type");

                if (r.periods.size() == 1)
                    return reuse(ref, r, lanes, offset, logs);

                try {
                    answer = residualSolve(ref, engine, logs, bits, center, f);
                } catch (const runtime_error &) {
                    checkStop(r.stop);
                    workBits = mp_bitcnt_t(ceil((r.goal + 52) / LB));
                    return reuse(ref, r, lanes, offset, logs);
                }
            } else {
                const bool shallow = r.goal < r.zoom * 1.65;
                const Cloud engine{r,
                                   shallow ? 42 : 56,
                                   shallow ? 20. : 24.,
                                   shallow ? 0.15 : 0.50,
                                   shallow        ? 1.5
                                   : r.goal < 310 ? 2.5
                                                  : 1.5,
                                   lanes >= 3 ? min(4, lanes / 3) : lanes};
                bool worth = false;
                if (auto deep = dynamic_cast<const MB2Reference<dex> *>(&ref))
                    worth = promising(*deep, engine);
                else if (auto shallowRef = dynamic_cast<const MB2Reference<double> *>(&ref))
                    worth = promising(*shallowRef, engine);
                if (!worth) {
                    vector<double> logs;
                    if (auto normal = dynamic_cast<const MB2Reference<double> *>(&ref))
                        logs = readLevels(*normal, r);
                    else if (auto deep = dynamic_cast<const MB2Reference<dex> *>(&ref))
                        logs = readLevels(*deep, r);
                    else
                        throw runtime_error("type");
                    if (r.goal + 14 + 3 * lognorm(r.d) < 4 * r.zoom) {
                        auto result = pieces(ref, r, lanes, offset, logs);

                        return result;
                    }
                    return reuse(ref, r, lanes, offset, logs);
                }
                answer = interpolate(engine, bits, center, f, lanes);
                if (!shallow) {
                    C derivative;
                    auto result = verify(r, f, answer, center, bits, offset, &derivative);
                    Cloud other = engine;
                    other.lanes = lanes;
                    other.slack += 1.;
                    for (int j = 0; j < 3; j++) {
                        Counters count;
                        Tape tape;
                        auto y = other.eval(result.center, r.goal + other.pad, count, tape);
                        C delta = y / derivative;
                        double pixels = lg(delta) + result.zoom;

                        if (pixels < -1)
                            return result;
                        if (2 * pixels > result.zoom - r.zoom - 12)
                            throw runtime_error("recheck drift");
                        result.center = result.center - delta;
                    }
                    throw runtime_error("recheck residual");
                }
            }
            return verify(r, f, answer, center, bits, offset);
        }

    } // namespace
} // namespace merutilm::rff2

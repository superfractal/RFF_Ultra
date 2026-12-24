//
// Modified by GPT-6 on 2026-12-19, 2026-12-21, 2026-12-23
//

namespace merutilm::rff2 {
    namespace {
        // Each worker owns its precision. GMP's process-wide default must stay unchanged.
        thread_local mp_bitcnt_t workBits = 128;
        constexpr double LB = 0.3010299956639812;
        void checkStop(const stop_token &stop) {
            if (stop.stop_requested())
                throw runtime_error("cancelled");
        }

        template<class Task>
        auto launchWorker(Task task) {
            return async(launch::async, [task = std::move(task), bits = workBits]() mutable {
                workBits = bits;
                return task();
            });
        }

        struct C {
            F x{0, workBits}, y{0, workBits};
        };
        C operator+(const C &a, const C &b) { return {a.x + b.x, a.y + b.y}; }
        C operator-(const C &a, const C &b) { return {a.x - b.x, a.y - b.y}; }
        C operator*(const C &a, const C &b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
        C operator/(const C &a, const C &b) {
            F den = b.x * b.x + b.y * b.y;
            if (den == 0)
                throw runtime_error("zero denominator");
            return {(a.x * b.x + a.y * b.y) / den, (a.y * b.x - a.x * b.y) / den};
        }
        C two(const C &a) { return {a.x * 2, a.y * 2}; }
        C square(const C &a) { return {(a.x - a.y) * (a.x + a.y), 2 * a.x * a.y}; }
        double lg(const F &x) {
            mp_exp_t e = 0;
            double f = mpf_get_d_2exp(&e, x.get_mpf_t());
            return f == 0 ? -1e10 : (log2(abs(f)) + e) * 0.3010299956639812;
        }
        double lg(const C &a) { return max(lg(a.x), lg(a.y)); }
        string decimal(const F &x) {
            if (x == 0)
                return "0.0";
            mp_exp_t e;
            auto digits = x.get_str(e, 10);
            string sign;
            if (digits[0] == '-') {
                sign = "-";
                digits.erase(0, 1);
            }
            if (e <= 0)
                return sign + "0." + string(-e, '0') + digits;
            if (e >= long(digits.size()))
                return sign + digits + string(e - digits.size(), '0') + ".0";
            return sign + digits.substr(0, e) + "." + digits.substr(e);
        }

        F scaled(double mantissa, int64_t exponent) {
            if (exponent < -numeric_limits<int>::max() || exponent > numeric_limits<int>::max())
                throw runtime_error("unrepresentable exponent");
            F x(mantissa, workBits);
            if (exponent < 0)
                x >>= -exponent;
            else
                x <<= exponent;
            return x;
        }
        using Poly = vector<C>;
        struct Input {
            double zoom, goal;
            int p;
            C c, z, d;
            vector<int> periods;
            stop_token stop;
            const vector<int> *extraEnds = nullptr;
            const vector<C> *extraAnchors = nullptr;
            pair<C, C> *factors = nullptr;
            int firstReturn = 0, tailStart = 0;
            void recordFactors(const C &a, const C &b) const {
                if (factors)
                    *factors = {a, b};
            }
        };
        double lognorm(const C &z) {
            mp_exp_t a = 0, b = 0;
            double x = mpf_get_d_2exp(&a, z.x.get_mpf_t()), y = mpf_get_d_2exp(&b, z.y.get_mpf_t());
            if (x == 0 && y == 0)
                return -1e10;
            if (x == 0)
                a = b;
            if (y == 0)
                b = a;
            mp_exp_t m = max(a, b);
            double u = ldexp(x, max(-1000, int(a - m))), v = ldexp(y, max(-1000, int(b - m)));
            return (m + 0.5 * log2(u * u + v * v)) * 0.3010299956639812;
        }
        C realC(long n) { return {n, 0}; }

        C reduced(const C &z) { return {F(z.x, workBits), F(z.y, workBits)}; }
        struct Model {
            vector<C> coeff, nodes;
            C eval(const C &y) const {
                C r = coeff.back();
                for (int j = int(coeff.size()) - 2; j >= 0; --j)
                    r = coeff[j] + r - r * y / nodes[j];
                return r;
            }
            void push(const C &c, const C &y) {
                C b = c;
                if (!nodes.empty()) {
                    b = c - eval(y);
                    for (auto &z: nodes)
                        b = b + b * y / (z - y);
                }
                coeff.push_back(b);
                nodes.push_back(y);
            }
        };

        struct Counters {
            int raw = 0;
            long long products = 0;
        };
        struct JetBlock {
            int length, bits;
            double peak, amp;
            Poly g;
            bool ready = false;
        };

        void shrink(C &a, int bits) {
            a.x >>= bits;
            a.y >>= bits;
        }
        C enlarge(const C &a, int bits) { return {a.x << bits, a.y << bits}; }
        int node(int i) { return (i & 1) ? (i + 1) / 2 : -i / 2; }
        Poly differences(const Poly &v) {
            int m = int(v.size()) - 1;
            Poly coeff(m + 1), a(m + 1);
            for (int k = 0; k <= m; k++)
                a[node(k) + m / 2] = v[k];
            F factorial(1, workBits);
            for (int j = 0; j <= m; j++) {
                coeff[j] = a[m / 2 - j / 2];
                if (j > 1) {
                    factorial *= j;
                    coeff[j].x /= factorial;
                    coeff[j].y /= factorial;
                }
                for (int k = 0; k < m - j; k++) {
                    a[k].x = a[k + 1].x - a[k].x;
                    a[k].y = a[k + 1].y - a[k].y;
                }
            }
            F t(0, workBits);
            for (int j = m - 1; j >= 1; j--) {
                int u = node(j);
                for (int k = j; k < m; k++) {
                    t = u * coeff[k + 1].x;
                    coeff[k].x -= t;
                    t = u * coeff[k + 1].y;
                    coeff[k].y -= t;
                }
            }
            return coeff;
        }
        C horner(const Poly &a, const C &x, int d) {
            C v = a[d];
            for (int j = d - 1; j >= 0; j--)
                v = a[j] + x * v;
            return v;
        }
        struct Move {
            int save, use, degree;
            double budget, gap;
        };
        struct Tape {
            vector<JetBlock> saved;
            vector<Move> steps;
        };
        struct Buffer {
            F a{0, workBits}, b{0, workBits}, e{0, workBits}, f{0, workBits}, h{0, workBits};
            C temp, extra;
            void raw(C &x, const C &c) {
                a = x.x + x.y;
                b = x.x - x.y;
                e = x.x * x.y;
                x.x = a * b + c.x;
                x.y = 2 * e + c.y;
            }
        };
        struct ChainWorkers {
            struct alignas(64) Lane {
                std::atomic<int> state{0};
                std::thread thread;
                std::exception_ptr failure;
            };
            int width;
            std::unique_ptr<Lane[]> lanes;
            std::function<void(int, Buffer &)> fn;
            Buffer local;
            explicit ChainWorkers(int n) : width(n), lanes(new Lane[n]) {
                try {
                    for (int i = 1; i < width; i++)
                        lanes[i].thread = std::thread([this, i, bits = workBits]() {
                            workBits = bits;
                            Buffer b;
                            auto &state = lanes[i].state;
                            while (true) {
                                state.wait(0, memory_order_acquire);
                                if (state.load() < 0)
                                    break;
                                try {
                                    fn(i, b);
                                } catch (...) {
                                    lanes[i].failure = current_exception();
                                }
                                state.store(0, std::memory_order_release);
                                state.notify_one();
                            }
                        });
                } catch (...) {
                    finish();
                    throw;
                }
            }
            void finish() {
                for (int i = 1; i < width; i++) {
                    lanes[i].state.store(-1);
                    lanes[i].state.notify_one();
                }
                for (int i = 1; i < width; i++)
                    if (lanes[i].thread.joinable())
                        lanes[i].thread.join();
            }
            ~ChainWorkers() { finish(); }
            template<typename Job>
            void run(int n, Job job) {
                int workers = n < 6 ? 1 : width;
                if (workers == 1) {
                    job(0, n, local);
                    return;
                }
                fn = [&](int i, Buffer &b) { job(n * i / workers, n * (i + 1) / workers, b); };
                for (int i = 1; i < workers; i++) {
                    lanes[i].state.store(1, std::memory_order_release);
                    lanes[i].state.notify_one();
                }
                try {
                    job(0, n / workers, local);
                } catch (...) {
                    lanes[0].failure = current_exception();
                }
                for (int i = 1; i < workers; i++) {
                    lanes[i].state.wait(1, memory_order_acquire);
                }
                for (int i = 0; i < workers; i++)
                    if (lanes[i].failure)
                        rethrow_exception(lanes[i].failure);
            }
        };

        C small(const C &a) { return {F(a.x, 160), F(a.y, 160)}; }
        struct Variable {

            static inline void update(C &x, const C &c, Buffer &w, mp_bitcnt_t bits) {
                const auto full = w.a.get_prec();
                if (bits >= full) {
                    w.raw(x, c);
                    return;
                }
                w.a.set_prec_raw(bits);
                w.b.set_prec_raw(bits);
                w.e.set_prec_raw(bits);
                w.a = x.x + x.y;
                w.b = x.x - x.y;
                w.e = x.x * x.y;
                w.a *= w.b;
                x.x = w.a + c.x;
                x.y = 2 * w.e + c.y;
                w.a.set_prec_raw(full);
                w.b.set_prec_raw(full);
                w.e.set_prec_raw(full);
            }
        };
        struct Probe {
            Counters stats;
            Tape tape;
            C residual;
        };
        struct Series {
            int bits, length;
            vector<Poly> byDegree;

            Poly active, base;
            vector<double> weight, required;
            vector<array<double, 2>> mags;
            double rad = 0;
            int wanted = 0;
        };
        static void applyJet(Buffer &, C &, const Poly &, int, int, double, double, const C *origin = nullptr);
        struct Family {
            vector<Series> family;
            vector<Move> steps;
            int pivot = 0;
            C pivotSlope, priorX, priorY;
            bool usable = false;
            double allow = 1e10;
            stop_token stop;
            Poly start;
            vector<int> prior;
            std::function<void(int, const C &)> observe;
            bool fftLaunch = false;

            void build(vector<Probe> &samples, double limit) {
                auto &first = samples.front().tape;
                steps = std::move(first.steps);
                family.resize(first.saved.size());
                auto column = [&](int k) {
                    Poly points;
                    for (auto &q: samples)
                        points.push_back(q.tape.saved[k].g.front());
                    return differences(points);
                };
                int cut = 0;
                for (int j = 0; j < int(steps.size()); j++) {
                    int k = steps[j].save;
                    if (k >= 0 && first.saved[k].peak < limit) {
                        cut = j;
                        pivot = first.saved[k].length;
                    }
                }
                // An empty prefix starts at z1 = c with unit input derivative.
                if (!cut && pivot) {
                    if (pivot != 1)
                        throw runtime_error("Invalid empty prefix");
                    pivotSlope = realC(1);
                }
                if (cut) {
                    start = column(steps[cut].save);
                    auto &chart = first.saved[steps[cut].save];
                    if (!chart.ready) {
                        chart.g = differences(chart.g);
                        chart.ready = true;
                    }
                    pivotSlope = enlarge(chart.g.at(1), chart.bits);
                    steps.erase(steps.begin(), steps.begin() + cut);
                }
                for (auto s: steps)
                    if (s.use >= 0) {
                        auto &b = family[s.use];
                        b.wanted = max(b.wanted, s.degree);
                    }
                for (size_t k = 0; k < family.size(); k++) {
                    auto &b = family[k];
                    if (!b.wanted)
                        continue;

                    if (first.saved[k].length < pivot) {
                        b.base = column(int(k));
                        prior.push_back(int(k));
                    }
                    auto &u = first.saved[k];
                    b.bits = u.bits;
                    b.length = u.length;
                    b.active.resize(b.wanted + 1);
                    {
                        b.weight.resize(b.wanted + 1, -1e50);
                        b.required.resize(b.wanted + 1, -1e50);
                        b.mags.resize(b.wanted + 1);
                        b.rad = u.peak;
                        for (auto t: steps)
                            if (t.use == int(k)) {
                                const double e = t.gap + u.peak;
                                for (int j = 1; j <= t.degree; j++) {
                                    b.weight[j] = max(b.weight[j], t.budget - (j - 1) * t.gap);
                                    b.required[j] = max(b.required[j], t.budget + e - j * (e - u.bits * LB));
                                }
                            }
                    }
                    for (int j = 1; j <= b.wanted; j++) {
                        Poly values;
                        for (auto &v: samples) {
                            auto it = lower_bound(v.tape.saved.begin(), v.tape.saved.end(), u.length,
                                                  [](const JetBlock &g, int q) { return g.length < q; });
                            if (it == v.tape.saved.end() || it->length != u.length || int(it->g.size()) <= j)
                                throw runtime_error("different-schedules-" + to_string(u.length));
                            if (!it->ready) {
                                it->g = differences(it->g);
                                it->ready = true;
                            }
                            C x = it->g[j];
                            const int64_t shift = (int64_t(it->bits) - u.bits) * j;
                            if (abs(shift) > numeric_limits<int>::max())
                                throw runtime_error("unrepresentable shift");
                            if (shift >= 0)
                                x = enlarge(x, int(shift));
                            else
                                shrink(x, int(-shift));
                            values.push_back(std::move(x));
                        }
                        b.byDegree.push_back(differences(values));
                        {
                            auto &row = b.byDegree.back();
                            b.mags[j] = {lg(row[1]), lg(row[2])};
                        }
                    }
                }
            }
            // Track the initial-value derivative separately from the parameter derivative.
            C eval(const C &c, const C &parameter, C *slope = nullptr, int end = -1, double remove = 0,
                   vector<Poly> *local = nullptr, int split = -1, C *atSplit = nullptr) {
                auto table = [&](Series &b) -> Poly & { return local ? (*local)[&b - family.data()] : b.active; };
                if (allow < 1e9) {
                    double p = lognorm(parameter) + lognorm(parameter + realC(1)) + lognorm(parameter - realC(1));
                    if (p > allow + remove)
                        throw runtime_error("quadratic guard");
                }
                if (slope)
                    *slope = small(pivot ? pivotSlope : realC(1));
                const double mag = lg(parameter) + 1;
                for (auto &b: family)
                    for (int k = 1; k <= b.wanted; k++) {
                        const auto &row = b.byDegree[k - 1];
                        if (k > 1 && b.weight[k] <= remove && !slope) {
                            break;
                        }
                        {
                            auto [p, q] = b.mags[k];
                            const double cost = b.required[k] - remove + 42;
                            if (slope && remove > 0)
                                throw runtime_error("slope cutoff");
                            double d2 = cost + q + 2 * mag, d1 = cost + p + mag;
                            if (max(d1, d2) <= 0) {
                                table(b)[k] = row[0];
                                continue;
                            }
                            {
                                auto mul = [&](const C &u, double need) {
                                    int n = clamp(int(ceil(need / LB)), 192, int(workBits));
                                    auto at = [&](const C &z) { return C{F(z.x, n), F(z.y, n)}; };
                                    return at(parameter) * at(u);
                                };
                                C v = row[1];
                                if (d2 > 0) {
                                    v = v + mul(row[2], d2);
                                }
                                table(b)[k] = row[0] + reduced(mul(v, max(d1, d2)));
                                continue;
                            }
                        }
                        table(b)[k] = horner(row, parameter, int(row.size()) - 1);
                    }

                for (auto k: prior)
                    table(family[k])[0] = horner(family[k].base, parameter, int(family[k].base.size()) - 1);
                C x = start.empty() ? c : horner(start, parameter, int(start.size()) - 1);
                Buffer work;
                int index = 0;
                for (auto t: steps) {
                    if (observe)
                        observe(index, x);
                    if (index == split && atSplit) {
                        *atSplit = x;
                        slope = nullptr;
                    }
                    if (index == end)
                        break;
                    if (!(index++ % 128))
                        checkStop(stop);
                    if (slope)
                        *slope = *slope * two(small(x));
                    if (t.save >= 0 && family[t.save].wanted)
                        table(family[t.save])[0] = x;
                    if (t.use < 0) {
                        if (!fftLaunch || !julia_fft::launch(x.x.get_mpf_t(), x.y.get_mpf_t(), c.x.get_mpf_t(), c.y.get_mpf_t()))
                            Variable::update(x, c, work, mp_bitcnt_t(max(192., t.gap - remove / LB)));
                    } else {
                        auto &g = family[t.use];
                        if (slope) {
                            C u = enlarge(square(small(x)), g.bits);
                            C d = small(table(g)[t.degree]) * realC(t.degree);
                            for (int j = t.degree - 1; j >= 1; --j)
                                d = d * u + small(table(g)[j]) * realC(j);
                            *slope = *slope * enlarge(d, g.bits);
                        }
                        int terms = clamp(int(ceil((t.budget - remove) / t.gap)), 1, t.degree);
                        applyJet(work, x, table(g), terms, g.bits, t.budget - remove, t.gap);
                    }
                }

                return x;
            }
        };
        using Triplet = array<Poly, 3>;
        using Sizes = array<int, 3>;
        static void applyJet(Buffer &w, C &x, const Poly &g, int d, int bits, double budget, double gap,
                             const C *origin) {
            F &a = w.a;
            F &b = w.b;
            F &v = w.e;
            F &y = w.f;
            auto &t = w.temp;
            a = x.x + x.y;
            b = x.x - x.y;
            t.x = a * b;
            t.y = x.x * x.y;
            t.x <<= bits;
            t.y <<= bits + 1;
            if (origin) {
                t.x -= origin->x;
                t.y -= origin->y;
            }
            w.h = t.x + t.y;
            x = g[d];
            auto full = a.get_prec();
            for (int j = d - 1; j >= 0; j--) {
                auto n = j == 0 ? full : min(full, mp_bitcnt_t(max(64., (budget - (j - 1) * gap + 12.) / LB)));
                a.set_prec_raw(n);
                b.set_prec_raw(n);
                v.set_prec_raw(n);
                y.set_prec_raw(n);
                x.x.set_prec_raw(n);
                x.y.set_prec_raw(n);
                v = x.x + x.y;

                a = x.x * t.x;
                b = x.y * t.y;
                y = v * w.h;

                x.x = a - b + g[j].x;
                x.y = y - a - b + g[j].y;
            }
        }
        // Interpolate each prefix at scaled perturbations of its first input.
        struct Cloud {
            const Input &ref;
            int cap;
            double pad, slope, slack;

            int lanes = 1;
            bool freeze = false;
            C eval(const C &c, double digits, Counters &stats, Tape &tape,
                   const std::function<void(int, double, double, const C &)> &visit = {}) const {
                auto order = [&](double R) {
                    int d = clamp(int(ceil((digits - R) / max(1., slope * R))) + 2, 2, cap);
                    return d + (d & 1);
                };
                bool medium = ref.zoom <= 600 && ref.goal >= ref.zoom * 1.65;
                double margin = medium ? -0.15 : 0.2;
                double radius = medium ? 1.25 : 0.7;
                auto minbits = [&](double R, int d) {
                    return int(ceil((R + max(0., digits - R) / d + log10(d * 0.5) + margin) / LB));
                };

                int m = cap, b = minbits(0, m) + int(slack / LB);
                Poly cloud(m + 1);
                for (int i = 0; i <= m; i++)
                    cloud[i] = c + C{F(node(i)) >> b, 0};
                vector<JetBlock> blocks;
                Buffer work;
                ChainWorkers team(lanes);
                int pending = 0;
                auto flush = [&]() {
                    if (!pending)
                        return;

                    team.run(m, [&](int lo, int hi, Buffer &w) {
                        for (int k = lo + 1; k <= hi; k++)
                            for (int v = 0; v < pending; v++)
                                w.raw(cloud[k], c);
                    });

                    pending = 0;
                };
                auto materialize = [&](JetBlock &t) {
                    if (!t.ready) {
                        t.g = differences(t.g);
                        t.ready = true;
                    }
                };
                int i = 1, next = 16;
                double A = 0, R = 0;
                const int p = ref.p;
                while (i < p) {
                    if (!(tape.steps.size() % 128))
                        checkStop(ref.stop);
                    if (3 * stats.products > p)
                        throw runtime_error("insufficient compression at " + to_string(i));
                    const double l = lognorm(cloud[0]);
                    if (visit)
                        visit(i, A, l, cloud[0]);
                    if (l > 1 || l < -digits)
                        throw runtime_error("escape at " + to_string(i));
                    bool record = m && (i >= next || binary_search(ref.periods.begin(), ref.periods.end(), i));
                    if (i >= next)
                        next *= 2;
                    if (record) {
                        flush();
                        A = lognorm(cloud[1] - cloud[2]) + (b - 1) * LB;
                        blocks.push_back({i, b, R, A, cloud});
                    }
                    const double A1 = A + l + LB;
                    JetBlock *t = nullptr;
                    int d = 0;
                    if (l < -2) {
                        for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
                            if (it->length > p - i || -2 * l < it->bits * LB - radius)
                                continue;
                            double gap = -2 * l - it->peak;
                            if (gap < 3)
                                continue;
                            d = max(1, int(ceil((digits + 2 * l - A1) / gap)));
                            if (d >= int(it->g.size()) || it->length < d)
                                continue;
                            t = &*it;
                            break;
                        }
                    }

                    R = max(R, A - l);
                    if (t)
                        R = max(R, A1 + t->peak);
                    if (m && (i > p / 2 || (freeze && b * LB >= ref.zoom && i > 32))) {
                        m = 0;
                        pending = 0;
                        cloud.resize(1);
                    }
                    if (m && b < minbits(R, m)) {
                        flush();

                        m = min(m, order(R));
                        int bn = minbits(R, m) + int(slack / LB);
                        if (record)
                            materialize(blocks.back());
                        Poly temporary;
                        if (!record)
                            temporary = differences(cloud);
                        const auto &coeff = record ? blocks.back().g : temporary;
                        cloud.resize(m + 1);
                        team.run(m, [&](int lo, int hi, Buffer &w) {
                            for (int j = lo + 1; j <= hi; j++) {
                                auto &a = cloud[j];
                                int u = node(j);
                                a = coeff.back();
                                for (int k = int(coeff.size()) - 2; k >= 0; k--) {
                                    shrink(a, bn - b);
                                    w.a = a.x * u;
                                    w.b = a.y * u;
                                    a.x = w.a + coeff[k].x;
                                    a.y = w.b + coeff[k].y;
                                }
                            }
                        });
                        b = bn;
                    }
                    double budget = digits + 2 * l - A1, gap = t ? -2 * l - t->peak : double(workBits);
                    tape.steps.push_back(
                            {record ? int(blocks.size()) - 1 : -1, t ? int(t - blocks.data()) : -1, d, budget, gap});

                    if (t) {
                        flush();
                        materialize(*t);

                        team.run(m + 1, [&](int lo, int hi, Buffer &w) {
                            for (int k = lo; k < hi; k++)
                                applyJet(w, cloud[k], t->g, d, t->bits, budget, gap);
                        });

                        i += t->length;
                        A = A1 + t->amp;

                        stats.products += cloud.size() * (d + 1);
                    } else {
                        work.raw(cloud[0], c);
                        if (m && ++pending >= 512)
                            flush();
                        i++;
                        A = A1;
                        stats.raw++;
                        stats.products += cloud.size();
                    }
                }
                tape.saved = std::move(blocks);
                return cloud[0];
            }
        };
    } // namespace
} // namespace merutilm::rff2

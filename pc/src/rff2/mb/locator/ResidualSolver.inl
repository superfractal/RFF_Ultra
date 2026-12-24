//
// Modified by GPT-6 on 2026-12-19, 2026-12-21, 2026-12-23
//

namespace merutilm::rff2 {
    namespace {
        // Plan deeper views from the sensitivity along the displayed reference.
        struct Knot {
            int index;
            double peak, amp;
            int want = 0;
            int carry = 0;
        };
        struct Edge {
            int i, idx, degree;
        };
        struct Layout {
            vector<Knot> points;
            vector<Edge> edges;
            double cost = 1e100;
            int cap = 0;
        };
        struct IndexMap {
            vector<Knot> knots;
            inline static thread_local vector<double> peaks, gridPeaks;
            inline static thread_local vector<double> work;
            const vector<double> &levels;
            vector<int> events;
            vector<double> amps;
            double digits;
            int p;
            stop_token stop;
            IndexMap(const Input &ref, const vector<double> &l, double D) : levels(l), digits(D), p(ref.p), stop(ref.stop) {
                if (int(l.size()) != p || ref.periods.empty() || ref.periods.back() != p || ref.periods.front() < 1 ||
                    !is_sorted(ref.periods.begin(), ref.periods.end()))
                    throw runtime_error("index");
                peaks.resize(p);
                gridPeaks.resize(p);
                amps.resize(p);
                work.resize(p);
                double R = 0, A = 0;
                int k = 0;
                for (int i = 1; i < p; i++) {
                    if ((i & 4095) == 0)
                        checkStop(stop);
                    peaks[i] = R;
                    amps[i] = A;
                    if (k < int(ref.periods.size()) && ref.periods[k] == i) {
                        if (i <= p / 2)
                            knots.push_back({i, R, A});
                        k++;
                    }
                    if (!finiteScalar(l[i]) || l[i] < -digits)
                        throw runtime_error("level");
                    if (l[i] < -5)
                        events.push_back(i);
                    R = max(R, A - l[i]);
                    A += l[i] + LB;
                }
                if (!finiteScalar(A) || !finiteScalar(R) || R >= digits)
                    throw runtime_error("invalid-magnitude");
                if (!knots.empty()) {
                    double a[18]{}, exposure = 0;
                    for (int h = 1; h < 18; h++)
                        a[h] = -1e100;
                    for (int i = 1; i <= knots.back().index; i++) {
                        if ((i & 4095) == 0)
                            checkStop(stop);
                        double upper = *max_element(a, a + 18);
                        exposure = max(exposure, upper);
                        gridPeaks[i] = min(peaks[i], exposure);
                        double k = l[i] < -3 ? 1.5 : l[i] < -1 ? 2. : 2.5;
                        double slow = k == 1.5 ? .000435 : k == 2. ? .00004344 : .000004344;
                        double g = l[i] + LB + slow;
                        double scale = 1. / 131072;
                        for (int j = 17; j > 0; --j) {
                            a[j] = max(a[j] + max(j == 17 ? 2 * k : -1e100, g) * scale, a[j - 1] + 2 * k * scale);
                            scale *= 2;
                        }
                        a[0] += g;
                    }
                }
            }
            Layout search(int cap, double slack, double jumpCost, double penalty, int passes) const {
                Layout result;
                result.cap = cap;
                result.points = knots;
                int pos = 1;
                size_t scanned = 0;
                for (auto it = events.begin(); it != events.end(); ++it) {
                    if ((scanned++ & 4095) == 0)
                        checkStop(stop);
                    if (*it < pos)
                        it = lower_bound(it, events.end(), pos);
                    if (it == events.end())
                        break;
                    const int i = *it;
                    const Knot e{i, -2 * levels[i], amps[i] + levels[i] + LB};
                    for (int j = int(knots.size()) - 1; j >= 0; j--) {
                        auto &u = result.points[j];
                        if (u.index > min(e.index, p - e.index))
                            continue;
                        double gap = e.peak - u.peak;
                        if (gap < 3)
                            continue;
                        int d = max(1, int(ceil((digits - e.peak - e.amp) / gap)));
                        if (d > cap || u.index < d * jumpCost)
                            continue;
                        int need = d;
                        for (int k = 0; k < 3; k++) {
                            double avail = gap - log10(max(1., need * 0.5)) - 0.2 - slack + 0.7 - LB;
                            if (avail < 1) {
                                need = cap + 1;
                                break;
                            }
                            need = max(need, int(ceil((digits - u.peak) / avail)));
                        }
                        need += need & 1;
                        if (need > cap)
                            continue;
                        u.want = max(u.want, need);
                        pos = e.index + u.index;
                        result.edges.push_back({e.index, j, d});
                        break;
                    }
                }
                int peak = 0;
                for (auto it = result.points.rbegin(); it != result.points.rend(); it++) {
                    peak = max(peak, it->want);
                    it->carry = peak;
                }
                double cost = 0;
                int m = peak, k = 0, j = 0;
                double R = 0;
                for (int i = 1; i < p;) {
                    while (k < int(knots.size()) && knots[k].index <= i) {
                        if (knots[k].index < i && result.points[k].want)
                            return result;
                        if (result.points[k].want)
                            cost += penalty * m * m;
                        R = knots[k].peak;
                        ++k;
                        m = k == int(knots.size()) ? 0 : result.points[k].carry;
                    }
                    int len = 1;
                    double work = 1;
                    if (j < int(result.edges.size()) && result.edges[j].i == i) {
                        auto &edge = result.edges[j++];
                        len = knots[edge.idx].index;
                        work = edge.degree * 0.78 + 1;
                    } else {
                        int next = j < int(result.edges.size()) ? result.edges[j].i : p;
                        if (k < int(knots.size()))
                            next = min(next, knots[k].index);
                        len = next - i;
                        work = len;
                    }
                    double count = m == 0 ? 3 : min(3. * (m + 1), m * (1.5 + 1.5 * R / (digits - R)) + 13.);
                    cost += (ceil(count / 16.) + (R > digits * 0.20 ? passes : 0)) * work;
                    i += len;
                }
                result.cost = cost;
                return result;
            }
            Layout best(double slack, int passes) {
                Layout out;
                for (int m = 64; m <= 450; m += 4) {
                    checkStop(stop);
                    auto q = search(m, slack, 1, 0.011, passes);
                    if (q.cost < out.cost)
                        out = std::move(q);
                }
                if (out.points.empty() || !out.points[0].carry)
                    throw runtime_error("no-plan");
                {

                    auto original = knots;
                    for (int sweep = 0; sweep < 2; sweep++) {
                        for (int j = 0; j < int(knots.size()); j++) {
                            if (!out.points[j].want)
                                continue;
                            checkStop(stop);
                            int left = j ? knots[j - 1].index : 1;
                            int right = original[j].index;
                            int bottom = max(left + 1, right / 2);
                            double prev = -1e6;
                            for (int i = right; i >= bottom; --i) {
                                if (prev > -1e5 && prev - peaks[i] < max(.2, original[j].peak * .005))
                                    continue;
                                prev = peaks[i];
                                knots[j] = {i, peaks[i], amps[i]};
                                auto q = search(out.cap, slack, 1, .011, passes);
                                if (q.cost < out.cost && q.points[0].carry)
                                    out = std::move(q);
                            }
                            knots[j] = {out.points[j].index, out.points[j].peak, out.points[j].amp};
                        }
                    }
                }
                return out;
            }
        };
        // Carry three parameter samples on the same sequence of interpolation grids.
        C fromFixed(const fixed_point_complex &);
        struct Nested {

            const Cloud &core;
            double digits;
            int bits;
            ChainWorkers team;
            const Layout &plan;
            Nested(const Cloud &c, int h, const Layout &layout) :
                core(c), digits(c.ref.goal + c.pad), bits(h), team(c.lanes), plan(layout) {}
            Sizes order(int m, double R) const {
                if (m == 0)
                    return {m, m, m};
                auto dim = [&](int k) {
                    double ratio = 1. - k * (bits * LB - R) / max(1., digits - R);
                    int d = int(ceil(m * max(0., ratio))) + 1;
                    return clamp(d + (d & 1), 2, m);
                };
                return {m, dim(1), dim(2)};
            }
            template<class Op>
            void batch(Triplet &v, int first, Op op) {
                int a = int(v[0].size()), b = a + int(v[1].size()), n = b + int(v[2].size());
                team.run(n - first, [&](int lo, int hi, Buffer &w) {
                    for (int j = lo + first; j < hi + first; j++) {
                        int k = (j >= b) ? 2 : (j >= a) ? 1 : 0;
                        int u = k == 0 ? j : k == 1 ? j - a : j - b;
                        op(k, u, v[k][u], w);
                    }
                });
            }
            static void expand(Triplet &v) {
                for (size_t j = 0; j < v[2].size(); j++)
                    v[2][j] = v[2][j] + v[1][j] - two(v[0][j]);
                for (size_t j = 0; j < v[1].size(); j++)
                    v[1][j] = v[1][j] - v[0][j];
                for (auto &row: v)
                    row = differences(row);
                v[1].resize(v[0].size());
                v[2].resize(v[0].size());
                for (size_t j = 0; j < v[0].size(); j++) {
                    v[2][j] = v[0][j] - v[1][j] + v[2][j];
                    v[1][j] = v[0][j] + v[1][j];
                }
            }
            struct Mesh {
                vector<C> x;
                vector<pair<C, double>> cover;
                Sizes deg{};
            };
            void regularize(const Mesh &mesh, Triplet &v, int m, int bitsHere) {
                for (size_t j = 0; j < v[2].size(); j++)
                    v[2][j] = v[2][j] + v[1][j] - two(v[0][j]);
                for (size_t j = 0; j < v[1].size(); j++)
                    v[1][j] = v[1][j] - v[0][j];
                vector<C> pts;
                for (const auto &z: mesh.x)
                    pts.push_back(enlarge(z, bitsHere));
                for (int row = 0; row < 3; row++) {
                    auto &data = v[row];
                    const int n = int(data.size());
                    const C base = data[0];
                    const int width = min(core.lanes, n);
                    vector<vector<C>> parts(width, vector<C>(n));
                    vector<C> coef(n);
                    team.run(width, [&](int lo, int hi, Buffer &) {
                        for (int thread = lo; thread < hi; thread++)
                            for (int i = 1 + thread; i < n; i += width) {
                                C w = reduced(realC(1));
                                for (int j = 0; j < n; j++)
                                    if (j != i)
                                        w = w * (pts[i] - pts[j]);
                                C add = (data[i] - base) / w;
                                for (int k = n - 1; k >= i; k--) {
                                    parts[thread][k] = parts[thread][k] + add;
                                    if (k > i)
                                        add = add * (pts[i] - pts[k]);
                                }
                            }
                    });
                    for (int k = 1; k < n; k++)
                        for (auto &r: parts)
                            coef[k] = coef[k] + r[k];
                    {
                        if (pts[0].x != 0 || pts[0].y != 0)
                            throw runtime_error("nonzero first node");
                        vector<C> prev(n), next(n);
                        prev[0] = coef.back();
                        for (int k = n - 2; k >= 1; k--) {
                            int count = n - 1 - k;
                            next[count] = prev[count - 1];
                            auto update = [&](int lo, int hi, Buffer &w) {
                                for (int j = lo; j < hi; j++) {
                                    auto &src = j ? prev[j - 1] : coef[k];
                                    auto &u = prev[j];
                                    auto &t = pts[k];
                                    w.a = u.x * t.x;
                                    w.b = u.y * t.y;
                                    w.e = u.x * t.y;
                                    w.f = u.y * t.x;
                                    w.a -= w.b;
                                    w.e += w.f;
                                    next[j].x = src.x - w.a;
                                    next[j].y = src.y - w.e;
                                }
                            };
                            if (count >= 16)
                                team.run(count, update);
                            else
                                update(0, count, team.local);
                            swap(prev, next);
                        }
                        data[0] = base;
                        for (int j = 1; j < n; j++)
                            data[j] = std::move(prev[j - 1]);
                        data.resize(m + 1);
                        continue;
                    }
                    const int reducedOrder = n - (n & 1);
                    data.resize(reducedOrder + 1);
                    team.run(reducedOrder, [&](int lo, int hi, Buffer &) {
                        for (int i = lo + 1; i <= hi; i++) {
                            C t = realC(node(i));
                            C u = coef[n - 1];
                            for (int k = n - 2; k >= 0; k--)
                                u = coef[k] + u * (t - pts[k]);
                            data[i] = base + u;
                        }
                    });
                    {
                        data = differences(data);
                        data.resize(m + 1);
                    }
                }
                for (int i = 0; i <= m; i++) {
                    v[2][i] = v[0][i] - v[1][i] + v[2][i];
                    v[1][i] = v[0][i] + v[1][i];
                }
            }
            void eval(const C &center, vector<Probe> &out, const vector<double> &levels,
                      const MB2ReferenceBase *refBase, const IndexMap &map) {

                auto &stats = out[0].stats;
                auto &tape = out[0].tape;
                auto &blocks = tape.saved;
                vector<Triplet> snapshots;
                int m = 0;
                size_t phase = 0;
                auto minbits = [&](double R, int d) {
                    return int(ceil((R + max(0., digits - R) / d + log10(d * 0.5) + 0.2) / LB));
                };
                struct Grid {
                    int i, m, b;
                    double peak;
                    bool save;
                };
                vector<Grid> grids;
                int last = 1;
                {
                    double scaledCost = 0;
                    size_t e = 0;
                    for (int i = 1; i < core.ref.p;) {
                        IndexMap::work[i] = scaledCost;
                        if (e < plan.edges.size() && plan.edges[e].i == i) {
                            auto edge = plan.edges[e++];
                            int end = i + plan.points[edge.idx].index;
                            for (int j = i + 1; j < end; j++)
                                IndexMap::work[j] = -1;
                            scaledCost += edge.degree * .78 + 1;
                            i = end;
                        } else {
                            scaledCost++;
                            i++;
                        }
                    }
                }
                for (const auto &q: plan.points)
                    if (q.want) {
                        int d = q.want;
                        // Keep the grid spacing nonincreasing so the final state is always reachable.
                        const int floorBits = grids.empty() ? 1 : grids.back().b;
                        const int endBits = max(floorBits, minbits(q.peak, d) + int(core.slack / LB));
                        vector<Grid> planned{{q.index, d, endBits, q.peak, true}};
                        if (d >= 12) {
                            struct State {
                                Grid at;
                                double cost;
                                int from;
                            };
                            const auto &cost = IndexMap::work;
                            const auto &profile = IndexMap::gridPeaks;
                            array<vector<State>, 7> stages;
                            auto units = [&](int m, double R) {
                                auto v = order(m, R);
                                return m + 1 + .63 * (v[1] + 1) + .20 * (v[2] + 1);
                            };
                            for (int depth = 6; depth >= 0; depth--) {
                                int b0 = endBits - depth;
                                if (b0 < floorBits)
                                    continue;
                                auto &row = stages[depth];
                                if (depth == 0)
                                    row.push_back({planned.front(), 0, -1});
                                else {
                                    int n = 2;
                                    for (int i = last + 1; i < q.index; i++) {
                                        if (cost[i] < 0)
                                            continue;
                                        double R = profile[i];
                                        while (n < d && minbits(R, n) > b0)
                                            n += 2;
                                        if (n >= d)
                                            break;
                                        if (!row.empty() && row.back().at.m == n)
                                            row.pop_back();
                                        row.push_back({{i, n, b0, R, false}, 0, -1});
                                    }
                                }
                                for (auto &e: row) {
                                    auto &g = e.at;
                                    double rate = units(g.m, g.peak);
                                    e.cost = (cost[g.i] - cost[last]) * rate;
                                    if (depth == 6)
                                        continue;
                                    auto &prev = stages[depth + 1];
                                    for (int k = 0; k < int(prev.size()); k++) {
                                        auto &h = prev[k].at;
                                        if (h.i >= g.i || h.m >= g.m)
                                            break;
                                        if (2 * h.m < g.m)
                                            continue;
                                        double transition = (.07 * h.m + .03 * g.m) * h.m;
                                        transition = transition * 2.5 + 260;
                                        double total = prev[k].cost + (cost[g.i] - cost[h.i]) * rate + transition;
                                        if (total < e.cost) {
                                            e.cost = total;
                                            e.from = k;
                                        }
                                    }
                                }
                            }
                            int k = 0;
                            for (int depth = 0; depth < 6; depth++) {
                                k = stages[depth][k].from;
                                if (k < 0)
                                    break;
                                planned.push_back(stages[depth + 1][k].at);
                            }
                        } else {
                            const auto &cost = IndexMap::work;
                            for (int iter = 0; iter < 6; iter++) {
                                auto to = planned.back();
                                if (to.m < 12)
                                    break;
                                Grid best{};
                                double gain = 0;
                                int b0 = to.b - 2;
                                if (!grids.empty() && b0 < grids.back().b)
                                    break;
                                int n = 2;
                                for (int i = last + 1; i < to.i; ++i) {
                                    if (cost[i] < 0)
                                        continue;
                                    // Ordinary inverse steps only need a direction to select the square root.
                                    double R = IndexMap::gridPeaks[i];
                                    while (n < to.m && minbits(R, n) > b0)
                                        n += 2;
                                    if (n >= to.m)
                                        break;
                                    if (n * 2 < to.m)
                                        continue;
                                    auto num = [&](int m, double p) {
                                        auto v = order(m, p);
                                        return v[0] + v[1] + v[2] + 3;
                                    };
                                    double net = (cost[i] - cost[last]) * (num(to.m, to.peak) - num(n, R)) -
                                                 0.07 * n * n - 0.03 * n * to.m;
                                    if (net > gain) {
                                        gain = net;
                                        best = {i, n, b0, R, false};
                                    }
                                }
                                if (!best.i)
                                    break;
                                planned.push_back(best);
                            }
                        }
                        grids.insert(grids.end(), planned.rbegin(), planned.rend());
                        last = q.index;
                    }

                grids.push_back({core.ref.p, 0, 0, 0, false});
                vector<Mesh> meshes(grids.size());
                if (refBase) {
                    vector<C> prefix;
                    {
                        C a = realC(1);
                        auto low = [](auto x) {
                            return F(scaled(x.get_mantissa(), x.get_exp2()), 128);
                        };
                        for (auto &u: refBase->checkpoints) {
                            if (u.refIteration > itt::ref(plan.points.back().index))
                                break;
                            a = a * C{low(u.fzgAn.re), low(u.fzgAn.im)};
                            prefix.push_back(a);
                        }
                    }
                    for (size_t pass = 0; pass + 1 < grids.size(); pass++) {
                        size_t idx = grids.size() - 2 - pass;
                        auto g = grids[idx];
                        if (!g.save)
                            continue;
                        size_t last = idx;
                        while (last > 0 && !grids[last - 1].save)
                            --last;
                        if (g.m < 10) {
                            last = idx + 1;
                            continue;
                        }
                        auto width = [&](int pos) {
                            auto it = find_if(grids.begin(), grids.end(), [&](const auto &t) { return t.i > pos; });
                            double orig = it->m ? it->b * LB - log10(it->m * .5) : core.ref.zoom - 6;
                            const auto &pts = meshes[it - grids.begin()].x;
                            if (pts.empty())
                                return orig;
                            double actual = core.ref.zoom - 6;
                            for (auto &x: pts)
                                actual = min(actual, -lognorm(x));
                            return actual;
                        };
                        int goal = g.i;
                        vector<int> where{0};
                        vector<double> sizes{width(goal) - .8}, weights{0};
                        for (auto edge: plan.edges)
                            if (plan.points[edge.idx].index == goal) {
                                int pos = edge.i;
                                where.push_back(pos);
                                sizes.push_back(width(pos) - map.amps[pos] - levels[pos] - 1);
                                weights.push_back(map.amps[pos] + levels[pos] + LB);
                            }
                        int n = int(where.size());
                        if (n < 2 || n > 40) {
                            last = idx + 1;
                            continue;
                        }
                        vector<C> centers(n), factor(n);
                        auto job = [&](int j) {
                            if (!j)
                                return;
                            int i = where[j];
                            const auto &v = refBase->checkpoints;
                            auto it = upper_bound(v.begin(), v.end(), i,
                                                  [](int k, const auto &t) { return itt::ref(k) < t.refIteration; });
                            --it;
                            int lo = int(it->refIteration);
                            int extra = -1;
                            if (core.ref.extraEnds && i > lo) {
                                auto &list = *core.ref.extraEnds;
                                int k = int(upper_bound(list.begin(), list.end(), i) - list.begin()) - 1;
                                if (k >= 0 && list[k] > lo) {
                                    extra = k;
                                    lo = list[k];
                                }
                            }
                            double base = map.amps[i];
                            for (int k = max(lo, 1); k < i; k++)
                                base = min(base, map.amps[k]);
                            int digitsHere = clamp(int(ceil((max(-levels[i] + 16., sizes[j] + levels[i] + 12.) +
                                                             map.amps[i] - base + 20) /
                                                            LB)),
                                                   192, int(workBits));
                            auto narrow = [&](const C &x) { return C{F(x.x, digitsHere), F(x.y, digitsHere)}; };
                            C z = extra >= 0 ? narrow((*core.ref.extraAnchors)[extra]) : narrow(fromFixed(it->z)),
                              c = narrow(core.ref.c);
                            if (extra < 0 && size_t(it - v.begin()) < prefix.size()) {
                                C a = prefix[it - v.begin()];
                                for (int k = lo; k < i; k++) {
                                    z = square(z) + c;
                                    a = a * two(C{F(z.x, 128), F(z.y, 128)});
                                }
                                factor[j] = a;
                            } else
                                for (int k = lo; k < i; k++)
                                    z = square(z) + c;
                            centers[j] = reduced(square(z));
                        };
                        team.run(max(core.lanes, n), [&](int lo, int hi, Buffer &) {
                            for (int j = lo; j < min(n, hi); j++)
                                job(j);
                        });
                        int references = n;
                        {
                            auto it = find_if(grids.begin(), grids.end(), [&](const auto &t) { return t.i > goal; });
                            auto &after = meshes[it - grids.begin()];
                            if (!after.cover.empty()) {
                                double cap = sizes[0] + 48.;
                                sizes[0] = min(cap, after.cover[0].second);
                                for (size_t k = 1; k < after.cover.size(); k++) {
                                    auto &a = after.cover[k];
                                    if (min(a.second, -lognorm(a.first)) >= sizes[0])
                                        continue;
                                    centers.push_back(after.cover[k].first);
                                    sizes.push_back(min(a.second, cap));
                                    weights.push_back(0);
                                    n++;
                                }
                            }
                        }
                        {
                            for (int j = 1; j < references; j++) {
                                int pos = where[j];
                                auto it = find_if(grids.begin(), grids.end(), [&](auto &t) { return t.i > pos; });
                                auto &later = meshes[it - grids.begin()];
                                if (later.x.size() < 2 || !later.cover.size() || n + later.cover.size() > 180)
                                    continue;
                                double A = lognorm(factor[j]);
                                if (!finiteScalar(A) || abs(A - weights[j]) > .01)
                                    continue;
                                double W = width(pos);
                                double protect = max({IndexMap::peaks[pos], map.amps[pos] - levels[pos], 0.});
                                double rise = min({8., W - protect - 4., core.ref.zoom - W - 6.});
                                if (rise < 3)
                                    continue;
                                double cut = W + rise;
                                vector<pair<C, double>> groups;
                                bool allow = true;
                                for (auto &t: later.cover) {
                                    if (t.second < W + 2.5) {
                                        allow = false;
                                        break;
                                    }
                                    if (t.first.x == 0 && t.first.y == 0)
                                        continue;
                                    if (-lognorm(t.first) >= cut)
                                        continue;
                                    double rad = min(cut, t.second);
                                    if (-lognorm(t.first) > rad - 2.) {
                                        allow = false;
                                        break;
                                    }
                                    groups.emplace_back(centers[j] + factor[j] * t.first, rad - A - 1.3);
                                }
                                if (!allow || groups.empty())
                                    continue;
                                sizes[j] = min(cut, later.cover.front().second) - A - 1.3;
                                for (auto &t: groups) {
                                    centers.push_back(t.first);
                                    sizes.push_back(t.second);
                                    double value = weights[j];
                                    weights.push_back(value);
                                    n++;
                                }
                            }
                        }
                        auto potential = weights;
                        vector<vector<double>> gains(n, vector<double>(n));
                        for (int j = 0; j < n; j++)
                            for (int t = 0; t < n; t++) {
                                double e = -lognorm(centers[j] - centers[t]);
                                gains[j][t] = min({e - .12, sizes[j] - .35, sizes[t] - .35}) - g.peak;
                                if (j == t)
                                    gains[j][t] = sizes[j] - 2.0 - g.peak;
                            }

                        Mesh active;
                        vector<int> used(n);
                        auto &pts = active.x;
                        vector<int> owner;
                        for (int row = 2; row >= 0; row--) {
                            double limit = digits - map.amps[goal] + 6 - row * (bits * LB - g.peak);
                            while (int(pts.size()) <= g.m) {
                                int j = int(min_element(potential.begin(), potential.end()) - potential.begin());
                                if (!pts.empty() && potential[j] >= limit)
                                    break;
                                if (sizes[j] > 1e5) {
                                    pts.push_back(centers[j]);
                                    ++used[j];
                                    owner.push_back(j);
                                    for (int t = 0; t < n; t++)
                                        potential[t] += gains[t][j];
                                    continue;
                                }
                                owner.push_back(j);
                                int step = int(ceil((sizes[j] - .8) / LB));
                                int mark = int(ceil((sizes[j] + 9) / LB));
                                int keep = clamp(mark - int(floor(g.peak / LB)) + 192, 192, int(workBits));
                                auto quantize = [&](const F &x) {
                                    F v = x << mark;
                                    mpf_trunc(v.get_mpf_t(), v.get_mpf_t());
                                    v >>= mark;
                                    return F(v, keep);
                                };
                                C v = centers[j] + C{F(node(used[j]++), workBits) >> step, 0};
                                pts.push_back({quantize(v.x), quantize(v.y)});
                                for (int t = 0; t < n; t++)
                                    potential[t] += gains[t][j];
                            }
                            active.deg[row] = int(pts.size()) - 1;
                        }
                        if (int(pts.size()) >= g.m) {
                            last = idx + 1;
                            continue;
                        }
                        {
                            for (int t = 0; t < n; t++)
                                if (used[t]) {
                                    C a = pts[find(owner.begin(), owner.end(), t) - owner.begin()];
                                    double radius = 1e6;
                                    for (int u = 0; u < int(owner.size()); u++)
                                        if (owner[u] == t && (pts[u].x != a.x || pts[u].y != a.y))
                                            radius = min(radius, -lognorm(pts[u] - a) - .2);
                                    if (used[t] == 1)
                                        radius = sizes[t];
                                    active.cover.emplace_back(a, radius);
                                }
                        }

                        meshes[idx] = std::move(active);
                        for (size_t k = last; k < idx; k++)
                            grids[k].i = -1;
                        last = idx + 1;
                    }
                    size_t put = 0;
                    for (size_t i = 0; i < grids.size(); i++)
                        if (grids[i].i >= 0) {
                            if (i != put) {
                                grids[put] = grids[i];
                                meshes[put] = std::move(meshes[i]);
                            }
                            ++put;
                        }
                    grids.resize(put);
                    meshes.resize(put);
                }
                m = grids.front().m;
                int b = grids.front().b;
                Sizes degrees = order(m, grids.front().peak);
                if (!meshes.front().x.empty())
                    degrees = meshes.front().deg;
                array<C, 3> c;
                Triplet v;
                for (int k = 0; k < 3; k++) {
                    c[k] = reduced(center + C{F(node(k)) >> bits, 0});
                    for (int j = 0; j <= degrees[k]; j++)
                        v[k].push_back(c[k] + (meshes.front().x.empty() ? C{F(node(j)) >> b, 0} : meshes.front().x[j]));
                }
                Buffer work;
                int pending = 0;
                bool grouped = false;
                vector<mp_bitcnt_t> precision;

                auto flush = [&]() {
                    if (!pending)
                        return;
                    checkStop(core.ref.stop);
                    if (grouped && pending >= 6 && m >= core.lanes && grids[phase].peak < bits * LB - 16) {
                        int n = int(v[0].size()), n1 = int(v[1].size()), n2 = int(v[2].size());
                        double gap = bits * LB - grids[phase].peak;
                        auto need = [&](int order) {
                            return mp_bitcnt_t(clamp(ceil((digits - order * gap + 52) / LB), 192., double(workBits)));
                        };
                        auto b1 = need(1), b2 = need(2);
                        int width = core.lanes;
                        vector<vector<int>> queue(width);
                        vector<double> time(width);
                        for (int j = 0; j < n; j++) {
                            int th = int(min_element(time.begin(), time.end()) - time.begin());
                            queue[th].push_back(j);
                            time[th] += 1. + (j < n1 ? 1.5 * pow(double(b1) / workBits, 1.52) : 0) +
                                        (j < n2 ? 3.5 * pow(double(b2) / workBits, 1.52) + .09 : 0);
                        }
                        team.run(width, [&](int lo, int hi, Buffer &w) {
                            F dr(0, b1), di(0, b1), xr(0, b1), xi(0, b1), cross(0, b1), real(0, b1), imag(0, b1),
                                    dc(1, b1);
                            dc >>= bits;
                            F ex(0, b2), ey(0, b2), u(0, b2), v1(0, b2), g(0, b2), p(0, b2), q(0, b2), s(0, b2),
                                    t(0, b2);
                            for (int th = lo; th < hi; th++)
                                for (int j: queue[th]) {
                                    auto &z = v[0][j];
                                    if (j >= n1) {
                                        for (int k = 0; k < pending; k++)
                                            Variable::update(z, c[0], w, precision[k]);
                                        continue;
                                    }
                                    C &plus = v[1][j];
                                    dr = plus.x - z.x;
                                    di = plus.y - z.y;
                                    if (j < n2) {
                                        auto &neg = v[2][j];
                                        F hiX = plus.x - z.x, hiY = plus.y - z.y;
                                        F loX = neg.x - z.x, loY = neg.y - z.y;
                                        ex = hiX + loX;
                                        ey = hiY + loY;
                                    }
                                    for (int k = 0; k < pending; k++) {
                                        if (j < n2) {
                                            u = z.x;
                                            v1 = z.y;
                                            u = 2 * u - 2 * dr + ex;
                                            v1 = 2 * v1 - 2 * di + ey;
                                            p = u * ex;
                                            q = v1 * ey;
                                            g = (u + v1) * (ex + ey) - p - q;
                                            s = dr + di;
                                            t = dr - di;
                                            ex = p - q + 2 * s * t;
                                            s = dr;
                                            t = di;
                                            ey = g + 4 * s * t;
                                        }
                                        xr = z.x;
                                        xi = z.y;
                                        xr = 2 * xr + dr;
                                        xi = 2 * xi + di;
                                        cross = xr + xi;
                                        imag = dr + di;

                                        real = xr * dr;
                                        xi *= di;
                                        di = cross * imag - real - xi;
                                        dr = real - xi + dc;

                                        Variable::update(z, c[0], w, precision[k]);
                                    }
                                    plus.x = z.x + dr;
                                    plus.y = z.y + di;
                                    if (j < n2) {
                                        auto &neg = v[2][j];
                                        neg.x = z.x - dr + ex;
                                        neg.y = z.y - di + ey;
                                    }
                                }
                        });
                    } else if (m >= 4 * core.lanes && pending >= 8 && grids[phase].peak < bits * LB) {
                        const int n1 = int(v[1].size()) - 1;
                        const int n2 = int(v[2].size());
                        const int n = m + n2 + 1 + int(grouped);
                        const int cost = int(ceil((digits - bits * LB + grids[phase].peak + 48) / LB));
                        const auto reducedBits = mp_bitcnt_t(clamp(cost, 192, int(workBits)));
                        team.run(n, [&](int lo, int hi, Buffer &w) {
                            F dr(0, reducedBits), di(0, reducedBits), xr(0, reducedBits), xi(0, reducedBits),
                                    cross(0, reducedBits), real(0, reducedBits), imag(0, reducedBits),
                                    dc(1, reducedBits);
                            dc >>= bits;
                            for (int j = lo; j < hi; j++) {
                                int before = j * n1 / n;
                                if ((j + 1) * n1 / n > before) {
                                    int col = before + 1;
                                    C &z = v[0][col], &p = v[1][col];
                                    dr = p.x - z.x;
                                    di = p.y - z.y;
                                    for (int q = 0; q < pending; q++) {
                                        xr = z.x;
                                        xi = z.y;
                                        xr = 2 * xr + dr;
                                        xi = 2 * xi + di;
                                        cross = xr + xi;
                                        imag = dr + di;
                                        real = xr * dr;
                                        xi *= di;
                                        di = cross * imag - real - xi;
                                        dr = real - xi + dc;
                                        Variable::update(z, c[0], w, precision[q]);
                                    }
                                    p.x = z.x + dr;
                                    p.y = z.y + di;
                                } else {
                                    int col = j - before + n1 + 1;
                                    int k = col <= m ? 0 : col == m + 1 ? 1 : 2;
                                    C &z = col == m + n2 + 2 ? v[0][0] : v[k][k == 0 ? col : k == 1 ? 0 : col - m - 2];
                                    if (col == m + n2 + 2)
                                        k = 0;
                                    for (int q = 0; q < pending; q++)
                                        Variable::update(z, c[k], w, precision[q]);
                                }
                            }
                        });
                    } else
                        batch(v, grouped ? 0 : 1, [&](int k, int, C &x, Buffer &w) {
                            for (int j = 0; j < pending; j++)
                                Variable::update(x, c[k], w, precision[j]);
                        });
                    pending = 0;
                    precision.clear();
                };
                auto materialize = [&](int idx) {
                    if (blocks[idx].ready)
                        return;

                    expand(snapshots[idx]);
                    blocks[idx].ready = true;
                };
                int i = 1;
                double A = 0, R = 0;
                const auto &ref = core.ref;
                int p = ref.p;
                while (i < p) {
                    if (!(tape.steps.size() % 128))
                        checkStop(ref.stop);
                    if (pending && grouped &&
                        (grids[phase].i == i || m == 0 || IndexMap::peaks[i] + 12 >= bits * LB || levels[i] < -10)) {
                        flush();
                    }
                    double l = (pending && grouped) || (!m) ? levels[i] : lognorm(v[0][0]);
                    if (!finiteScalar(l) || l > 1 || l < -digits)
                        throw runtime_error("escape");
                    if (grids[phase].i < i)
                        throw runtime_error("missed-grid");
                    bool anchor = grids[phase].i == i;
                    bool record = anchor && grids[phase].save;
                    if (anchor) {
                        flush();
                        if (!meshes[phase].x.empty()) {
                            regularize(meshes[phase], v, m, b);
                            degrees = {m, m, m};
                        }

                        phase++;
                    }
                    int pendingOrder = grids[phase].m;
                    if (record) {
                        flush();
                        bool transformed = !meshes[phase - 1].x.empty();
                        A = transformed ? lognorm(v[0][1]) + b * LB : lognorm(v[0][1] - v[0][2]) + (b - 1) * LB;
                        blocks.push_back({i, b, R, A, {}});
                        snapshots.push_back(v);
                        blocks.back().ready = transformed;
                    }
                    double A1 = A + l + LB;
                    int use = -1, d = 0;
                    if (l < -2) {
                        // Keep the first return and each terminal direction visible to the Julia branch check.
                        int end = grids[phase].i;
                        if (ref.firstReturn)
                            end = min(end, i < ref.firstReturn ? ref.firstReturn : max(i + 1, ref.tailStart));
                        for (int k = int(blocks.size()) - 1; k >= 0; k--) {
                            auto &u = blocks[k];
                            if (u.length > end - i || -2 * l < u.bits * LB - 0.7)
                                continue;
                            double gap = -2 * l - u.peak;
                            if (gap < 3)
                                continue;
                            d = max(1, int(ceil((digits + 2 * l - A1) / gap)));
                            if (d >= int(snapshots[k][0].size()) || u.length < d)
                                continue;
                            use = k;
                            break;
                        }
                    }
                    R = max(R, A - l);
                    if (use >= 0)
                        R = max(R, A1 + blocks[use].peak);
                    if (m && pendingOrder == 0) {
                        flush();
                        for (auto &row: v)
                            row.resize(1);
                        m = 0;
                        degrees = {0, 0, 0};
                    }
                    if (m && anchor) {
                        flush();

                        m = pendingOrder;
                        int bn = grids[phase].b;
                        if (bn < b)
                            throw runtime_error("reversed");
                        Triplet tmp;
                        if (record)
                            materialize(int(blocks.size()) - 1);
                        else {
                            tmp = v;
                            expand(tmp);
                        }
                        const auto &g = record ? snapshots.back() : tmp;
                        degrees = meshes[phase].x.empty() ? order(m, grids[phase].peak) : meshes[phase].deg;
                        for (int k = 0; k < 3; k++)
                            v[k].resize(degrees[k] + 1);
                        int terms = int(g[0].size()) - 1;
                        double evalMag = log10(max(1., m * .5)) - (bn - b) * LB;
                        if (evalMag < 0) {
                            while (terms > 2) {
                                double hi = -1e10;
                                for (auto &row: g)
                                    hi = max(hi, lg(row[terms]));
                                if (hi + terms * evalMag > -digits - 30)
                                    break;
                                --terms;
                            }
                        }
                        batch(v, 0, [&](int k, int j, C &x, Buffer &w) {
                            if (!j)
                                return;
                            auto &row = g[k];
                            if (!meshes[phase].x.empty()) {
                                C arg = enlarge(meshes[phase].x[j], b);
                                x = horner(row, arg, int(row.size()) - 1);
                                return;
                            }
                            int u = node(j);
                            x = row[terms];
                            for (int q = terms - 1; q >= 0; q--) {
                                shrink(x, bn - b);
                                w.a = x.x * u;
                                w.b = x.y * u;
                                x.x = w.a + row[q].x;
                                x.y = w.b + row[q].y;
                            }
                        });
                        b = bn;
                    }
                    mp_bitcnt_t prec = mp_bitcnt_t(ceil(max(64., digits - min(A, A1) + 24.) / LB));
                    double budget = digits + 2 * l - A1, gap = use < 0 ? double(prec) : -2 * l - blocks[use].peak;
                    tape.steps.push_back({record ? int(blocks.size()) - 1 : -1, use, d, budget, gap});

                    if (!m) {
                        if (use >= 0) {
                            materialize(use);
                            i += blocks[use].length;
                            A = A1 + blocks[use].amp;
                        } else {
                            i++;
                            A = A1;
                        }
                        continue;
                    }
                    int count = degrees[0] + degrees[1] + degrees[2] + 3;

                    if (use >= 0) {
                        flush();
                        materialize(use);

                        auto &rows = snapshots[use];
                        int bitsHere = blocks[use].bits;
                        bool shifted = false;
                        if (d >= 24 && count >= 24) {
                            C anchor = enlarge(square(v[0][0]), bitsHere);
                            double shiftBits = ceil(lognorm(anchor) / LB);
                            if (!finiteScalar(shiftBits) || shiftBits < 256. - numeric_limits<int>::max() ||
                                shiftBits > numeric_limits<int>::max())
                                throw runtime_error("invalid pivot");
                            int e = int(shiftBits);
                            int roundBits = 256 - e;
                            auto narrow = [&](F value) {
                                if (roundBits < 0)
                                    return F(value, 320);
                                value <<= roundBits;
                                mpf_trunc(value.get_mpf_t(), value.get_mpf_t());
                                value >>= roundBits;
                                return F(value, 320);
                            };
                            C origin{narrow(anchor.x), narrow(anchor.y)};
                            double radius = -1e6;
                            for (auto &row: v)
                                for (auto &x: row)
                                    radius = max(radius, lognorm(enlarge(square(x), bitsHere) - origin));
                            double save = lognorm(anchor) - radius - 1.5;
                            int top = d;
                            while (top > 1 && !mpf_sgn(rows[0][top].x.get_mpf_t()) &&
                                   !mpf_sgn(rows[0][top].y.get_mpf_t()))
                                --top;
                            int n = int(ceil((budget + gap + 20) / (gap + max(save, 0.))));
                            if (save > 5 && n < top && roundBits >= 0) {
                                Triplet temp;
                                for (auto &row: temp)
                                    row.resize(n + 1);
                                atomic<int> cursor{0};
                                team.run(3 * (n + 1), [&](int, int, Buffer &w) {
                                    int index;
                                    while ((index = cursor.fetch_add(1, memory_order_relaxed)) < 3 * (n + 1)) {
                                        int k = index / 3, j = index % 3;
                                        auto &coef = rows[j];
                                        auto &val = temp[j][k];
                                        auto cap = w.a.get_prec();
                                        auto wanted = mp_bitcnt_t(clamp(
                                                ceil((budget + gap - k * (gap + save) + 64) / LB), 256., double(cap)));
                                        w.a.set_prec_raw(wanted);
                                        w.b.set_prec_raw(wanted);
                                        w.e.set_prec_raw(wanted);
                                        w.f.set_prec_raw(wanted);
                                        w.h.set_prec_raw(wanted);
                                        F sum = origin.x + origin.y;
                                        w.a = coef[top].x;
                                        w.b = coef[top].y;
                                        for (int s = top; s > k; s--) {
                                            w.e = w.a * origin.x;
                                            w.f = w.b * origin.y;
                                            w.h = w.a + w.b;
                                            w.h *= sum;
                                            w.h -= w.e;
                                            w.h -= w.f;
                                            w.e -= w.f;
                                            if (k) {
                                                w.e *= s;
                                                w.h *= s;
                                                w.e /= (s - k);
                                                w.h /= (s - k);
                                            }
                                            w.a = w.e + coef[s - 1].x;
                                            w.b = w.h + coef[s - 1].y;
                                        }
                                        val.x = w.a;
                                        val.y = w.b;
                                        w.a.set_prec_raw(cap);
                                        w.b.set_prec_raw(cap);
                                        w.e.set_prec_raw(cap);
                                        w.f.set_prec_raw(cap);
                                        w.h.set_prec_raw(cap);
                                    }
                                });
                                batch(v, 0, [&](int k, int, C &x, Buffer &w) {
                                    applyJet(w, x, temp[k], n, bitsHere, budget - save, gap + save, &origin);
                                });

                                shifted = true;
                            }
                        }
                        if (!shifted)
                            batch(v, 0, [&](int k, int, C &x, Buffer &w) {
                                applyJet(w, x, rows[k], d, bitsHere, budget, gap);
                            });

                        i += blocks[use].length;
                        A = A1 + blocks[use].amp;

                        stats.products += count * (d + 1);
                    } else {
                        if (!pending)
                            grouped = m && IndexMap::peaks[i] + 12 < bits * LB;
                        if (!grouped)
                            Variable::update(v[0][0], c[0], work, prec);
                        precision.push_back(prec);
                        pending++;
                        i++;
                        if (pending >= 512)
                            flush();
                        stats.raw++;
                        stats.products += count;
                        A = A1;
                    }
                }
                flush();

                for (int j = 0; j < int(blocks.size()); j++) {
                    auto &u = blocks[j];
                    for (int k = 1; k < 3; k++)
                        out[k].tape.saved.push_back(
                                {u.length, u.bits, u.peak, u.amp, std::move(snapshots[j][k]), u.ready});
                    u.g = std::move(snapshots[j][0]);
                }
                for (int k = 0; k < 3; k++)
                    out[k].residual = v[k][0];
            }
        };

        void shiftPivot(const Cloud &engine, int bits, const C &center, Family &f, vector<Probe> &samples) {

            const auto &ref = engine.ref;
            const double B = min(ref.zoom, bits * LB) - 17;
            const int maxOrder = min(2, (engine.lanes - 1) / 2) * 2;
            auto &tables = samples.front().tape.saved;
            int at = max(1, f.pivot), cut = 0, degree = 0, i = 0, next = at;
            for (auto t: f.steps) {
                at += t.use < 0 ? 1 : tables[t.use].length;
                if (at >= ref.p || (ref.firstReturn && at > ref.firstReturn) || !finiteScalar(IndexMap::peaks[at]))
                    break;
                const double gap = B - IndexMap::peaks[at];
                if (gap < 24 || maxOrder * gap < ref.goal + engine.pad + 32 - B)
                    break;
                int m = max(4, int(ceil((ref.goal + engine.pad + 32 - B) / gap)));
                degree = max(degree, m + (m & 1));
                next = at;
                cut = ++i;
            }
            if (cut < 40 || !f.pivot || engine.lanes < 5) {

                cut = 0;
                degree = 2;
            }
            vector<int> carry;
            for (int j = 0; j < cut; j++) {
                int t = f.steps[j].save;
                if (t >= 0 && f.family[t].wanted)
                    carry.push_back(t);
            }
            int n = degree + 1;
            vector<Poly> vals(carry.size() + 1, Poly(n));
            C product;
            ChainWorkers workers(min(n, engine.lanes));
            workers.run(max(6, n), [&](int lo, int hi, Buffer &) {
                for (int j = lo; j < min(n, hi); j++) {
                    vector<Poly> scratch(f.family.size());
                    for (size_t k = 0; k < scratch.size(); k++)
                        scratch[k].resize(f.family[k].active.size());
                    C step = reduced(realC(node(j)));
                    C h = step;
                    shrink(h, bits);
                    if (j < 3) {
                        samples[j].residual = f.eval(center + h, step, j || !cut ? nullptr : &product, -1, 0, &scratch,
                                                     cut, &vals[0][j]);
                    } else
                        vals[0][j] = f.eval(center + h, step, j ? nullptr : &product, cut, 0, &scratch);
                    for (size_t k = 0; k < carry.size(); k++)
                        vals[k + 1][j] = scratch[carry[k]][0];
                }
            });

            if (!cut)
                return;
            f.start = differences(vals[0]);
            for (size_t k = 0; k < carry.size(); k++) {
                f.family[carry[k]].base = differences(vals[k + 1]);
                f.prior.push_back(carry[k]);
            }
            f.steps.erase(f.steps.begin(), f.steps.begin() + cut);
            for (auto &b: f.family)
                b.wanted = 0;
            for (auto t: f.steps)
                if (t.use >= 0)
                    f.family[t.use].wanted = max(f.family[t.use].wanted, t.degree);

            f.pivotSlope = product;
            f.pivot = next;
        }

        double thirdLimit(const Cloud &engine, const vector<double> &logs, const IndexMap &map, int bits,
                          const vector<Probe> &samples, Family &f) {
            const auto &ref = engine.ref;
            double limit = .46 * bits * LB;

            int at = 1;
            auto add = [](double a, double b) {
                double gap = abs(a - b);
                return max(a, b) + (gap > 21 ? 0. : log1p(pow(10., -gap)) / log(10.));
            };
            double u = -1e12, v = -1e12, w = -1e12;
            double budget = 3. * bits * LB - ref.goal;
            for (const auto &chart: samples.front().tape.saved) {
                if (chart.peak < limit)
                    continue;
                if (chart.peak > ref.zoom - 64 || 2 * chart.peak > budget + 8)
                    break;
                for (; at < chart.length; at++) {
                    double a = map.amps[at], g = a - logs[at];
                    u = add(u, -a);
                    w = add(w, u + v + g);
                    v = add(v, 2 * u + g - LB);
                }

                if (budget - w < 16 + 2)
                    break;
                f.allow = budget - w - 16;
                limit = nextafter(chart.peak, 1e20);
            }
            return limit;
        }

        // Solve P(u)^2 = L(u) without extracting a square root at the critical split.
        C solveProfile(const MB2ReferenceBase *refBase, const Cloud &engine, const vector<double> &logs, int bits,
                        const C &center, Family &f, vector<Probe> *retained = nullptr) {
            const auto &r = engine.ref;
            vector<Probe> samples(3);
            double limit = .46 * bits * LB;
            {
                IndexMap map(r, logs, r.goal + engine.pad);

                auto layout = map.best(engine.slack, 7);

                Nested engine3(engine, bits, layout);
                engine3.eval(center, samples, logs, refBase, map);

                limit = thirdLimit(engine, logs, map, bits, samples, f);
            }
            if (retained)
                *retained = samples;
            f.build(samples, limit);

            shiftPivot(engine, bits, center, f, samples);
            {
                Model model;
                for (int k: {1, 2}) {
                    if (lognorm(samples[k].residual) < -r.goal)
                        return center + C{F(node(k)) >> bits, 0};
                    model.push(C{F(node(k)) >> bits, 0}, samples[k].residual);
                }
                C h{};
                double drop = 0;
                for (int j = 0; j < 20; j++) {
                    C y = j ? f.eval(center + h, enlarge(h, bits), nullptr, -1, drop) : samples[0].residual;
                    double mag = lognorm(y);
                    if (mag < -32 && mag > -lognorm(r.d) + 48 && lognorm(r.d) - drop + mag > 30) {
                        f.priorX = center + h;
                        f.priorY = y;
                        f.usable = true;
                    }
                    const double scale = lognorm(r.d);
                    const double reduction = refBase ? scale : min(scale, r.goal - scale);
                    drop = max(0., reduction + 4.25 * min(-1., mag) - 80.);
                    double off = lognorm(y) - lognorm(r.d);

                    if (off < -r.goal - 1)
                        return center + h;
                    model.push(h, y);
                    h = model.eval(C{});
                    if (lognorm(h) + bits * LB > 14)
                        break;
                    if (j >= 1 && 2 * off + r.zoom < -r.goal - 6)
                        return center + h;
                }
                throw runtime_error("inverse failed");
            }
        }

        C residualSolve(const MB2ReferenceBase &refBase, const Cloud &engine, const vector<double> &logs, int bits,
                        const C &center, Family &f) {
            return solveProfile(&refBase, engine, logs, bits, center, f);
        }

        // Inverse interpolation of the terminal residual for shorter precision budgets.
        C interpolate(const Cloud &engine, int bits, const C &center, Family &f, int threads, bool accelerate = false) {
            const auto &r = engine.ref;
            vector<Probe> samples(3);
            auto work = [&](int k) {
                auto &a = samples[k];
                C c = center + C{F(node(k)) >> bits, 0};
                a.residual = engine.eval(c, r.goal + engine.pad, a.stats, a.tape);
            };
            vector<future<void>> jobs;
            for (int k: {1, 2}) {
                if (threads >= 3)
                    jobs.push_back(launchWorker([&, k] { work(k); }));
                else
                    work(k);
            }
            work(0);
            for (auto &job: jobs)
                job.get();
            if (accelerate) {
                auto &t = samples[0].tape;
                int last = 0;
                for (auto &s: t.steps)
                    if (s.use >= 0)
                        last = max(last, t.saved[s.use].length);
            }
            f.build(samples, accelerate ? .42 * bits * LB : -1);
            Model model;
            for (int k: {1, 2}) {
                if (lognorm(samples[k].residual) < -r.goal)
                    return center + C{F(node(k)) >> bits, 0};
                model.push(C{F(node(k)) >> bits, 0}, samples[k].residual);
            }
            C h{};
            for (int j = 0; j < 18; j++) {
                C y = j ? f.eval(center + h, enlarge(h, bits)) : samples[0].residual;
                double off = lognorm(y) - lognorm(r.d);
                if (accelerate && lognorm(y) < -30 && lognorm(y) > -lognorm(r.d) + 42) {
                    f.priorX = center + h;
                    f.priorY = y;
                    f.usable = true;
                }
                if (off < -r.goal - 1)
                    return center + h;
                model.push(h, y);
                h = model.eval(C{});
                if (lognorm(h) > -r.zoom + 5)
                    break;
                if (j >= 1 && 2 * off + r.zoom < -r.goal - 6)
                    return center + h;
            }
            throw runtime_error("no convergence");
        }

        template<Number Num>
        vector<double> readLevels(const MB2Reference<Num> &reference, const Input &r) {
            auto view = reference.makeReferenceView();
            vector<double> levels(r.p);
            for (int i = 1; i < r.p; i++) {
                if (!(i % 1024))
                    checkStop(r.stop);
                if (!view.hasNext())
                    throw runtime_error("incomplete reference");
                view.next();
                auto z = static_cast<complex<dex>>(view.get());
                if (z.is_zero())
                    throw runtime_error("critical point");
                levels[i] = 0.5 * rff_math::log10(z.re * z.re + z.im * z.im);
            }
            return levels;
        }

        // Estimate the work before launching the three high-precision probes.
        template<Number Num>
        bool promising(const MB2Reference<Num> &reference, const Cloud &engine) {
            const auto &r = engine.ref;
            auto view = reference.makeReferenceView();
            const double digits = r.goal + engine.pad;
            const bool medium = r.goal >= r.zoom * 1.65;
            auto minbits = [&](double peak, int degree) {
                return int(ceil((peak + max(0., digits - peak) / degree + log10(degree * .5) + (medium ? -.15 : .2)) /
                                LB));
            };
            struct Mark {
                int index, degree, bits;
                double peak, amp;
            };
            vector<Mark> blocks;
            int m = engine.cap, b = minbits(0, m) + int(engine.slack / LB);
            int cursor = 0, next = 16;
            double A = 0, R = 0;
            long long work = 0;
            for (int i = 1; i < r.p;) {
                while (cursor < i) {
                    if (!(cursor % 1024))
                        checkStop(r.stop);
                    if (!view.hasNext())
                        return false;
                    view.next();
                    ++cursor;
                }
                auto z = static_cast<complex<dex>>(view.get());
                if (z.is_zero())
                    return false;
                double l = .5 * rff_math::log10(z.re * z.re + z.im * z.im);
                if (!finiteScalar(l) || l > 1 || l < -digits)
                    return false;
                if (m && (i >= next || binary_search(r.periods.begin(), r.periods.end(), i)))
                    blocks.push_back({i, m, b, R, A});
                if (i >= next)
                    next *= 2;
                double a1 = A + l + LB;
                R = max(R, A - l);
                A = a1;
                int jump = 1, degree = 0;
                if (l < -2) {
                    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
                        double gap = -2 * l - it->peak;
                        if (it->index > r.p - i || -2 * l < it->bits * LB - (medium ? 1.25 : .7) || gap < 3)
                            continue;
                        int d = max(1, int(ceil((digits + 2 * l - a1) / gap)));
                        if (d > it->degree || d > it->index)
                            continue;
                        jump = it->index;
                        degree = d;
                        R = max(R, a1 + it->peak);
                        A += it->amp;
                        break;
                    }
                }
                if (i > r.p / 2)
                    m = 0;
                if (m && b < minbits(R, m)) {
                    int order = clamp(int(ceil((digits - R) / max(1., engine.slope * R))) + 2, 2, engine.cap);
                    m = min(m, order + (order & 1));
                    b = minbits(R, m) + int(engine.slack / LB);
                }
                work += 3LL * (m + 1) * (degree + 1);
                i += jump;
                if (work > r.p)
                    return false;
                if (work <= i - 1)
                    return true;
            }
            return work <= r.p;
        }

        struct Candidate {
            C center;
            double zoom;
            int period = 0;
        };

        // Re-evaluate at the estimated center and compute both factors in the standard locator's zoom.
        Candidate verify(const Input &r, Family &f, C answer, const C &origin, int bits, double offset,
                         C *measured = nullptr) {
            C u = enlarge(answer - origin, bits);
            if (lognorm(u) > 14)
                throw runtime_error("extrapolation");
            C a;

            C y = f.eval(answer, u, &a);

            int shift = max(bits, int(ceil(lognorm(r.d) / LB))) + 80;
            C h{F(1) >> shift, 0};
            C d;
            if (f.usable && lognorm(f.priorY) - lognorm(y) > 25 && lognorm(answer - f.priorX) > -r.goal + 30) {
                d = (y - f.priorY) / (answer - f.priorX);

            } else {
                C nearby = f.eval(answer + h, u + enlarge(h, bits));
                d = enlarge(nearby - y, shift);
            }
            if (lognorm(d) < 1 || abs(lognorm(d) - lognorm(r.d)) > 2)
                throw runtime_error("unstable derivative");
            if (measured)
                *measured = d;
            double zoom = lg(a * small(d)) + offset;
            if (!(zoom > r.zoom && zoom <= r.goal + 8))
                throw runtime_error("invalid zoom");
            for (int j = 0; j < 3; j++) {
                if (lognorm(y) - lognorm(d) < -zoom - 2) {
                    r.recordFactors(a, d);
                    return {answer, zoom};
                }
                if (j == 2 || lognorm(y) > -5)
                    break;
                answer = answer - y / d;
                y = f.eval(answer, enlarge(answer - origin, bits));
            }
            throw runtime_error("residual");
        }

    } // namespace
} // namespace merutilm::rff2

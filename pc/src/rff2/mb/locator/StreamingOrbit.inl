//
// Modified by GPT-6 on 2026-12-19, 2026-12-24
//

namespace merutilm::rff2 {
    namespace {
        // Retain only reusable prefix polynomials when a period is too long for the indexed solver.
        struct PrefixMap {
            itt::ref length;
            int bits;
            double peak;
            Poly coefficients;
        };

        struct OrbitSample {
            C end, gain;
        };

        OrbitSample streamOrbit(const MB2ReferenceBase &ref, itt::ref period, const C &c, double digits, int order,
                                int lanes, stop_token stop) {
            auto scale = [&](double peak) {
                double n = ceil((peak + max(0., digits - peak) / order + log10(order * .5) + .85) / LB);
                if (!finiteScalar(n) || n >= numeric_limits<int>::max())
                    throw runtime_error("unrepresentable grid");
                return int(n);
            };
            ChainWorkers workers(min(lanes, order));
            vector<PrefixMap> maps;
            int bits = scale(0.), pending = 0;
            Poly points(order + 1);
            for (int j = 0; j <= order; ++j)
                points[j] = c + C{F(node(j)) >> bits, 0};
            auto flush = [&] {
                if (!pending)
                    return;
                workers.run(order, [&](int lo, int hi, Buffer &buffer) {
                    for (int j = lo + 1; j <= hi; ++j) {
                        checkStop(stop);
                        for (int k = 0; k < pending; ++k)
                            buffer.raw(points[j], c);
                    }
                });
                pending = 0;
            };
            Buffer buffer;
            double peak = 0, growth = 0;
            std::complex<double> mantissa(1., 0.);
            int64_t exponent = 0;
            auto accumulateGain = [&](const C &v, int shift) {
                mp_exp_t er = 0, ei = 0;
                double x = mpf_get_d_2exp(&er, v.x.get_mpf_t()), y = mpf_get_d_2exp(&ei, v.y.get_mpf_t());
                if (x == 0 && y == 0)
                    throw runtime_error("critical point");
                const auto e = x == 0 ? ei : y == 0 ? er : max(er, ei);
                auto align = [e](double m, mp_exp_t a) {
                    return m == 0 || a < e - 1074 ? 0. : ldexp(m, int(a - e));
                };
                mantissa *= std::complex<double>(align(x, er), align(y, ei));
                exponent += int64_t(e) + shift;
                if (norm(mantissa) < 1e-100 || norm(mantissa) > 1e100) {
                    int s = 0;
                    frexp(abs(mantissa), &s);
                    mantissa *= ldexp(1., -s);
                    exponent += s;
                }
            };
            auto level = ref.period.begin();
            for (itt::ref i = 1; i < period;) {
                checkStop(stop);
                while (level != ref.period.end() && *level < i)
                    ++level;
                double l = lognorm(points.front());
                if (!finiteScalar(l) || l > 1 || l < -digits)
                    throw runtime_error("unusable prefix");
                if (level != ref.period.end() && *level == i) {
                    if (order && i <= period / 2 && -2 * l >= bits * LB - .4) {
                        flush();
                        maps.push_back({i, bits, peak, differences(points)});
                    }
                    ++level;
                }
                auto map = maps.rbegin();
                if (l < -3) {
                    while (map != maps.rend() && (map->length > period - i || -2 * l < map->bits * LB - .4))
                        ++map;
                } else {
                    map = maps.rend();
                }
                const double next = growth + l + LB;
                peak = max(peak, growth - l);
                if (map != maps.rend())
                    peak = max(peak, next + map->peak);
                if (order && (peak > ref.logZoom + 2 || level == ref.period.end() || *level > period / 2)) {
                    order = pending = 0;
                    points.resize(1);
                }
                if (order && bits + 1 < scale(peak)) {
                    flush();
                    int finer = scale(peak);
                    auto poly = differences(points);
                    for (int j = 1; j <= order; ++j)
                        points[j] = horner(poly, C{F(node(j)) >> (finer - bits), 0}, order);
                    bits = finer;
                }
                accumulateGain(points.front(), 1);
                if (map == maps.rend()) {
                    buffer.raw(points[0], c);
                    if (order && ++pending >= 2048)
                        flush();
                    growth = next;
                    ++i;
                } else {
                    flush();
                    const auto &g = map->coefficients;
                    int degree = int(g.size()) - 1;
                    C x = enlarge(square(points[0]), map->bits), derivative{};
                    for (int j = degree; j > 0; --j)
                        derivative = derivative * x + g[j] * realC(j);
                    accumulateGain(derivative, map->bits);
                    for (auto &point: points) {
                        checkStop(stop);
                        point = horner(g, enlarge(square(point), map->bits), degree);
                    }
                    growth = exponent * LB + log10(abs(mantissa));
                    i += map->length;
                }
            }
            return {points[0], {scaled(mantissa.real(), exponent), scaled(mantissa.imag(), exponent)}};
        }

        optional<MB2LocateResult> streamCenter(const MB2ReferenceBase &ref, itt::ref period, const fixed_point_complex &end,
                                               complex<dex> slope, const SearchWindow &window, int lanes, stop_token stop) {
            try {
                checkStop(stop);
                workBits = 192;
                C estimate{scaled(slope.re.mantissa, slope.re.exp2), scaled(slope.im.mantissa, slope.im.exp2)};
                const double goal = 2 * lognorm(estimate) + 3;
                if (!(goal >= ref.logZoom && goal <= 2 * ref.logZoom + 80))
                    return nullopt;
                workBits = mp_bitcnt_t(ceil((goal + 80) / LB));
                C base = fromFixed(ref.center), h = C{} - fromFixed(end) / reduced(estimate);
                if (lognorm(h) < -goal || !containsShift(window, h, ref.logZoom))
                    return nullopt;
                const int order = 2 * int(ceil(sqrt((goal + 24) / 3.)));
                C x = base + h;
                auto first = streamOrbit(ref, period, x, goal + 24, order, lanes, stop);
                auto origin = streamOrbit(ref, period, base, goal + 24, order, lanes, stop);
                C d = (first.end - origin.end) / h;
                if (lognorm(d - estimate) > lognorm(d) - 2)
                    return nullopt;
                double previous = numeric_limits<double>::max();
                for (;;) {
                    checkStop(stop);
                    C next = x - first.end / d;
                    if (!containsShift(window, next - base, ref.logZoom))
                        return nullopt;
                    auto test = streamOrbit(ref, period, next, goal + 32, order + 2, lanes, stop);
                    double zoom = lg(test.gain * d) + 2;
                    double error = lognorm(test.end) - lognorm(d) + zoom;
                    if (!finiteScalar(error) || !finiteScalar(zoom) || zoom < ref.logZoom || zoom > goal + 8)
                        return nullopt;
                    if (error < -8 && abs(zoom - (lg(first.gain * d) + 2)) < 1e-8) {
                        return makeLocateResult(next, zoom, period);
                    }
                    if (error >= previous)
                        return nullopt;
                    previous = error;
                    d = (test.end - first.end) / (next - x);
                    first = std::move(test);
                    x = std::move(next);
                }
            } catch (const std::exception &) {
                return nullopt;
            }
        }
    }
}

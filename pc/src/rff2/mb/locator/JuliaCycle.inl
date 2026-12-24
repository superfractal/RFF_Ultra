//
// Modified by GPT-6 on 2026-12-23, 2026-12-24
//

// RFF_Ultra JGMN, GPL v3. Poincare linearization background: Mihaljevic-Brandt & Peter, arXiv:1010.0299.
namespace merutilm::rff2 {
    namespace {
        enum class JuliaAnchor { General, RealTip };

        struct JuliaCycle {
            int prefix = 0, period = 0;
        };

        JuliaCycle findJuliaCycle(const C &c, int maxPeriod, int maxPrefix, double digits, stop_token stop) {
            vector<C> prefix;
            C z{};
            double gain = 0;
            vector<double> gains;
            for (int i = 1; i <= maxPrefix + maxPeriod; ++i) {
                checkStop(stop);
                if (abs(z.x) > 4 || abs(z.y) > 4)
                    break;
                z = square(z) + c;
                const double x = z.x.get_d(), y = z.y.get_d();
                for (int j = max(1, i - maxPeriod); j <= int(prefix.size()); ++j) {
                    const auto &v = prefix[j - 1];
                    if (gain - gains[j - 1] <= .05 || abs(x - v.x.get_d()) > 1.e-12 || abs(y - v.y.get_d()) > 1.e-12)
                        continue;
                    if (lognorm(z - v) <= -digits)
                        return {j, i - j};
                }
                if (i <= maxPrefix) {
                    prefix.push_back(z);
                    gains.push_back(gain);
                }
                gain += lognorm(z) + LB;
            }
            return {};
        }

        // Count real products, with an additional allowance for division, to reject expensive first passes.
        struct CycleWork {
            int64_t cost = 0;
            C multiply(const C &a, const C &b) {
                cost += 4;
                return a * b;
            }
            C sqr(const C &z) {
                cost += 2;
                return square(z);
            }
            C divide(const C &a, const C &b) {
                cost += 22;
                return a / b;
            }
            C step(const C &z, const C &c) {
                if (abs(z.x) > 4 || abs(z.y) > 4)
                    throw runtime_error("Cycle escaped");
                return sqr(z) + c;
            }
        };

        // Linearize the return map about the periodic point for the current Newton parameter.
        class JuliaCycleMap {
            const Input &input;
            const C &c;
            const JuliaCycle cycle;
            const int degree;
            CycleWork &work;
            C fixed, lambda;
            double gain = 0, logRadius = 0;
            vector<C> coefficients;

            vector<C> solveCycle() {
                const C one = reduced(realC(1));
                for (int i = 0; i < cycle.prefix; ++i)
                    fixed = work.step(fixed, c);
                vector<C> orbit(cycle.period);
                for (int pass = 0; pass < 9; ++pass) {
                    C z = fixed;
                    lambda = one;
                    double peak = -1.e9;
                    for (int i = 0; i < cycle.period; ++i) {
                        if (!(i % 64))
                            checkStop(input.stop);
                        orbit[i] = z;
                        const double level = lognorm(z);
                        if (level < -1.e9)
                            throw runtime_error("Critical cycle");
                        peak = max(peak, lognorm(lambda) - level);
                        lambda = work.multiply(two(z), lambda);
                        z = work.step(z, c);
                    }
                    gain = lognorm(lambda);
                    if (!(gain > .05))
                        throw runtime_error("Weak cycle multiplier");
                    // Bound amplification at every phase using R = (|lambda|-1)/(16*q*max_i |D_i/z_i|).
                    logRadius = gain + log10(1. - pow(10., -gain)) - log10(16. * cycle.period) - peak;
                    const C correction = work.divide(z - fixed, lambda - one);
                    const double error = lognorm(correction);
                    if (error < -input.goal - 28)
                        return orbit;
                    if (error > min(-16., logRadius - 10))
                        break;
                    fixed = fixed - correction;
                }
                throw runtime_error("Cycle point did not converge");
            }

            void linearize(const vector<C> &orbit) {
                const int q = cycle.period;
                vector<vector<C>> b(q + 1, vector<C>(degree + 1));
                b[0][1] = reduced(realC(1));
                for (int i = 0; i < q; ++i)
                    b[i + 1][1] = work.multiply(two(orbit[i]), b[i][1]);
                C power = lambda;
                // L(lambda*u) = lambda*L(u) + L(u)^2 in coordinates relative to the fixed point.
                // For period q, propagate the coefficient through all q phases before enforcing closure.
                for (int k = 2; k <= degree; ++k) {
                    power = work.multiply(power, lambda);
                    for (int i = 0; i < q; ++i) {
                        if (!(i % 32))
                            checkStop(input.stop);
                        C sum{};
                        for (int j = 1; 2 * j < k; ++j)
                            sum = sum + work.multiply(b[i][j], b[i][k - j]);
                        sum = two(sum);
                        if (k % 2 == 0)
                            sum = sum + work.sqr(b[i][k / 2]);
                        b[i + 1][k] = sum + work.multiply(two(orbit[i]), b[i][k]);
                    }
                    b[0][k] = work.divide(b[q][k], power - lambda);
                    if (lognorm(b[0][k]) + (k - 1) * logRadius > 1.)
                        throw runtime_error("Unstable cycle coefficient");
                    for (int i = 1; i < q; ++i)
                        b[i][k] = b[i][k] + work.multiply(b[i][1], b[0][k]);
                }
                coefficients = std::move(b[0]);
            }

            C nonlinear(const C &u, int order) const {
                C v = coefficients[order];
                for (int j = order - 1; j >= 2; --j)
                    v = coefficients[j] + work.multiply(u, v);
                return work.multiply(work.sqr(u), v);
            }

        public:
            JuliaCycleMap(const Input &r, const C &parameter, JuliaCycle index, int order, CycleWork &ops) :
                input(r), c(parameter), cycle(index), degree(order), work(ops) {
                linearize(solveCycle());
            }

            C advance(C z, int length) const {
                for (int i = 0; i < cycle.prefix; ++i)
                    z = work.step(z, c);
                const C t = z - fixed;
                const double gap = logRadius - lognorm(t);
                const double digits = input.goal + 48 + max(0., logRadius);
                const double guard = digits / (degree + 1) + 1.;
                const int available = (length - cycle.prefix) / cycle.period;
                const double count = min(double(available), floor((gap - guard) / gain));
                if (gap < 8 || !(count >= 1))
                    throw runtime_error("Outside cycle radius");
                C scale = reduced(realC(1)), multiplier = lambda;
                for (int n = int(count); n; n >>= 1) {
                    if (n & 1)
                        scale = work.multiply(scale, multiplier);
                    if (n > 1)
                        multiplier = work.sqr(multiplier);
                }
                const double growth = lognorm(scale);
                const double order = max(2., ceil((digits + growth) / (gap - 1)));
                if (!(order <= degree))
                    throw runtime_error("Insufficient cycle degree");
                // Invert L at the start, apply the multiplier, then return to orbit coordinates.
                C u = t;
                for (int j = 0; j < 16; ++j) {
                    checkStop(input.stop);
                    C next = t - nonlinear(u, int(order));
                    const double error = lognorm(next - u);
                    u = std::move(next);
                    if (error + growth < -input.goal - 32)
                        break;
                    if (j == 15)
                        throw runtime_error("Cycle inverse did not converge");
                }
                u = work.multiply(scale, u);
                if (lognorm(u) > logRadius - guard)
                    throw runtime_error("Cycle series outside radius");
                z = fixed + u + nonlinear(u, degree);
                for (int i = cycle.prefix + int(count) * cycle.period; i < length; ++i) {
                    if (!(i % 64))
                        checkStop(input.stop);
                    z = work.step(z, c);
                }
                return z;
            }
        };

        // This only proposes a starting point for the full orbit and derivative checks.
        optional<C> cycleFoldSeed(const Input &r, int period, const C &guess, const C &slope, JuliaAnchor anchor) {
            const int extra = r.p - 2 * period;
            if (extra < 1 || extra > 3 || period < 8)
                return nullopt;
            // Near c = -2 both returns spend most of their steps close to the positive fixed point.
            const auto cycle = anchor == JuliaAnchor::RealTip
                                   ? JuliaCycle{2, 1}
                                   : findJuliaCycle(guess, min(2048, period / 6), min(96, period / 8),
                                                    max(32., .42 * r.zoom), r.stop);
            if (!cycle.period)
                return nullopt;
            const int degree = clamp(int(round(cbrt(7. * period / cycle.period))) - 1, 4, 48);
            const int64_t budget = 4LL * period;
            if (1LL * cycle.period * degree * degree >= budget)
                return nullopt;
            Model inverse;
            C h{};
            double previous = 0;
            for (int pass = 0; pass < 20; ++pass) {
                checkStop(r.stop);
                const C c = guess + h;
                CycleWork work;
                JuliaCycleMap map(r, c, cycle, degree, work);
                C z = map.advance({}, period);
                z = map.advance(z, period);
                for (int i = 0; i < extra; ++i)
                    z = work.step(z, c);
                if (work.cost > budget)
                    return nullopt;
                const double residual = lognorm(z);
                if (residual - r.zoom < -r.goal + 8)
                    return c;
                if (residual >= previous - 1)
                    return nullopt;
                previous = residual;
                inverse.push(h, z);
                h = pass ? inverse.eval(C{}) : C{} - z / slope;
            }
            return nullopt;
        }
    } // namespace
} // namespace merutilm::rff2

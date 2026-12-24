//
// Modified by GPT-6 on 2026-12-23, 2026-12-24
//

// J-PRO, RFF_Ultra, GNU GPL v3. See NOTICE.
namespace merutilm::rff2 {
    namespace {
        namespace jpro {
            constexpr int minLanes = 3, maxLanes = 32;
            constexpr int maxIntervalLength = 32768;
            constexpr int replayStride = 64;

            bool eligible(int lanes, int period, double goal) {
                constexpr int minPeriod = 512;
                constexpr double setupBits = 1920., minWork = 8.e6;
                return lanes >= minLanes && period >= minPeriod && period * (goal / LB - setupBits) > minWork;
            }

            int spacing(int period) {
                constexpr int desiredJobs = 80, minSpacing = 96, maxSpacing = 8192;
                return clamp(period / desiredJobs, minSpacing, maxSpacing);
            }

            struct Seed {
                int index;
                C point;
            };

            struct Search {
                C answer, guess;
                int bits;
                mp_bitcnt_t precision;
                double goal;
                vector<double> levels;
                vector<int> exponents;
                vector<Probe> probes;
                vector<Seed> tail;
            };

            struct Job {
                int first, last, step;
            };

            struct Schedule {
                const int target;
                const unsigned partition;
                vector<int> width;
                vector<Job> jobs;

                int prepareTail(vector<Seed> &tail) const {
                    if (tail.empty())
                        return target;
                    for (size_t k = 0; k < tail.size(); ++k) {
                        const int end = k + 1 == tail.size() ? target : tail[k + 1].index;
                        if (end - tail[k].index > maxIntervalLength) {
                            tail.clear();
                            return target;
                        }
                    }
                    return tail.front().index;
                }

                static Move chooseStep(const Search &s, const Tape &tape, const vector<double> &gain,
                                       int i, int cutoff, int save) {
                    constexpr double minGap = 3., levelLimit = -2., bitTolerance = .65;
                    constexpr double stepMargin = 28., directMargin = 35., minimumBits = 64.;
                    const double level = s.levels[i];
                    const double budget = s.goal + stepMargin + 2 * level - gain[i + 1];
                    if (level < levelLimit) {
                        for (int j = int(tape.saved.size()) - 1; j >= 0; --j) {
                            const auto &jet = tape.saved[j];
                            if (jet.length > maxIntervalLength || jet.length > cutoff - i || jet.length >= i ||
                                jet.length <= 0 || -2 * level < jet.bits * LB - bitTolerance)
                                continue;
                            const double gap = -2 * level - jet.peak;
                            if (gap < minGap)
                                continue;
                            const int terms = max(1, int(ceil(budget / gap)));
                            if (terms < int(jet.g.size()) && terms <= jet.length)
                                return {save, j, terms, budget, gap};
                        }
                    }
                    const double digits = s.goal + directMargin - min(gain[i], gain[i + 1]);
                    const double bits = min(double(s.precision), ceil(max(minimumBits, digits) / LB));
                    return {save, -1, 0, budget, bits};
                }

                void append(int index, int step) {
                    if (!jobs.empty())
                        jobs.back().last = index;
                    jobs.push_back({index, target, step});
                }

                Schedule(Search &s, int exp10, unsigned stride, stop_token cancel)
                    : target(int(s.levels.size())), partition(stride), width(target) {
                    auto &tape = s.probes.at(0).tape;
                    vector<double> gain(target + 1);
                    vector<int> save(target, -1);
                    for (int j = 0; j < int(tape.saved.size()); ++j)
                        save.at(tape.saved[j].length) = j;
                    for (int i = 1; i < target; i++) {
                        gain[i + 1] = gain[i] + s.levels[i] + LB;
                        auto estimate = static_cast<int64_t>(double(s.exponents[i]) / numbers::ln10 * numbers::ln2);
                        width[i] = -F::exp10_to_exp2div64(min<int64_t>(-1, int64_t(exp10) + estimate));
                    }
                    tape.steps.clear();
                    const int cutoff = prepareTail(s.tail);
                    const int interval = spacing(target);
                    for (int i = 1; i < cutoff;) {
                        if (jobs.empty() || i - jobs.back().first >= interval)
                            append(i, int(tape.steps.size()));
                        if (!(tape.steps.size() % 1024))
                            checkStop(cancel);
                        const Move move = chooseStep(s, tape, gain, i, cutoff, save[i]);
                        tape.steps.push_back(move);
                        i += move.use < 0 ? 1 : tape.saved[move.use].length;
                    }
                    for (const auto &seed : s.tail)
                        append(seed.index, -1);
                }

                bool boundary(int i, int start) const {
                    return i <= start + 1 || i == target - 1 || i % replayStride == 0 || i % partition == 0 ||
                           abs(width[i] - width[i - 1]) > 1 || width[i - 1] > width[i - 2] + 1;
                }
            };

            struct Slot {
                vector<L> digits;
                vector<Edge> rows;
                optional<C> seed;
                int published = -1;
                size_t save(const Z &z, int pitch) {
                    size_t offset = digits.size();
                    digits.resize(offset + 2 * size_t(pitch));
                    storeValue(digits.data() + offset, z.real);
                    storeValue(digits.data() + offset + pitch, z.imag);
                    return offset;
                }
            };

            class Session final : public JuliaReferenceSession {
                const Z center;
                const Schedule schedule;
                const bool fft;
                vector<Slot> slots;
                mutex gate;
                condition_variable_any changed;
                int ready = 0, claim = 0, consumed = 0, current = -1;
                atomic<bool> failed = false;
                stop_token cancel;
                Replay replay;
                vector<jthread> threads;

                void fail() {
                    {
                        lock_guard lock(gate);
                        failed = true;
                    }
                    changed.notify_all();
                }
                // The producer may run only one ring ahead of the ordered consumer.
                void produce(Search &s, stop_token stop) {
                    workBits = s.precision;
                    auto publish = [&](const C &x) {
                        unique_lock lock(gate);
                        changed.wait(lock, stop, [&] { return failed || ready - consumed < int(slots.size()); });
                        if (failed || stop.stop_requested() || cancel.stop_requested())
                            throw runtime_error("cancelled");
                        slots[ready % slots.size()].seed.emplace(x);
                        ++ready;
                        lock.unlock();
                        changed.notify_all();
                    };
                    if (schedule.jobs.front().step != -1) {
                        Family family;
                        family.stop = stop;
                        family.fftLaunch = fft;
                        family.build(s.probes, -1.e9);
                        s.probes.clear();
                        if (family.pivot)
                            throw runtime_error("unexpected Julia pivot");
                        family.observe = [&](int step, const C &x) {
                            if (ready < int(schedule.jobs.size()) && schedule.jobs[ready].step == step)
                                publish(x);
                        };
                        auto residual = family.eval(s.answer, enlarge(s.answer - s.guess, s.bits));
                        if (s.tail.empty() && lognorm(residual) > -5)
                            throw runtime_error("Unstable Julia replay");
                    }
                    for (const auto &seed : s.tail) {
                        if (schedule.jobs.at(ready).first != seed.index)
                            throw runtime_error("Invalid Julia launch index");
                        publish(seed.point);
                    }
                    if (ready != int(schedule.jobs.size()))
                        fail();
                }
                void compute(Slot &slot, Job job, const C &seed, stop_token stop) {
                    FixedOrbit orbit(center, fft, seed, schedule.width[job.first]);
                    slot.rows.resize(job.last - job.first);
                    slot.digits.resize(1);
                    bool aborted = false;
                    for (int i = job.first; i < job.last; ++i) {
                        if (stop.stop_requested() || cancel.stop_requested() || failed)
                            return;
                        auto &row = slot.rows[i - job.first];
                        row.valid = false;
                        if (aborted)
                            continue;
                        if (!orbit.prepare(row, schedule.width[i], i == job.first)) {
                            aborted = true;
                            continue;
                        }
                        const int pitch = row.n + 1;
                        row.src = schedule.boundary(i, job.first) ? slot.save(orbit.z, pitch) : 0;
                        if (!orbit.advance(row))
                            continue;
                        const bool save = i + 1 == job.last || schedule.boundary(i + 1, job.first);
                        row.dst = save ? slot.save(orbit.z, pitch) : 0;
                        row.valid = true;
                    }
                }
                void worker(stop_token stop) {
                    while (true) {
                        unique_lock lock(gate);
                        changed.wait(lock, stop, [&] { return failed || claim < ready || claim == int(schedule.jobs.size()); });
                        if (stop.stop_requested() || failed || claim == int(schedule.jobs.size()))
                            return;
                        int j = claim++;
                        auto &slot = slots[j % slots.size()];
                        lock.unlock();
                        compute(slot, schedule.jobs[j], *slot.seed, stop);
                        slot.seed.reset();
                        lock.lock();
                        if (stop.stop_requested() || cancel.stop_requested()) {
                            lock.unlock();
                            fail();
                            return;
                        }
                        slot.published = j;
                        lock.unlock();
                        changed.notify_all();
                    }
                }
                bool accept(int i, Z &z, int n, JuliaProjection &out) {
                    if (cancel.stop_requested() || failed || i < 1 || i >= schedule.target)
                        return false;
                    if (current < 0 || i == schedule.jobs[current].last) {
                        unique_lock lock(gate);
                        consumed = ++current;
                        changed.notify_all();
                        changed.wait(lock, cancel,
                                     [&] { return failed || slots[current % slots.size()].published == current; });
                        if (cancel.stop_requested() || failed)
                            return false;
                    }
                    const auto &slot = slots[current % slots.size()];
                    const auto &f = slot.rows[i - schedule.jobs[current].first];
                    return replay.apply(i, z, n, f, slot.digits, schedule.width, out);
                }

            public:
                Session(unique_ptr<Search> s, const Z &origin, int exp10, unsigned lanes, unsigned stride,
                        stop_token token, bool useFFT)
                    : center(origin), schedule(*s, exp10, stride, token), fft(useFFT), cancel(token) {
                    const unsigned workers = min<unsigned>(lanes - 2, schedule.jobs.size());
                    slots.resize(min<size_t>(workers * 2, schedule.jobs.size()));
                    for (unsigned k = 0; k < workers; k++)
                        threads.emplace_back([this](stop_token stop) {
                            try {
                                worker(stop);
                            } catch (...) {
                                fail();
                            }
                        });
                    threads.emplace_back([this, search = std::move(s)](stop_token stop) {
                        try {
                            produce(*search, stop);
                        } catch (...) {
                            fail();
                        }
                    });
                }
                ~Session() override {
                    for (auto &thread : threads)
                        thread.request_stop();
                }
                bool pending() const override { return replay.held != 0; }
                bool trySquare(Z &z) override { return fftSquare(z, nullptr, fft); }
                void settle(Z &z) override { replay.settle(z, center, schedule.width, fft); }
                bool step(int64_t index, Z &z, const Z &c, JuliaProjection &out) override {
                    const int n = -c.real.exp2div64;
                    if (index >= 1 && index < schedule.target && accept(int(index), z, n, out))
                        return true;
                    settle(z);
                    carryPrecision(z, n, true);
                    return false;
                }
            };
            class Plan final : public JuliaReferencePlan {
                mutex gate;
                unique_ptr<Search> data;
                string re, im;
                double zoom;
                bool fft = false;

            public:
                Plan(unique_ptr<Search> s, const JuliaLocation &loc)
                    : data(std::move(s)), re(loc.real), im(loc.imag), zoom(loc.zoom) {}
                bool supportsFFT() const override { return hasFFT(); }
                void enableFFT(bool enabled) override {
                    lock_guard lock(gate);
                    fft = enabled && supportsFFT();
                }
                unique_ptr<JuliaReferenceSession> start(const Z &center, int exp10, double requested, unsigned lanes,
                                                        unsigned partition, stop_token stop) override {
                    lock_guard lock(gate);
                    if (!data || requested != zoom || lanes < minLanes || !partition || stop.stop_requested())
                        return {};
                    try {
                        if (!same(center, Z(re, im, exp10)))
                            return {};
                        return make_unique<Session>(std::move(data), center, exp10, min<unsigned>(lanes, maxLanes), partition, stop, fft);
                    } catch (const exception &) {
                        return {};
                    }
                }
            };
        }
    }
}

//
// Modified by Opus 5.5 on 2026-11-22
// Modified by Gemini 4 Neon on 2026-11-26, 2026-11-27, 2026-11-28, 2026-12-04
//

#include "RFFReferenceBinary.hpp"

#include <bit>
#include <fstream>
#include <limits>
#include <type_traits>

#include "vulkan-helper/base/logger.hpp"

namespace merutilm::rff2 {

    namespace {
        static_assert(std::endian::native == std::endian::little, "The reference file is little-endian only.");
        static_assert(sizeof(mp_limb_t) == sizeof(uint64_t));
        static_assert(sizeof(size_t) == sizeof(uint64_t));
        static_assert(std::is_trivially_copyable_v<complex<float>> && sizeof(complex<float>) == 8);
        static_assert(std::is_trivially_copyable_v<complex<double>> && sizeof(complex<double>) == 16);
        static_assert(std::is_trivially_copyable_v<complex<fex>> && sizeof(complex<fex>) == 16);
        static_assert(std::is_trivially_copyable_v<complex<dex>> && sizeof(complex<dex>) == 32);
        static_assert(std::is_trivially_copyable_v<complex_dd_dex> && sizeof(complex_dd_dex) == 48);

        class Writer {
            std::ofstream &out;

        public:
            explicit Writer(std::ofstream &out) : out(out) {}

            template<typename T>
                requires std::is_trivially_copyable_v<T>
            void put(const T &v) {
                out.write(reinterpret_cast<const char *>(&v), sizeof(T));
            }

            void putBool(const bool v) { put(static_cast<uint8_t>(v)); }

            template<typename T>
                requires std::is_trivially_copyable_v<T>
            void putArray(const std::vector<T> &v) {
                put(static_cast<uint64_t>(v.size()));
                out.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
            }

            // Stores the raw GMP limbs so that the high-precision value is restored bit-exactly.
            void putDecimal(const fixed_point_decimal &d) {
                put(d.exp2div64);
                put(d.size);
                out.write(reinterpret_cast<const char *>(d.data),
                          static_cast<std::streamsize>(std::abs(d.size) * sizeof(mp_limb_t)));
            }

            void putComplex(const fixed_point_complex &c) {
                putDecimal(c.real);
                putDecimal(c.imag);
            }

            [[nodiscard]] bool ok() const { return out.good(); }
        };

        class Reader {
            std::ifstream &in;
            uint64_t fileSize;

        public:
            Reader(std::ifstream &in, const uint64_t fileSize) : in(in), fileSize(fileSize) {}

            template<typename T>
                requires std::is_trivially_copyable_v<T>
            bool get(T &v) {
                in.read(reinterpret_cast<char *>(&v), sizeof(T));
                return in.good();
            }

            bool getBool(bool &v) {
                uint8_t b = 0;
                if (!get(b) || b > 1)
                    return false;
                v = b != 0;
                return true;
            }

            // Rejects element counts that cannot fit in the rest of the file before allocating memory.
            [[nodiscard]] bool fits(const uint64_t count, const uint64_t elementSize) {
                const auto pos = in.tellg();
                if (pos < 0)
                    return false;
                const uint64_t remaining = fileSize - static_cast<uint64_t>(pos);
                return elementSize == 0 || count <= remaining / elementSize;
            }

            template<typename T>
                requires std::is_trivially_copyable_v<T>
            bool getArray(std::vector<T> &v) {
                uint64_t count = 0;
                if (!get(count) || !fits(count, sizeof(T)))
                    return false;
                v.resize(count);
                in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
                return in.good();
            }

            bool getDecimal(fixed_point_decimal &d) {
                int64_t exp2div64 = 0;
                int64_t size = 0;
                if (!get(exp2div64) || !get(size))
                    return false;
                if (exp2div64 >= 0 || size == std::numeric_limits<int64_t>::min())
                    return false;
                const auto limbs = static_cast<uint64_t>(std::abs(size));
                if (!fits(limbs, sizeof(mp_limb_t)))
                    return false;

                d.set_exp2div64(exp2div64, false);
                d.try_realloc_inc(limbs, false);
                in.read(reinterpret_cast<char *>(d.data), static_cast<std::streamsize>(limbs * sizeof(mp_limb_t)));
                d.size = size;
                return in.good();
            }

            bool getComplex(fixed_point_complex &c) { return getDecimal(c.real) && getDecimal(c.imag); }

            [[nodiscard]] bool atEnd() {
                in.peek();
                return in.eof();
            }
        };

        void writeGeneralSettings(Writer &w, const FrtGeneralSettings &g) {
            w.put(g.bailout);
            w.put(g.logZoom);
            w.put(g.threads);
        }

        bool readGeneralSettings(Reader &r, FrtGeneralSettings &g, const uint32_t version) {
            if (version <= 4) {
                float bailoutF = 0.0f;
                if (!r.get(bailoutF))
                    return false;
                g.bailout = static_cast<double>(bailoutF);
            } else if (!r.get(g.bailout)) {
                return false;
            }
            return r.get(g.logZoom) && r.get(g.threads);
        }

        void writeReferenceSettings(Writer &w, const FrtReferenceSettings &s) {
            w.putComplex(s.center);
            w.putBool(s.useParallelRefCalculation);
            w.put(s.sync.referenceSynchronizationInterval);
            w.put(s.sync.referenceSynchronizationRadiusPower);
            w.put(s.compression.minCompressSize);
            w.put(s.compression.compressionThresholdPower);
            w.putBool(s.reuse);
            w.putBool(s.useFixedPrecision);
            w.put(s.partitionSize);
            w.put(s.fixedPrecisionNeg);
            w.putBool(s.useReturnMapSkip);
            w.put(s.returnMapMaxDegree);
        }

        bool readReferenceSettings(Reader &r, FrtReferenceSettings &s) {
            return r.getComplex(s.center) && r.getBool(s.useParallelRefCalculation) &&
                   r.get(s.sync.referenceSynchronizationInterval) && r.get(s.sync.referenceSynchronizationRadiusPower) &&
                   r.get(s.compression.minCompressSize) && r.get(s.compression.compressionThresholdPower) &&
                   r.getBool(s.reuse) && r.getBool(s.useFixedPrecision) && r.get(s.partitionSize) &&
                   r.get(s.fixedPrecisionNeg) && r.getBool(s.useReturnMapSkip) && r.get(s.returnMapMaxDegree);
        }

        template<Number Num>
        void writeReference(Writer &w, const MB2Reference<Num> &ref) {
            writeGeneralSettings(w, ref.generalSettings);
            writeReferenceSettings(w, ref.refSettings);
            w.putComplex(ref.center);
            w.putArray(ref.period);

            w.put(static_cast<uint64_t>(ref.checkpoints.size()));
            for (const auto &[z, refIteration, fzgAn] : ref.checkpoints) {
                w.putComplex(z);
                w.put(refIteration);
                w.put(fzgAn);
            }

            w.put(ref.fpgBn);
            w.put(ref.logZoom);
            w.put(ref.dcMax);

            const ReferenceData<Num> &data = ref.getReferenceData();
            w.put(data.uncompressedSize);
            w.putArray(data.compressedArray);
            w.putArray(ref.getCompressedArrayLo());
            w.put(static_cast<uint64_t>(data.compressor.size()));
            for (const auto &[start, end, recoverIndex] : data.compressor) {
                w.put(start);
                w.put(end);
                w.put(static_cast<uint64_t>(recoverIndex));
            }
            const auto &rmDerivs = ref.getReturnMapDerivs();
            w.put(static_cast<uint64_t>(rmDerivs.size()));
            for (const auto &rm : rmDerivs) {
                w.put(rm.period);
                w.put(rm.shiftLimbs);
                w.putArray(rm.gPrimeCoeffsDD);
                w.put(rm.bRemCoeffsDD);
            }
            w.put(static_cast<uint64_t>(ref.fpgFrontier.size()));
            for (const auto &entry : ref.fpgFrontier) {
                w.put(entry.period);
                w.put(entry.log10Tau);
            }
        }

        template<Number Num>
        std::unique_ptr<MB2Reference<Num>> readReference(Reader &r, const uint32_t version) {
            FrtGeneralSettings generalSettings{};
            FrtReferenceSettings refSettings{};
            fixed_point_complex center;
            std::vector<itt::ref> period;
            if (!readGeneralSettings(r, generalSettings, version) || !readReferenceSettings(r, refSettings) ||
                !r.getComplex(center) || !r.getArray(period) || period.empty())
                return nullptr;

            uint64_t checkpointCount = 0;
            // One checkpoint is at least four empty decimals, an iteration and a complex<dex>.
            constexpr uint64_t minCheckpointSize = 4 * 2 * sizeof(int64_t) + sizeof(itt::ref) + sizeof(complex<dex>);
            if (!r.get(checkpointCount) || !r.fits(checkpointCount, minCheckpointSize))
                return nullptr;
            std::vector<ReferenceCheckpoint> checkpoints(checkpointCount);
            for (auto &[z, refIteration, fzgAn] : checkpoints) {
                if (!r.getComplex(z) || !r.get(refIteration) || !r.get(fzgAn))
                    return nullptr;
            }

            complex<dex> fpgBn{};
            double logZoom = 0;
            dex dcMax{};
            if (!r.get(fpgBn) || !r.get(logZoom) || !r.get(dcMax))
                return nullptr;

            ReferenceData<Num> data;
            std::vector<complex<double>> compressedArrayLo;
            uint64_t unitCount = 0;
            if (!r.get(data.uncompressedSize) || !r.getArray(data.compressedArray) || data.compressedArray.empty() ||
                !r.getArray(compressedArrayLo) ||
                (!compressedArrayLo.empty() && compressedArrayLo.size() != data.compressedArray.size()) ||
                !r.get(unitCount) || !r.fits(unitCount, 2 * sizeof(itt::ref) + sizeof(uint64_t)))
                return nullptr;
            data.compressor.resize(unitCount);
            for (auto &unit : data.compressor) {
                uint64_t recoverIndex = 0;
                if (!r.get(unit.start) || !r.get(unit.end) || !r.get(recoverIndex))
                    return nullptr;
                unit.recoverIndex = static_cast<size_t>(recoverIndex);
            }

            uint64_t rmCount = 0;
            constexpr uint64_t minRmSize =
                    sizeof(itt::ref) + sizeof(int64_t) + sizeof(uint64_t) + sizeof(std::array<complex_dd_dex, 3>);
            if (!r.get(rmCount) || !r.fits(rmCount, minRmSize))
                return nullptr;
            std::vector<ReturnMapDerivInfo> returnMapDerivs(rmCount);
            for (auto &rm : returnMapDerivs) {
                if (!r.get(rm.period) || !r.get(rm.shiftLimbs) || !r.getArray(rm.gPrimeCoeffsDD) ||
                    !r.get(rm.bRemCoeffsDD))
                    return nullptr;
            }

            std::vector<FpgPeriodEntry> fpgFrontier;
            if (version >= 4) {
                uint64_t fpgCount = 0;
                constexpr uint64_t fpgEntrySize = sizeof(itt::ref) + sizeof(double);
                if (!r.get(fpgCount) || !r.fits(fpgCount, fpgEntrySize))
                    return nullptr;
                fpgFrontier.resize(fpgCount);
                for (auto &entry : fpgFrontier) {
                    if (!r.get(entry.period) || !r.get(entry.log10Tau))
                        return nullptr;
                }
            }

            return MB2Reference<Num>::restore(generalSettings, std::move(refSettings), std::move(center),
                                              std::move(period), std::move(checkpoints), fpgBn, logZoom, dcMax,
                                              std::move(data), std::move(compressedArrayLo),
                                              std::move(returnMapDerivs), std::move(fpgFrontier));
        }

        template<Number Num>
        bool tryWrite(Writer &w, const MB2ReferenceBase &reference, const RFFReferenceBinary::NumType type) {
            const auto typed = dynamic_cast<const MB2Reference<Num> *>(&reference);
            if (!typed)
                return false;
            w.put(type);
            writeReference(w, *typed);
            return true;
        }
    } // namespace


    bool RFFReferenceBinary::exportFile(const MB2ReferenceBase &reference, const bool computeShaderUsed,
                                        const std::filesystem::path &path) {
        std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            vkh::logger::log_err("ERROR : Cannot save reference file");
            return false;
        }
        Writer w(out);
        out.write(MAGIC.data(), MAGIC.size());
        w.put(VERSION);
        w.putBool(computeShaderUsed);

        using enum NumType;
        if (!tryWrite<float>(w, reference, FLOAT) && !tryWrite<double>(w, reference, DOUBLE) &&
            !tryWrite<fex>(w, reference, FEX) && !tryWrite<dex>(w, reference, DEX)) {
            vkh::logger::log_err("ERROR : Unknown reference type");
            out.close();
            std::filesystem::remove(path);
            return false;
        }

        out.close();
        if (!w.ok() || out.fail()) {
            vkh::logger::log_err("ERROR : Failed to write reference file");
            return false;
        }
        return true;
    }


    std::optional<RFFReferenceBinary> RFFReferenceBinary::importFile(const std::filesystem::path &path) {
        std::error_code ec;
        const uint64_t fileSize = std::filesystem::file_size(path, ec);
        std::ifstream in(path, std::ios::in | std::ios::binary);
        if (ec || !in.is_open()) {
            vkh::logger::log_err("ERROR : Cannot open reference file");
            return std::nullopt;
        }
        Reader r(in, fileSize);

        std::array<char, MAGIC.size()> magic{};
        in.read(magic.data(), magic.size());
        if (!in.good() || magic != MAGIC) {
            vkh::logger::log_err("ERROR : Not a reference file");
            return std::nullopt;
        }
        uint32_t version = 0;
        if (!r.get(version) || version < 3 || version > VERSION) {
            vkh::logger::log_err("ERROR : Unsupported reference file version");
            return std::nullopt;
        }

        RFFReferenceBinary result;
        uint8_t type = 0;
        if (!r.getBool(result.computeShaderUsed) || !r.get(type)) {
            vkh::logger::log_err("ERROR : Broken reference file");
            return std::nullopt;
        }
        result.numType = static_cast<NumType>(type);

        switch (result.numType) {
            using enum NumType;
            case FLOAT:
                result.reference = readReference<float>(r, version);
                break;
            case DOUBLE:
                result.reference = readReference<double>(r, version);
                break;
            case FEX:
                result.reference = readReference<fex>(r, version);
                break;
            case DEX:
                result.reference = readReference<dex>(r, version);
                break;
            default:
                vkh::logger::log_err("ERROR : Unknown reference type");
                return std::nullopt;
        }

        if (!result.reference || !r.atEnd()) {
            vkh::logger::log_err("ERROR : Broken reference file");
            return std::nullopt;
        }
        return result;
    }
} // namespace merutilm::rff2

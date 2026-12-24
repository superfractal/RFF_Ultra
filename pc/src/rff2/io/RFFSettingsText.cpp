//
// Modified by Opus 5.5 on 2026-11-22, 2026-11-23
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-26, 2026-11-28, 2026-11-30, 2026-12-01, 2026-12-04
// Modified by GPT-6 on 2026-12-24
//

#include "RFFSettingsText.hpp"

#include <bit>
#include <charconv>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../constants/FractalConstants.hpp"

namespace merutilm::rff2 {

    namespace {
        struct Field {
            std::string key;
            std::function<std::string()> get;
            std::function<bool(std::string_view)> set;
        };

        template<typename T>
        Field field(std::string key, T &ref) {
            Field f{.key = std::move(key)};
            f.get = [&ref]() -> std::string {
                if constexpr (std::is_same_v<T, bool>) {
                    return ref ? "true" : "false";
                } else if constexpr (std::is_floating_point_v<T>) {
                    return std::format("{}", ref); // shortest text that reads back to the same value
                } else if constexpr (std::is_signed_v<T>) {
                    return std::format("{}", static_cast<int64_t>(ref));
                } else {
                    return std::format("{}", static_cast<uint64_t>(ref));
                }
            };
            f.set = [&ref](const std::string_view text) -> bool {
                if constexpr (std::is_same_v<T, bool>) {
                    if (text == "true") {
                        ref = true;
                        return true;
                    }
                    if (text == "false") {
                        ref = false;
                        return true;
                    }
                    return false;
                } else {
                    T value{};
                    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
                    if (ec != std::errc() || ptr != text.data() + text.size())
                        return false;
                    ref = value;
                    return true;
                }
            };
            return f;
        }

        // The single list of covered fields, used for both writing and reading so the two cannot drift apart.
        std::vector<Field> fieldsOf(Settings &s, uint32_t &width, uint32_t &height) {
            auto &frt = s.fractal;
            auto &ref = frt.reference;
            auto &cs = s.render.computeShader;
            return {
                    field("window.width", width),
                    field("window.height", height),
                    field("render.clarity_multiplier", s.render.display.clarityMultiplier),
                    field("render.block_size", s.render.display.blockSize),
                    field("render.simd", s.render.simd),
                    field("render.compute_shader.use", cs.use),
                    field("render.compute_shader.fp64", cs.useFp64),
                    field("render.compute_shader.preferred_batch_duration", cs.preferredBatchDuration),
                    field("render.compute_shader.allowed_glitch_pixel_count", cs.allowedGlitchPixelCount),
                    field("render.compute_shader.completely_ignore_mpa", cs.completelyIgnoreMpa),
                    field("render.compute_shader.automatic_accept_mpa_batches", cs.automaticAcceptMpaBatches),
                    Field{
                            .key = "fractal.bailout",
                            .get = [&frt]() { return std::format("{}", frt.general.bailout); },
                            .set =
                                    [&frt](const std::string_view text) {
                                        double parsed = 0.0;
                                        const auto [ptr, ec] =
                                                std::from_chars(text.data(), text.data() + text.size(), parsed);
                                        const uint64_t bits = std::bit_cast<uint64_t>(parsed);
                                        if (ec != std::errc() || ptr != text.data() + text.size() ||
                                            ((bits >> 52) & 0x7FFull) == 0x7FFull ||
                                            parsed < Constants::Fractal::BAILOUT_MIN ||
                                            parsed > Constants::Fractal::BAILOUT_MAX) {
                                            return false;
                                        }
                                        frt.general.bailout = parsed;
                                        return true;
                                    },
                    },
                    field("fractal.reference.use_parallel_ref_calculation", ref.useParallelRefCalculation),
                    field("fractal.reference.sync_interval", ref.sync.referenceSynchronizationInterval),
                    field("fractal.reference.sync_radius_power", ref.sync.referenceSynchronizationRadiusPower),
                    field("fractal.reference.min_compress_size", ref.compression.minCompressSize),
                    field("fractal.reference.compression_threshold_power", ref.compression.compressionThresholdPower),
                    field("fractal.reference.use_fixed_precision", ref.useFixedPrecision),
                    field("fractal.reference.partition_size", ref.partitionSize),
                    field("fractal.reference.fixed_precision_neg", ref.fixedPrecisionNeg),
                    field("fractal.reference.use_return_map_skip", ref.useReturnMapSkip),
                    field("fractal.reference.return_map_max_degree", ref.returnMapMaxDegree),
                    field("fractal.sa.use", frt.sa.use),
                    field("fractal.sa.applied_terms_count", frt.sa.appliedTermsCount),
                    field("fractal.sa.validated_terms_count", frt.sa.validatedTermsCount),
                    field("fractal.sa.epsilon_power", frt.sa.epsilonPower),
                    field("fractal.mpa.min_skip_reference", frt.mpa.minSkipReference),
                    field("fractal.mpa.max_multiplier_between_level", frt.mpa.maxMultiplierBetweenLevel),
                    field("fractal.mpa.epsilon_power", frt.mpa.epsilonPower),
                    field("fractal.mpa.use_at", frt.mpa.useAt),
                    field("fractal.perturb.smooth_iteration", frt.perturb.smoothIteration),
                    field("fractal.perturb.auto_max_iteration", frt.perturb.autoMaxIteration),
                    field("fractal.perturb.interior_detect_radius_power", frt.perturb.interiorDetectRadiusPower),
                    field("fractal.perturb.auto_iteration_multiplier", frt.perturb.autoIterationMultiplier),
                    field("fractal.perturb.absolute_iteration_mode", frt.perturb.absoluteIterationMode),
                    field("fractal.perturb.auto_extend_max_iteration", frt.perturb.autoExtendMaxIteration),
                    field("fractal.perturb.auto_extend_escape_percent", frt.perturb.autoExtendEscapePercent),
                    field("fractal.perturb.auto_extend_max_steps", frt.perturb.autoExtendMaxSteps),
            };
        }

        std::string_view trim(std::string_view v) {
            const auto first = v.find_first_not_of(" \t\r");
            if (first == std::string_view::npos)
                return {};
            const auto last = v.find_last_not_of(" \t\r");
            return v.substr(first, last - first + 1);
        }
    } // namespace

    std::vector<std::pair<std::string, std::string>>
    RFFSettingsText::toPairs(const Settings &settings, uint32_t windowWidth, uint32_t windowHeight) {
        Settings copy = settings;
        std::vector<std::pair<std::string, std::string>> pairs;
        for (const auto &f: fieldsOf(copy, windowWidth, windowHeight)) {
            pairs.emplace_back(f.key, f.get());
        }
        return pairs;
    }

    bool RFFSettingsText::exportFile(const Settings &settings, const uint32_t windowWidth,
                                     const uint32_t windowHeight, const std::filesystem::path &path) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out)
            return false;
        out << "# Calculation settings for RFF-headless. Location is in .rfl and shader settings are in .rfs.\n";
        out << "format = " << FORMAT << "\n";
        out << "version = " << VERSION << "\n";
        for (const auto &[key, value]: toPairs(settings, windowWidth, windowHeight)) {
            out << key << " = " << value << "\n";
        }
        out.flush();
        return static_cast<bool>(out);
    }

    bool RFFSettingsText::setValue(Settings &settings, uint32_t &windowWidth, uint32_t &windowHeight,
                                   const std::string_view key, const std::string_view value, std::string &error) {
        for (auto &f: fieldsOf(settings, windowWidth, windowHeight)) {
            if (f.key == key) {
                if (f.set(trim(value)))
                    return true;
                error = std::format("invalid value '{}' for '{}'", value, key);
                return false;
            }
        }
        error = std::format("unknown key '{}'", key);
        return false;
    }

    std::optional<RFFSettingsText> RFFSettingsText::importFile(const std::filesystem::path &path, const Settings &base,
                                                               std::string &error) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            error = std::format("cannot open settings file: {}", path.string());
            return std::nullopt;
        }

        RFFSettingsText result{.settings = base};
        std::unordered_map<std::string, Field> fields;
        for (auto &f: fieldsOf(result.settings, result.windowWidth, result.windowHeight)) {
            std::string key = f.key;
            fields.emplace(std::move(key), std::move(f));
        }
        // Validate retired version 9 fields on import only, even when the version follows the settings.
        bool legacyEnabled = false;
        uint8_t legacyDegree = 0;
        float legacyEpsilon = 0;
        const Field legacyFields[] = {
                field("fractal.sa.use_tile_sa", legacyEnabled),
                field("fractal.sa.tile_sa_degree", legacyDegree),
                field("fractal.sa.tile_sa_epsilon_power", legacyEpsilon),
        };
        for (const auto &f: legacyFields)
            fields.emplace(f.key, f);
        std::unordered_map<std::string, uint32_t> seen;
        bool formatSeen = false;
        uint32_t version = 0;

        std::string line;
        uint32_t lineNumber = 0;
        while (std::getline(in, line)) {
            ++lineNumber;
            const std::string_view v = trim(line);
            if (v.empty() || v.front() == '#')
                continue;
            const auto eq = v.find('=');
            if (eq == std::string_view::npos) {
                error = std::format("line {}: expected 'key = value'", lineNumber);
                return std::nullopt;
            }
            const std::string key(trim(v.substr(0, eq)));
            const std::string_view value = trim(v.substr(eq + 1));

            if (key == "format") {
                if (value != FORMAT && value != LEGACY_FORMAT) {
                    error = std::format("line {}: not an RFF_Ultra settings file", lineNumber);
                    return std::nullopt;
                }
                formatSeen = true;
                continue;
            }
            if (key == "version") {
                if (version != 0) {
                    error = std::format("line {}: duplicate key 'version'", lineNumber);
                    return std::nullopt;
                }
                const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), version);
                if (ec != std::errc() || ptr != value.data() + value.size() || (version != 9 && version != VERSION)) {
                    error = std::format("line {}: unsupported settings version '{}'", lineNumber, value);
                    return std::nullopt;
                }
                continue;
            }

            const auto it = fields.find(key);
            if (it == fields.end()) {
                error = std::format("line {}: unknown key '{}'", lineNumber, key);
                return std::nullopt;
            }
            if (++seen[key] > 1) {
                error = std::format("line {}: duplicate key '{}'", lineNumber, key);
                return std::nullopt;
            }
            if (!it->second.set(value)) {
                error = std::format("line {}: invalid value '{}' for '{}'", lineNumber, value, key);
                return std::nullopt;
            }
        }

        if (!formatSeen || version == 0) {
            error = "missing 'format' or 'version' line";
            return std::nullopt;
        }
        if (version != 9) {
            for (const auto &f: legacyFields) {
                if (seen.contains(f.key)) {
                    error = std::format("unknown key '{}'", f.key);
                    return std::nullopt;
                }
                fields.erase(f.key);
            }
        }
        for (const auto &[key, f]: fields) {
            if (!seen.contains(key)) {
                error = std::format("missing key '{}'", key);
                return std::nullopt;
            }
        }
        if (legacyEnabled)
            std::clog << "Warning: Tile SA was removed. Ignoring its version 9 settings.\n";
        return result;
    }
} // namespace merutilm::rff2

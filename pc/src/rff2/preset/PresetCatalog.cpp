//
// Modified by Opus 5.5 on 2026-11-23
//

#include "PresetCatalog.hpp"

#include <functional>
#include <type_traits>

#include "Presets.hpp"
#include "calc/approx/ClcApproxPresets.hpp"
#include "calc/compress/ClcCompressPresets.hpp"
#include "calc/sync/ClcSyncPresets.hpp"
#include "render/compute/RndComputePresets.hpp"
#include "render/display/RndDisplayPresets.hpp"
#include "resolution/ResolutionPresets.hpp"

namespace merutilm::rff2 {
    namespace {
        using ApplyFn = std::function<void(Settings &, uint32_t &, uint32_t &)>;

        struct Entry {
            std::string group;
            std::string name;
            ApplyFn apply;
        };

        template<typename P>
        void applyTo(const P &p, Settings &s, uint32_t &width, uint32_t &height) {
            using namespace Presets;
            if constexpr (std::is_base_of_v<CalculationPresets::ApproxPreset, P>) {
                s.fractal.mpa = p.genMPA();
            } else if constexpr (std::is_base_of_v<CalculationPresets::CompressPreset, P>) {
                s.fractal.reference.compression = p.genRefComp();
            } else if constexpr (std::is_base_of_v<CalculationPresets::ReferenceSyncPreset, P>) {
                s.fractal.reference.sync = p.genRefSync();
            } else if constexpr (std::is_base_of_v<RenderPresets::DisplayPreset, P>) {
                s.render.display = p.genDisplay();
            } else if constexpr (std::is_base_of_v<RenderPresets::ComputeShaderPreset, P>) {
                s.render.computeShader = p.genComputeShader();
            } else {
                static_assert(std::is_base_of_v<ResolutionPreset, P>);
                const auto r = p.genResolution();
                width = static_cast<uint32_t>(r[0]);
                height = static_cast<uint32_t>(r[1]);
            }
        }

        template<typename P>
        void add(std::vector<Entry> &entries, const char *group) {
            const P preset;
            entries.push_back({group, preset.getName(), [preset](Settings &s, uint32_t &w, uint32_t &h) {
                                   applyTo(preset, s, w, h);
                               }});
        }

        const std::vector<Entry> &entries() {
            static const std::vector<Entry> list = [] {
                std::vector<Entry> v;
                add<ClcApproxPresets::UltraFast>(v, "Approximation");
                add<ClcApproxPresets::Fast>(v, "Approximation");
                add<ClcApproxPresets::Normal>(v, "Approximation");
                add<ClcApproxPresets::Best>(v, "Approximation");
                add<ClcApproxPresets::UltraBest>(v, "Approximation");
                add<ClcCompressPresets::None>(v, "Compression");
                add<ClcCompressPresets::SemiCompressed>(v, "Compression");
                add<ClcCompressPresets::Compressed>(v, "Compression");
                add<ClcCompressPresets::MoreCompressed>(v, "Compression");
                add<ClcSyncPresets::Fast>(v, "Synchronization");
                add<ClcSyncPresets::Normal>(v, "Synchronization");
                add<ClcSyncPresets::Best>(v, "Synchronization");
                add<RndDisplayPresets::Potato>(v, "Display");
                add<RndDisplayPresets::Low>(v, "Display");
                add<RndDisplayPresets::Medium>(v, "Display");
                add<RndDisplayPresets::High>(v, "Display");
                add<RndDisplayPresets::Ultra>(v, "Display");
                add<RndDisplayPresets::Extreme>(v, "Display");
                add<RndComputePresets::None>(v, "Compute Shader");
                add<RndComputePresets::General>(v, "Compute Shader");
                add<RndComputePresets::LightZoomSpirals>(v, "Compute Shader");
                add<RndComputePresets::DeepZoomSpirals>(v, "Compute Shader");
                add<ResolutionPresets::L1>(v, "Resolution");
                add<ResolutionPresets::L2>(v, "Resolution");
                add<ResolutionPresets::L3>(v, "Resolution");
                add<ResolutionPresets::L4>(v, "Resolution");
                add<ResolutionPresets::L5>(v, "Resolution");
                return v;
            }();
            return list;
        }
    } // namespace

    std::vector<PresetCatalog::Group> PresetCatalog::groups() {
        std::vector<Group> result;
        for (const auto &e: entries()) {
            if (result.empty() || result.back().name != e.group) {
                result.push_back({e.group, {}});
            }
            result.back().presets.push_back(e.name);
        }
        return result;
    }

    bool PresetCatalog::apply(const std::string_view group, const std::string_view preset, Settings &settings,
                              uint32_t &windowWidth, uint32_t &windowHeight) {
        for (const auto &e: entries()) {
            if (e.group == group && e.name == preset) {
                e.apply(settings, windowWidth, windowHeight);
                return true;
            }
        }
        return false;
    }
} // namespace merutilm::rff2

//
// Modified by Opus 5.5 on 2026-11-22, 2026-11-23
// Modified by Gemini 4 Neon on 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-27, 2026-11-28, 2026-11-30, 2026-12-01
//

// RFF-headless: computes an RFF dynamic map (.rfm) on the CPU or GPU without a window, swapchain, ImGui or file dialogs.

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gmp.h>

#include "../app/ComputeShaderRenderManager.hpp"
#include "../constants/FractalConstants.hpp"
#include "../constants/RenderConstants.hpp"
#include "../data/ApproxTableBuffer.h"
#include "../io/RFFBinary.hpp"
#include "../io/RFFDynamicMapBinary.hpp"
#include "../io/RFFLocationBinary.hpp"
#include "../io/RFFReferenceBinary.hpp"
#include "../io/RFFSettingsText.hpp"
#include "../mb/MB2RenderSetup.hpp"
#include "../mb/Perturbator.h"
#include "../parallel/ParallelArrayDispatcher.h"
#include "../parallel/ParallelRenderState.h"
#include "../preset/DefaultSettings.hpp"
#include "../preset/PresetCatalog.hpp"
#include "../util/Utilities.h"
#include "../vulkan/CPCIterate.hpp"
#include "../vulkan/CPCPrepareIndirect.hpp"
#include "../vulkan/desc/SharedDescriptorManager.hpp"
#include "../vulkan/desc/SharedDescriptorTemplate.hpp"
#include "vulkan-helper/engine/Engine.hpp"
#include "vulkan-helper/engine/executor/ScopedCommandBufferExecutor.hpp"
#include "vulkan-helper/engine/executor/ScopedPipelineBarrierRecorder.hpp"
#include "vulkan-helper/util/BufferImageContextUtils.hpp"
#include "vulkan-helper/util/DescriptorUpdater.hpp"

namespace merutilm::rff2 {
    namespace {

        constexpr auto USAGE = R"(usage:
  RFF-headless [inputs] --output <out.rfm> [--monitor <dir>] [options]   compute a map
  RFF-headless [inputs] --describe                                       print the resolved settings as JSON
  RFF-headless [inputs] --write-settings <out.rfc>                       save the resolved settings

Computes the iteration map on the CPU or GPU (Compute Shader), matching the RFF GUI.
Settings are resolved in this order: GUI defaults or --settings, then each --preset, then each --set.
The location is resolved from GUI defaults or --location, then --real/--imag/--log-zoom/--max-iteration.

inputs:
  --settings <file.rfc>         calculation settings saved by RFF_Ultra (File > Save Settings)
  --preset <group>=<name>       apply a GUI preset, e.g. "Approximation=Ultra Fast" (see --describe)
  --set <key>=<value>           set one settings key, e.g. "fractal.bailout=2.1" (keys as in .rfc)
  --location <file.rfl>         location saved by RFF
  --real <decimal> --imag <decimal> --log-zoom <number> --max-iteration <integer>
  --reference <file.rfr>        reuse a reference orbit saved by RFF_Ultra instead of computing it
  --keep-location               with --reference, keep the CLI location/log-zoom instead of the reference's

options:
  --save-reference <file.rfr>   save the reference orbit used for this map
  --monitor <dir>               write status.json there; create 'request' for a preview.rfm, 'stop' to cancel
  --preview-size <n>            longest side of preview.rfm in pixels (default 1024)
  --threads <n>                 worker threads (default: hardware threads - 1)
  --allow-large-memory          allow tables larger than 16 GiB without asking
  --help                        show this help
)";

        struct Options {
            std::optional<std::filesystem::path> settings;
            std::vector<std::pair<std::string, std::string>> presets;
            std::vector<std::pair<std::string, std::string>> sets;
            std::optional<std::filesystem::path> location;
            std::optional<std::string> real;
            std::optional<std::string> imag;
            std::optional<double> logZoom;
            std::optional<std::string> maxIteration;
            std::optional<std::filesystem::path> reference;
            std::optional<std::filesystem::path> output;
            std::optional<std::filesystem::path> saveReference;
            std::optional<std::filesystem::path> writeSettings;
            std::optional<std::filesystem::path> monitor;
            uint32_t previewSize = 1024;
            std::optional<uint32_t> threads;
            bool describe = false;
            bool allowLargeMemory = false;
            bool keepLocation = false;
        };

        // Settings and location after defaults, files and overrides are applied.
        struct Resolved {
            Settings settings;
            uint32_t windowWidth = 0;
            uint32_t windowHeight = 0;
            uint16_t iterationWidth = 0;
            uint16_t iterationHeight = 0;
            std::string real;
            std::string imag;
            double logZoom = 0;
            itt::ptb maxIteration = 0;
        };

        ParallelRenderState *activeState = nullptr;

        void onSignal(int) {
            if (activeState)
                activeState->interrupt();
        }

        template<typename... Args>
        void info(std::format_string<Args...> fmt, Args &&...args) {
            std::cout << std::format(fmt, std::forward<Args>(args)...) << std::endl;
        }

        template<typename... Args>
        void fail(std::format_string<Args...> fmt, Args &&...args) {
            std::cerr << "error: " << std::format(fmt, std::forward<Args>(args)...) << std::endl;
        }

        double now() {
            using namespace std::chrono;
            return duration<double>(steady_clock::now().time_since_epoch()).count();
        }

        std::string jsonString(const std::string_view v) {
            std::string out = "\"";
            for (const char c: v) {
                switch (c) {
                    case '"': out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\n': out += "\\n"; break;
                    case '\r': out += "\\r"; break;
                    case '\t': out += "\\t"; break;
                    default:
                        if (static_cast<unsigned char>(c) < 0x20) {
                            out += std::format("\\u{:04x}", static_cast<unsigned>(c));
                        } else {
                            out += c;
                        }
                }
            }
            return out + "\"";
        }

        template<typename T>
        bool parseNumber(const std::string_view text, T &out) {
            const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
            return ec == std::errc() && ptr == text.data() + text.size();
        }

        std::optional<std::pair<std::string, std::string>> splitPair(const std::string &v) {
            const auto eq = v.find('=');
            if (eq == std::string::npos || eq == 0)
                return std::nullopt;
            return std::pair{v.substr(0, eq), v.substr(eq + 1)};
        }

        // Same check as the GUI Real/Imag fields (FnFractal): a base-10 GMP float smaller than MAX_LOC_LEN.
        bool isValidCoordinate(const std::string &text) {
            mpf_t t;
            mpf_init(t);
            bool ok = mpf_set_str(t, text.c_str(), 10) == 0;
            if (ok) {
                mpf_abs(t, t);
                ok = mpf_cmp_d(t, Constants::Fractal::MAX_LOC_LEN) < 0;
            }
            mpf_clear(t);
            return ok;
        }

        bool isDigits(const std::string_view v) {
            return !v.empty() && v.find_first_not_of("0123456789") == std::string_view::npos;
        }

        std::optional<Options> parseArgs(const int argc, char **argv) {
            Options o;
            for (int i = 1; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "--help" || a == "-h") {
                    std::cout << USAGE;
                    std::exit(0);
                }
                if (a == "--describe") {
                    o.describe = true;
                    continue;
                }
                if (a == "--allow-large-memory") {
                    o.allowLargeMemory = true;
                    continue;
                }
                if (a == "--keep-location") {
                    o.keepLocation = true;
                    continue;
                }
                if (i + 1 >= argc) {
                    fail("{} needs a value", a);
                    return std::nullopt;
                }
                const std::string v = argv[++i];
                if (a == "--settings") {
                    o.settings = v;
                } else if (a == "--preset" || a == "--set") {
                    const auto p = splitPair(v);
                    if (!p) {
                        fail("{} needs <name>=<value>, got '{}'", a, v);
                        return std::nullopt;
                    }
                    (a == "--preset" ? o.presets : o.sets).push_back(*p);
                } else if (a == "--location") {
                    o.location = v;
                } else if (a == "--real") {
                    o.real = v;
                } else if (a == "--imag") {
                    o.imag = v;
                } else if (a == "--log-zoom") {
                    double z = 0;
                    if (!parseNumber(v, z)) {
                        fail("--log-zoom must be a number");
                        return std::nullopt;
                    }
                    o.logZoom = z;
                } else if (a == "--max-iteration") {
                    o.maxIteration = v;
                } else if (a == "--reference") {
                    o.reference = v;
                } else if (a == "--output") {
                    o.output = v;
                } else if (a == "--save-reference") {
                    o.saveReference = v;
                } else if (a == "--write-settings") {
                    o.writeSettings = v;
                } else if (a == "--monitor") {
                    o.monitor = v;
                } else if (a == "--preview-size" || a == "--threads") {
                    uint32_t n = 0;
                    if (!parseNumber(v, n) || n == 0) {
                        fail("{} must be a positive number", a);
                        return std::nullopt;
                    }
                    if (a == "--threads") {
                        o.threads = n;
                    } else {
                        o.previewSize = n;
                    }
                } else {
                    fail("unknown option {}", a);
                    return std::nullopt;
                }
            }
            if (!o.describe && !o.output && !o.writeSettings) {
                std::cerr << USAGE;
                return std::nullopt;
            }
            return o;
        }

        std::optional<Resolved> resolve(const Options &opt) {
            Resolved r;
            r.settings = DefaultSettings::generate();
            r.windowWidth = DefaultSettings::WINDOW_WIDTH;
            r.windowHeight = DefaultSettings::WINDOW_HEIGHT;

            std::string error;
            if (opt.settings) {
                const auto loaded = RFFSettingsText::importFile(*opt.settings, r.settings, error);
                if (!loaded) {
                    fail("{}: {}", opt.settings->string(), error);
                    return std::nullopt;
                }
                r.settings = loaded->settings;
                r.windowWidth = loaded->windowWidth;
                r.windowHeight = loaded->windowHeight;
            }
            for (const auto &[group, name]: opt.presets) {
                if (!PresetCatalog::apply(group, name, r.settings, r.windowWidth, r.windowHeight)) {
                    fail("unknown preset '{}={}' (see --describe)", group, name);
                    return std::nullopt;
                }
            }
            for (const auto &[key, value]: opt.sets) {
                if (!RFFSettingsText::setValue(r.settings, r.windowWidth, r.windowHeight, key, value, error)) {
                    fail("--set: {}", error);
                    return std::nullopt;
                }
            }

            const float clarity = r.settings.render.display.clarityMultiplier;
            const float iw = static_cast<float>(r.windowWidth) * clarity;
            const float ih = static_cast<float>(r.windowHeight) * clarity;
            if (!(iw >= 1 && ih >= 1 && iw <= 65535 && ih <= 65535)) {
                fail("window {}x{} at clarity {} gives an iteration buffer outside 1-65535 pixels", r.windowWidth,
                     r.windowHeight, clarity);
                return std::nullopt;
            }
            r.iterationWidth = MB2RenderSetup::iterationBufferLength(r.windowWidth, clarity);
            r.iterationHeight = MB2RenderSetup::iterationBufferLength(r.windowHeight, clarity);

            if (opt.location) {
                if (!std::filesystem::is_regular_file(*opt.location)) {
                    fail("file not found: {}", opt.location->string());
                    return std::nullopt;
                }
                const auto location = RFFBinary::importFile<RFFLocationBinary>(*opt.location);
                r.real = location.real;
                r.imag = location.imag;
                r.logZoom = location.logZoom;
                r.maxIteration = location.maxIteration;
            } else {
                const auto &center = r.settings.fractal.reference.center;
                r.real = center.real.to_string();
                r.imag = center.imag.to_string();
                r.logZoom = r.settings.fractal.general.logZoom;
                r.maxIteration = r.settings.fractal.perturb.maxIteration;
            }
            if (opt.real)
                r.real = *opt.real;
            if (opt.imag)
                r.imag = *opt.imag;
            if (opt.logZoom)
                r.logZoom = *opt.logZoom;
            if (opt.maxIteration) {
                if (!isDigits(*opt.maxIteration)) {
                    fail("--max-iteration must be a non-negative integer");
                    return std::nullopt;
                }
                r.maxIteration = itt::strtou128(*opt.maxIteration);
            }
            if (!isValidCoordinate(r.real) || !isValidCoordinate(r.imag)) {
                fail("real and imag must be decimal numbers with an absolute value below {}",
                     Constants::Fractal::MAX_LOC_LEN);
                return std::nullopt;
            }
            if (!(r.logZoom >= Constants::Fractal::ZOOM_MIN)) {
                fail("log zoom must be at least {}", Constants::Fractal::ZOOM_MIN);
                return std::nullopt;
            }
            return r;
        }

        void printDescription(const Resolved &r, const uint32_t threads) {
            std::string out = "{\n";
            out += std::format("  \"settings_format\": {},\n", jsonString(RFFSettingsText::FORMAT));
            out += std::format("  \"settings_version\": {},\n", RFFSettingsText::VERSION);
            out += "  \"settings\": {\n";
            const auto pairs = RFFSettingsText::toPairs(r.settings, r.windowWidth, r.windowHeight);
            for (size_t i = 0; i < pairs.size(); ++i) {
                out += std::format("    {}: {}{}\n", jsonString(pairs[i].first), jsonString(pairs[i].second),
                                   i + 1 < pairs.size() ? "," : "");
            }
            out += "  },\n";
            out += std::format("  \"location\": {{\"real\": {}, \"imag\": {}, \"log_zoom\": {}, \"max_iteration\": {}}},\n",
                               jsonString(r.real), jsonString(r.imag), jsonString(std::format("{}", r.logZoom)),
                               jsonString(itt::u128tostr(r.maxIteration)));
            out += std::format("  \"iteration\": {{\"width\": {}, \"height\": {}}},\n", r.iterationWidth,
                               r.iterationHeight);
            out += std::format("  \"threads\": {},\n", threads);
            out += "  \"presets\": [\n";
            const auto groups = PresetCatalog::groups();
            for (size_t g = 0; g < groups.size(); ++g) {
                out += std::format("    {{\"group\": {}, \"presets\": [", jsonString(groups[g].name));
                for (size_t p = 0; p < groups[g].presets.size(); ++p) {
                    out += (p ? ", " : "") + jsonString(groups[g].presets[p]);
                }
                out += std::format("]}}{}\n", g + 1 < groups.size() ? "," : "");
            }
            out += "  ]\n}\n";
            std::cout << out;
        }

        // Status and preview files for a notebook: status.json, preview.rfm on 'request', cancel on 'stop'.
        class Monitor {
            std::filesystem::path dir;
            uint32_t previewSize;
            ParallelRenderState &state;
            double start = now();
            std::mutex mutex;
            std::string phase = "starting";
            std::optional<double> progress;
            std::string detail;
            std::string error;
            // Pixel results for previews; written with atomic_ref by workers while the map is being computed.
            std::vector<float> *pixels = nullptr;
            uint16_t width = 0;
            uint16_t height = 0;
            double logZoom = 0;
            itt::ptb period = 0;
            itt::ptb maxIteration = 0;
            std::jthread thread;

            void writeStatusUnsafe(const bool previewWritten) {
                std::string out = "{";
                out += std::format("\"phase\": {}, ", jsonString(phase));
                out += progress ? std::format("\"progress\": {:.3f}, ", *progress) : "\"progress\": null, ";
                out += std::format("\"detail\": {}, ", jsonString(detail));
                out += std::format("\"elapsed\": {:.3f}, ", now() - start);
                out += std::format("\"width\": {}, \"height\": {}, ", width, height);
                out += std::format("\"preview\": {}, ", previewWritten ? "true" : "false");
                out += std::format("\"error\": {}", jsonString(error));
                out += "}\n";
                const auto tmp = dir / "status.json.tmp";
                {
                    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                    f << out;
                }
                std::error_code ec;
                std::filesystem::rename(tmp, dir / "status.json", ec);
            }

            bool writePreviewUnsafe() {
                if (pixels == nullptr || width == 0 || height == 0)
                    return false;
                const uint32_t longest = std::max(width, height);
                const auto pw = static_cast<uint16_t>(std::max<uint32_t>(1, longest > previewSize ? width * previewSize / longest : width));
                const auto ph = static_cast<uint16_t>(std::max<uint32_t>(1, longest > previewSize ? height * previewSize / longest : height));
                std::vector<itt::IterDD> sampled(static_cast<size_t>(pw) * ph);
                for (uint32_t y = 0; y < ph; ++y) {
                    const uint32_t sy = y * height / ph;
                    for (uint32_t x = 0; x < pw; ++x) {
                        const uint32_t sx = x * width / pw;
                        sampled[static_cast<size_t>(y) * pw + x] = itt::IterDD::fromDouble(
                                static_cast<double>(std::atomic_ref((*pixels)[static_cast<size_t>(sy) * width + sx])
                                                            .load(std::memory_order_relaxed)));
                    }
                }
                const auto tmp = dir / "preview.rfm.tmp";
                RFFBinary::exportFile(RFFDynamicMapBinary(logZoom, period, maxIteration, std::move(sampled), pw, ph), tmp);
                std::error_code ec;
                std::filesystem::rename(tmp, dir / "preview.rfm", ec);
                return !ec;
            }

            void loop(const std::stop_token &stop) {
                while (!stop.stop_requested()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    std::error_code ec;
                    if (std::filesystem::exists(dir / "stop", ec)) {
                        std::filesystem::remove(dir / "stop", ec);
                        state.interrupt();
                    }
                    if (std::filesystem::exists(dir / "request", ec)) {
                        std::scoped_lock lock(mutex);
                        writeStatusUnsafe(writePreviewUnsafe());
                        std::filesystem::remove(dir / "request", ec);
                    }
                }
            }

        public:
            Monitor(std::filesystem::path dir, const uint32_t previewSize, ParallelRenderState &state) :
                dir(std::move(dir)), previewSize(previewSize), state(state) {
                std::error_code ec;
                std::filesystem::remove(this->dir / "request", ec);
                std::filesystem::remove(this->dir / "stop", ec);
                std::filesystem::remove(this->dir / "preview.rfm", ec);
                {
                    std::scoped_lock lock(mutex);
                    writeStatusUnsafe(false);
                }
                thread = std::jthread([this](const std::stop_token &stop) { loop(stop); });
            }

            ~Monitor() {
                thread.request_stop();
                thread.join();
            }

            Monitor(const Monitor &) = delete;
            Monitor &operator=(const Monitor &) = delete;

            void setPhase(std::string name, std::optional<double> p = std::nullopt, std::string d = {}) {
                std::scoped_lock lock(mutex);
                phase = std::move(name);
                progress = p;
                detail = std::move(d);
                writeStatusUnsafe(false);
            }

            void setProgress(const std::optional<double> p, std::string d) {
                std::scoped_lock lock(mutex);
                progress = p;
                detail = std::move(d);
            }

            void attachPixels(std::vector<float> &values, const uint16_t w, const uint16_t h, const double z,
                              const itt::ptb p, const itt::ptb m) {
                std::scoped_lock lock(mutex);
                pixels = &values;
                width = w;
                height = h;
                logZoom = z;
                period = p;
                maxIteration = m;
            }

            void setMaxIteration(const itt::ptb m) {
                std::scoped_lock lock(mutex);
                maxIteration = m;
            }

            void finish(std::string name, std::string err = {}) {
                std::scoped_lock lock(mutex);
                phase = std::move(name);
                progress = phase == "done" ? std::optional(100.0) : std::nullopt;
                error = std::move(err);
                writeStatusUnsafe(writePreviewUnsafe());
                pixels = nullptr;
            }
        };

        // Detaches the headless window context after waiting for the device to finish.
        struct HeadlessWindowGuard {
            vkh::Engine &engine;
            vkh::WindowContext &wc;
            uint32_t id;

            HeadlessWindowGuard(vkh::Engine &engine, const VkExtent2D extent, const uint32_t id = 0) :
                engine(engine), wc(engine.attachHeadlessWindowContext(extent, id)), id(id) {}

            ~HeadlessWindowGuard() {
                engine.getCore().getLogicalDevice().waitDeviceIdle();
                engine.detachWindowContext(id);
            }

            HeadlessWindowGuard(const HeadlessWindowGuard &) = delete;
            HeadlessWindowGuard &operator=(const HeadlessWindowGuard &) = delete;
        };

        // Runs the compute shader batch loop in a headless Vulkan context, matching RFF2::fillIterationComputeShader.
        template<Number Num, typename ReportFn>
        bool runComputeGPU(vkh::Engine &engine, vkh::WindowContext &wc, ParallelRenderState &state, const Settings &s,
                           MB2RenderDataBase &renderData, ApproxTableBuffer &approxTableCache,
                           const uint16_t width, const uint16_t height, std::vector<itt::IterDD> &iterations,
                           std::vector<float> &preview, Monitor *monitor, ReportFn &&report) {
            using namespace SharedDescriptorTemplate;
            using namespace SharedDescriptorManager;

            auto &layoutRepo = *engine.getGlobalRepositories().getRepository<vkh::GlobalDescriptorSetLayoutRepo>();
            auto &descRepo = *wc.getWindowLocalRepositories().getRepository<vkh::WindowLocalDescriptorRepo>();

            auto queue = vkh::DescriptorUpdater::createQueue();
            auto &iterDesc = descRepo.pick(vkh::DescriptorTemplate::from<DescRenderMetaIterationVariant>(),
                                           engine.getSharedResource(), layoutRepo);
            auto &batchDesc = descRepo.pick(vkh::DescriptorTemplate::from<DescBatchResult>(),
                                            engine.getSharedResource(), layoutRepo);
            for (uint32_t i = 0; i < engine.getCore().getPhysicalDeviceLoader().getMaxFramesInFlight(); ++i) {
                iterDesc.queue(queue, i, {}, {});
                batchDesc.queue(queue, i, {}, {});
            }
            vkh::DescriptorUpdater::write(wc.core.getLogicalDevice().getLogicalDeviceHandle(), queue);

            DescManagerIteration renderMetaIteration(wc, iterDesc);
            DescManagerBatchResult batchResult(wc, batchDesc);
            ComputeShaderRenderManager computeManager(wc);

            std::vector<std::unique_ptr<vkh::PipelineConfigurator>> configurators;
            auto *target =
                    vkh::ComputePipelineConfigurator::createComputePipeline<CPCIterate<Num>>(configurators, engine, wc);
            auto *prepareIndirect =
                    vkh::ComputePipelineConfigurator::createComputePipeline<CPCPrepareIndirect>(configurators, engine,
                                                                                                wc);
            for (const auto &cfg: configurators) {
                cfg->pipelineInitialized();
            }

            const VkExtent2D extent{.width = width, .height = height};
            vkh::CommandPool &commandPool = *computeManager.commandPool;

            batchResult.resizeBatchResultBuffer(commandPool, width, height);
            renderMetaIteration.resetIterationBuffer(commandPool, width, height);
            target->setExtent(extent);
            target->resizeWriteBuffer(commandPool, width, height);

            auto &tableData = approxTableCache.mpaTable;
            auto &mapperData = approxTableCache.flattenIndexMapper;
            const auto *typedRenderData = dynamic_cast<const MB2RenderData<Num> *>(&renderData);
            if (!typedRenderData || !typedRenderData->reference)
                return false;
            const auto *typedRef = typedRenderData->reference.get();
            const MPAInfo *mpaInfo = (typedRenderData->table && typedRenderData->table->data.buffer)
                                             ? &typedRenderData->table->data.info
                                             : nullptr;
            const ATInfo<Num> *atInfo = (typedRenderData->table && typedRenderData->table->data.buffer)
                                                ? &typedRenderData->table->atInfo
                                                : nullptr;

            const bool bypassMpa = renderData.getPerturbator() && renderData.getPerturbator()->bypassMpa;
            const bool baseIgnoreMpa = s.render.computeShader.completelyIgnoreMpa || bypassMpa;
            target->setMPAIgnore(baseIgnoreMpa);
            target->setBatchSize(Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE);
            target->clearWriteBuffer(commandPool);
            target->setMeta(s.fractal, s.render, typedRef->getCompressedArray(), typedRef->getCompressor(),
                            typedRef->longestPeriod(), static_cast<complex<Num>>(renderData.getPerturbator()->off),
                            s.fractal.perturb.maxIteration, renderData.getPerturbator()->dcMax,
                            mpaInfo, atInfo, tableData, mapperData, commandPool,
                            renderData.getPerturbator()->zoomedOutMpaGuard);

            if (state.interruptRequested()) {
                wc.core.getLogicalDevice().waitDeviceIdle();
                return false;
            }

            const vkh::BufferContext &iterResultCtx = renderMetaIteration.getResultIterationBuffer();
            const vkh::BufferContext &batchResultCtx = batchResult.getBatchResultBuffer();
            const vkh::BufferContext &activeCtrlCtx = batchResult.getActiveCtrlBuffer();
            const vkh::BufferContext &activeQueueACtx = batchResult.getActiveQueueABuffer();
            const vkh::BufferContext &activeQueueBCtx = batchResult.getActiveQueueBBuffer();
            const vkh::BufferContext &indirectDispatchCtx = batchResult.getIndirectDispatchBuffer();
            computeManager.tryCreateOrResizeTransferDstBuffer(iterResultCtx, extent);

            const vkh::BufferContext &dstCtrlBuffer = computeManager.dstCtrlBuffer;
            const vkh::BufferContext &dstIterBuffer = computeManager.dstIterBuffer;

            struct ActiveQueueCtrl {
                uint32_t mode;
                uint32_t parity;
                uint32_t inCount;
                uint32_t outCount;
                uint32_t reserved0;
                uint32_t workCursor;
                uint32_t batchSize;
                uint32_t done;
                uint32_t totalBatchItersLo;
                uint32_t totalBatchItersHi;
                uint32_t subbatchesRun;
                uint32_t allowedGlitch;
                uint32_t maxBatchSize;
                uint32_t persistentGroups;
                uint32_t doubleOnChain;
                uint32_t autoExtendHold;
                uint32_t escapedCount;
                uint32_t escapedLateCount;
                uint32_t interiorCount;
                uint32_t hitMaxCount;
            };
            static_assert(sizeof(ActiveQueueCtrl) == 80);

            constexpr uint32_t PERSISTENT_GROUPS = 512u;
            constexpr uint32_t MAX_BATCH_SIZE = Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE * (1u << 26);

            const uint32_t tilesX = (width + 15u) >> 4u;
            const uint32_t tilesY = (height + 15u) >> 4u;
            const uint32_t pixelCount = static_cast<uint32_t>(width) * height;
            const uint32_t maxChainCount = pixelCount > 2000000u ? 2u : 4u;
            uint32_t glitches = pixelCount;
            uint32_t mode = 0;
            uint32_t parity = 0;
            uint32_t inCount = 0;
            uint32_t batchSize = Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE;
            uint32_t chainCount = maxChainCount;
            bool doubleOnChain = true;
            uint32_t totalBatchesRun = 0;
            itt::ptb currentBatchIteration = 0;
            bool prevIgnoreMpa = baseIgnoreMpa;
            bool ranAnyBatch = false;
            bool iterCopiedUpToDate = false;
            auto lastPreviewCopy = std::chrono::high_resolution_clock::now();

            const bool autoExtendEnabled =
                    s.fractal.perturb.autoExtendMaxIteration && !s.fractal.perturb.absoluteIterationMode;
            const uint16_t maxExtensions = std::clamp<uint16_t>(s.fractal.perturb.autoExtendMaxSteps, 1u, 30u);
            const double escapeThresholdPct =
                    std::clamp<double>(s.fractal.perturb.autoExtendEscapePercent, 0.0001, 50.0);
            itt::ptb currentMaxIter = s.fractal.perturb.maxIteration;
            uint16_t extensionsDone = 0;
            bool autoExtendHold = autoExtendEnabled;
            bool needMaxIterUpload = false;
            uint64_t totalEscaped = 0;
            uint64_t roundEscapedLate = 0;
            uint64_t pausedAtMax = 0;

            for (uint32_t sub = 0; glitches > s.render.computeShader.allowedGlitchPixelCount; ++sub) {
                if (state.interruptRequested())
                    break;

                computeManager.fence->waitAndReset();
                const auto actualTime = std::chrono::high_resolution_clock::now();
                // Transfer full iteration buffer during batching only when monitor preview is active and due.
                const bool copyIterNow =
                        !preview.empty() &&
                        ((sub == 0) ||
                         (std::chrono::duration<double>(actualTime - lastPreviewCopy).count() >= 0.5));

                uint32_t subChainCount = chainCount;
                const uint32_t autoMpa = s.render.computeShader.automaticAcceptMpaBatches;
                if (!prevIgnoreMpa && autoMpa != 0u) {
                    const uint32_t untilSwitch = totalBatchesRun <= autoMpa ? (autoMpa - totalBatchesRun + 1u) : 1u;
                    subChainCount = std::min(subChainCount, untilSwitch);
                }

                const ActiveQueueCtrl ctrlInit{
                        .mode = mode,
                        .parity = parity,
                        .inCount = inCount,
                        .outCount = 0u,
                        .reserved0 = 0u,
                        .workCursor = 0u,
                        .batchSize = batchSize,
                        .done = 0u,
                        .totalBatchItersLo = 0u,
                        .totalBatchItersHi = 0u,
                        .subbatchesRun = 0u,
                        .allowedGlitch = s.render.computeShader.allowedGlitchPixelCount,
                        .maxBatchSize = MAX_BATCH_SIZE,
                        .persistentGroups = PERSISTENT_GROUPS,
                        .doubleOnChain = doubleOnChain ? 1u : 0u,
                        .autoExtendHold = autoExtendHold ? 1u : 0u,
                        .escapedCount = 0u,
                        .escapedLateCount = 0u,
                        .interiorCount = 0u,
                        .hitMaxCount = 0u,
                };

                {
                    const vkh::CommandBuffer &commandBuffer = *computeManager.commandBuffer;
                    const vkh::Fence &fence = *computeManager.fence;
                    const VkCommandBuffer cbh = commandBuffer.getCommandBufferHandle();

                    const vkh::ScopedCommandBufferExecutor executor(wc, commandBuffer, fence, VK_NULL_HANDLE,
                                                                    VK_NULL_HANDLE);

                    if (needMaxIterUpload) {
                        target->cmdUpdateMaxIteration(cbh, currentMaxIter);
                        needMaxIterUpload = false;
                    }

                    vkCmdUpdateBuffer(cbh, activeCtrlCtx.buffer, 0, sizeof(ctrlInit), &ctrlInit);
                    {
                        vkh::ScopedPipelineBarrierRecorder spr(cbh);
                        spr.cmdBufferMemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                   activeCtrlCtx.buffer, 0, activeCtrlCtx.bufferSize,
                                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }

                    if (mode == 0u && target->isTileSaEnabled()) {
                        target->cmdDispatchTileSA(cbh, 0);
                    }

                    // Launch bounded persistent workers that dynamically refill per subgroup (Aila & Laine, HPG 2009; Tzeng et al., HPG 2010).
                    const uint32_t workGroups = mode == 1u ? ((inCount + 255u) / 256u) : (tilesX * tilesY);
                    const uint32_t dispatchGroups = std::min(PERSISTENT_GROUPS, workGroups);
                    target->cmdDispatchCount(cbh, 0, dispatchGroups * 256u, {});

                    // Chain subsequent sub-batches on the GPU via vkCmdDispatchIndirect to avoid per-batch CPU sync.
                    for (uint32_t k = 1u; k < subChainCount; ++k) {
                        {
                            vkh::ScopedPipelineBarrierRecorder spr(cbh);
                            spr.cmdBufferMemoryBarrier(
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, iterResultCtx.buffer, 0,
                                    iterResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            spr.cmdBufferMemoryBarrier(
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, batchResultCtx.buffer, 0,
                                    batchResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            spr.cmdBufferMemoryBarrier(
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, activeCtrlCtx.buffer, 0,
                                    activeCtrlCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            spr.cmdBufferMemoryBarrier(
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, activeQueueACtx.buffer, 0,
                                    activeQueueACtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            spr.cmdBufferMemoryBarrier(
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, activeQueueBCtx.buffer, 0,
                                    activeQueueBCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            spr.cmdBufferMemoryBarrier(
                                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_SHADER_WRITE_BIT, indirectDispatchCtx.buffer, 0,
                                    indirectDispatchCtx.bufferSize,
                                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        }
                        prepareIndirect->cmdDispatchCount(cbh, 0, 1u, {});
                        {
                            vkh::ScopedPipelineBarrierRecorder spr(cbh);
                            spr.cmdBufferMemoryBarrier(
                                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                    activeCtrlCtx.buffer, 0, activeCtrlCtx.bufferSize,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                            spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                                                       indirectDispatchCtx.buffer, 0, indirectDispatchCtx.bufferSize,
                                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
                        }
                        target->cmdDispatchIndirect(cbh, 0, indirectDispatchCtx.buffer, 0, {});
                    }

                    {
                        vkh::ScopedPipelineBarrierRecorder spr(cbh);
                        spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                   VK_ACCESS_TRANSFER_READ_BIT, activeCtrlCtx.buffer, 0,
                                                   activeCtrlCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                        if (copyIterNow) {
                            spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                       VK_ACCESS_TRANSFER_READ_BIT, iterResultCtx.buffer, 0,
                                                       iterResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                        }
                    }
                    vkh::BufferImageContextUtils::cmdCopyBuffer(commandBuffer, activeCtrlCtx, dstCtrlBuffer);
                    if (copyIterNow) {
                        vkh::BufferImageContextUtils::cmdCopyBuffer(commandBuffer, iterResultCtx, dstIterBuffer);
                    }
                }

                computeManager.fence->wait();
                ranAnyBatch = true;
                const auto afterWait = std::chrono::high_resolution_clock::now();
                const auto elapsed = std::chrono::duration_cast<std::chrono::duration<float>>(afterWait - actualTime);

                ActiveQueueCtrl ctrlOut{};
                std::memcpy(&ctrlOut, dstCtrlBuffer.mappedMemory, sizeof(ctrlOut));

                uint64_t gpuIters = (static_cast<uint64_t>(ctrlOut.totalBatchItersHi) << 32) |
                                    static_cast<uint64_t>(ctrlOut.totalBatchItersLo);
                uint32_t gpuBatches = ctrlOut.subbatchesRun;
                if (ctrlOut.done == 0u) {
                    gpuIters += ctrlOut.batchSize;
                    gpuBatches += 1u;
                }
                currentBatchIteration += gpuIters;
                totalBatchesRun += gpuBatches;

                totalEscaped += ctrlOut.escapedCount;
                roundEscapedLate += ctrlOut.escapedLateCount;
                pausedAtMax += ctrlOut.hitMaxCount;

                const uint32_t outCount = ctrlOut.outCount;
                glitches = outCount;
                mode = 1u;
                parity = 1u - ctrlOut.parity;
                inCount = outCount;
                batchSize = ctrlOut.batchSize;

                const float prefDur = s.render.computeShader.preferredBatchDuration;
                if (elapsed.count() < prefDur * 0.5f) {
                    batchSize = std::min(batchSize <= MAX_BATCH_SIZE / 2u ? batchSize * 2u : MAX_BATCH_SIZE,
                                         MAX_BATCH_SIZE);
                    chainCount = maxChainCount;
                    doubleOnChain = true;
                } else if (elapsed.count() < prefDur) {
                    batchSize = std::min(batchSize <= MAX_BATCH_SIZE / 2u ? batchSize * 2u : MAX_BATCH_SIZE,
                                         MAX_BATCH_SIZE);
                    chainCount = 1u;
                    doubleOnChain = false;
                } else if (elapsed.count() > prefDur * 2.0f) {
                    batchSize = std::max(Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE, batchSize / 2u);
                    chainCount = 1u;
                    doubleOnChain = false;
                } else {
                    chainCount = 1u;
                    doubleOnChain = false;
                }

                const bool currIgnoreMpa = baseIgnoreMpa || (autoMpa != 0u && totalBatchesRun > autoMpa);
                if (prevIgnoreMpa != currIgnoreMpa) {
                    batchSize = Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE;
                    chainCount = 1u;
                    doubleOnChain = false;
                    target->setMPAIgnore(currIgnoreMpa);
                    prevIgnoreMpa = currIgnoreMpa;
                }

                if (copyIterNow) {
                    std::memcpy(iterations.data(), dstIterBuffer.mappedMemory, dstIterBuffer.bufferSize);
                    if (!preview.empty()) {
                        for (size_t idx = 0; idx < iterations.size(); ++idx) {
                            std::atomic_ref(preview[idx]).store(static_cast<float>(iterations[idx].toDouble()),
                                                                std::memory_order_relaxed);
                        }
                    }
                    lastPreviewCopy = afterWait;
                    iterCopiedUpToDate = true;
                } else {
                    iterCopiedUpToDate = false;
                }

                const double ratio = static_cast<double>(pixelCount - glitches) / static_cast<double>(pixelCount) * 100.0;
                report("GPU Calculation", ratio,
                       std::format("{:.3f}% (batch {}, remaining {}, {}ms)", ratio,
                                   itt::u128tostr(currentBatchIteration), glitches,
                                   static_cast<uint32_t>(elapsed.count() * 1000)));

                // Extend max_iteration in-place when pixels are still actively escaping near the current cap.
                if (glitches <= s.render.computeShader.allowedGlitchPixelCount && autoExtendHold &&
                    pausedAtMax > s.render.computeShader.allowedGlitchPixelCount && extensionsDone < maxExtensions &&
                    currentMaxIter < (~itt::ptb(0))) {
                    const double latePct =
                            static_cast<double>(roundEscapedLate) / static_cast<double>(std::max(1u, pixelCount)) * 100.0;
                    const uint16_t blindCap = std::min<uint16_t>(
                            maxExtensions, s.fractal.perturb.interiorDetectRadiusPower > 0 ? 6u : 3u);
                    const bool blindUnderIter = (totalEscaped * 100ull < static_cast<uint64_t>(pixelCount)) &&
                                                (pausedAtMax * 10ull > static_cast<uint64_t>(pixelCount)) &&
                                                (extensionsDone < blindCap);
                    if (latePct >= escapeThresholdPct || blindUnderIter) {
                        constexpr itt::ptb MAX_U128 = ~itt::ptb(0);
                        const itt::ptb baseStep = currentMaxIter > 0 ? currentMaxIter : itt::ptb(300);
                        currentMaxIter = (baseStep > MAX_U128 / 2) ? MAX_U128 : (baseStep * 2);
                        ++extensionsDone;
                        autoExtendHold = (extensionsDone < maxExtensions) && (currentMaxIter < MAX_U128);
                        needMaxIterUpload = true;
                        renderData.fractalSettings.perturb.maxIteration = currentMaxIter;
                        if (monitor) {
                            monitor->setMaxIteration(currentMaxIter);
                        }
                        mode = 2u;
                        parity = 0u;
                        inCount = 0u;
                        glitches = pixelCount;
                        roundEscapedLate = 0;
                        pausedAtMax = 0;
                        batchSize = std::min(batchSize, Constants::Render::COMPUTE_SHADER_INIT_BATCH_SIZE * 512u);
                        chainCount = 1u;
                        doubleOnChain = false;
                        iterCopiedUpToDate = false;
                        info("Auto-Extend : raising max iteration to {}", itt::u128tostr(currentMaxIter));
                    }
                }
            }

            // Finalize paused/interior pixels (mode 3) and copy final iterations when needed.
            if (ranAnyBatch && !state.interruptRequested() && (autoExtendEnabled || !iterCopiedUpToDate)) {
                computeManager.fence->waitAndReset();
                {
                    const vkh::CommandBuffer &commandBuffer = *computeManager.commandBuffer;
                    const vkh::Fence &fence = *computeManager.fence;
                    const VkCommandBuffer cbh = commandBuffer.getCommandBufferHandle();
                    const vkh::ScopedCommandBufferExecutor executor(wc, commandBuffer, fence, VK_NULL_HANDLE,
                                                                    VK_NULL_HANDLE);
                    if (autoExtendEnabled) {
                        if (needMaxIterUpload) {
                            target->cmdUpdateMaxIteration(cbh, currentMaxIter);
                            needMaxIterUpload = false;
                        }
                        const ActiveQueueCtrl ctrlFinal{.mode = 3u};
                        vkCmdUpdateBuffer(cbh, activeCtrlCtx.buffer, 0, sizeof(ctrlFinal), &ctrlFinal);
                        {
                            vkh::ScopedPipelineBarrierRecorder spr(cbh);
                            spr.cmdBufferMemoryBarrier(VK_ACCESS_TRANSFER_WRITE_BIT,
                                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                       activeCtrlCtx.buffer, 0, activeCtrlCtx.bufferSize,
                                                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                        }
                        const uint32_t dispatchGroups = std::min(PERSISTENT_GROUPS, tilesX * tilesY);
                        target->cmdDispatchCount(cbh, 0, dispatchGroups * 256u, {});
                    }
                    {
                        vkh::ScopedPipelineBarrierRecorder spr(cbh);
                        spr.cmdBufferMemoryBarrier(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                   VK_ACCESS_TRANSFER_READ_BIT, iterResultCtx.buffer, 0,
                                                   iterResultCtx.bufferSize, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
                    }
                    vkh::BufferImageContextUtils::cmdCopyBuffer(commandBuffer, iterResultCtx, dstIterBuffer);
                }
                computeManager.fence->wait();
                std::memcpy(iterations.data(), dstIterBuffer.mappedMemory, dstIterBuffer.bufferSize);
                if (!preview.empty()) {
                    for (size_t idx = 0; idx < iterations.size(); ++idx) {
                        std::atomic_ref(preview[idx]).store(static_cast<float>(iterations[idx].toDouble()),
                                                            std::memory_order_relaxed);
                    }
                }
            }

            wc.core.getLogicalDevice().waitDeviceIdle();
            return !state.interruptRequested();
        }

        int compute(const Options &opt, Resolved r, Monitor *monitor) {
            auto failWith = [&](const int code, const std::string &message) {
                fail("{}", message);
                if (monitor)
                    monitor->finish(code == 2 ? "cancelled" : "failed", message);
                return code;
            };

            if (opt.reference && !std::filesystem::is_regular_file(*opt.reference)) {
                return failWith(1, std::format("file not found: {}", opt.reference->string()));
            }
            // Fail now rather than after a long calculation if the output cannot be written.
            for (const auto &p: {opt.output, opt.saveReference}) {
                if (p && !std::ofstream(*p, std::ios::binary | std::ios::app)) {
                    return failWith(1, std::format("cannot write: {}", p->string()));
                }
            }
            Settings &s = r.settings;
            const bool useGPU = s.render.computeShader.use;
            const bool useFp64 = useGPU && s.render.computeShader.useFp64;

            CachedPodVector::confirmLargeAllocation = [allow = opt.allowLargeMemory](const size_t size) {
                if (!allow)
                    fail("more than {} of memory requested; rerun with --allow-large-memory to permit it",
                         Utilities::formatByte(size));
                return allow;
            };

            s.fractal.general.threads = opt.threads.value_or(std::max(1u, std::thread::hardware_concurrency() - 1));
            s.fractal.reference.reuse = false;
            s.file.autoSaveBackup = false;

            // Same as RFF2::loadLocation followed by RFF2::matchSettingsBeforeCreatingRenderData.
            s.fractal.reference.center = fixed_point_complex(
                    r.real, r.imag, Perturbator::getExp10WithSettings(s.fractal.reference, r.logZoom));
            s.fractal.general.logZoom = r.logZoom;
            s.fractal.perturb.maxIteration = r.maxIteration;
            MB2RenderSetup::matchSettingsBeforeCreatingRenderData(s);

            const uint16_t w = r.iterationWidth;
            const uint16_t h = r.iterationHeight;
            ParallelRenderState &state = *activeState;

            // Keep Vulkan objects ordered so GPU buffers and render data are destroyed before the engine.
            const vkh::ApplicationCreateInfo vkInfo{
                    .version = VK_API_VERSION_1_3, .instanceExtensions = {}, .deviceExtensions = {}, .headless = true};
            std::optional<vkh::Engine> engine;
            std::optional<HeadlessWindowGuard> headlessWindow;
            if (useGPU) {
                try {
                    engine.emplace(vkInfo);
                    const auto &pd = engine->getCore().getPhysicalDeviceLoader();
                    const auto &props = pd.getPhysicalDeviceProperties();
                    const auto &feats = pd.getPhysicalDeviceFeatures();
                    if (!feats.shaderInt64) {
                        return failWith(1, "the selected Vulkan device does not support shaderInt64");
                    }
                    if (useFp64 && !feats.shaderFloat64) {
                        return failWith(1, "the selected Vulkan device does not support shaderFloat64");
                    }
                    info("Vulkan device : {} (shaderInt64={}, shaderFloat64={})", props.deviceName,
                         feats.shaderInt64 != 0, feats.shaderFloat64 != 0);
                    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
                        info("WARNING : CPU Vulkan fallback (e.g. Mesa lavapipe) is in use, not a hardware GPU");
                    }
                    headlessWindow.emplace(*engine, VkExtent2D{.width = w, .height = h}, 0);
                } catch (const std::exception &e) {
                    return failWith(1, std::format("Vulkan initialization failed: {}", e.what()));
                }
            }

            std::optional<ApproxTableBuffer> buffer;
            if (useGPU) {
                buffer.emplace(engine->getCore());
            } else {
                buffer.emplace(nullptr);
            }
            std::unique_ptr<MB2RenderDataBase> renderData;
            const double start = now();
            double lastPrint = 0;
            auto report = [&](const std::string &phase, const std::optional<double> progress, const std::string &detail) {
                if (monitor)
                    monitor->setProgress(progress, detail);
                if (const double t = now(); t - lastPrint >= 5) {
                    lastPrint = t;
                    info("{} : {}", phase, detail);
                }
            };
            std::string currentPhase;
            auto enter = [&](const std::string &phase) {
                if (currentPhase != phase) {
                    currentPhase = phase;
                    if (monitor)
                        monitor->setPhase(phase);
                }
            };
            auto fnRefCalc = [&](const itt::ref p) {
                enter("reference");
                report("Reference", std::nullopt, std::format("Period : {}", Utilities::formatThousands(p)));
            };
            auto fnSeriesApprox = [&](const float p) {
                enter("series_approximation");
                report("Series approximation", p * 100.0, std::format("{:.3f}%", p * 100));
            };
            auto fnCreatingTable = [&](const float p) {
                enter("mpa_table");
                report("MP-Approximation", p * 100.0, std::format("{:.3f}%", p * 100));
            };

            info("Location : log zoom {} / max iteration {}", r.logZoom, itt::u128tostr(r.maxIteration));
            info("Window {}x{} / clarity {} / iteration size {}x{} / mode {}", r.windowWidth, r.windowHeight,
                 s.render.display.clarityMultiplier, w, h, useGPU ? (useFp64 ? "GPU FP64" : "GPU FP32") : "CPU");

            RFFResult result = RFFResult::UNDEFINED;
            try {
                if (opt.reference) {
                    enter("loading_reference");
                    // Same as RFF2::loadReference followed by the reuse branch of RFF2::prepareRenderData.
                    std::optional<RFFReferenceBinary> ref = RFFReferenceBinary::importFile(*opt.reference);
                    if (!ref) {
                        return failWith(1, std::format("cannot load reference: {}", opt.reference->string()));
                    }
                    if (ref->computeShaderUsed != useGPU) {
                        return failWith(
                                1, ref->computeShaderUsed
                                           ? "this reference was made with Compute Shader; enable render.compute_shader.use"
                                           : "this reference was made without Compute Shader; disable render.compute_shader.use");
                    }
                    if (useGPU) {
                        const bool refFp64 = ref->numType == RFFReferenceBinary::NumType::DOUBLE ||
                                             ref->numType == RFFReferenceBinary::NumType::DEX;
                        if (refFp64 != useFp64) {
                            return failWith(1, refFp64
                                                       ? "this reference was made with FP64 Compute Shader; set render.compute_shader.fp64=true"
                                                       : "this reference was made with FP32 Compute Shader; set render.compute_shader.fp64=false");
                        }
                    }
                    const MB2ReferenceBase &base = *ref->reference;
                    if (!opt.keepLocation && base.logZoom != r.logZoom) {
                        info("Note : the reference log zoom {} replaces the location log zoom {}", base.logZoom, r.logZoom);
                    }
                    FractalSettings frt = s.fractal;
                    frt.general.bailout = base.generalSettings.bailout;
                    frt.general.logZoom = base.logZoom;
                    frt.reference.center = base.center;
                    frt.reference.reuse = true;
                    if (!MB2RenderSetup::restoreRenderData(state, frt, useGPU, *buffer, ref->reference, fnSeriesApprox,
                                                           fnCreatingTable, renderData, result)) {
                        return failWith(1, "unknown reference type");
                    }
                    if (result != RFFResult::SUCCESS) {
                        return failWith(2, "reference loading cancelled");
                    }
                    s.fractal.general.bailout = frt.general.bailout;
                    if (!opt.keepLocation) {
                        s.fractal.general.logZoom = frt.general.logZoom;
                        s.fractal.reference.center = frt.reference.center;
                    }
                    s.fractal.reference.reuse = true;

                    const auto &f = s.fractal;
                    const dex dcMax = MB2RenderSetup::calcDcMax(w, h, f.general.logZoom, s.render.display.clarityMultiplier);
                    result = renderData->translate(f.general.logZoom, dcMax, f.perturb, f.reference.center, fnSeriesApprox);
                } else {
                    // Same as the non-reuse branch of RFF2::prepareRenderData.
                    enter("reference");
                    const auto &f = s.fractal;
                    const dex dcMax = MB2RenderSetup::calcDcMax(w, h, f.general.logZoom, s.render.display.clarityMultiplier);
                    const int64_t exp10 = Perturbator::getExp10WithSettings(f.reference, f.general.logZoom);
                    result = MB2RenderSetup::createAppropriateRenderData(state, useGPU, f.general.logZoom, f, *buffer,
                                                                         dcMax, exp10, 0, fnRefCalc, fnSeriesApprox,
                                                                         fnCreatingTable, renderData, useFp64);
                }
            } catch (allocation_cancelled &) {
                return failWith(1, "memory allocation cancelled");
            } catch (allocation_failed &) {
                return failWith(1, "memory allocation failed");
            }
            if (result != RFFResult::SUCCESS) {
                if (state.interruptRequested())
                    return failWith(2, "calculation cancelled");
                return failWith(2, std::format("reference / approximation preparation did not finish (result {})",
                                               static_cast<int>(result)));
            }

            s.fractal = renderData->fractalSettings; // same as RFF2::loadSettingsFromRenderData
            const MB2ReferenceBase &reference = *renderData->getReference();
            info("Reference ready in {} : period {} / length {} / MP-Approx size {}",
                 Utilities::formatTime(now() - start), Utilities::formatThousands(reference.longestPeriod()),
                 Utilities::formatThousands(reference.length()), Utilities::formatThousands(buffer->mpaTable.sizeUsed));

            const itt::ptb mapPeriod = renderData->effectivePeriod > 0
                                               ? renderData->effectivePeriod
                                               : reference.longestPeriod();
            std::vector<itt::IterDD> iterationsDD(static_cast<size_t>(w) * h);
            std::vector<float> preview;
            if (monitor) {
                preview.assign(iterationsDD.size(), 0.0f);
                monitor->attachPixels(preview, w, h, renderData->fractalSettings.general.logZoom,
                                      mapPeriod, renderData->fractalSettings.perturb.maxIteration);
            }
            enter("pixels");
            const double fillStart = now();
            if (useGPU) {
                try {
                    bool ok = false;
                    if (dynamic_cast<FloatMB2RenderData *>(renderData.get())) {
                        info("GPU kernel : float");
                        ok = runComputeGPU<float>(*engine, headlessWindow->wc, state, s, *renderData, *buffer, w, h,
                                                  iterationsDD, preview, monitor, report);
                    } else if (dynamic_cast<FexMB2RenderData *>(renderData.get())) {
                        info("GPU kernel : fex");
                        ok = runComputeGPU<fex>(*engine, headlessWindow->wc, state, s, *renderData, *buffer, w, h,
                                                iterationsDD, preview, monitor, report);
                    } else if (dynamic_cast<DoubleMB2RenderData *>(renderData.get())) {
                        info("GPU kernel : double");
                        ok = runComputeGPU<double>(*engine, headlessWindow->wc, state, s, *renderData, *buffer, w, h,
                                                   iterationsDD, preview, monitor, report);
                    } else if (dynamic_cast<DexMB2RenderData *>(renderData.get())) {
                        info("GPU kernel : dex");
                        ok = runComputeGPU<dex>(*engine, headlessWindow->wc, state, s, *renderData, *buffer, w, h,
                                                iterationsDD, preview, monitor, report);
                    } else {
                        return failWith(1, "unsupported render data type for Compute Shader");
                    }
                    if (!ok && state.interruptRequested()) {
                        return failWith(2, "calculation cancelled");
                    }
                    if (!ok) {
                        return failWith(1, "GPU compute shader failed");
                    }
                } catch (const std::exception &e) {
                    return failWith(1, std::format("GPU compute shader failed: {}", e.what()));
                }
            } else {
                // Same pixel loop as RFF2::fillIterationMultithreaded.
                std::atomic<uint64_t> done = 0;
                const auto dispatcher = ParallelArrayDispatcher<itt::IterDD>(
                        state, iterationsDD, w, h, s.fractal.general.threads, s.render.display.blockSize,
                        [&](SIMDChunk<itt::IterDD> &chunk) {
                            MB2RenderSetup::iterateChunkCPU(*renderData, chunk, w, h, s.fractal.general.logZoom,
                                                            s.render.display.clarityMultiplier, s.render.simd);
                            if (!preview.empty()) {
                                for (uint32_t i = 0; i < chunk.validLen; ++i) {
                                    const size_t index = static_cast<size_t>(chunk.data[i].y) * w + chunk.data[i].x;
                                    std::atomic_ref(preview[index])
                                            .store(static_cast<float>(chunk.data[i].value->toDouble()),
                                                   std::memory_order_relaxed);
                                }
                            }
                            done += chunk.validLen;
                        });
                auto status = std::jthread([&](const std::stop_token &stop) {
                    while (!stop.stop_requested()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        const double ratio =
                                static_cast<double>(done.load()) / static_cast<double>(iterationsDD.size()) * 100;
                        report("Calculation", ratio, std::format("{:.3f}%", ratio));
                    }
                });
                dispatcher.dispatch();
                status.request_stop();
                status.join();
                if (state.interruptRequested()) {
                    return failWith(2, "calculation cancelled");
                }
            }
            info("Calculation done in {}", Utilities::formatTime(now() - fillStart));

            if (monitor)
                monitor->setPhase("saving");
            // Same fields as RFF2::generateMap (v6 stores full 128-bit double-double IterDD per pixel).
            const RFFDynamicMapBinary map(renderData->fractalSettings.general.logZoom, mapPeriod,
                                          renderData->fractalSettings.perturb.maxIteration, std::move(iterationsDD), w, h);
            RFFBinary::exportFile(map, *opt.output);
            info("Saved map : {}", opt.output->string());

            if (opt.saveReference) {
                if (!RFFReferenceBinary::exportFile(reference, renderData->computeShaderUsed, *opt.saveReference)) {
                    return failWith(1, std::format("cannot save reference: {}", opt.saveReference->string()));
                }
                info("Saved reference : {}", opt.saveReference->string());
            }
            if (monitor) {
                // The preview buffer already holds every pixel, so the final preview is complete.
                monitor->finish("done");
            }
            info("Total time : {}", Utilities::formatTime(now() - start));
            return 0;
        }

        int run(const Options &opt) {
            const auto resolved = resolve(opt);
            if (!resolved)
                return 1;
            const uint32_t threads = opt.threads.value_or(std::max(1u, std::thread::hardware_concurrency() - 1));

            if (opt.writeSettings) {
                if (!RFFSettingsText::exportFile(resolved->settings, resolved->windowWidth, resolved->windowHeight,
                                                 *opt.writeSettings)) {
                    fail("cannot write: {}", opt.writeSettings->string());
                    return 1;
                }
                info("Saved settings : {}", opt.writeSettings->string());
            }
            if (opt.describe) {
                printDescription(*resolved, threads);
                return 0;
            }
            if (!opt.output)
                return 0;

            ParallelRenderState state;
            activeState = &state;
            std::signal(SIGINT, onSignal);
            std::signal(SIGTERM, onSignal);

            std::optional<Monitor> monitor;
            if (opt.monitor) {
                std::error_code ec;
                std::filesystem::create_directories(*opt.monitor, ec);
                if (!std::filesystem::is_directory(*opt.monitor)) {
                    fail("cannot create monitor directory: {}", opt.monitor->string());
                    return 1;
                }
                monitor.emplace(*opt.monitor, opt.previewSize, state);
            }
            const int code = compute(opt, *resolved, monitor ? &*monitor : nullptr);
            monitor.reset();
            activeState = nullptr;
            return code;
        }
    } // namespace
} // namespace merutilm::rff2

int main(const int argc, char **argv) {
    merutilm::vkh::logger::dialogs = false;
    const auto opt = merutilm::rff2::parseArgs(argc, argv);
    if (!opt)
        return 1;
    return merutilm::rff2::run(*opt);
}

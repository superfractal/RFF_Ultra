<!-- Modified by Opus 5.5 on 2026-11-21, 2026-11-22, 2026-11-23. -->
<!-- Modified by Gemini 4 Neon on 2026-12-01 -->
<!-- Modified by GPT-6 on 2026-12-24, 2026-12-25 -->
# Project Overview

**RFF_Ultra** is a modified version of **RFF 2.0** by Merutilm (upstream: `Merutilm/RFF-2.0`, GNU GPL v3),
a fast Mandelbrot set renderer built with C++20, the Vulkan API, and GMP. The purpose of this fork is to
run RFF 2.0's heavy work — reference orbits, approximation tables, keyframe maps, and video export — on
Google Colab GPU runtimes (target: **A100**), which have no display.

- **Fast-period-guessing (FPG):** Resolves the current view's maximal period automatically (fixed, not user-editable).
- **Multi-Periodic Approximation (MPA):** Skips directly to the periodic point. **This is NOT BLA** — MPA derives
  its skip levels from the reference orbit's *periodic structure*, not from per-iteration reference magnitude.
  Skip lengths are variable and tied to period levels. Do not refer to it as BLA.
- **Reference Compression:** Compresses the reference and approximation tables, heavily reducing RAM usage and skipping table-creation work.
- **Perturbation Theory:** Perturbators compute pixel values around a high-precision (GMP) reference orbit.

## Colab Port: Goals and Constraints

- **No display.** Colab has no display and the A100 has no display engine. The headless path must not require
  `VK_KHR_swapchain`, a GLFW window, ImGui, or NFD/GTK file dialogs. Paths and settings come from
  command-line arguments or files; results are written to files (`.png`, `.rfm`, `.mp4`, ...).
- **Keep the desktop build working.** The Windows/Linux GUI build must keep compiling and behaving as before.
  Add headless support as a separate CMake target or option, sharing the existing calculation and
  shader code rather than duplicating it.
- **Same result as the GUI.** For the same location and settings, headless output must match the GUI output.
  Do not change algorithms, precision, or defaults as part of the port.
- **Desktop ↔ Colab file exchange.** Files saved by the upstream RFF 2.0 desktop app must load unchanged on
  Colab, and Colab output must open in the desktop app (see File-Format Stability).
- **Vulkan driver on Colab.** NVIDIA's user-space Vulkan libraries are obtained at runtime from NVIDIA's driver
  package whose version matches `nvidia-smi` exactly. Never commit or redistribute NVIDIA driver files. Never
  replace the kernel module or CUDA libraries (`libcuda`, `libnvidia-ml`, ...). Mesa lavapipe (CPU Vulkan) is
  a fallback only; whenever it is in use, say so explicitly in logs and reports.
- **Notebooks** live in `colab/`. They must run top to bottom on a fresh runtime, be safe to re-run, keep
  large outputs in Google Drive rather than the repository, and be committed with outputs cleared.

## Project Structure

**Repository layout:**

- Root - `README.md`, `AGENTS.md`, `LICENSE`, `NOTICE`, `THIRD-PARTY-LICENSE`, and Git settings (`.gitignore`, `.gitattributes`, `.gitmodules`). Keep source code and build files out of the root.
- `pc/` - The desktop app (Windows/Linux GUI): sources, shaders, CMake files, resources, submodules, and build scripts. `pc/` is the CMake source directory (`cmake -S pc ...`).
- `colab/` - The Colab notebook (`RFF_Colab.ipynb`).

**Core (`pc/src/rff2/`):**

- `app/` - GUI application (`RFF2`), menu functions (`Fn*`), video export (`VideoWindow`, `FnVideo`), file dialogs (`IOUtilities`).
- `calc/` - Number types (complex, fixed-point, extended-exponent), math helpers, thread pool.
- `mb/` - Mandelbrot reference generation, perturbators, minibrot locator (`MB2Locator`).
  `MB2RenderSetup.hpp` holds the view math and render-data setup shared by the GUI and `RFF-headless`; change it there so both stay identical.
- `headless/` - `RFF-headless` CLI (CPU or Vulkan GPU), built instead of the GUI with `-DRFF_HEADLESS=ON`.
  GUI defaults (`preset/DefaultSettings`) and the GUI preset list (`preset/PresetCatalog`) are shared C++; the Colab
  notebook must get defaults, presets and validation from `RFF-headless --describe`, never from Python copies.
- `mrthy/` - Multi-Periodic Approximation tables (`MPA*`) and reference compression (`SRPC*`).
- `parallel/` - SIMD chunks and multithreaded rendering.
- `vulkan/` - Graphics/Compute pipelines (`GPC*` graphics, `CPC*` compute): palettes, blurs, blooms, smooth zoom, 3D fractal.
- `io/` - Map, location, shader-settings, and KFR palette files (`RFF*Binary`, `KFRColorLoader`).
- `settings/`, `preset/`, `constants/`, `data/`, `util/` - Settings structures, presets, constants, buffers, utilities.

**Vendored vulkan-helper (`pc/extern/vulkan-helper/`):** Merutilm's Vulkan wrapper (`Merutilm/Vulkan-Helper`,
MIT; `Application`, window, and swapchain handling live here). It is a regular directory, not a submodule:
`LICENSE.txt`, `include/`, and `src/` imported from upstream commit `4809059` (code identical to `b4e62af`, which
upstream RFF 2.0 pins). Keep `LICENSE.txt` unchanged, tag every modified file, and keep changes small so upstream
updates can be merged by diff. When importing a newer upstream commit, record it here and in `NOTICE`.
RFF_Ultra adds a headless mode: `ApplicationCreateInfo::headless` skips GLFW and surfaces when choosing the device,
and `Engine::attachHeadlessWindowContext` creates a `WindowContext` with no window or swapchain (`isHeadless()`, `getExtent()`).
Set `logger::dialogs = false` in headless programs so errors never open a dialog.

**Pinned dependencies (pc/extern/)**

The SHA-256 release repository stores the ImGui and stb pins in `pc/cmake/PinnedDependencies.cmake`.
Keep them in sync with the development gitlinks, which match upstream RFF 2.0.
Never edit these checkouts in place. Changes go to a fork with an updated pin and a commit message explaining why.
Only record pinned revisions, never the dependency files.

- Keep `.gitmodules` intact. In the release tree use `cmake -P pc/cmake/PinnedDependencies.cmake` to prefetch both dependencies over HTTPS.
- `stb_image` comes from the `stb` submodule (`deprecated/stb_image.c` compiled, `stb_image.h` included by
  vulkan-helper). Do not add loose copies of stb files under `pc/extern/`.

**Shaders (`pc/shaders/`):** GLSL in `include/` and `src/`, compiled SPIR-V committed in `out/`, built by
`pc/glsl-compile.sh`. When a shader source changes, recompile and commit the matching `.spv`.

**Other (`pc/`):** `cmake/` (toolchain, build profiles, dependencies), `res/` (icon, fonts), `windows_dependency/`
(Windows runtime DLLs, stored with Git LFS), `cross-compile.sh` (release build script).

## Guidelines

- **Precision:** Perturbation equations are highly sensitive to floating-point drift. *Never* trade precision for speed.
  Do not change floating-point or optimization flags (`pc/cmake/BuildProfiles.cmake`) as a side effect of other work.
- **Memory:** Array compressors are heavily used — storing billions of iterations in memory is prohibitive. Verify rendering stays crisp, free of pixelation or visual glitches.
- **Vulkan:** Descriptor sets, push constants, and pipeline layouts must match exactly between the C++ pipeline configurator, the GLSL shaders, and the compiled `.spv` in `pc/shaders/out/`.
- **Comments:** Keep explanatory comments to a SINGLE line. This does NOT apply to the `// Modified by ...` modification tag.
- **Header history:** Keep existing `Created by`/`Modified by` entries in one block:
  `//`, `Created by` (only if present), contiguous `Modified by` rows, `//`, one blank line,
  then code. Preserve names and creation text; merge repeated modifier names and sort their
  unique dates oldest first. Never invent, drop, or convert entries. Keep license/copyright/
  NOTICE/provenance comments outside the block and unchanged.
- **Binaries in Git:** `*.dll` is tracked with Git LFS (`.gitattributes`). Never commit an LFS pointer text file in place of the real binary.

## License (GNU GPL v3)

RFF 2.0 is licensed under the GNU General Public License v3 (`LICENSE`). This repository is a modified
version of it, and every change made here is released under GPL v3 as well.

- **Preserve existing rights notices.** Leave `LICENSE` unchanged. Preserve existing copyright notices,
  license terms, permission notices and warranty disclaimers in `NOTICE` and `THIRD-PARTY-LICENSE` verbatim.
  Keep upstream copyright and author headers (`Created by Merutilm ...`), the README's original author
  credit and any existing "Uses of AI" section intact.
- **Maintain attribution records.** You may add new notices and correct or expand credits, citations,
  source links and implementation paths in `NOTICE` and `THIRD-PARTY-LICENSE` while preserving the
  rights notices above. Retain credit for all existing contributors and sources.
- **Compatible code only.** New code must be GPL v3 compatible (for example: GPL-3.0, LGPL-3.0, Apache-2.0,
  MIT, BSD, zlib). Do not add code or assets under GPL-2.0-only, non-commercial, no-derivatives, or
  proprietary terms, or with unknown license.
- **Modification notices (GPL v3 §5a).** Every modified file carries a modification notice and a relevant date
  (see Code Modification Tracking). If the historical date is unavailable, state that uncertainty and add
  the current modification or release date.
- **Corresponding Source (GPL v3 §6).** Any distributed binary (a headless executable, a build shared through
  Colab or Drive, a release archive) must be built from a committed, pushed tag, and that tag must be
  stated where the binary is offered. The Corresponding Source includes the build scripts and notebooks used
  to produce it. Build source archives only from a committed tag; never ZIP the working directory because
  ignored folders can contain third-party binaries, headers, and build products.
- **vulkan-helper is MIT.** `Merutilm/Vulkan-Helper` added an MIT `LICENSE.txt` on 2026-11-23 (`4809059`).
  The vendored copy keeps that file; every distributed binary or archive must include its copyright and
  permission notice (see `NOTICE`). Do not import upstream code from before `4809059` without that license file.
- **Third-party binaries and assets.** Before adding any, record its name, origin, and license in `NOTICE` or
  `THIRD-PARTY-LICENSE`. Proprietary components that may not be redistributed (NVIDIA driver files, for
  example) are downloaded by the user at runtime and never committed, packaged, or shared.

## Attribution and Low-Risk Provenance

`NOTICE` is the canonical record for third-party components and named algorithms. Keep it in sync
with source comments whenever shader, palette, noise, hashing, dithering, tone-mapping, or color-space
code is added or changed. When a companion paper corrects an attribution relevant to the renderer,
update the corresponding entry in `NOTICE`. Distinguish code used in the renderer from research
background, comparisons, future work and inputs used only for benchmarks.

- Find the earliest practical original source and its actual license before adapting a distinctive
  formula or constant set. Do not infer the license from a hosting site's default terms.
- Put a one-line source/author/license comment beside recognizable implementations. Add a matching
  `NOTICE` acknowledgement when the technique has a named author or publication.
- Generic textbook operations normally need no attribution. Still record a source if code or
  distinctive constants were actually copied.
- Mathematical or very short idioms can be low copyright risk without being provenance-free. Record
  the known origin when practical, and replace an uncertain implementation with a clearly licensed one
  when that is cheap.
- When third-party-derived material is duplicated between implementations or documentation, keep an
  attribution at each primary implementation or add an explicit pointer to `NOTICE`.
- Use technical names only to identify implemented functionality, distinguish approximations from full
  standards, and never imply certification or trademark approval.
- Implement file-format compatibility independently; a public format name or documented field does not
  grant permission to copy another program's source.

## File-Format Stability (file couples to code — read before editing)

These formats are exchanged with the upstream RFF 2.0 desktop app and must stay byte-compatible with it.
Paths below are relative to `pc/src/rff2/`.
Do not change their layout, field order, or meaning without explicit approval from the user.

- **Dynamic map** `.rfm` (`io/RFFDynamicMapBinary`): per-pixel iteration data; video keyframes read this path.
- **Static map** `.rfsm` + `.png` (`io/RFFStaticMapBinary`): image plus info file.
- **Location** `.rfl` (`io/RFFLocationBinary`): the input for headless runs prepared on the desktop.
- **Shader settings** `.rfs` (`io/RFFShaderBinary`).
- **KFR palette import** `.kfr` (`io/KFRColorLoader`): read-only compatibility, implemented independently.

RFF_Ultra-only formats (upstream does not read them): reference orbit `.rfr` (`io/RFFReferenceBinary`) and
calculation settings `.rfc` (`io/RFFSettingsText`, text, every key required). Bump their `VERSION` when the layout changes.

## Debug / Test Programs

Any throwaway debugging or test program (CPU verification scripts, scratch tools, one-off
experiments, trial notebooks, etc.) MUST be created inside the `debug/` folder at the repository root, which is gitignored.

## Code Modification Tracking

Whenever you (the AI) modify or add code, insert a dated modification tag (e.g. `// Modified by Sonnet 4.6 on 2026-08-23`):

- Place it BELOW any existing leading comments (header/copyright block), never above them.
- If the file has no leading comment, place it at the top of the file.
- If a tag for the same model and version already exists in the file, do NOT add another one.
- Append every later change date to the existing tag as an individual ISO `YYYY-MM-DD` date.
- Never abbreviate dates with a range or ellipsis such as `..` or `...`; list every date explicitly, separated by commas.
- For OpenAI models, use only the GPT version name (for example, `GPT-5`) in modification tags; do not use variants such as `GPT-5.x` or `Codex GPT-5`.
- Use the file's own comment syntax: `//` for C++ and GLSL, `#` for CMake, shell, and Python, `<!-- -->`
  for Markdown, and an HTML comment at the top of the first Markdown cell for Jupyter notebooks.
  A shell script keeps its `#!` line first, with the tag directly below it.

```cpp
//
// Created by Merutilm on 2025-08-08.
// Modified by Sonnet 4.6 on 2026-08-23
//

#pragma once
```

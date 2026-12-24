<!-- Modified by GPT-6 on 2026-12-24, 2026-12-25 -->
# Desktop release packages

Use the normal CMake targets for development. The release path below builds both desktop targets on the Linux cross-compilation host. Run it from a clean checkout of the public RFF_Ultra tag. CMake checks out the pinned ImGui and stb revisions over HTTPS on first use. Run `cmake -P pc/cmake/PinnedDependencies.cmake` to prepare them before an offline build. These separate SHA-1 checkouts are ignored by the SHA-256 release repository. The private development repository is not a public source location.

## Prepare the release

1. Collect the exact dependency sources used for both targets, including the static GNU MP libraries, local patches, configuration options and build scripts. Include the source and notices required by any other redistributed component. Record the version and build inputs separately for each platform. Make this material available to recipients alongside the release and retain it while offering the binaries. A link to a dependency homepage alone does not identify the build.
2. When redistributing a Windows runtime, place only reviewed DLLs in `pc/windows_dependency/`. Track DLLs through Git LFS. For each `example.dll` add `example.dll.txt` in the same directory. Include its name, version, upstream source, complete required license and copyright notices, any corresponding source directions, and a line containing `SHA256` followed by a space and the 64-digit file digest. Record each component in NOTICE or THIRD-PARTY-LICENSE before adding it. The packager checks the digest. Reviewers must check the actual terms and contents. Never package NVIDIA driver files. If the directory is absent or empty, the Windows package relies on separately installed runtime dependencies. State this on the download page.
3. Commit the release sources and scripts and push the release tag to the public repository. Use a fresh checkout with the configured toolchains, CMake, Ninja, Git, Git LFS and Python 3.8 or later. Fetch the LFS contents before packaging. Set `RFF_DEPENDENCY_SOURCE_URL` to the public URL of the matching dependency source bundle. Set `RFF_TAG` if multiple tags point to the commit. Otherwise the script detects the tag.

## Build and verify

Run `bash pc/cross-compile.sh` from the repository root. It checks the tag against the public repository before building and again before packaging. It records the fetched Native File Dialog Extended revision for each target. Keep that revision available with the release sources. To reproduce it with CMake, check out the recorded revision and set `FETCHCONTENT_SOURCE_DIR_NFD` to that checkout.

Inspect `pc/RFF-linux.zip` and `pc/RFF-windows.zip`. Each should contain the correct executable, tracked resources and shaders, `res/OFL.txt`, the root license and notices, third-party license files under `licenses/` and a generated `SOURCE.txt`. Check the source links from an unauthenticated session. Confirm each package runs with the dependencies described on the download page.

Publish the tag, renderer source link and matching dependency source link next to each binary. Keep the source accessible on equivalent terms. See [GNU GPL v3, section 6](../LICENSE) and [GNU MP licensing](https://gmplib.org/).

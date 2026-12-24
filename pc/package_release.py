# Modified by GPT-6 on 2026-12-24, 2026-12-25
"""Package the two desktop builds from cross-compile.sh. See PACKAGING.md."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

PC = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/superfractal/RFF_Ultra"


def git(*args, cwd=PC):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def release_info():
    if git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=none", "--", ":/"):
        raise SystemExit("Release sources or submodules differ from HEAD.")
    commit = git("rev-parse", "HEAD")
    tag = os.environ.get("RFF_TAG") or git("describe", "--tags", "--exact-match", "HEAD")
    ref = "refs/tags/" + tag
    git("check-ref-format", ref)
    if git("rev-parse", ref + "^{commit}") != commit:
        raise SystemExit("The selected release tag does not identify HEAD.")
    remote = git("ls-remote", "--tags", UPSTREAM + ".git", ref, ref + "^{}")
    revisions = {name: sha for sha, name in (row.split() for row in remote.splitlines())}
    if revisions.get(ref + "^{}", revisions.get(ref)) != commit:
        raise SystemExit("The release tag must identify this commit in the public source repository.")

    sources = os.environ.get("RFF_DEPENDENCY_SOURCE_URL", "")
    url = urlsplit(sources)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
        raise SystemExit("Set RFF_DEPENDENCY_SOURCE_URL to the public source bundle for this build (see PACKAGING.md).")
    subprocess.run(["cmake", "-P", "cmake/PinnedDependencies.cmake"], cwd=PC, check=True)
    pins = []
    for name in ("imgui", "stb"):
        directory = PC / "extern" / name
        if git("status", "--porcelain", cwd=directory):
            raise SystemExit(f"Unexpected changes in {directory}")
        pins.append(f"{name} {git('rev-parse', 'HEAD', cwd=directory)}")
    return f"""RFF_Ultra {tag}
Commit {commit}
Source and build scripts: {UPSTREAM}/tree/{tag}

git clone --branch {tag} {UPSTREAM}.git
The build scripts are in pc/. See pc/PACKAGING.md.
Pinned dependency revisions:
{os.linesep.join(pins)}

Matching dependency sources, including the static GMP builds, patches,
configuration and build instructions for this release:
{sources}
"""


def windows_runtime(directory):
    files = {}
    if not directory.is_dir():
        return files
    tracked = set(git("ls-files", "-z", "--", "windows_dependency").split("\0"))
    for dll in sorted(directory.iterdir()):
        if dll.suffix.lower() != ".dll":
            continue
        notice = dll.with_suffix(dll.suffix + ".txt")
        if dll.is_symlink() or notice.is_symlink() or dll.name.lower().startswith(("nv", "cuda")):
            raise SystemExit(f"Unsupported runtime file: {dll.name}")
        if any(path.relative_to(PC).as_posix() not in tracked for path in (dll, notice)):
            raise SystemExit(f"Untracked runtime or license record: {dll.name}")
        with dll.open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise SystemExit(f"Expected a Windows binary, not an LFS pointer or text: {dll.name}")
        digest = hashlib.sha256(dll.read_bytes()).hexdigest()
        lines = notice.read_text(encoding="utf-8").splitlines() if notice.is_file() else []
        if not any(line.lower().split() == ["sha256", digest] for line in lines) or len(lines) < 2:
            raise SystemExit(f"Missing or stale license record for {dll.name}. See PACKAGING.md.")
        files["bin/" + dll.name] = dll
        files["licenses/" + notice.name] = notice
    return files


def shared_files():
    files = {name: PC.parent / name for name in ("LICENSE", "NOTICE", "THIRD-PARTY-LICENSE")}
    for name, filename in (("vulkan-helper", "LICENSE.txt"), ("imgui", "LICENSE.txt"), ("stb", "LICENSE")):
        files[f"licenses/{name}.txt"] = PC / "extern" / name / filename
    for name in git("ls-files", "-z", "--", "res", "shaders/out").split("\0"):
        if name and (name.startswith("res/") or name.endswith(".spv")):
            files[name] = PC / name
    if "res/OFL.txt" not in files or "res/IBMPlexSansKR-Medium.ttf" not in files:
        raise SystemExit("The release must contain the font and its license.")
    return files


def write_package(destination, files, source):
    staged = destination.with_suffix(".zip.tmp")
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for name, path in files.items():
                if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                    raise SystemExit(f"Missing or invalid package input: {path}")
                archive.write(path, name)
            archive.writestr("SOURCE.txt", source)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = release_info()
    shared = shared_files()
    runtime = windows_runtime(PC / "windows_dependency")
    if not runtime:
        print("No Windows DLLs bundled. Windows requires separately installed runtime dependencies.")
    if args.check:
        return
    for platform, exe in (("linux", "RFF"), ("windows", "RFF.exe")):
        nfd = PC / "export" / ("build-" + platform) / "_deps/nfd-src"
        revision = git("rev-parse", "HEAD", cwd=nfd)
        files = {**shared, "bin/" + exe: PC / "bin" / exe, "licenses/nfd.txt": nfd / "LICENSE"}
        if platform == "windows":
            files.update(runtime)
        detail = f"\nNative File Dialog Extended: https://github.com/btzy/nativefiledialog-extended/tree/{revision}\n"
        write_package(PC / f"RFF-{platform}.zip", files, source + detail)


if __name__ == "__main__":
    main()

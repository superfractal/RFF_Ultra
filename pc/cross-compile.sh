#!/bin/bash
# Modified by GPT-6 on 2026-12-24

set -euo pipefail
cd "$(dirname "$0")" || exit 1

ROOT_DIR="$PWD"
EXPORT_DIR="$ROOT_DIR/export"

mkdir -p "$EXPORT_DIR"

python3 package_release.py --check

# Linux x86-64
cmake -S "$ROOT_DIR" \
        -B "$EXPORT_DIR/build-linux" -G Ninja \
        -DCMAKE_TOOLCHAIN_FILE="cmake/linux-x86_64.cmake" \
        -DRFF_BUILD_PROFILE=Release \
        -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$ROOT_DIR/bin" \
        -DGMP_STATIC="/usr/local/lib/gmp-general/libgmp.a"
cmake --build "$EXPORT_DIR/build-linux"


## Windows x86-64
cmake -S "$ROOT_DIR" \
      -B "$EXPORT_DIR/build-windows" -G Ninja \
      -DCMAKE_TOOLCHAIN_FILE="cmake/windows-x86_64-cross.cmake" \
      -DMSYS2_CLANG="/opt/mingw" \
      -DRFF_BUILD_PROFILE=Release \
      -DVulkan_INCLUDE_DIR=/opt/mingw/include \
      -Dglfw3_DIR=/opt/mingw/lib/cmake/glfw3 \
      -DVulkan_LIBRARY=/opt/mingw/lib/libvulkan-1.dll.a \
      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$ROOT_DIR/bin"

cmake --build "$EXPORT_DIR/build-windows"

# ZIP packages
python3 package_release.py

echo "Build and packaging completed."

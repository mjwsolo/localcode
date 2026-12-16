#!/bin/bash
# Pass a static Metal-enabled CMake build directory. No model or server required.
set -euo pipefail
build=$(cd "${1:?pass the llama.cpp CMake build directory}" && pwd)
cd "$(dirname "$0")/../.."
src=llama-cpp-turboquant
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
clang++ -std=c++17 -I"$src/src" -I"$src/include" -I"$src/ggml/include" \
    tests/native/stream_cache.cpp "$build/src/libllama.a" \
    "$build"/ggml/src/*.a "$build"/ggml/src/ggml-*/*.a \
    -framework Accelerate -framework Foundation -framework Metal \
    -framework MetalKit -framework CoreGraphics -o "$out/check-stream"
"$out/check-stream"

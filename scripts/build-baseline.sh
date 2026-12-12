#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
upstream="$root/vendor/stable-diffusion.cpp"
build_dir=${1:-"$root/build/baseline"}
expected=9e2415c1b05ae79ca0edea86c9c443e50426aaa8
expected_ggml=5db9ef67837ac4595b7d1470ef8070bf6c69b0f3

if [[ ! -f "$upstream/CMakeLists.txt" || ! -f "$upstream/ggml/CMakeLists.txt" ]] ||
    [[ $(git -C "$upstream" rev-parse HEAD) != "$expected" ]] ||
    [[ $(git -C "$upstream/ggml" rev-parse HEAD) != "$expected_ggml" ]]; then
    printf 'Initialize the pinned upstream and its ggml submodule before building.\n' >&2
    exit 1
fi

cmake -S "$upstream" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSD_BUILD_EXAMPLES=ON \
    -DSD_OPENSSL=OFF \
    -DSD_SERVER_BUILD_FRONTEND=OFF \
    -DSD_WEBP=OFF \
    -DSD_WEBM=OFF \
    -DSD_METAL=ON \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build "$build_dir" --target sd-cli --parallel "${QWEN_BUILD_JOBS:-4}"

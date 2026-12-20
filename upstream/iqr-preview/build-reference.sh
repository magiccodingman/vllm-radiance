#!/usr/bin/env bash
# Cross-compile the reference engine without mapping any graphics devices.
set -euo pipefail
source_dir=$(realpath "${1:?StillDeadcode v2.11.0 checkout}")
build_dir=$(realpath -m "${2:?World7 build directory}")
test "$(git -C "$source_dir" rev-parse HEAD)" = 127f164786e107d2c93c7021d9711db1c06a4a43
# Compare raw tracked bytes, avoiding workstation-wide LFS filters.
git -C "$source_dir" diff --name-only -z HEAD | while IFS= read -r -d '' path; do
    test "$(git -C "$source_dir" hash-object --no-filters "$path")" = "$(git -C "$source_dir" rev-parse "HEAD:$path")"
done
mkdir -p "$build_dir"
docker run --rm --cpus 6 --memory 12g --memory-swap 12g --user "$(id -u):$(id -g)" \
  -e HOME=/build -e TMPDIR=/build -v "$source_dir:/src:ro" -v "$build_dir:/build" \
  --entrypoint bash "${BASE_IMAGE:-radiance-helper:pr52-9648aa9d}" -ec '
test ! -e /dev/kfd && test ! -e /dev/dri || exit 1
test -x /build/tools/cmake/data/bin/cmake || python -m pip install --disable-pip-version-check --no-cache-dir --target /build/tools cmake==3.31.6
export PATH=/build/tools/cmake/data/bin:/opt/rocm/llvm/bin:$PATH
cmake -S /src -B /build -G Ninja -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
nice -n 12 cmake --build /build -j 5'

#!/usr/bin/env bash
# Isolated rebuild of the standalone research pair. No devices or network.
set -euo pipefail
src=$(realpath "${1:?matching standalone 2.11.0 source}")
b=$(realpath "${2:?Builder !118 directory}")
a=$(realpath -m "${3:?fresh output directory}")
cmake=$(realpath "${4:?extracted cmake package with data/bin}")
here=$(cd "$(dirname "$0")" && pwd)
(cd "$src" && sha256sum -c "$here/SHA256SUMS")
echo "1b6593267ba8db1a8c3232c23688f95b21dfced388b272bc33382f193fb4418d  $b/muse.cpp" | sha256sum -c -
echo "7bdf06027c929f11b66c217c140dd0adc63d2fb38ff4aaa8fb31d0ef6f2d1744  $b/include/arch/rad_linear.h" | sha256sum -c -
mkdir "$a"
mkdir -p "$a/build" "$a/plugin/arch"
cp -a "$src" "$a/src"
patch -F0 --batch -d "$a/src" -p1 < "$here/standalone.patch"
cp "$here/muse_policy.h" "$a/src/core/"
cp "$a/src/arch/common/rad_block_dflash2.h" "$a/plugin/arch/"
cp "$b/muse.cpp" "$a/shared.cpp"
patch --batch "$a/shared.cpp" < "$here/../shared.patch"
g++ -std=c++20 -O2 -fPIC -shared -I"$a/plugin" -I"$b" -I"$b/include" -I"$b/include/arch" \
  -I"$a/src/abi" -I"$a/src/arch/museglimmer" "$a/shared.cpp" -o "$a/auto.so"
sudo -n docker run --rm --network none --cpus 5 --memory 10g --memory-swap 10g --user "$(id -u):$(id -g)" -e HOME=/build -e TMPDIR=/build -v "$a/src:/src:ro" -v "$a/build:/build" -v "$cmake:/tools/cmake:ro" -v /usr/bin/ninja:/usr/bin/ninja:ro --entrypoint bash 439edaa8f0c4be4a3728e528f87b8a2ea1f051f34cf10b27caa4bd94f562eda7 -ec '
export PATH=/tools/cmake/data/bin:/opt/rocm/llvm/bin:$PATH
cmake -S /src -B /build -G Ninja -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build /build -j 5 --target radiance'
cp "$a/build/bin/radiance" "$a/muse-auto-core"
sha256sum "$a/auto.so" "$a/muse-auto-core"

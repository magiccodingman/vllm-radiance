#!/usr/bin/env bash
# Build an opt-in overlay inside the pinned ROCm development environment.
set -euo pipefail
src=$(realpath "${1:?pass path to standalone Radiance source}")
out=$(realpath -m "${2:?pass a fresh output directory}")
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
mkdir "$out"/{include,kernels,architectures}
ln -s "$src/arch/common" "$out/include/arch"
python3 "$here/adapt.py" "$src/arch/museglimmer/museglimmer.cpp" "$out/muse.cpp"
/opt/rocm/llvm/bin/clang++ -std=c++17 -O2 -fPIC -shared -I"$here" -I"$out/include" \
  -I"$src/abi" -I"$src/arch/museglimmer" "$out/muse.cpp" -o "$out/architectures/museglimmer.so"
hip=(/opt/rocm/bin/hipcc -std=c++17 -O3 --offload-arch=gfx1201 -I"$src/abi")
"${hip[@]}" -fPIC -shared "$here/museqad.hip" -o "$out/kernels/museqad.so"
"${hip[@]}" "$here/test_vocab.hip" -o "$out/test_vocab"
sha256sum "$out"/*/*.so "$out/test_vocab"

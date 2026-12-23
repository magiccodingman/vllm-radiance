#!/usr/bin/env bash
# Host compilation only, plus optional offline cross-compile. No device enumeration.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?prepared directory}"
cc=("${CXX:-g++}" -std=c++20 -O2 -fPIC -shared)
inc=(-Iinclude -Isrc/arch/common -Isrc/abi -Isrc/arch/museglimmer)
"${cc[@]}" "${inc[@]}" packed.cpp -o packed.so
"${cc[@]}" "${inc[@]}" shared.cpp -o shared.so
"${cc[@]}" -Iprivate "${inc[@]}" shared.cpp -o auto.so
# Quoted rad_linear.h from common attention wins over -I alone. Load the
# BF16-scale draft exception first, only for these three plugin variants.
"${cc[@]}" -Ifp8 -include arch/rad_linear.h "${inc[@]}" -Wl,-Bsymbolic shared.cpp -o shared-fp8.so
"${cc[@]}" -Ifp8 -include arch/rad_linear.h "${inc[@]}" -Wl,-Bsymbolic llama.cpp -o llama_fp8.so
"${cc[@]}" -Ifp8 -include arch/rad_linear.h "${inc[@]}" -Wl,-Bsymbolic packed.cpp -o native3.so
for rows in 2 8; do
    "${cc[@]}" -I"short$rows" "${inc[@]}" shared.cpp -o "short$rows.so"
done
g++ -std=c++17 "$here/../muse-meta/spec/auto/test_policy.cpp" -o policy-test
g++ -std=c++17 "$here/../qad-iqr/test_partition.cpp" -o partition-test
./policy-test
./partition-test
if [[ ${2:-} == cross ]]; then
    r=${ROCM_PATH:?explicit ROCm root}
    "$r/llvm/bin/clang++" --rocm-path="$r" --offload-arch=gfx1201 \
        -std=c++17 -O3 -Isrc/abi -fPIC -shared grouped.hip -o grouped.so
fi
sha256sum *.so > plugin-sha256.txt

#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$1")
(cd "$src";sha256sum -c - <<'HASH'
46e90e627e4c62084cc71a409ae6d9ebdcad4ab4bc07dc2fe4cccf52cb8ebfd6  libr4d/r4d_gemm_fp8a8.hip
3c200f7f0a441d38dfc417893cbd40e6804c7b18cbd48880a7960aeab2cab56a  kernelcommon/rad_gpu_fp8_layout.h
HASH
)
# Extend only the block FP8 GEMMs. Codes retain the RDNA4 fragment layout.
sed -e 's/g.bscale->dtype != RAD_BF16/g.bscale->dtype != RAD_F32/g' \
    -e 's/ws = bscale(Sw\[\(.*sw_ld + kb\)\]);/ws = ((const float*)Sw)[\1];/' \
    -e 's/(uint32_t)((const uint16_t\*)Sa)\[/(uint32_t)((const uint32_t*)Sa)[/' \
    -e 's/bscale((uint16_t)s_ws\[wave \* kFolds + f\])/__uint_as_float(s_ws[wave * kFolds + f])/' \
    "$src/libr4d/r4d_gemm_fp8a8.hip" > scale.hip
sed 's|../kernelcommon/rad_gpu_fp8_layout.h|scale_layout.h|' "$src/libr4d/r4d_fp8_layout.cpp" > layout.cpp
sed 's/RAD_F8E4M3, RAD_BF16/RAD_F8E4M3, RAD_F32/g' "$src/kernelcommon/rad_gpu_fp8_layout.h" > scale_layout.h
sed -i '/^void frag_tiles(.* {$/,/^}$/c\void frag_tiles(const uint8_t* s, long long N, long long K, uint8_t* d) { frag_walk(N,K,[&](int64_t at,int64_t from){ std::memcpy(d+at,s+from,8); }); }' scale_layout.h
hip=(sudo -n docker run --rm --network none --cpus 3 --memory 6g --memory-swap 6g --user "$(id -u):$(id -g)" -v "$src:/s:ro" -v "$PWD:/b" -w /b --entrypoint /opt/rocm/bin/hipcc sha256:439edaa8f0c4be4a3728e528f87b8a2ea1f051f34cf10b27caa4bd94f562eda7 -std=c++20 -include hip/hip_runtime.h -O3 --offload-arch=gfx1201 -I/s/abi -I/s/kernelcommon -I/s/libr4d)
"${hip[@]}" -fPIC -c scale.hip -o scale.o
"${hip[@]}" -fPIC -shared -Wl,-Bsymbolic -Wl,--no-undefined scale.o /s/libr4d/r4d_keyed.hip layout.cpp plugin.cpp -o nbscale.so
"${hip[@]}" fixture.hip -L. -l:nbscale.so -o fixture

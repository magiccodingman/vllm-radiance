#!/bin/bash
set -eu
src=$(realpath "$1")
checks=$(realpath "$(dirname "$0")/inputs.sha256")
(cd "$src" && sha256sum -c "$checks")
sed -e 's/if (ngrp >= 4u)      R4D_I8K_NT(4u, 256u, false);/if (N == 21504 \&\& K == 3072 \&\& M <= 16) R4D_I8K_NT(2u, 256u, false); else if (ngrp >= 4u) R4D_I8K_NT(4u, 256u, false);/' "$src/libr4d/r4d_gemm_i8a8.hip" >kw.hip
grep -q 'N == 21504' kw.hip
sed 's|../kernelcommon/rad_gpu_fp8_layout.h|kw_layout.h|' "$src/libr4d/r4d_fp8_layout.cpp" > layout.cpp
sed '/^void frag_tiles(.* {$/,/^}$/c\void frag_tiles(const uint8_t* s, long long N, long long K, uint8_t* d) { frag_walk(N,K,[&](int64_t at,int64_t from){ std::memcpy(d+at,s+from,8); }); }' "$src/kernelcommon/rad_gpu_fp8_layout.h" >kw_layout.h
function cc_gpu(){
sudo -n docker run --rm --network none --cpus 3 --memory 6g --memory-swap 6g --user "$(id -u):$(id -g)" -v "$src:/s:ro" -v "$PWD:/b" -w /b --entrypoint /opt/rocm/bin/hipcc sha256:439edaa8f0c4be4a3728e528f87b8a2ea1f051f34cf10b27caa4bd94f562eda7 -std=c++20 -include hip/hip_runtime.h -O3 --offload-arch=gfx1201 -I/s/abi -I/s/kernelcommon -I/s/libr4d -I/s/libgeneric -fPIC "$@"
}
cc_gpu -c kw.hip -o kw.o
cc_gpu -shared -Wl,-Bsymbolic -Wl,--no-undefined kw.o /s/libr4d/r4d_keyed.hip layout.cpp kw.cpp -o nbkw.so

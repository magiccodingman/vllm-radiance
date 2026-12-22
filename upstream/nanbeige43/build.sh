#!/bin/bash
set -euo pipefail
src=$(realpath "$1")
patchfile=$(realpath "$2")
(cd "$src";sha256sum -c - <<'HASH'
be7e90dd5eaabb7cff17f4a67468e9ee3c2619878c15221ff59fa100b99893d3  arch/llama_fp8/llama_fp8.cpp
7bdf06027c929f11b66c217c140dd0adc63d2fb38ff4aaa8fb31d0ef6f2d1744  arch/common/rad_linear.h
e53dc1a755862cb7ff08dc46443afd53b8363cba91a9d94d6e4cb5c5b4007427  arch/common/rad_block_dflash2.h
HASH
)
mkdir -p include/arch
cp "$src"/arch/common/*.h include/arch/
patch --batch -F0 -p1 < "$patchfile"
cp "$src"/arch/llama_fp8/llama_fp8.cpp llama.cpp
sed -i '/m.loop_final_norm = m.n_loops/a\    if (meta->arch_id \&\& std::strcmp(meta->arch_id, "nanbeige")==0 \&\& g.n_embd==3072 \&\& g.n_head==48 \&\& g.n_head_kv==8 \&\& g.head_dim==128 \&\& m.n_phys==22 \&\& m.n_loops==2 \&\& g.world==1) g.native_fp = true;' llama.cpp
g++ -std=c++20 -O2 -fPIC -shared -Wl,-Bsymbolic -Iinclude -I"$src/abi" llama.cpp -o llama_fp8.so

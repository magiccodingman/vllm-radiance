#!/bin/bash
set -eu
src=$(realpath "$1")
checks=$(realpath "$(dirname "$0")/inputs.sha256")
(cd "$src" && sha256sum -c "$checks")
cp -r ../include .
sed '/out->draft_depth = 0;/a\    if(meta->arch_id \&\& !std::strcmp(meta->arch_id,"nanbeige") \&\& meta->n_layers==22 \&\& meta->n_embd==3072 \&\& meta->n_head==48 \&\& meta->n_head_kv==8 \&\& meta->head_dim==128) out->kv_fp8_ok=1;' ../llama.cpp >nb.cpp
g++ -std=c++20 -O2 -fPIC -shared -Wl,-Bsymbolic -Iinclude -I"$src/abi" nb.cpp -o llama_fp8.so
sed -e 's/2 \* 128 + 4/2 * 128/g' -e 's/G8_P_OPT_128 | O_KVI8/G8_P_OPT_128/g' -e 's/<128, 0, O_KVI8>/<128, 0, 0>/g' "$src/libr4d/r4d_attn_paged_gqa8.hip" >r4d_attn_paged_gqa8.hip
cp "$src/libr4d/r4d_attn_paged_h128_gqa6.hip" attn.hip
function cc_gpu(){
sudo -n docker run --rm --network none --cpus 3 --memory 6g --memory-swap 6g --user "$(id -u):$(id -g)" -v "$src:/s:ro" -v "$PWD:/b" -w /b --entrypoint /opt/rocm/bin/hipcc sha256:439edaa8f0c4be4a3728e528f87b8a2ea1f051f34cf10b27caa4bd94f562eda7 -std=c++20 -include hip/hip_runtime.h -O3 --offload-arch=gfx1201 -I/s/abi -I/s/kernelcommon -I/s/libr4d -I/s/libgeneric -fPIC "$@"
}
cc_gpu -c attn.hip -o attn.o
cc_gpu -c /s/libgeneric/gen_model_kv_rope.hip -o store.o
cc_gpu -shared -Wl,-Bsymbolic -Wl,--no-undefined attn.o store.o /s/libr4d/r4d_keyed.hip kv.cpp -o nbkv.so

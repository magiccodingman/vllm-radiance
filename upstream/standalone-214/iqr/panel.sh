#!/usr/bin/env bash
# In an existing exclusive, resource-bounded two-card allocation.
# No downloads, device acquisition, deployment or overwrite.
set -euo pipefail
kit="$(cd "$(dirname "$0")" && pwd)"
: "${SOURCE:?absolute Muse BF16 view}" "${CALIB:?absolute Gram path}"
: "${STOCK:?absolute standalone prefix}" "${TUNED:?absolute candidate prefix}"
: "${OUTPUT:?new scratch directory}"
mkdir "$OUTPUT"
cd "$OUTPUT"
export CALIB OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4 RAD_LQ_LAPACK=1
unset RAD_IQR_LANES RAD_IQR_SHARED_GRAM RAD_IQR_STATS RAD_IQR_SPLIT
layers=${LAYERS:-2}
[[ "$layers" =~ ^[1-9][0-9]?$ ]] && ((layers < 52)) || exit 2
args=(--gpus 0,1 --large-f32-bytes 1048576 --set quantization_config.quant_method=compressed-tensors
      --tokenizer "$SOURCE/tokenizer.json" --chat-template "$SOURCE/chat_template.jinja"
      --defer 'v.*' --defer output.weight --defer token_embd.weight)
for ((i=layers; i<52; ++i)); do args+=(--defer "blk.$i.*"); done

for bit in 4 3; do
    gain=1.12
    if [[ $bit == 3 ]]; then gain=1.08; fi
    for ((i=0; i<52; ++i)); do
        for name in attn_q attn_gate attn_k attn_v attn_output ffn_gate_up ffn_down; do
            case $name in
                attn_q|attn_gate) rows=1024 ;;
                attn_k|attn_v) rows=128 ;;
                ffn_gate_up) rows=512 ;;
                *) rows=256 ;;
            esac
            prefix="blk.$i.$name.weight gptq codes="
            if [[ $name == attn_output ]]; then
                echo "${prefix}u5 tcq=16 tcq_code=mad tcq_rows=256 group=128 scale=bf16 dyn=1 transform=fwht128 tcq_gain=1.20 damp=0.01 calib=\$CALIB"
            else
                line="${prefix}u$bit tcq=16 tcq_code=mad tcq_rows=$rows block=1x* scale=f32 transform=fwht128 tcq_gain=$gain damp=0.01"
                if [[ $name == ffn* ]]; then
                    echo "$line calib=\$CALIB tcq_order=1"
                else
                    echo "$line tcq_order=1 calib=\$CALIB"
                fi
            fi
        done
    done > "donor$bit.recipe"
done
sha256sum donor?.recipe

measure() {
    local tag=$1 prefix=$2 bit=$3
    shift 3
    time RADIANCE_HOME="$prefix/share/radiance" "$prefix/bin/rad-convert" "$SOURCE" \
        "${args[@]}" --recipe "donor$bit.recipe" "$@" -o "$tag.rad" >"$tag.log" 2>&1
    sha256sum "$tag.rad"
}
measure stock4 "$STOCK" 4
measure stock3 "$STOCK" 3 --reuse stock4.rad
export RAD_IQR_LANES=6 RAD_IQR_SHARED_GRAM=1 RAD_IQR_STATS=1
export RAD_IQR_SPLIT=96
measure tuned4 "$TUNED" 4
python3 "$kit/compare.py" stock4.rad tuned4.rad
# The three-bit run was faster at the native threshold.
unset RAD_IQR_SPLIT
measure tuned3 "$TUNED" 3 --reuse tuned4.rad
python3 "$kit/compare.py" stock3.rad tuned3.rad

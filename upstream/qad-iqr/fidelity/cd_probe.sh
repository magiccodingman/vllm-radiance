#!/bin/sh
# Costs are bounded to one existing three-bit IQ3R query projection.
set -eu
export CALIB=/lab/calibration/INT4-full RADIANCE_HOME=/opt/radiance/share/radiance
test -s "$CALIB/gram.r0.blk.7.attn_q.bin"
src=/controls/INT4-unpacked
out=/models/cd7.rad
test ! -e "$out"
test ! -e "$out.journal"
sed 's/tcq_order=1/tcq_order=1 cd=1/' recipes/context3.recipe > recipes/cd7.recipe
set -- --defer 'v.*' --defer output.weight --defer token_embd.weight \
    --defer 'blk.*.attn_k.*' --defer 'blk.*.attn_v.*' --defer 'blk.*.attn_output.*' \
    --defer 'blk.*.attn_gate.*' --defer 'blk.*.ffn*'
i=0
while [ "$i" -lt 52 ]; do
    if [ "$i" -ne 7 ];then set -- "$@" --defer "blk.$i.*";fi
    i=$((i+1))
done
date -u
timeout -k 8 330 /opt/radiance/bin/rad-convert "$src" --gpus 0 --large-f32-bytes 1048576 \
    --recipe recipes/cd7.recipe --set quantization_config.quant_method=compressed-tensors \
    --tokenizer "$src/tokenizer.json" --chat-template "$src/chat_template.jinja" "$@" -o "$out"
test ! -e "$out.journal"
sha256sum "$out" recipes/cd7.recipe > manifests/cd7.sha256
date -u

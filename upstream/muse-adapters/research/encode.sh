#!/bin/sh
# Within the isolated converter environment. Only the missing down projections.
set -eu
export CALIB=/lab/calibration/INT4-full
src=/lab/src
test ! -e /models/complement.rad
test ! -e /models/complement.rad.journal
set -- --defer 'v.*' --defer output.weight --defer token_embd.weight \
       --defer 'blk.*.attn*' --defer 'blk.*.ffn_gate_up.*'
i=0
while [ "$i" -lt 52 ];do
 if [ "$i" -lt 24 ] || [ "$i" -gt 41 ];then set -- "$@" --defer "blk.$i.ffn_down.weight";fi
 i=$((i+1))
done
export RAD_LQ_LAPACK=1 RAD_IQR_STATS=1 RAD_IQR_SHARED_GRAM=1 RAD_IQR_LANES=3 RAD_IQR_SPLIT=32
/opt/radiance/bin/rad-convert "$src" --gpus 0 --large-f32-bytes 1048576 \
 --recipe /lab/recipes/complement.recipe --set quantization_config.quant_method=compressed-tensors \
 --tokenizer "$src/tokenizer.json" --chat-template "$src/chat_template.jinja" \
 "$@" -o /models/complement.rad

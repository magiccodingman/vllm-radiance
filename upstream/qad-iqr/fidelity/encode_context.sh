#!/bin/sh
# Run from lab root in patched two-device container after context_plan.py plan.
set -eu
export CALIB=/cal RADIANCE_HOME=/opt/radiance/share/radiance
test -s /cal/complete.json
test ! -e /out/context3.rad
test ! -e /out/context3.rad.journal
set -- --defer 'v.*' --defer output.weight --defer token_embd.weight \
       --defer 'blk.*.attn_k.*' --defer 'blk.*.attn_v.*' --defer 'blk.*.attn_output.*'
while read -r key; do
    set -- "$@" --defer "$key"
done < manifests/context3.defer
i=0
while [ "$i" -lt 52 ]; do
    for site in attn_q attn_gate ffn_gate_up ffn_down;do
        test -s "/cal/gram.r0.blk.$i.$site.bin"
    done
    i=$((i+1))
done
exec /opt/radiance/bin/rad-convert /src --gpus 0,1 --large-f32-bytes 1048576 \
    --recipe /recipes/context3.recipe --set quantization_config.quant_method=compressed-tensors \
    --tokenizer /src/tokenizer.json --chat-template /src/chat_template.jinja "$@" -o /out/context3.rad

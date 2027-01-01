#!/bin/sh
# Lab paths are inside a single-device converter container.
set -eu
export CALIB=/lab/calibration/INT4-full RADIANCE_HOME=/opt/radiance/share/radiance
src=/controls/INT4-unpacked
for mode in "$@"; do
    export CALIB=/lab/calibration/INT4-full
    case "$mode" in
        original) edit='s/damp=0.01/damp=0.01/' ;;
        multi) export CALIB=/lab/calibration/INT4-multi; edit='s/damp=0.01/damp=0.01/' ;;
        low) edit='s/tcq_gain=1.08/tcq_gain=1.02/' ;;
        high) edit='s/tcq_gain=1.08/tcq_gain=1.14/' ;;
        damp) edit='s/damp=0.01/damp=0.003/' ;;
        cd) edit='s/tcq_order=1/tcq_order=1 cd=1/' ;;
        *) exit 2 ;;
    esac
    test -s "$CALIB/complete.json"
    for layer in 7 32 46; do
        for site in attn_q attn_gate ffn_down ffn_gate_up; do
            test -s "$CALIB/gram.r0.blk.$layer.$site.bin" || exit 4
        done
    done
    recipe="recipes/pilot_$mode.recipe"
    out="/models/pilot_$mode.rad"
    test ! -e "$out" && test ! -e "$out.journal" || exit 3
    sed "$edit" /comparison/recipes/donor3.recipe > "$recipe"
    set -- --defer 'v.*' --defer output.weight --defer token_embd.weight \
        --defer 'blk.*.attn_k.*' --defer 'blk.*.attn_v.*' --defer 'blk.*.attn_output.*'
    i=0
    while [ "$i" -lt 52 ]; do
        case "$i" in 7|32|46) ;; *) set -- "$@" --defer "blk.$i.*";; esac
        i=$((i+1))
    done
    date -u
    /opt/radiance/bin/rad-convert "$src" --gpus 0 --large-f32-bytes 1048576 \
        --recipe "$recipe" --set quantization_config.quant_method=compressed-tensors \
        --tokenizer "$src/tokenizer.json" --chat-template "$src/chat_template.jinja" "$@" -o "$out"
    test ! -e "$out.journal"
    sha256sum "$out" "$recipe" > "manifests/pilot_$mode.sha256"
    date -u
done

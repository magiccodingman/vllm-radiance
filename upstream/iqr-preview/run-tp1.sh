#!/usr/bin/env bash
# Workstation-specific, explicit GPU 1 research runs only.
set -euo pipefail
script=screen_model.py
# Named RAM experiments deliberately take no tuning flags.
case "${1:-}" in
    ram-prefill|ram-prefill-http)
        [[ -z ${!IQR_@} && $# == 1 ]]
        ram_mode=$1
        set -- agents-ceiling 2048
        ;;
    ram-history|ram-global|ram-http)
        [[ -z ${!IQR_@} && $# == 1 ]]
        ram_mode=$1
        set -- agents-ceiling 1536
        ;;
    *) ram_mode= ;;
esac
image=sha256:45227477f526e555e94bffcaef85ed13ef624dd414d0255da29b9cc8aa7e42ef
case "${1:-}" in
    global|global-control|recheck|short-ceiling|long-ceiling|early-ceiling|agents-ceiling|scale-ceiling|stage-ceiling|migrate-ceiling|tier-ceiling|trace-ceiling|bracket-ceiling|slots-ceiling|reader8-ceiling|reader16-ceiling|causal-ceiling|sync-ceiling|mark-ceiling|fast-ceiling|window-ceiling|lane4-ceiling)
        # Single performance candidate. Keep comparison flags out of this run.
        nargs=1
        if [[ $1 == agents-ceiling || $1 == scale-ceiling || $1 == stage-ceiling || $1 == tier-ceiling || $1 == migrate-ceiling ]]; then nargs=2; fi
        if [[ -n ${!IQR_@} || $# != "$nargs" ]]; then
            echo 'fixed trials take no overrides or additional arguments' >&2
            exit 2
        fi
        IQR_HC=1
        IQR_MORE_KV=1
        mode=(-e IQR_GLOBAL=1 -e IQR_CAPACITY=1 -e IQR_LONG=1 -e IQR_PERIODIC=1)
        if [[ $1 == global ]]; then
            IQR_TRANSPORT=lane4
            mode+=(-e IQR_FINAL_PANEL=1)
        fi
        if [[ $1 == agents-ceiling || $1 == scale-ceiling || $1 == stage-ceiling || $1 == migrate-ceiling || $1 == tier-ceiling || $1 == trace-ceiling || $1 == bracket-ceiling || $1 == early-ceiling || $1 == slots-ceiling || $1 == reader*-ceiling || $1 == causal-ceiling ]]; then
            IQR_TRANSPORT=lane4
            if [[ $1 == reader8-ceiling ]]; then mode+=(-e IQR_READER_THREADS=8); fi
            if [[ $1 == causal-ceiling ]]; then IQR_QSA=fp8; fi
        fi
        if [[ $1 == sync-ceiling ]]; then mode+=(-e IQR_SYNC_TEST=1); fi
        if [[ $1 == mark-ceiling ]]; then
            mode+=(-e IQR_MARKS=1 -v /mnt/world7/Scratch/radiance-helper-v035-01/tp1/stage2d/clock_marks.so:/clock_marks.so:ro)
        fi
        if [[ $1 == window-ceiling ]]; then mode+=(-e IQR_WINDOW=1); fi
        if [[ $1 == lane4-ceiling || $1 == fast-ceiling ]]; then IQR_TRANSPORT=lane4; fi
        if [[ $1 == *-ceiling ]]; then mode+=(-e IQR_CEILING="$1"); fi
        if [[ $1 == recheck ]]; then mode+=(-e IQR_RECHECK=1); fi
        ;;
    shared-check) mode=(); script=check_shared.py ;;
    stage-check) mode=(-e IQR_STAGE=1); script=check_tier.py; IQR_TRANSPORT=lane4 ;;
    move-check) mode=(-e IQR_MIGRATE=check); script=check_tier.py; IQR_TRANSPORT=lane4 ;;
    tier-check) mode=(); script=check_tier.py; IQR_TRANSPORT=lane4 ;;
    gather) mode=(); script=check_gather.py ;;
    transport) mode=(); script=check_transport.py ;;
    scan-control) mode=(); script=check_scan.py ;;
    scan-211) mode=(); script=check_scan.py
        image=sha256:7613daa5d57c26f045696dec68cafc120abcb5d2856cd4acc3989bf2b8ddfe77 ;;
    hc) mode=(); script=check_hc.py
        image=sha256:1e00c0ee0415078424bb11b0cd8eff69be6910ddd0aae58d14348e3e2497d4f4 ;;
    prefill) mode=(-e IQR_PREFILL=1) ;;
    panel) mode=() ;;
    causal-check) mode=(); script=check_causal.py; IQR_QSA=fp8 ;;
    balanced-http|lane4-http)
        [[ -z ${!IQR_@} && $# == 1 ]]
        IQR_HC=1
        IQR_MORE_KV=1
        if [[ $1 == lane4-http ]]; then IQR_TRANSPORT=lane4; fi
        mode=(-e IQR_BALANCED_HTTP=1)
        script=api_probe.py ;;
    api) mode=(); script=api_probe.py ;;
    boundary) mode=(-e IQR_CAPACITY=1 -e IQR_LONG=1 -e IQR_DENSITY=1 -e IQR_BOUNDARY=1 -e IQR_ALIGNED=1) ;;
    density) mode=(-e IQR_CAPACITY=1 -e IQR_WORK=1 -e IQR_DENSITY=1 -e IQR_INSPECT=1) ;;
    sweep) mode=(-e IQR_CAPACITY=1 -e IQR_WORK=1 -e IQR_SWEEP=1 -e IQR_INSPECT=1) ;;
    work) mode=(-e IQR_CAPACITY=1 -e IQR_WORK=1 -e IQR_INSPECT=1) ;;
    service) mode=(-e IQR_CAPACITY=1 -e IQR_WORK=1 -e IQR_INSPECT=1 -e IQR_SERVE=1) ;;
    capacity) mode=(-e IQR_CAPACITY=1) ;;
    five) mode=(-e IQR_CAPACITY=1 -e IQR_LONG=1 -e IQR_SHARED=1 -e IQR_ALIGNED=1 -e IQR_FIVE=1) ;;
    aligned) mode=(-e IQR_CAPACITY=1 -e IQR_LONG=1 -e IQR_SHARED=1 -e IQR_ALIGNED=1) ;;
    periodic) mode=(-e IQR_CAPACITY=1 -e IQR_LONG=1 -e IQR_SHARED=1 -e IQR_PERIODIC=1) ;;
    shared) mode=(-e IQR_CAPACITY=1 -e IQR_LONG=1 -e IQR_SHARED=1) ;;
    agents) mode=(-e IQR_CAPACITY=1 -e IQR_LONG=1 -e IQR_AGENTS=1) ;;
    long) mode=(-e IQR_CAPACITY=1 -e IQR_LONG=1) ;;
    *) echo 'usage: run-tp1.sh {ram-prefill|ram-prefill-http|ram-history|ram-global|ram-http|global|global-control|recheck|short-ceiling|long-ceiling|early-ceiling|agents-ceiling|scale-ceiling|stage-ceiling|migrate-ceiling|tier-ceiling|trace-ceiling|bracket-ceiling|slots-ceiling|reader8-ceiling|reader16-ceiling|causal-ceiling|sync-ceiling|mark-ceiling|fast-ceiling|window-ceiling|lane4-ceiling|prefill|panel|causal-check|balanced-http|lane4-http|api|boundary|density|sweep|work|service|capacity|five|aligned|periodic|shared|agents|long|shared-check|stage-check|move-check|tier-check|gather|transport|scan-control|scan-211|hc} [3|4|5|7] [2048|4096]' >&2; exit 2 ;;
esac
width=${2:-3}
if [[ $1 == agents-ceiling || $1 == scale-ceiling || $1 == stage-ceiling || $1 == tier-ceiling || $1 == migrate-ceiling ]]; then width=3; fi
batch=${3:-2048}
if [[ ($1 == density || $1 == boundary || $1 == api) && ($width != 3 || $batch != 2048) ]]; then exit 2; fi
if [[ ($1 == five || $1 == boundary) && ${IQR_MORE_KV:-0} != 1 ]]; then exit 2; fi
if [[ $1 == periodic && $width != 3 ]]; then exit 2; fi
[[ ($1 == sweep && $width == 4) || $width == 3 || $width == 5 || $width == 7 ]]
[[ $batch == 2048 || $batch == 4096 ]]
if [[ ${IQR_MORE_KV:-0} == 1 ]]; then
    [[ ($1 == balanced-http || $1 == lane4-http || $1 == *-ceiling || $1 == global || $1 == global-control || $1 == recheck || $1 == density || $1 == boundary || $1 == work || $1 == service || $1 == five || $1 == aligned || $1 == periodic || $1 == shared || $1 == agents) && $width == 3 && $batch == 2048 ]]
    mode+=(-e IQR_MORE_KV=1)
fi
preview=$(cd "$(dirname "$0")" && pwd)
models=/mnt/world7/AI/Models
target=Qwen4-35B-A3B-Qwen
if [[ -n ${IQR_READER_THREADS:-} ]]; then
    [[ $1 == prefill && ($IQR_READER_THREADS == 8 || $IQR_READER_THREADS == 16) ]]
    mode+=(-e IQR_READER_THREADS="$IQR_READER_THREADS")
fi
if [[ ${IQR_QUARK:-0} == 1 ]]; then
    target=Qwen4-35B-A3B-Quark-MXFP4-amd
    mode+=(-e IQR_QUARK=1 -e RADIANCE_QUARK_MXFP4_MOE=1)
fi
if [[ ${IQR_FP8_DRAFT:-0} == 1 ]]; then
    mode+=(-e IQR_FP8_DRAFT=1 -e IQR_INSPECT=1)
fi
kv=${IQR_KV:-fp8}
[[ $kv == fp8 || $kv == auto ]]
mode+=(-e IQR_KV="$kv")
scratch=/mnt/world7/Scratch/radiance-helper-v035-01
run=$scratch/tp1
if [[ $1 == agents-ceiling || $1 == scale-ceiling || $1 == stage-ceiling || $1 == tier-ceiling || $1 == migrate-ceiling ]]; then
    if [[ $1 == agents-ceiling ]]; then
        [[ $2 =~ ^(0|1024|1536|2048|2304|3328)$ ]]
        if [[ $ram_mode == ram-prefill* ]]; then
            mode+=(-e IQR_BULK=1)
            if [[ $ram_mode == ram-prefill ]]; then
                mode+=(-e IQR_LONG_TIER=1)
            else
                script=api_probe.py
                mode+=(-e IQR_BALANCED_HTTP=1 -e IQR_RAM_HTTP=1)
            fi
        elif [[ $ram_mode == ram-history ]]; then
            mode+=(-e IQR_HISTORY=1)
        elif [[ $ram_mode == ram-global ]]; then
            mode+=(-e IQR_LONG_TIER=1)
        elif [[ $ram_mode == ram-http ]]; then
            script=api_probe.py
            mode+=(-e IQR_BALANCED_HTTP=1 -e IQR_RAM_HTTP=1)
        fi
        if [[ $2 != 0 ]]; then mode+=(-e IQR_MIGRATE=on -e IQR_WIDE=1); fi
    fi
    if [[ $1 == scale-ceiling ]]; then
        [[ $2 == 1024 || $2 == 2048 || $2 == 3072 || $2 == 4096 ]]
        mode+=(-e IQR_MIGRATE=on -e IQR_WIDE=1)
    fi
    if [[ $1 == stage-ceiling ]]; then
        [[ $2 != 0 ]]
        mode+=(-e IQR_STAGE=1)
    fi
    if [[ $1 == migrate-ceiling ]]; then
        [[ $2 != 0 ]]
        mode+=(-e IQR_MIGRATE=on)
    fi
    plan="$preview/../../benchmarks/results/20261220-helper-stage2e/plan.json"
    [[ -f $plan && ${2:-} =~ ^(0|1024|1536|2048|2304|3072|3328|4096|6144)$ ]]
    if [[ $2 != 0 ]]; then
        awk '/MemAvailable:/ {exit !($2>32*1024*1024)}' /proc/meminfo
        awk '/^full/ {split($2,a,"=");exit !(a[2]+0 < 0.1)}' /proc/pressure/memory
    fi
    mode+=(-e IQR_HOST_ROWS="$2" -v "$plan:/tier/plan.json:ro")
fi
if [[ $1 == trace-ceiling ]]; then
    mkdir -p "$run/stage2e/trace"
    mode+=(-v "$run/stage2e/trace:/tier")
fi
if [[ $1 == window-ceiling || $1 == mark-ceiling ]]; then
    python3 "$preview/graph_window.py" "$run/stage2d"
    mode+=(-v "$run/stage2d/window.py:/opt/vllm/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py:ro")
fi
if [[ $script == check_shared.py ]]; then
    [[ -f $run/stage2c/shared_gate.so ]]
    mode+=(-v "$run/stage2c/shared_gate.so:/shared_gate.so:ro")
fi
if [[ $script == check_gather.py || $script == check_transport.py || ${IQR_TRANSPORT:-torch} != torch ]]; then
    [[ -f $run/transport.so ]]
    mode+=(-v "$run/transport.so:/transport.so:ro" -e IQR_TRANSPORT="${IQR_TRANSPORT:-torch}")
fi
if [[ ${IQR_HC:-0} == 1 ]]; then
    paths=/opt/vllm/lib/python3.12/site-packages/vllm/models/qwen4_exp/amd
    echo "87403525985e06061268618e46dca38ac21b40bdd8fbb9647ea53165d6ad6ec9  $run/hc74287/hyperconnection.py" | sha256sum -c -
    echo "c1d34bde2ecc177a1ce17aa04695abfbb0512bdf7d2de8121f45cefc5f4d389d  $run/hc74287/ops/hc_rdna4.py" | sha256sum -c -
    for file in hyperconnection.py ops/hc_rdna4.py; do
        mode+=(-v "$run/hc74287/$file:$paths/$file:ro")
    done
fi
if [[ ${IQR_QSA:-0} == 1 || ${IQR_QSA:-0} == fp8 ]]; then
    [[ ($IQR_QSA == 1 && $kv == auto) || ($IQR_QSA == fp8 && $kv == fp8) ]]
    if [[ $1 == prefill || $1 == causal-ceiling ]]; then mode+=(-e IQR_COUNT_DENSE=1); fi
    base=/opt/vllm/lib/python3.12/site-packages
    while read -r file; do
        source_file=$run/qsa/$file
        if [[ $IQR_QSA == fp8 && $file == vllm/models/qwen4_exp/amd/qsa.py ]]; then
            source_file=$run/stage2c/qsa.py
            echo "2c2609eba0a3a9219155bc86617f9a70a3bd442caf11c3063eb1530224cc3af6  $source_file" | sha256sum -c -
        fi
        [[ -f $source_file ]]
        mode+=(-v "$source_file:$base/$file:ro")
    done < <(awk '/^\+\+\+ b\// {print substr($2,3)}' "$preview/74920.patch")
fi
docker image inspect "$image" >/dev/null
echo "229d60195cccdee8eddfd16d11449e07d409194af33c56111fcf78d83313a6d0  $run/ring.json" | sha256sum -c -
mountpoint -q /mnt/world7
exec 9>"$XDG_RUNTIME_DIR/gpu-0000-18-00-0-research.lock"
flock -n 9
amd-smi list -g 1 | grep -F 'BDF: 0000:18:00.0'
amd-smi process -g 1 | grep -F 'No running processes detected'
node=$(readlink -f /dev/dri/by-path/pci-0000:18:00.0-render)
[[ $node == /dev/dri/renderD129 ]]
if [[ ${IQR_MORE_KV:-0} == 1 ]]; then
    gpu=/sys/bus/pci/devices/0000:18:00.0
    if [[ $1 == slots-ceiling || $1 == scale-ceiling || $1 == agents-ceiling ]]; then
        (( $(cat "$gpu/mem_info_vram_total") - $(cat "$gpu/mem_info_vram_used") >= 32100 * 1024**2 ))
    fi
    (( $(cat "$gpu/mem_info_vram_total") - $(cat "$gpu/mem_info_vram_used") >= 31 * 1024**3 ))
fi
free -h
cat /proc/pressure/memory
exec docker run --rm --pull never --name rh-iqr-native --network none --shm-size 4g \
    --security-opt "seccomp=$run/ring.json" --device /dev/kfd --device "$node" \
    --group-add "$(stat -c %g "$node")" --user "$(id -u):$(id -g)" \
    -e ROCR_VISIBLE_DEVICES=GPU-41c69e5013beb777 -e HOME=/tmp \
    -e HF_HUB_OFFLINE=1 -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e VLLM_ROCM_USE_AITER=1 \
    -e VLLM_GDN_DECODE_KERNEL=cuda -e VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1 \
    -e IQR_PANEL=1 -e IQR_GRAPH=1 -e IQR_DFLASH=1 "${mode[@]}" \
    -e IQR_BATCH="$batch" -e IQR_WIDTH="$width" \
    -v "$run/iqcache:/icache" -e TRITON_CACHE_DIR=/icache/triton \
    -v "$run/cache/aiter:/tmp/aiter" -e AITER_JIT_DIR=/tmp/aiter \
    -v "$models/Qwen4-35B-A3B-Dflash2-RadixArk:/draft:ro" \
    -v "$models/$target:/model:ro" \
    -v "$models/Qwen4-35B-A3B-IQ5R-V4-StillDeadcode:/models:ro" \
    -v "$scratch/sdbuild:/build:ro" -v "$scratch/bridge.so:/oracle.so:ro" \
    -v "$scratch/combined.so:/routed.so:ro" -v "$preview:/preview:ro" \
    --entrypoint python "$image" "/preview/$script"

#!/usr/bin/env bash
# From g32-muse, run "bash streamdev/stream_smoke.sh prepare" for CPU checks.
set -euo pipefail
umask 077
test "$(findmnt -n -o TARGET -T .)" = /nvme/lexar-1
test "$(findmnt -n -o TARGET -T /nvme/lexar-2/ai/models)" = /nvme/lexar-2
source ./env
unset RAD_MUSE_GLOBAL_KV
ulimit -c 0
if [[ $1 == serve ]]; then
    run=$2
    mode=$3
    # Reuse the lab launcher lock, PCI, memory and runtime checks verbatim.
    sed -e 's@\$PWD/data/\$1.yaml@$1/config.yaml@' -e 's@\$PWD/cache@$1/cache@g' \
        -e 's@\$PWD/tmp@$1/tmp@g' ./start >"$run/start"
    exec bash "$run/start" "$run" "$mode"
fi
case $1 in prepare|run) ;; *) exit 2;; esac
run=$(mktemp -d "$PWD/streamdev/case.XXXXXX")
echo "$run"
mkdir "$run/cache" "$run/tmp"
sed -e "s@/models/muse.rad@/nvme/lexar-2/ai/models/muse-iqr-v5/IQ4R-plus-DF2-Vision.rad@" \
    -e "s@/recipes/muse-false.jinja@$S/../muse-false.jinja@" \
    -e 's/port: 8000/port: 19884/' -e 's/max-model-len:.*/max-model-len: 32768/' \
    -e 's/max-num-seqs:.*/max-num-seqs: 2/' -e 's/checkpoint-slots:.*/checkpoint-slots: 4/' \
    -e "s/kv-streaming:.*/kv-streaming: 'off'/" -e 's/prefix-cache-mib:.*/prefix-cache-mib: 512/' \
    -e "/prefix-cache-mib:/a\\    prefix-cache-save: $run/kv.save" \
    ../upgrade214/plan/oc-longoff.yaml >"$run/config.yaml"
python3 - "$run/config.yaml" <<'PY'
import sys,yaml,os
c=yaml.safe_load(open(sys.argv[1]))
m=c['models']['muse15']
assert all(m[k]==v for k,v in {'tp':2,'tp-wire':'exact','kv-cache-dtype':'i8',
    'max-num-batched-tokens':4096,'max-num-seqs':2,'max-model-len':32768,'checkpoint-slots':4,
    'checkpoint-policy':'tip-only','num-speculative-tokens':0,'prefix-cache-mib':512,
    'kv-streaming':'off','mm-max-patches':0}.items())
assert os.path.isfile(m['model']) and os.path.isfile(m['override-chat-template'])
assert m['prefix-cache-save']==os.path.join(os.path.dirname(sys.argv[1]),'kv.save')
assert any(isinstance(x,dict) and x.get('host')=='127.0.0.1' and x.get('port')==19884 for x in c.values())
PY
probe(){ python3 streamdev/stream_smoke.py "$1" "$run"; }
probe selftest
probe input
[[ $1 == run ]] || exit 0
unit=g32-check-${run##*.}
active=
stop_lab(){
    if [[ -n $active ]]; then
        sudo -n systemctl stop "$unit"
        active=
        sleep 3
    fi
}
trap stop_lab EXIT
for stage in cold restore reject; do
    mode=g32
    if [[ $stage == reject ]]; then mode=i8; fi
    if [[ $stage != cold ]]; then test -s "$run/kv.save"; sha256sum "$run/kv.save"; fi
    ! systemctl is-active -q muse535 || exit 1
    ! systemctl is-active -q g32-lab || exit 1
    test "$(sudo -n amd-smi process -g 0 1|grep -c 'No running processes')" = 2
    test -z "$(ss -Hltn sport = :19884)"
    sudo -n systemd-run --collect --unit="$unit" --working-directory="$PWD" --uid=codex \
        -p SupplementaryGroups=render -p DevicePolicy=closed -p 'DeviceAllow=/dev/kfd rw' \
        -p 'DeviceAllow=/dev/dri/renderD128 rw' -p 'DeviceAllow=/dev/dri/renderD129 rw' \
        -p LimitMEMLOCK=infinity -p MemoryMax=44G -p MemorySwapMax=0 -p RuntimeMaxSec=420 \
        -p "StandardOutput=truncate:$run/$stage.log" -p StandardError=inherit \
        /bin/bash "$PWD/streamdev/stream_smoke.sh" serve "$run" "$mode"
    active=yes
    for i in {1..110}; do
        systemctl is-active -q "$unit" || exit 1
        if curl --noproxy '*' -sf http://127.0.0.1:19884/health >/dev/null; then break; fi
        sleep 1
    done
    systemctl is-active -q "$unit"
    probe "$stage"
    if [[ $stage == cold ]]; then probe warm; fi
    stop_lab
done
probe verify

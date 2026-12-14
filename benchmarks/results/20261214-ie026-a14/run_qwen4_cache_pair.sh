#!/usr/bin/env bash
# Executed only under the existing ai-deploy lease and restoration watchdog.
set -euo pipefail
root=$1 reference=$2 scratch=${1%/*}
model=/nvme/lexar-2/ai/models/qwen4-qualification/Qwen4-35B-A3B-Quark-MXFP4-3a6923b99623cdad0d42ad68935a7fbc7d85cce5
test "$(findmnt -T "$root" -no TARGET)" = /nvme/lexar-1
test "$(findmnt -T "$model" -no TARGET)" = /nvme/lexar-2
if [[ -z "${3:-}" ]]; then
  mkdir "$root/artifacts"
  arms=(fresh retained)
elif [[ "$3" == --retained-only ]]; then
  test -d "$root/artifacts"
  test -s "$root/artifacts-retained.sha256"
  (cd "$root/artifacts" && sudo -n sha256sum -c --quiet "$root/artifacts-retained.sha256")
  arms=(retained)
else
  exit 2
fi
shopt -s nullglob
shards=("$model"/*.safetensors)
test "${#shards[@]}" -eq 33

function stamp() {
  local uptime unused
  read -r uptime unused </proc/uptime
  printf '%s %s\n' "$uptime" "$1" >>"$2"
}

for arm in "${arms[@]}"; do
  dir="$root/$arm"
  name="qwen4-engram-io_uring-${dir##*/}-${root##*/}-target"
  test ! -e "$root/watchdog-stop"
  sha256sum -c --quiet "$dir/target/inputs.sha256"
  fincore -b -n -o RES,SIZE,FILE "${shards[@]}" >"$dir/weights-before.tsv"
  cat /proc/diskstats >"$dir/disk-before.tsv"
  stamp launch_begin "$dir/timing.tsv"
  bash "$dir/target/launch.sh" io_uring
  test "$(sudo -n docker inspect -f '{{.Image}}' "$name")" = "$(cat "$dir/target/image-id.txt")"
  sudo -n docker inspect -f '{{.State.StartedAt}}' "$name" >"$dir/container-start.txt"
  CONTROL_CONTEXT_LEN=131072 bash "$scratch/await-control-smoke.sh" "$name"
  stamp health_smoke_end "$dir/timing.tsv"
  timeout -k 5 60 sudo -n docker exec "$name" python3 -c 'from vllm.radiance_certified_prefill import manifest; assert manifest() is not None'
  cat /proc/diskstats >"$dir/disk-ready.tsv"
  stamp bracket_begin "$dir/timing.tsv"
  timeout -k 10 300 python3 "$dir/gate/run_resident_panels.py" "$dir" "$reference" --single-panel
  stamp bracket_end "$dir/timing.tsv"
  sudo -n docker logs --timestamps "$name" >"$dir/server.log" 2>&1
  sudo -n docker stop --timeout 30 "$name"
  stamp stop_end "$dir/timing.tsv"
  fincore -b -n -o RES,SIZE,FILE "${shards[@]}" >"$dir/weights-after.tsv"
  du -sb "$root/artifacts" >"$dir/artifact-size.tsv"
  if [[ "$arm" == fresh ]]; then
    (
      cd "$root/artifacts"
      sudo -n find . -type f -print0 | LC_ALL=C sort -z | sudo -n xargs -0 -r sha256sum
    ) >"$root/artifacts-retained.sha256"
    test -s "$root/artifacts-retained.sha256"
    (cd "$root/artifacts" && sudo -n sha256sum -c --quiet "$root/artifacts-retained.sha256")
  fi
done

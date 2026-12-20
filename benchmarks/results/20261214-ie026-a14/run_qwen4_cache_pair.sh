#!/usr/bin/env bash
# Executed only under the existing ai-deploy lease and restoration watchdog.
set -euo pipefail
function cache_manifest() (
  cd "$1"
  local unexpected
  unexpected=$(sudo -n find . ! -type d ! -type f -print -quit) || return
  if [[ -n "$unexpected" ]]; then
    printf '%s\n' "unexpected entry in compiler artifact tree" >&2
    return 1
  fi
  sudo -n find . -type f -print0 | LC_ALL=C sort -z | sudo -n xargs -0 -r sha256sum
)

function verify_cache() (
  set -euo pipefail
  test -s "$2"
  local manifest
  manifest=$(cache_manifest "$1") || return
  printf '%s\n' "$manifest" | cmp -s "$2" -
)

# Reuse is deliberately restricted to the same boot, immutable image and
# ordered devices. Checkpoint bytes are verified separately at model admission.
function cache_identity() (
  set -euo pipefail
  local lane=$1 model=$2 drafter=$3 run_root=$4
  local device target_node dir checkpoint
  for device in 0000:03:00.0 0000:06:00.0; do
    target_node=$(readlink -e "/dev/dri/by-path/pci-$device-render")
    test -c "$target_node"
    printf '%s %s\n' "$device" "$target_node"
    cat "/sys/bus/pci/devices/$device"/{vendor,device,revision}
  done
  uname -r
  cat /proc/sys/kernel/random/boot_id
  cat "$lane/target/image-id.txt"
  # Remove just the per-arm container name and per-session artifact path.
  sed -E -e '/docker run /s/--name "[^"]+"/--name "research"/' \
    -e '/mkdir -p|:\/cache"/s|/nvme/lexar-1/[^" ]+/artifacts|ARTIFACT_ROOT|g' \
    "$lane/target/launch.sh" | sha256sum
  for dir in "$lane/target" "$lane/gate"; do
    (
      cd "$dir"
      find . -maxdepth 1 -type f ! -name inputs.sha256 ! -name input-paths \
        ! -name panel-controls.sha256 ! -name launch.sh ! -name start.txt -print0 \
        | LC_ALL=C sort -z | xargs -0 -r sha256sum
    )
  done
  for checkpoint in "$model" "$drafter"; do
    printf '%s\n' "$checkpoint"
    sudo -n sha256sum "$checkpoint/config.json"
    sudo -n stat -c '%d %i %s %Y %Z %n' "$checkpoint"/*.safetensors
  done
  # Name is a required path-sanity check, not part of the machine identity.
  test "${lane%/*}" = "$run_root"
)

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

root=$1 reference=$2 scratch=${1%/*}
model=/nvme/lexar-2/ai/models/qwen4-qualification/Qwen4-35B-A3B-Quark-MXFP4-3a6923b99623cdad0d42ad68935a7fbc7d85cce5
drafter=/nvme/lexar-2/ai/models/qwen4-qualification/Qwen4-35B-A3B-Dflash2-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
test "$(findmnt -T "$root" -no TARGET)" = /nvme/lexar-1
test "$(findmnt -T "$model" -no TARGET)" = /nvme/lexar-2
if [[ -z "${3:-}" ]]; then
  mkdir "$root/artifacts"
  arms=(fresh retained)
elif [[ "$3" == --retained-only ]]; then
  test -d "$root/artifacts"
  test -s "$root/artifacts-retained.sha256"
  verify_cache "$root/artifacts" "$root/artifacts-retained.sha256"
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
  identity=$(cache_identity "$dir" "$model" "$drafter" "$root")
  if [[ "$arm" == fresh ]]; then
    printf '%s\n' "$identity" >"$root/artifacts-identity.txt"
  else
    printf '%s\n' "$identity" | cmp -s "$root/artifacts-identity.txt" -
  fi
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
    cache_manifest "$root/artifacts" >"$root/artifacts-retained.sha256"
    verify_cache "$root/artifacts" "$root/artifacts-retained.sha256"
  fi
done

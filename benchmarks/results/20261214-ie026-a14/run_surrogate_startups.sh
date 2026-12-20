#!/usr/bin/env bash
# Run only inside the admitted outer research lease and restoration trap.
set -euo pipefail
s=$1 r=$2
model=/nvme/lexar-2/ai/models/Qwen3.5-0.8B-Qwen
shard=$model/model.safetensors-00001-of-00001.safetensors
image=$(cat "$r/target/image-id.txt")
test "$(findmnt -T "$r" -no TARGET)" = /nvme/lexar-1
test "$(findmnt -T "$model" -no TARGET)" = /nvme/lexar-2
test "$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render)" = /dev/dri/renderD128
test "$(readlink -f /dev/dri/by-path/pci-0000:06:00.0-render)" = /dev/dri/renderD129
sudo -n sha256sum "$model/config.json" "$model/model.safetensors.index.json" >"$r/model-metadata.sha256"
sudo -n stat -c '%d %i %s %Y %Z' "$shard" >"$r/model-before.txt"
if [[ -f "$r/artifact-ab.json" ]]; then
  test -s "$r/artifact-manifest.sha256"
  (
    cd "$r/retained-artifacts"
    test -z "$(find . ! -type d ! -type f -print -quit)"
    diff -u <(cut -d ' ' -f3- "$r/artifact-manifest.sha256" | LC_ALL=C sort) \
      <(find aiter triton -type f -print | LC_ALL=C sort)
    sha256sum -c --quiet "$r/artifact-manifest.sha256"
  )
  test -d "$r/fresh-artifacts"
  test -z "$(find "$r/fresh-artifacts" -mindepth 1 -maxdepth 1 -print -quit)"
else
  mkdir "$r/cache"
fi
for arm in first second; do
  dir="$r/$arm"
  mkdir "$dir"
  cache="$r/cache"
  if [[ -f "$r/artifact-ab.json" ]]; then
    cache="$r/fresh-artifacts"
    if [[ "$arm" == first ]]; then cache="$r/retained-artifacts"; fi
  fi
  name="radiance-a14-${r##*/}-$arm"
  test ! -e "$r/watchdog-stop"
  test "$(sudo -n docker inspect -f '{{.State.Running}}' vllm-radiance)" = false
  test "$(sudo -n amd-smi process -g 0 1 | grep -c 'No running processes detected')" = 2
  awk '$1=="MemAvailable:" {exit !($2 >= 44*1024*1024)}' /proc/meminfo
  sudo -n fincore -b -n -o RES,PAGES,SIZE "$shard" >"$dir/cache-before.txt"
  cat /proc/diskstats >"$dir/disk-before.txt"
  sudo -n docker run -d --name "$name" \
    --memory 44g --memory-swap 44g --cpus 4 --shm-size 24g \
    --device /dev/kfd --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
    -p 127.0.0.1:18746:8000 -v "$model:/model:ro" -v "$cache:/cache" \
    -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
    -e AITER_JIT_DIR=/cache/aiter -e MAX_JOBS=2 -e ROCR_VISIBLE_DEVICES=0,1 \
    -e NCCL_GRAPH_MIXING_SUPPORT=1 -e NCCL_P2P_DISABLE=0 \
    -e HSA_FORCE_FINE_GRAIN_PCIE=1 -e HSA_ENABLE_IPC_MODE_LEGACY=0 \
    -e VLLM_GDN_DECODE_KERNEL=triton -e VLLM_ROCM_USE_AITER=1 \
    "$image" --model /model --served-model-name a14-qwen35-surrogate \
    --language-model-only --tensor-parallel-size 2 --cpu-offload-gb 0 \
    --no-enable-prefix-caching --max-model-len 4096 --kv-cache-memory-bytes 536870912 \
    --max-num-seqs 2 --max-num-batched-tokens 4096 --enforce-eager
  test "$(sudo -n docker inspect -f '{{.Image}}' "$name")" = "$image"
  sudo -n docker inspect -f '{{.State.StartedAt}}' "$name" >"$dir/container-start.txt"
  status=0
  python3 "$r/gate/surrogate_smoke.py" >"$dir/smoke.json" || status=$?
  sudo -n docker logs --timestamps "$name" >"$dir/server.log" 2>&1
  cat /proc/diskstats >"$dir/disk-ready.txt"
  sudo -n fincore -b -n -o RES,PAGES,SIZE "$shard" >"$dir/cache-after.txt"
  sudo -n docker stop --timeout 15 "$name"
  test "$status" = 0
done
sudo -n stat -c '%d %i %s %Y %Z' "$shard" >"$r/model-after.txt"
cmp "$r/model-before.txt" "$r/model-after.txt"

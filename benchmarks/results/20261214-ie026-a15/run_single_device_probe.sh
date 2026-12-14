#!/usr/bin/env bash
# Run only as a child of the admitted TP2 research lease.
set -euo pipefail
root=$1
lane=$2
case "$lane" in warmup|isolated|co-resident) ;; *) exit 2 ;; esac
test "$(findmnt -T "$root" -no TARGET)" = /nvme/lexar-1
test ! -e "$root/watchdog-stop"
device=/sys/bus/pci/devices/0000:03:00.0
test "$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render)" = /dev/dri/renderD128
test "$(cat "$device/vendor")" = 0x1002
free=$(($(cat "$device/mem_info_vram_total") - $(cat "$device/mem_info_vram_used")))
test "$free" -ge "$((8 * 1024**3))"
awk '/^MemAvailable:/ {exit !($2 >= 44*1024*1024)}' /proc/meminfo
image=sha256:d56c7e8556848c8e0d04c5150f28a0eeec19b95ff036830aa7e0fbd13d2bb731
model=/nvme/lexar-2/ai/models/Qwen3.5-0.8B-Qwen
test "$(findmnt -T "$model" -no TARGET)" = /nvme/lexar-2
printf '%s  %s\n' b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204 "$model/config.json" \
  | sudo -n sha256sum -c --quiet
name="radiance-a15-${root##*/}-probe-$lane"
mkdir -p "$root/probe-cache"
read -r start _ </proc/uptime
timeout -k 5 100 sudo -n docker run --pull never --rm --name "$name" --network none \
  --memory 4g --memory-swap 4g --cpus 4 --device /dev/kfd --device /dev/dri/renderD128 \
  -v "$root/probe:/probe:ro" -v "$model/config.json:/model/config.json:ro" \
  -v "$root/probe-cache:/cache" -e TRITON_CACHE_DIR=/cache/triton -e HIP_VISIBLE_DEVICES=0 \
  --entrypoint python3 "$image" /probe/check_qwen35_surrogate_gdn.py /model/config.json \
  >"$root/probe-$lane.json"
read -r finish _ </proc/uptime
printf '%s %s %s\n' "$lane" "$start" "$finish" >>"$root/probe-timing.tsv"

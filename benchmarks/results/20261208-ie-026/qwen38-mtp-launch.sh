set -euo pipefail
r=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
model=/nvme/lexar-2/ai/models/Qwen3.8-27B-FP8-Qwen
mode=${1:?specify control or mtp}
case "$mode" in
  control) spec=() ;;
  mtp) spec=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}') ;;
  *) exit 2 ;;
esac
test "$(readlink -f /dev/dri/by-path/pci-0000:03:00.0-render)" = /dev/dri/renderD128
test "$(readlink -f /dev/dri/by-path/pci-0000:06:00.0-render)" = /dev/dri/renderD129
test "$(sudo -n amd-smi process -g 0 1 | grep -c 'No running processes detected')" = 2
awk '$1=="MemAvailable:" {exit !($2 >= 44*1024*1024)}' /proc/meminfo
exec sudo -n docker run -d --name "ie026-qwen38-$(basename "$r")-$mode" \
 --memory 44g --memory-swap 44g --cpus 4 --shm-size 24g \
 --device /dev/kfd --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
 -e ROCR_VISIBLE_DEVICES=0,1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
 -v "$model:/model:ro" -p 127.0.0.1:18746:8000 --entrypoint python3 \
 "$(cat "$r/target/image-id.txt")" -m vllm.entrypoints.openai.api_server \
 --model /model --served-model-name qwen38-ie026 --tensor-parallel-size 2 \
 --max-model-len 8192 --max-num-batched-tokens 2048 --max-num-seqs 4 \
 --gpu-memory-utilization .70 --cpu-offload-gb 0 --kv-cache-dtype fp8 --enforce-eager "${spec[@]}"

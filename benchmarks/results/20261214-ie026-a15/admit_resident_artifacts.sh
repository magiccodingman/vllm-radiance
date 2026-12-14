#!/usr/bin/env bash
# Invoke during staging, before the exclusive serve wrapper stops any endpoint.
set -euo pipefail
root=$(realpath "$1")
seed=${2:-}
test "$(findmnt -T "$root" -no TARGET)" = /nvme/lexar-1
source "$root/gate/run_qwen4_cache_pair.sh"
model=/nvme/lexar-2/ai/models/qwen4-qualification/Qwen4-35B-A3B-Quark-MXFP4-3a6923b99623cdad0d42ad68935a7fbc7d85cce5
draft=/nvme/lexar-2/ai/models/qwen4-qualification/Qwen4-35B-A3B-Dflash2-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
test "$(findmnt -T "$model" -no TARGET)" = /nvme/lexar-2
cache_identity "$root" "$model" "$draft" "$(dirname "$root")" >"$root/cache-identity.txt"
mkdir "$root/artifacts"
if [[ -n "$seed" ]]; then
  seed=$(realpath "$seed")
  test "$(findmnt -T "$seed" -no TARGET)" = /nvme/lexar-1
  test "$(cat "$seed/exit-status.txt")" = 0
  cmp "$seed/cache-identity.txt" "$root/cache-identity.txt"
  verify_cache "$seed/artifacts" "$seed/cache-final.sha256"
  sudo -n cp -a --reflink=auto "$seed/artifacts/." "$root/artifacts/"
  verify_cache "$root/artifacts" "$seed/cache-final.sha256"
  cp "$seed/cache-final.sha256" "$root/cache-admitted.sha256"
fi

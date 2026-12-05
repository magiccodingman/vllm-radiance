#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
  echo "Usage: $0 PREPARED_VLLM_CONTEXT NEW_RUNTIME_CONTEXT" >&2
  exit 2
fi

payload=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$payload/../.." && pwd)
embedding=$1/vllm/models/qwen4_exp/nvidia/ngram_embedding.py
context=$2
expected=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["runtime_embedding_sha256"])' "$payload/SOURCE_PROVENANCE.json")
actual=$(sha256sum < "$embedding")
if [[ ${actual%% *} != "$expected" ]]; then
  echo "Engram module differs from the pinned runtime payload. Rerun prepare-source.sh." >&2
  exit 1
fi

mkdir -- "$context"
cp -- "$payload/Dockerfile.runtime" "$context/Dockerfile"
cp -- "$repo/_patchlib.py" "$repo/patch_from_json_filter.py" "$repo/patch_qwen_tool_grammar.py" "$context/"
cp -- "$repo/patch_chat_stream_tool_finish.py" "$repo/patch_completion_structured_reasoning.py" "$context/"
cp -- "$repo/patch_lfm3_backport.py" "$repo/patch_quark_mxfp4_moe.py" "$context/"
cp -- "$embedding" "$context/ngram_embedding.py"
(
  cd -- "$context"
  sha256sum Dockerfile _patchlib.py ngram_embedding.py patch_chat_stream_tool_finish.py patch_completion_structured_reasoning.py patch_from_json_filter.py patch_lfm3_backport.py patch_quark_mxfp4_moe.py patch_qwen_tool_grammar.py
)

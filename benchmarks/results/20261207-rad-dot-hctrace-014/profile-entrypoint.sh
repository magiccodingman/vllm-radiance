#!/bin/bash
set -euo pipefail
prof=/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/bin/rocprofv3
exec "$prof" --selected-regions --kernel-trace --hip-runtime-trace --marker-trace \
  --output-format json --output-directory /width-layer-captures/profiler \
  --output-file %pid% -- /usr/local/bin/vllm serve "$@"

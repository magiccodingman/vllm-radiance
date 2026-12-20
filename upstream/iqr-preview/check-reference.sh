#!/usr/bin/env bash
# Configuration, metadata and plugins only. No model server.
set -euo pipefail
build=$(realpath "${1:?reference build}")
models=$(realpath "${2:?IQ5R model directory}")
docker run --rm --network none --memory 4g --memory-swap 4g --user "$(id -u):$(id -g)" \
  -e RADIANCE_HOME=/build/radiance_home -e HOME=/tmp \
  -v "$build:/build:ro" -v "$models:/models:ro" -v "$(realpath "$(dirname "$0")"):/preview:ro" \
  --entrypoint bash "${BASE_IMAGE:-radiance-helper:pr52-9648aa9d}" -ec '
test ! -e /dev/kfd && test ! -e /dev/dri || exit 1
/build/bin/rad-info --plugins | grep -E "libr4d .*gfx1201|qwen4exp_fp8 .*architecture"
/build/bin/rad-info --planes blk.1.ple_ngram.weight /models/qwen4-35b-a3b-iq5r-v4-df2-1215.rad
/build/bin/radiance --config /preview/iq5r.yaml --check'

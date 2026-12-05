#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
  echo "Usage: $0 VLLM_CHECKOUT NEW_CONTEXT_DIRECTORY" >&2
  exit 2
fi

payload=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$payload/../.." && pwd)
source=$1
context=$2
revision=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["base_commit"])' "$payload/SOURCE_PROVENANCE.json")
git -C "$source" cat-file -e "$revision^{commit}"
python3 - "$payload" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

payload = Path(sys.argv[1])
for name, expected in json.loads((payload / "SOURCE_PROVENANCE.json").read_text())["sha256"].items():
    actual = hashlib.sha256((payload / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Digest mismatch for {name}: {actual}")
PY

mkdir -- "$context"
git -C "$source" archive "$revision" | tar -x -C "$context"
git -C "$context" apply --no-index --check "$payload/rocm-direct-reader.patch"
git -C "$context" apply --no-index "$payload/rocm-direct-reader.patch"
python3 "$repo/patch_xgrammar_request_whitespace.py" --root "$context/vllm/v1/structured_output"

python3 - "$context/docker/Dockerfile.rocm" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text()
for stage, settings in {
    "FROM dev AS version-calc": "ENV SETUPTOOLS_SCM_PRETEND_VERSION=0.34.1rc1.dev0+g937ab3837",
    "FROM triton-kernels AS csrc": "ENV MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2",
}.items():
    if source.count(stage + "\n") != 1:
        raise SystemExit(f"Missing or ambiguous Dockerfile stage: {stage}")
    source = source.replace(stage + "\n", f"{stage}\n{settings}\n")
path.write_text(source)
PY

git -C "$source" rev-parse "$revision"

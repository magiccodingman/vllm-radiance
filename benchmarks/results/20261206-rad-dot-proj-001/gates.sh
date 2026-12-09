set -euo pipefail
run=$1 workspace=$2
repo="$workspace/rad-dot-proj-001"
d="$repo/benchmarks/results/20261206-rad-dot-proj-001"
p=$(dirname "$run")
original=$(cat "$p/ie016-selector.txt")
sudo -n env PYTHONPATH="$repo/benchmarks/conformance/src" python3 \
 "$repo/benchmarks/results/20261206-ie-015/assess_deferred.py" "$run" 12156 >"$run/fidelity.json"
sudo -n env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /nvme/lexar-1/workspace/venv/vllm-bench-env/bin/python \
 "$repo/benchmarks/results/20261206-ie-016/assess_selector.py" "$run" "$run/fidelity.json" >"$run/selector.json"
python3 "$d/check_gate.py" "$run/selector.json" "$run/fidelity.json" >"$run/gate.json"
sudo -n env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /nvme/lexar-1/workspace/venv/vllm-bench-env/bin/python - "$run" "$original" "$repo" >"$run/stock-control.json" <<'PYCODE'
import json,sys
from pathlib import Path
run,orig,repo=map(Path,sys.argv[1:])
sys.path.insert(0,str(repo/"benchmarks/results/20261206-ie-016"))
from assess_selector import load,unpack,compare
data=[]
for rank in (0,1):
 a,b=[unpack(load(root/"target/captures"/f"on-0-selector-rank-{rank}.pt")) for root in (orig,run)]
 data.append(compare(a,b))
print(json.dumps(data,indent=2))
PYCODE

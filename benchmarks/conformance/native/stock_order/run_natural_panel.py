"""Exercise greedy Qwen4 continuations with a bounded eager projection scope."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4
import sys

from check_qwen4_host_kv_retention import tokenize
from check_qwen4_mtp_parity import PROMPTS, TRIALS, compare
from run_kv_offload_restore_gate import request_json

MODEL = "qwen4-fp8-control"
SERVER = "http://127.0.0.1:18746"


def drained_sizes(paths):
    deadline = monotonic() + 8
    previous = None
    while monotonic() < deadline:
        sizes = tuple(p.stat().st_size if p.exists() else 0 for p in paths)
        if sizes == previous:
            return sizes
        previous = sizes
        sleep(1)
    raise RuntimeError("verifier scope records did not drain")


def capture(root, mode, *, mixed=False):
    paired = os.getenv("RADIANCE_PAIRED_NATURAL") == "1"
    if paired and not mixed:
        raise ValueError("paired admission requires mixed natural cases")
    marker_name = "ie024-graph-scope.json" if os.getenv("RADIANCE_GRAPH_SCOPE_PANEL") == "1" else "ie023-natural.json"
    marker = root / "captures" / marker_name
    rank_paths = [marker.parent / f"ie023-natural-rank{rank}.jsonl" for rank in range(2)]
    offsets = [p.stat().st_size if p.exists() else 0 for p in rank_paths]
    if marker.exists():
        raise ValueError("an existing natural scope marker must be reconciled")
    prompts = {case: tokenize(SERVER, MODEL, prompt) if isinstance(prompt, str) else prompt
               for case, prompt in PROMPTS.items()}
    panel = [(case, trial, f"ie023-{uuid4().hex}") for case in prompts for trial in TRIALS]
    admission = marker.parent / "ie024-paired-admission.json"
    if mode not in ("stock", "target"):
        plan = {owner: [len(prompts[case]), len(prompts[case]) + 35]
                for case, _, owner in panel}
        with marker.open("x") as stream:
            json.dump(plan, stream)
    def complete(item):
        case, trial, owner = item
        body = dict(model=MODEL, prompt=prompts[case], temperature=0, seed=20260823,
                    max_tokens=32, logprobs=5, return_token_ids=True,
                    request_id=owner, cache_salt=owner)
        result = request_json("POST", SERVER + "/v1/completions", body, timeout=65)
        return dict(case=case, trial=trial, response=result)

    with (root / f"{mode}.jsonl").open("x") as receipt:
        if mixed:
            # Pair distinct prompt families and retain both scheduled owners.
            middle = len(panel) // 2
            with ThreadPoolExecutor(max_workers=2) as worker:
                for pair in zip(panel[:middle], panel[middle:], strict=True):
                    if paired:
                        with admission.open("x") as stream:
                            json.dump([item[2] for item in pair], stream)
                    try:
                        for result in worker.map(complete, pair):
                            print(json.dumps(result), file=receipt, flush=True)
                    finally:
                        if paired:
                            admission.unlink()
        else:
            for item in panel:
                print(json.dumps(complete(item)), file=receipt, flush=True)
    drained_sizes(rank_paths)
    geometry, scopes = [], []
    for path, offset in zip(rank_paths, offsets, strict=True):
        counts = Counter()
        scope = []
        if path.exists():
            with path.open() as capture:
                capture.seek(offset)
                for row in map(json.loads, capture):
                    scope.append(row)
                    if row["selected"]:
                        counts[row["batch"], row["selected"]] += 1
        scopes.append(scope)
        geometry.append([dict(batch=batch, selected=selected, forwards=count)
                         for (batch, selected), count in sorted(counts.items())])
    (root / f"{mode}-geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    hashes = [sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest() for scope in scopes]
    (root / f"{mode}-scope-hashes.json").write_text(json.dumps(hashes) + "\n")
    if mode in ("stock", "target"):
        return 0
    if not geometry[0] or geometry[0] != geometry[1] or hashes[0] != hashes[1]:
        raise ValueError("candidate dispatch absent or unequal across ranks")
    if marker_name == "ie024-graph-scope.json":
        required_mode = os.getenv("RADIANCE_PROJECTION_REQUIRED_MODE", "FULL")
        if required_mode not in ("FULL", "NONE"):
            raise ValueError("invalid required projection execution mode")
        if not any(row["selected"] and row.get("graph_mode") == required_mode for row in scopes[0]):
            raise ValueError(f"no selected {required_mode} projection execution observed")
    if mode.startswith("width") and not any(row["selected"] > 1 for row in geometry[0]):
        raise ValueError("no multi-row verification dispatch observed")
    if mixed and mode.startswith("width") and not any(
        len({entry[0] for entry in row["rows"]}) == 2 and row["selected"] > 2
        for row in scopes[0]
    ):
        raise ValueError("no two-owner verifier forward observed")
    return compare(SimpleNamespace(reference=root / "stock.jsonl", candidate=root / f"{mode}.jsonl",
                                   output=root / f"{mode}-compared.json"))


if __name__ == "__main__":
    raise SystemExit(capture(Path(sys.argv[1]), sys.argv[2]))
